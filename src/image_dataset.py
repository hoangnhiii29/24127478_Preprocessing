"""Project-local, versioned Kaggle download and read-only integrity validation.

Only a fresh successful Kaggle archive extraction can establish a manifest.
An existing payload is never promoted to trusted data merely because it has
plausible directory names. Statistics and class names are discovered separately.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


DATASET_HANDLE = "puneet6060/intel-image-classification"
DATASET_VERSION = 2
VERSIONED_HANDLE = f"{DATASET_HANDLE}/versions/{DATASET_VERSION}"


class DatasetIntegrityError(RuntimeError):
    """The existing dataset is incomplete, ambiguous, or changed."""


class DatasetDownloadError(RuntimeError):
    """The public dataset could not be downloaded."""


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _check_local_cache_paths(project_root: Path, *paths: Path) -> None:
    """Reject redirected cache roots before any downloader can write to them."""
    for path in paths:
        if not path.resolve().is_relative_to(project_root):
            raise DatasetIntegrityError(f"Cache path is outside the repository: {path}")
        for ancestor in (path, *path.parents):
            if ancestor == project_root:
                break
            if _is_link(ancestor):
                raise DatasetIntegrityError(f"Symlinks/junctions are not allowed in the cache: {ancestor}")


def find_project_root(start: Path | None = None) -> Path:
    """Find repository markers from root, book/, or a nested build directory."""
    current = Path.cwd() if start is None else Path(start)
    current = current.resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if ((candidate / "requirements.txt").is_file()
                and (candidate / "_config.yml").is_file()
                and (candidate / "_toc.yml").is_file()):
            return candidate
    raise FileNotFoundError(
        "Could not find the project root containing requirements.txt, _config.yml, and "
        "_toc.yml. Open the notebook from the repository or its book/ directory."
    )


def _visible_children(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if not p.name.startswith(".")),
                  key=lambda p: p.name)


def discover_splits(root: Path) -> dict[str, Path]:
    """Resolve flat/nested split containers and reject duplicate or invalid layouts."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise DatasetIntegrityError(f"Dataset directory does not exist: {root}")
    result = {}
    for key, name in (("train", "seg_train"), ("test", "seg_test"), ("pred", "seg_pred")):
        named = [p for p in (root, *root.rglob(name)) if p.is_dir() and p.name == name]
        # A repeated split name is an archive wrapper, not a class label.
        leaves = [p for p in named if not any(q != p and p in q.parents for q in named)]
        if len(leaves) != 1:
            raise DatasetIntegrityError(
                f"Expected exactly one {name} data directory; found {len(leaves)} in {root}. "
                "The dataset is missing a split or contains ambiguous duplicate copies."
            )
        result[key] = leaves[0]
    for key in ("train", "test"):
        children = _visible_children(result[key])
        labels = [p for p in children if p.is_dir()]
        if not labels or any(p.is_file() for p in children):
            raise DatasetIntegrityError(f"Split {key} must contain class directories: {result[key]}")
        for label in labels:
            if not any(p.is_file() for p in label.rglob("*")):
                raise DatasetIntegrityError(f"Empty class in split {key}: {label.name}")
    train_labels = {p.name for p in _visible_children(result["train"]) if p.is_dir()}
    test_labels = {p.name for p in _visible_children(result["test"]) if p.is_dir()}
    if train_labels != test_labels:
        raise DatasetIntegrityError(
            "Train/test class names are inconsistent. "
            f"Train only: {sorted(train_labels - test_labels)}; "
            f"test only: {sorted(test_labels - train_labels)}."
        )
    if not any(p.is_file() for p in result["pred"].rglob("*")):
        raise DatasetIntegrityError("The prediction split contains no data files.")
    return result


def _file_manifest(root: Path) -> dict[str, dict[str, int | str]]:
    records = {}
    resolved_root = root.resolve()
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        if _is_link(path) or not path.resolve().is_relative_to(resolved_root):
            raise DatasetIntegrityError(f"Symlinks/junctions are not allowed in the cache: {path}")
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        records[path.relative_to(root).as_posix()] = {
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }
    return records


def _download_dataset(destination: Path) -> Path:
    """Download a public pinned bundle into a new directory; never request login."""
    try:
        import kagglehub
    except ImportError as exc:
        raise DatasetDownloadError(
            "kagglehub is missing. Run python -m pip install -r requirements.txt "
            "in the project environment, then select Restart & Run All."
        ) from exc
    try:
        # output_dir bypasses personal caches. force_download deliberately stays False.
        return Path(kagglehub.dataset_download(VERSIONED_HANDLE, output_dir=str(destination)))
    except Exception as exc:
        raise DatasetDownloadError(
            f"Could not download {VERSIONED_HANDLE} with kagglehub ({type(exc).__name__}: {exc}). "
            "Check the Internet connection, proxy/firewall, Kaggle access, and cache write permissions. "
            "This public dataset does not require entering a token in the notebook. If Kaggle returns "
            "401/403, check the current service status/access permissions and try again. "
            "No synthetic data or substitute statistics have been generated."
        ) from exc


def _cache_error(cache: Path, detail: str) -> DatasetIntegrityError:
    return DatasetIntegrityError(
        f"Invalid dataset cache: {detail}. Existing data has been preserved at {cache}. "
        "Restore the files from a complete backup, or manually preserve/move this cache directory "
        "outside .cache/intel-image-classification, then select Restart & Run All to download "
        "the dataset automatically. The notebook does not delete, move, or overwrite existing data."
    )


def ensure_intel_dataset(project_root: Path) -> dict:
    """Reuse a fully verified cache offline, or download once into an empty cache.

    The integrity manifest is a local baseline of a successful extraction, not
    an upstream authenticity signature. Every original payload file is hashed
    on each invocation. Damaged encoded images from the source are left for the
    notebook's per-image decoding report rather than silently removed.
    """
    project_root = Path(project_root).resolve()
    cache = project_root / ".cache" / "intel-image-classification"
    destination = cache / f"dataset-v{DATASET_VERSION}"
    manifest_path = cache / "integrity.json"
    _check_local_cache_paths(project_root, cache, destination, manifest_path)
    source = "reuse"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (not isinstance(manifest, dict)
                    or manifest.get("schema_version") != 1
                    or manifest.get("dataset_handle") != VERSIONED_HANDLE
                    or not isinstance(manifest.get("files"), dict)
                    or not manifest["files"]):
                raise ValueError("invalid manifest version, source, or file inventory")
            if not destination.is_dir():
                raise ValueError("missing payload directory")
            actual = _file_manifest(destination)
            expected = manifest["files"]
            missing = sorted(expected.keys() - actual.keys())
            added = sorted(actual.keys() - expected.keys())
            modified = sorted(name for name in expected.keys() & actual.keys()
                              if expected[name] != actual[name])
            if missing or added or modified:
                raise ValueError(
                    f"missing files={len(missing)}, added={len(added)}, modified={len(modified)}; "
                    f"examples={(missing + added + modified)[:5]}"
                )
            split_dirs = discover_splits(destination)
        except (OSError, ValueError, TypeError, DatasetIntegrityError) as exc:
            raise _cache_error(cache, str(exc)) from exc
    else:
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise _cache_error(cache, "the payload already exists without a trusted integrity.json")
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatasetDownloadError(f"Could not create cache directory {cache}; check write permissions: {exc}") from exc
        dataset_root = _download_dataset(destination).resolve()
        if dataset_root != destination.resolve():
            raise _cache_error(cache, f"kagglehub returned a path outside output_dir: {dataset_root}")
        try:
            split_dirs = discover_splits(dataset_root)
            manifest = {"schema_version": 1, "dataset_handle": VERSIONED_HANDLE,
                        "files": _file_manifest(dataset_root)}
            # Exclusive creation cannot overwrite an existing manifest.
            with manifest_path.open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
        except (OSError, ValueError, TypeError, DatasetIntegrityError) as exc:
            raise _cache_error(cache, f"download completed, but validation/manifest saving failed: {exc}") from exc
        source = "download"
    return {"dataset_root": destination.resolve(), "split_dirs": split_dirs,
            "source": source, "dataset_handle": VERSIONED_HANDLE,
            "dataset_version": DATASET_VERSION, "manifest_path": manifest_path,
            "verified_files": len(manifest["files"])}
