"""Regression tests for image inspection, using tiny isolated image fixtures.

These fixtures test failure handling; they never replace the Kaggle dataset in
the notebook. Run with ``python -m unittest discover -s tests -p test_image_inspection.py -v``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import image_dataset  # noqa: E402
from image_inspection import scan_image_metadata, sample_train_images  # noqa: E402


def save_image(path: Path, mode: str = "RGB", size=(17, 11), fmt="PNG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size).save(path, format=fmt)


def make_dataset(root: Path, *, nested: bool = True) -> dict[str, Path]:
    """Create a deliberately small, valid layout independent of Kaggle counts."""
    splits = {}
    for key, name in (("train", "seg_train"), ("test", "seg_test"), ("pred", "seg_pred")):
        folder = root / name / name if nested else root / name
        splits[key] = folder
        if key == "pred":
            save_image(folder / "prediction.jpg", fmt="JPEG")
        else:
            for label in ("coast", "forest"):
                save_image(folder / label / f"{key}_{label}.jpg", fmt="JPEG")
    return splits


def snapshot_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class DatasetLocationTests(unittest.TestCase):
    def test_project_root_resolves_from_root_book_and_build_working_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "requirements.txt").write_text("", encoding="utf-8")
            book = project / "book"
            book.mkdir()
            (project / "_config.yml").write_text("", encoding="utf-8")
            (project / "_toc.yml").write_text("", encoding="utf-8")
            build = project / "_build" / "jupyter_execute"
            build.mkdir(parents=True)
            module = project / "src" / "image_dataset.py"
            module.parent.mkdir()
            module.write_text("", encoding="utf-8")
            for start in (project, book, build, module):
                with self.subTest(start=start):
                    self.assertEqual(image_dataset.find_project_root(start), project.resolve())

    def test_nested_and_flat_splits_resolve_to_image_containers(self):
        for nested in (False, True):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                expected = make_dataset(folder / "wrapper", nested=nested)
                actual = image_dataset.discover_splits(folder)
                self.assertEqual(actual, expected)

    def test_ambiguous_duplicate_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            make_dataset(folder / "one")
            make_dataset(folder / "two")
            with self.assertRaises(image_dataset.DatasetIntegrityError):
                image_dataset.discover_splits(folder)

    def test_missing_split_and_mismatched_class_names_are_rejected(self):
        for scenario in ("missing_prediction", "mismatched_class"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                if scenario == "missing_prediction":
                    for split in ("seg_train", "seg_test"):
                        save_image(folder / split / "coast" / "one.png")
                else:
                    splits = make_dataset(folder)
                    (splits["test"] / "forest" / "test_forest.jpg").unlink()
                    (splits["test"] / "forest").rmdir()
                    save_image(splits["test"] / "mountain" / "one.png")
                with self.assertRaises(image_dataset.DatasetIntegrityError):
                    image_dataset.discover_splits(folder)


class DatasetCacheTests(unittest.TestCase):
    def _fake_download(self, destination: Path) -> Path:
        make_dataset(destination)
        return destination

    def test_valid_cache_reuses_data_offline_without_any_file_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            with patch.object(image_dataset, "_download_dataset", side_effect=self._fake_download) as download:
                first = image_dataset.ensure_intel_dataset(project)
                self.assertEqual(download.call_count, 1)
            snapshot = snapshot_files(project)
            with patch.object(image_dataset, "_download_dataset", side_effect=AssertionError("offline: download forbidden")):
                second = image_dataset.ensure_intel_dataset(project)
            self.assertEqual(first["source"], "download")
            self.assertEqual(second["source"], "reuse")
            self.assertEqual(first["split_dirs"], second["split_dirs"])
            self.assertEqual(snapshot_files(project), snapshot)

    def test_missing_modified_and_added_files_reject_cache_without_repairing_it(self):
        for change in ("missing", "same_length_modified", "zero_bytes", "added"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                with patch.object(image_dataset, "_download_dataset", side_effect=self._fake_download):
                    first = image_dataset.ensure_intel_dataset(project)
                original = next(first["split_dirs"]["train"].rglob("*.jpg"))
                if change == "missing":
                    original.unlink()
                elif change == "same_length_modified":
                    data = bytearray(original.read_bytes())
                    data[-1] ^= 1
                    original.write_bytes(data)
                elif change == "zero_bytes":
                    original.write_bytes(b"")
                else:
                    save_image(first["split_dirs"]["train"] / "coast" / "extra.png")
                damaged_snapshot = snapshot_files(project)
                with patch.object(image_dataset, "_download_dataset", side_effect=AssertionError("must not overwrite cache")):
                    with self.assertRaises(image_dataset.DatasetIntegrityError):
                        image_dataset.ensure_intel_dataset(project)
                self.assertEqual(snapshot_files(project), damaged_snapshot)

    def test_payload_without_manifest_is_rejected_without_trusting_or_overwriting_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            with patch.object(image_dataset, "_download_dataset", side_effect=self._fake_download):
                image_dataset.ensure_intel_dataset(project)
            manifests = list(project.rglob("integrity.json"))
            self.assertEqual(len(manifests), 1)
            manifests[0].unlink()
            snapshot = snapshot_files(project)
            with patch.object(image_dataset, "_download_dataset", side_effect=AssertionError("must not overwrite unverified files")):
                with self.assertRaises(image_dataset.DatasetIntegrityError):
                    image_dataset.ensure_intel_dataset(project)
            self.assertEqual(snapshot_files(project), snapshot)

    def test_failed_download_never_records_a_complete_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            failure = image_dataset.DatasetDownloadError("Test fixture: network unavailable")
            with patch.object(image_dataset, "_download_dataset", side_effect=failure):
                with self.assertRaises(image_dataset.DatasetDownloadError):
                    image_dataset.ensure_intel_dataset(project)
            self.assertFalse(list(project.rglob("integrity.json")))

    def test_manifest_with_invalid_json_structure_has_clear_integrity_error(self):
        for invalid in (None, [], "not a manifest"):
            with self.subTest(manifest=invalid), tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                with patch.object(image_dataset, "_download_dataset", side_effect=self._fake_download):
                    image_dataset.ensure_intel_dataset(project)
                manifest = next(project.rglob("integrity.json"))
                manifest.write_text(json.dumps(invalid), encoding="utf-8")
                snapshot = snapshot_files(project)
                with patch.object(image_dataset, "_download_dataset", side_effect=AssertionError("must preserve invalid cache")):
                    with self.assertRaises(image_dataset.DatasetIntegrityError):
                        image_dataset.ensure_intel_dataset(project)
                self.assertEqual(snapshot_files(project), snapshot)

    def test_linked_cache_root_cannot_write_outside_the_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            project, external = parent / "project", parent / "external"
            project.mkdir()
            external.mkdir()
            try:
                (project / ".cache").symlink_to(external, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"OS does not permit directory symlink fixtures: {exc}")
            with patch.object(image_dataset, "_download_dataset", side_effect=AssertionError("outside download forbidden")):
                with self.assertRaises(image_dataset.DatasetIntegrityError):
                    image_dataset.ensure_intel_dataset(project)
            self.assertEqual(list(external.iterdir()), [])


class ImageMetadataTests(unittest.TestCase):
    def test_actual_format_channels_prediction_labels_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            splits = make_dataset(root)
            save_image(splits["train"] / "coast" / "jpeg_disguised_as_png.png", size=(23, 19), fmt="JPEG")
            save_image(splits["train"] / "forest" / "gray.png", mode="L", size=(9, 13))
            save_image(splits["test"] / "forest" / "alpha.png", mode="RGBA", size=(8, 7))
            corrupt = splits["train"] / "coast" / "broken.jpg"
            corrupt.write_bytes(b"This is not an encoded image.")
            truncated = splits["pred"] / "truncated.jpg"
            save_image(truncated, size=(300, 300), fmt="JPEG")
            truncated.write_bytes(truncated.read_bytes()[:700])
            original_files = snapshot_files(root)
            metadata = scan_image_metadata(splits)
            by_name = {Path(row["relative_path"]).name: row for _, row in metadata.iterrows()}

            disguised = by_name["jpeg_disguised_as_png.png"]
            self.assertEqual(disguised["status"], "ok")
            self.assertEqual(disguised["format"], "JPEG")
            self.assertEqual((disguised["width"], disguised["height"]), (23, 19))
            self.assertEqual(disguised["channels"], 3)
            self.assertEqual(by_name["gray.png"]["channels"], 1)
            self.assertEqual(by_name["gray.png"]["color_mode"], "L")
            self.assertEqual(by_name["alpha.png"]["channels"], 4)
            self.assertEqual(by_name["alpha.png"]["color_mode"], "RGBA")
            for filename in ("broken.jpg", "truncated.jpg"):
                self.assertEqual(by_name[filename]["status"], "error")
                self.assertTrue(str(by_name[filename]["error"]))
            self.assertTrue(metadata.loc[metadata["split"].eq("pred"), "class_label"].isna().all())
            self.assertEqual(int(metadata["size_bytes"].sum()), sum(path.stat().st_size for path in root.rglob("*") if path.is_file()))
            self.assertEqual(snapshot_files(root), original_files)

    def test_stratified_samples_are_reproducible_and_exclude_invalid_or_unlabeled_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            splits = make_dataset(root)
            for label in ("coast", "forest"):
                for number in range(8):
                    save_image(splits["train"] / label / f"sample_{number}.png")
            (splits["train"] / "forest" / "broken.jpg").write_bytes(b"corrupt")
            metadata = scan_image_metadata(splits)
            before = metadata.copy(deep=True)
            first = sample_train_images(metadata, seed=42, per_class=3)
            repeated = sample_train_images(metadata.sample(frac=1, random_state=6), seed=42, per_class=3)
            self.assertEqual(first["relative_path"].tolist(), repeated["relative_path"].tolist())
            self.assertTrue(first["split"].eq("train").all())
            self.assertTrue(first["status"].eq("ok").all())
            self.assertEqual(first.groupby("class_label").size().to_dict(), {"coast": 3, "forest": 3})
            self.assertEqual(first["relative_path"].nunique(), 6)
            pd.testing.assert_frame_equal(metadata, before)

    def test_sparse_class_samples_never_duplicate_the_available_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            splits = make_dataset(Path(temporary))
            metadata = scan_image_metadata(splits)
            samples = sample_train_images(metadata, seed=42, per_class=3)
            self.assertEqual(samples.groupby("class_label").size().to_dict(), {"coast": 1, "forest": 1})
            self.assertEqual(samples["relative_path"].nunique(), 2)


if __name__ == "__main__":
    unittest.main()
