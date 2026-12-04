"""Verify executed evidence and explicitly recorded Markdown-only corrections.

The default command is read-only. Run --finalize after building the book to write
the final receipt, or --staged after staging the verified files to inspect Git's
index. No command executes a notebook, fits a model, or changes old manifests.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "results/reproducibility"
COUNTS = {
    "01_EDA_tabular": 8,
    "02_preprocessing_tabular": 23,
    "03_EDA_image": 15,
    "04_preprocessing_image": 21,
}
EDITED_NOTEBOOK = "book/04_preprocessing_image.ipynb"
EDITED_CELLS = {
    "image-resize-discussion",
    "image-color-discussion",
    "image-normalization-discussion",
    "image-augmentation-discussion",
    "image-combination-discussion",
    "image-test-error-discussion",
    "image-pca-linked-discussion",
    "image-final-cautious-conclusion",
}


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def root_path(name):
    path = (ROOT / name).resolve()
    require(path.is_relative_to(ROOT), f"Path escapes project: {name}")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check(path, expected):
    path = Path(path)
    require(path.is_file(), f"Missing: {path}")
    require(sha(path) == expected, f"Hash mismatch: {path}")


def check_map(mapping, base=ROOT):
    for name, expected in mapping.items():
        path = (base / name).resolve()
        require(path.is_relative_to(ROOT), f"Path escapes project: {name}")
        check(path, expected)


def notebook_source(notebook):
    payload = [
        [c["cell_type"], c.get("id"), "".join(c.get("source", []))]
        for c in notebook["cells"]
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def unchanged_content(notebook):
    payload = copy.deepcopy(notebook)
    for cell in payload["cells"]:
        if cell["cell_type"] == "markdown":
            cell.pop("source", None)
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def read_log(path):
    data = Path(path).read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding)


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_cleanup():
    """Verify the later prose cleanup and reconstruct its historical evidence view."""
    path = AUDIT / "markdown_cleanup.json"
    if not path.is_file():
        return {}
    record = load(path)
    require(record.get("schema_version") == 1 and record.get("kind") == "markdown_cleanup",
            "Unsupported Markdown cleanup record")
    previous = record["previous_provenance"]
    require(previous["path"] == "results/reproducibility/pre_cleanup_provenance.json",
            "Unexpected previous provenance path")
    archive_path = root_path(previous["path"])
    check(archive_path, previous["sha256"])
    archive = load(archive_path)
    require(archive.get("checks_passed") is True, "Previous provenance did not record success")
    check(AUDIT / "start_snapshot.json", archive["source_snapshot_sha256"])
    check(AUDIT / "editorial_update.json", archive["editorial_update_sha256"])
    notebooks = {"book/02_preprocessing_tabular.ipynb", "book/04_preprocessing_image.ipynb"}
    require(set(record["notebook_changes"]) == notebooks, "Unexpected cleanup notebooks")
    historical = {}
    for rel, change in record["notebook_changes"].items():
        current_path = root_path(rel)
        require(change["before_sha256"] == archive["file_sha256"][rel],
                f"Cleanup baseline does not match previous provenance: {rel}")
        check(current_path, change["after_sha256"])
        current = load(current_path)
        require(unchanged_content(current) == change["unchanged_content_sha256"],
                f"Code, saved outputs, counts or metadata changed during cleanup: {rel}")
        original = copy.deepcopy(current)
        changes, seen = change["cells"], set()
        require(isinstance(changes, list) and changes, f"Empty cleanup changes: {rel}")
        for item in changes:
            position = item["document_cell"] - 1
            require(type(position) is int and 0 <= position < len(current["cells"]),
                    f"Invalid cleanup cell position: {rel}")
            require(position not in seen, f"Duplicate cleanup cell position: {rel}")
            seen.add(position)
            cell = current["cells"][position]
            require(cell["cell_type"] == "markdown" and cell.get("id") == item["id"],
                    f"Cleanup targets a non-Markdown or different cell: {rel}")
            require(cell["source"] == item["after_source"]
                    and item["before_source"] != item["after_source"],
                    f"Markdown differs from its cleanup record: {rel}, {item['id']}")
            original["cells"][position]["source"] = item["before_source"]
        require(unchanged_content(original) == change["unchanged_content_sha256"],
                f"Cleanup reconstruction changed non-Markdown content: {rel}")
        original_bytes = (json.dumps(original, ensure_ascii=False, indent=1) + "\n").replace(
            "\n", "\r\n").encode("utf-8")
        require(hashlib.sha256(original_bytes).hexdigest() == change["before_sha256"],
                f"Restoring Markdown does not recover the exact previous notebook bytes: {rel}")
        historical[current_path] = original_bytes

    workflow = record["workflow_change"]
    workflow_rel = ".github/workflows/deploy-book.yml"
    require(workflow["path"] == workflow_rel
            and workflow["kind"] == "pre_existing_deployment_runner_update",
            "Unexpected workflow maintenance record")
    before = workflow["before_content"].encode("utf-8")
    after = workflow["after_content"].encode("utf-8")
    require(workflow["before_sha256"] == archive["file_sha256"][workflow_rel]
            and hashlib.sha256(before).hexdigest() == workflow["before_sha256"],
            "Workflow baseline does not match previous provenance")
    old_runner, new_runner = b"runs-on: ubuntu-latest", b"runs-on: ubuntu-24.04"
    require(before.count(old_runner) == 2 and before.replace(old_runner, new_runner) == after,
            "Workflow maintenance must contain only the two recorded runner replacements")
    workflow_path = root_path(workflow_rel)
    check(workflow_path, workflow["after_sha256"])
    require(workflow_path.read_bytes() == after, "Workflow differs from recorded maintenance")
    historical[workflow_path] = before

    tool_rel = "results/reproducibility/verify_evidence.py"
    tool = record["verification_tool"]
    require(tool["before_sha256"] == archive["file_sha256"][tool_rel],
            "Verifier baseline does not match previous provenance")
    check(root_path(tool_rel), tool["after_sha256"])
    changed = notebooks | {workflow_rel, tool_rel}
    check_map({name: expected for name, expected in archive["file_sha256"].items()
               if name not in changed})
    check_map(archive["local_artifacts_sha256"])
    return historical


def verify_editorial(start, historical_bytes=None):
    # Only this older receipt sees the reconstructed, verified historical files.
    # Execution and experiment checks continue to inspect current files.
    historical_bytes = historical_bytes or {}

    def read_bytes(path):
        resolved = Path(path).resolve()
        return historical_bytes[resolved] if resolved in historical_bytes else resolved.read_bytes()

    def view_check(path, expected):
        require(hashlib.sha256(read_bytes(path)).hexdigest() == expected, f"Hash mismatch: {path}")

    def view_check_map(mapping):
        for name, expected in mapping.items():
            view_check(root_path(name), expected)

    path = AUDIT / "editorial_update.json"
    record = load(path)
    require(record.get("schema_version") == 1, "Unsupported editorial record schema")
    require(record.get("kind") == "post_execution_markdown_update", "Wrong editorial record kind")
    check(AUDIT / "start_snapshot.json", record["snapshot_sha256"])
    view_check_map(record["preserved_files_sha256"])
    require(set(record["notebook_changes"]) == {EDITED_NOTEBOOK}, "Unexpected notebook edit")
    require(set(record["file_changes"]) == {"README.md"}, "Unexpected source edit")

    for name, expected in start["source"].items():
        if name != "README.md":
            view_check(root_path(name), expected)

    readme_change = record["file_changes"]["README.md"]
    require(readme_change["before_sha256"] == start["source"]["README.md"],
            "README baseline does not match the original snapshot")
    readme = root_path("README.md")
    view_check(readme, readme_change["after_sha256"])
    original_bytes = read_bytes(readme)
    for replacement in reversed(readme_change["replacements"]):
        before = replacement["before"].encode("utf-8")
        after = replacement["after"].encode("utf-8")
        require(before != after and original_bytes.count(after) == 1,
                "README correction must have one exact target")
        original_bytes = original_bytes.replace(after, before, 1)
    require(hashlib.sha256(original_bytes).hexdigest() == readme_change["before_sha256"],
            "README contains changes outside the editorial record")

    notebooks = {}
    for rel, expected in start["notebook_source"].items():
        notebook = json.loads(read_bytes(root_path(rel)))
        notebooks[Path(rel).stem] = notebook
        if rel != EDITED_NOTEBOOK:
            require(notebook_source(notebook) == expected, f"Notebook source changed: {rel}")
            continue
        change = record["notebook_changes"][rel]
        view_check(root_path(rel), change["after_sha256"])
        require(change["before_source_sha256"] == expected, "Wrong executed notebook baseline")
        require(notebook_source(notebook) == change["after_source_sha256"],
                "Notebook source differs from recorded editorial result")
        require(unchanged_content(notebook) == change["unchanged_content_sha256"],
                "Code, saved outputs, counts or metadata changed after execution")
        require(len(change["cells"]) == len(EDITED_CELLS)
                and {item["id"] for item in change["cells"]} == EDITED_CELLS,
                "Editorial changes must identify exactly the eight reviewed Markdown cells")
        original = copy.deepcopy(notebook)
        seen_positions = set()
        for item in change["cells"]:
            position = item["document_cell"] - 1
            require(isinstance(position, int) and 0 <= position < len(notebook["cells"]),
                    "Invalid editorial cell position")
            require(position not in seen_positions, "Duplicate editorial cell position")
            seen_positions.add(position)
            cell = notebook["cells"][position]
            require(cell["cell_type"] == "markdown" and cell.get("id") == item["id"],
                    "An editorial correction targets a non-Markdown or different cell")
            require(cell["source"] == item["after_source"],
                    f"Markdown differs from recorded correction: {item['id']}")
            require(item["before_source"] != item["after_source"], "Empty editorial correction")
            original["cells"][position]["source"] = item["before_source"]
        require(notebook_source(original) == expected,
                "Restoring recorded Markdown does not recover the executed source")
        require(unchanged_content(original) == change["unchanged_content_sha256"],
                "Editorial reconstruction changed non-Markdown evidence")
        serialization = change["serialization"]
        require(serialization == {"encoding": "utf-8", "indent": 1,
                                  "newline": "\r\n", "trailing_newline": True},
                "Unexpected executed-notebook serialization")
        original_text = json.dumps(original, ensure_ascii=False, indent=1) + "\n"
        original_bytes = original_text.replace("\n", "\r\n").encode("utf-8")
        require(hashlib.sha256(original_bytes).hexdigest() == change["before_sha256"],
                "Restoring Markdown does not recover the exact executed notebook bytes")
    require(set(notebooks) == set(COUNTS), "Original snapshot must cover all four notebooks")
    return record, notebooks


def verify_runs(notebooks):
    runs = {}
    for name, count in COUNTS.items():
        notebook = notebooks[name]
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        require(len(cells) == count, f"Code-cell count differs: {name}")
        require([c.get("execution_count") for c in cells] == list(range(1, count + 1)),
                f"Execution counts are incomplete or out of order: {name}")
        require(all(o.get("output_type") != "error" for c in cells for o in c.get("outputs", [])),
                f"Saved runtime error: {name}")
        require("ablation_refresh" not in notebook.get("metadata", {}), f"Stale metadata: {name}")
        for cell in cells:
            require(not {"execution_scope", "coverage_output_refresh", "ablation_refresh"}
                    & set(cell.get("metadata", {})), f"Stale cell metadata: {name}")
        run = json.loads(read_log(AUDIT / f"{name}.log").strip().splitlines()[-1])
        require(run["failed_cell"] is None and run["executed_cells"] == count,
                f"Execution log does not show a complete successful run: {name}")
        require(Path(run["notebook"]).resolve() == root_path(f"book/{name}.ipynb"),
                f"Execution log points to another notebook: {name}")
        runs[name] = run
    require(any(line.startswith("OK") for line in read_log(AUDIT / "tests.log").splitlines()),
            "The retained test log does not show success")
    return runs


def verify_manifests(notebooks):
    tab = ROOT / "results/tabular"
    manifest = load(tab / "run_manifest.json")
    check_map(manifest["code_sha256"])
    expected_code = {
        p.relative_to(ROOT).as_posix()
        for directory in ("src", "scripts") for p in (ROOT / directory).glob("*.py")
    }
    require(set(manifest["code_sha256"]) == expected_code, "Tabular source inventory changed")
    check(ROOT / "data/raw/hotel_bookings.csv", manifest["source_sha256"]["raw"])
    check(ROOT / "book/01_EDA_tabular.ipynb", manifest["source_sha256"]["eda"])
    for name in ("full_history_stability_provenance.csv", "lof_sensitivity_provenance.csv"):
        for row in csv_rows(tab / name):
            if row["sha256"]:
                check(root_path(row["path"]), row["sha256"])
    lof = load(tab / "lof_sensitivity_provenance.json")
    check_map(lof["sha256"])
    require(lof["execution_mode"] == "full_notebook" and lof["coverage_full_cell_executed"] is True,
            "LOF provenance must describe the full notebook execution")
    require(not any("resampling_" in name for name in lof["sha256"]), "Circular LOF/resampling evidence")
    cells = {c.get("id"): c for c in notebooks["02_preprocessing_tabular"]["cells"]}
    for cid, expected in lof["cell_source_sha256"].items():
        actual = hashlib.sha256("".join(cells[cid]["source"]).encode("utf-8")).hexdigest()
        require(actual == expected, f"LOF cell source changed: {cid}")
    rows = csv_rows(tab / "lof_sensitivity_provenance.csv")
    require({r["path"]: r["sha256"] for r in rows if r["sha256"]} == lof["sha256"],
            "LOF CSV and JSON checksum maps disagree")
    protocols = [r for r in rows if r["record_kind"] == "protocol"]
    require(len(protocols) == 1 and json.loads(protocols[0]["value"])
            == {k: v for k, v in lof.items() if k != "sha256"}, "LOF CSV/JSON protocols disagree")
    resampling = load(tab / "resampling_manifest.json")
    check_map(resampling["source_sha256"])
    check_map(resampling["protected_sha256"])
    check_map(resampling["result_sha256"], tab)
    integrity = ROOT / ".cache/intel-image-classification/integrity.json"
    for directory in ("image_eda", "image_preprocessing"):
        base = ROOT / "results" / directory
        image = load(base / "run_manifest.json")
        check_map(image["helper_sha256"], ROOT / "src")
        check_map(image["result_sha256"], base)
        check(integrity, image["dataset_integrity_manifest_sha256"])
        if "eda_manifest_sha256" in image:
            check(ROOT / "results/image_eda/run_manifest.json", image["eda_manifest_sha256"])
    base = ROOT / "results/image_preprocessing"
    pca = load(base / "pca_tsne_manifest.json")
    check_map(pca["source_sha256"])
    check_map(pca["input_sha256"])
    check_map(pca["result_sha256"], base)


def finalize(start, runs):
    require("Built 5 chapters" in read_log(AUDIT / "build.log"), "Build log does not show five chapters")
    html = ROOT / "_build/html"
    require(all((html / f"{name}.html").is_file() for name in ("index", "intro", *COUNTS)),
            "Built HTML book is incomplete")
    files = {root_path(name) for name in start["source"]}
    files.update((ROOT / "book").glob("*.ipynb"))
    files.update(
        p for p in (ROOT / "results").rglob("*")
        if p.is_file() and p.suffix in {".csv", ".json", ".txt", ".log"}
        and p != AUDIT / "final_provenance.json"
    )
    files.add(Path(__file__).resolve())
    local = [ROOT / "data/raw/hotel_bookings.csv",
             ROOT / "data/processed/hotel_cancellation_pipeline.pkl",
             ROOT / "data/processed/intel_image_pipeline.pkl",
             ROOT / ".cache/intel-image-classification/integrity.json"]
    require(all(p.is_file() for p in local), "A local dataset or fitted artifact is missing")
    proof = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": True,
        "scope": "Successful notebook execution plus explicitly recorded post-execution Markdown corrections",
        "source_snapshot_sha256": sha(AUDIT / "start_snapshot.json"),
        "editorial_update_sha256": sha(AUDIT / "editorial_update.json"),
        "notebook_runs": runs,
        "file_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)},
        "local_artifacts_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in local},
    }
    if (AUDIT / "markdown_cleanup.json").is_file():
        proof["markdown_cleanup_sha256"] = sha(AUDIT / "markdown_cleanup.json")
    (AUDIT / "final_provenance.json").write_text(
        json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("FINAL PROVENANCE SAVED: results/reproducibility/final_provenance.json")


def verify_staged():
    path = AUDIT / "final_provenance.json"
    proof = load(path)
    require(proof.get("checks_passed") is True, "Final proof does not record successful checks")
    check(AUDIT / "start_snapshot.json", proof["source_snapshot_sha256"])
    check(AUDIT / "editorial_update.json", proof["editorial_update_sha256"])
    if "markdown_cleanup_sha256" in proof:
        check(AUDIT / "markdown_cleanup.json", proof["markdown_cleanup_sha256"])
    check_map(proof["local_artifacts_sha256"])
    files = dict(proof["file_sha256"])
    files[path.relative_to(ROOT).as_posix()] = sha(path)
    for name, expected in files.items():
        check(root_path(name), expected)
        staged = subprocess.run(["git", "show", ":" + name], cwd=ROOT, capture_output=True)
        require(staged.returncode == 0, f"Not staged: {name}")
        require(hashlib.sha256(staged.stdout).hexdigest() == expected, f"Staged bytes differ: {name}")
    print("STAGED BYTES MATCH VERIFIED FILES")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--finalize", action="store_true", help="Write final provenance after a successful build")
    modes.add_argument("--staged", action="store_true", help="Check the final receipt against Git's index")
    args = parser.parse_args()
    try:
        start = load(AUDIT / "start_snapshot.json")
        historical = verify_cleanup()
        verify_editorial(start, historical)
        notebooks = {name: load(root_path(f"book/{name}.ipynb")) for name in COUNTS}
        runs = verify_runs(notebooks)
        verify_manifests(notebooks)
        print("ALL CHECKS PASSED: execution evidence and recorded Markdown corrections agree")
        if args.finalize:
            finalize(start, runs)
        elif args.staged:
            verify_staged()
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"EVIDENCE CHECK FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
