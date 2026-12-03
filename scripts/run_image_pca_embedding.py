"""Refresh only PCA-linked image t-SNE; preserve original classifier/test evidence."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import notebook_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from image_dataset import ensure_intel_dataset
from image_preprocessing_workflow import prepare_image_records
from image_preprocessing_diagnostics import full_pca_analysis
from image_transforms import load_image_array


def main():
    started = time.perf_counter()
    output = ROOT / "results/image_preprocessing"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protected = [p for p in output.iterdir() if p.is_file() and not p.name.startswith("pca_tsne_")]
    protected += [ROOT / "data/processed/intel_image_pipeline.pkl", ROOT / "book/03_EDA_image.ipynb",
                  ROOT / "results/image_eda/run_manifest.json"]
    original_hashes = {p: sha(p) for p in protected if p.is_file()}
    path = ROOT / "book/04_preprocessing_image.ipynb"
    original_bytes = path.read_bytes()
    notebook = json.loads(original_bytes)
    ids = ("image-pca-linked-embedding", "image-pca-linked-export")
    preserved = {c["id"]: c for c in notebook["cells"] if c.get("id") not in ids}
    print("Verifying original image dataset and EDA handoff", flush=True)
    location = ensure_intel_dataset(ROOT)
    prepared = prepare_image_records(ROOT, location)
    records = prepared["train_records"]
    print(f"Refitting the advanced 16x16 full PCA on {len(records):,} retained train originals", flush=True)
    images = load_image_array(records, 16, "RGB")
    model, _, _ = full_pca_analysis(images, seed=42)
    del images
    namespace = {"PROJECT_ROOT": ROOT, "train_records": records, "dataset_location": location,
                 "full_pca": model, "pca_scree": pd.read_csv(output / "pca_scree.csv"),
                 "pca_thresholds": pd.read_csv(output / "pca_thresholds.csv"),
                 "pca_projection": pd.read_csv(output / "pca_all_source_projection.csv"),
                 "SEED": 42, "load_image_array": load_image_array, "plt": plt,
                 "display": runtime.display, "Markdown": runtime.Markdown}
    original_show = plt.show
    count = max((c.get("execution_count") or 0 for c in notebook["cells"]), default=0)
    try:
        for offset, cid in enumerate(ids, 1):
            cell = next(c for c in notebook["cells"] if c.get("id") == cid)
            outputs = []
            token = runtime._active_outputs.set(outputs)

            def capture(*args, **kwargs):
                for number in plt.get_fignums():
                    figure = plt.figure(number)
                    buffer = io.BytesIO()
                    figure.savefig(buffer, format="png", bbox_inches="tight")
                    outputs.append({"output_type": "display_data", "metadata": {},
                                    "data": {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")}})

            plt.show = capture
            print(f"Executing supplement cell {cid}", flush=True)
            try:
                with redirect_stdout(runtime._NotebookStream(outputs, "stdout")), \
                        redirect_stderr(runtime._NotebookStream(outputs, "stderr")):
                    runtime._execute_python("".join(cell["source"]), f"{path.name}:{cid}", namespace)
            finally:
                runtime._active_outputs.reset(token)
                plt.close("all")
            cell["outputs"] = outputs
            cell["execution_count"] = count + offset
            cell["metadata"]["execution_scope"] = "PCA-linked descriptive supplement only; zero classifier/test evaluations."
    finally:
        plt.show = original_show
    assert all(sha(p) == digest for p, digest in original_hashes.items()), "Original evidence changed."
    assert all(c == preserved[c["id"]] for c in notebook["cells"] if c.get("id") not in ids)
    # Protect against editing a different notebook version while the fit runs.
    if path.read_bytes() != original_bytes:
        raise RuntimeError("Notebook changed during the focused run; preserve outputs and rerun after review.")
    newline = "\r\n" if b"\r\n" in original_bytes else "\n"
    path.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").replace("\n", newline).encode("utf-8"))
    print(namespace["pca_tsne_tables"]["pca_tsne_metrics.csv"].to_string(index=False))
    print(f"Saved five CSVs, a separate manifest and two executed cells in {time.perf_counter()-started:.1f}s.")
    print(f"Preserved {len(original_hashes)} original evidence files and every unrelated notebook cell.")


if __name__ == "__main__":
    main()
