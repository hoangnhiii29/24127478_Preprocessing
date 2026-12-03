"""Refresh only the LOF diagnostics/removal cells and their evidence tables.

The coverage table is refreshed from the measured outlier results plus retained
non-LOF evidence. Other outputs and the frozen fitted pipeline are preserved.
No test predictions, final selection, clipping, CV, or other diagnostics run.
"""
from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import sys
import time

# Establish the same bounded thread policy before importing numerical libraries.
import notebook_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing_core import SEED, load_data, prepare_data, split_data
from preprocessing_diagnostics import outlier_experiment
from preprocessing_workflow import evaluate_outlier_removal
from preprocessing_workflow import outlier_comparison_coverage


def refresh_coverage(notebook, results, outliers, save_table):
    """Replace only the coverage display, without executing its final-test cell."""
    coverage = pd.read_csv(results / "mandatory_coverage.csv")
    if "executed" in coverage:
        passed = coverage.pop("executed").map({True: True, False: False, "True": True, "False": False})
        if passed.isna().any():
            raise ValueError("Unrecognized legacy coverage status.")
        coverage["status"] = np.where(passed, "complete", "incomplete")
        coverage["reason"] = np.where(passed,
            "Retained non-LOF experiment evidence; not rerun by the focused LOF refresh.",
            "Required evidence is missing in the retained comparison.")
    if list(coverage.columns) != ["mandatory_tabular_group", "status", "reason"]:
        raise ValueError("Coverage must have a requirement name plus status and reason only.")
    matching = coverage.mandatory_tabular_group.eq(
        "IQR, Z-score, Isolation Forest grids, LOF grids, DBSCAN")
    if matching.sum() != 1:
        raise ValueError("Expected exactly one outlier coverage row.")
    assessment = outlier_comparison_coverage(outliers)
    for column in ("status", "reason"):
        coverage.loc[matching, column] = assessment[column]
    save_table(coverage, "mandatory_coverage")
    cell = next(c for c in notebook["cells"] if c.get("id") == "1e93ad25")
    outputs = []
    token = runtime._active_outputs.set(outputs)
    try:
        with pd.option_context("display.max_colwidth", None):
            runtime.display(coverage)
    finally:
        runtime._active_outputs.reset(token)
    matches = [i for i, output in enumerate(cell["outputs"])
               if "mandatory_tabular_group" in str(output.get("data", {}).get("text/plain", ""))]
    if len(matches) != 1 or len(outputs) != 1:
        raise ValueError("Expected one coverage output to replace.")
    cell["outputs"][matches[0]] = outputs[0]
    cell["metadata"]["coverage_output_refresh"] = {
        "scope": "Outlier measurements refreshed; non-LOF comparison evidence retained.",
        "full_cell_executed": False,
        "official_test_evaluations": 0,
    }
    return coverage


def main():
    path = ROOT / "book/02_preprocessing_tabular.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    results = ROOT / "results/tabular"
    results.mkdir(parents=True, exist_ok=True)
    sha256 = lambda target: hashlib.sha256(target.read_bytes()).hexdigest()
    protected = [ROOT / "data/raw/hotel_bookings.csv", ROOT / "book/01_EDA_tabular.ipynb",
                 ROOT / "data/processed/hotel_cancellation_pipeline.pkl",
                 *[p for p in results.iterdir() if p.is_file()
                   and not p.name.startswith(("lof_", "outlier_"))
                   and p.name != "mandatory_coverage.csv"]]
    before = {target: sha256(target) for target in protected if target.is_file()}
    raw = load_data(ROOT)
    X, y, meta = prepare_data(raw)
    splits = split_data(X, y, meta)
    Xt, yt = X.loc[splits["train"]], y.loc[splits["train"]]
    Xv, yv = X.loc[splits["validation"]], y.loc[splits["validation"]]
    written = []

    def save_table(frame, name, index=False):
        if name not in {"mandatory_coverage", "outlier_counts", "outlier_iqr_audit", "outlier_ks_all",
                        "outlier_jaccard", "outlier_removal_predictive"} and not name.startswith("lof_"):
            raise ValueError("The focused runner can write only outlier/LOF evidence.")
        target = results / f"{name}.csv"
        frame.to_csv(target, index=index)
        written.append(target)
        return frame

    def show_plot():
        plt.tight_layout()
        plt.show()
        plt.close("all")

    namespace = dict(raw=raw, Xt=Xt, yt=yt, Xv=Xv, yv=yv, SEED=SEED,
                     np=np, pd=pd, plt=plt, sns=sns, json=json,
                     outlier_experiment=outlier_experiment,
                     evaluate_outlier_removal=evaluate_outlier_removal,
                     save_table=save_table, show_plot=show_plot,
                     display=runtime.display, Markdown=runtime.Markdown)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "figure.figsize": (10, 4)})
    pd.set_option("display.max_columns", 16)
    selected = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"
                and ("".join(cell["source"]).startswith("INITIAL_QUANTITATIVE =")
                     or "".join(cell["source"]).startswith("forensic = raw.loc"))]
    if len(selected) != 2:
        raise ValueError("Expected exactly the diagnostics and gated-removal cells.")
    original_show = plt.show
    started = time.perf_counter()
    execution_count = max((c.get("execution_count") or 0 for c in notebook["cells"]), default=0)
    try:
        for offset, cell in enumerate(selected, start=1):
            outputs = []
            token = runtime._active_outputs.set(outputs)

            def capture_figures(*args, **kwargs):
                for number in plt.get_fignums():
                    figure = plt.figure(number)
                    buffer = io.BytesIO()
                    figure.savefig(buffer, format="png", bbox_inches="tight")
                    outputs.append({"output_type": "display_data", "metadata": {},
                                    "data": {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                                             "text/plain": repr(figure)}})

            plt.show = capture_figures
            print(f"Refreshing LOF cell {cell['id']}", flush=True)
            try:
                with redirect_stdout(runtime._NotebookStream(outputs, "stdout")), \
                        redirect_stderr(runtime._NotebookStream(outputs, "stderr")):
                    runtime._execute_python("".join(cell["source"]),
                                            f"{path.name}:{cell['id']}", namespace)
            finally:
                runtime._active_outputs.reset(token)
                plt.close("all")
            cell["outputs"] = outputs
            cell["execution_count"] = execution_count + offset
            cell["metadata"]["execution_scope"] = "LOF sensitivity refresh; original training and validation only"
    finally:
        plt.show = original_show
    # The numerical gate must also hold in the saved downstream evidence.
    outliers = namespace["outliers"]
    excluded = set(outliers["lof_audit"].query("not eligible_for_comparison").method)
    predictive = namespace["outlier_predictive"]
    assert excluded.isdisjoint(outliers["jaccard"].index)
    assert excluded.isdisjoint(outliers["ks"].method)
    assert excluded.isdisjoint(predictive.query("status == 'executed'").policy)
    coverage = refresh_coverage(notebook, results, outliers, save_table)
    assert coverage.status.isin(["complete", "complete_with_adjustment"]).all()
    assert all(sha256(target) == digest for target, digest in before.items())
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    provenance = {
        "scope": "LOF diagnostics and gated removal only; original outcome-mature train/validation",
        "seed": SEED, "training_rows": len(Xt), "validation_rows": len(Xv),
        "sample_rows": len(outliers["sample"]), "executed_cell_ids": [c["id"] for c in selected],
        "coverage_output_refreshed_in_cell": "1e93ad25",
        "coverage_full_cell_executed": False,
        "official_test_evaluations": 0, "changes_final_selection": False,
        "versions": {package: version(package) for package in
                     ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn")},
        "seconds": time.perf_counter() - started, "settings": outliers["settings"],
        "sha256": {target.relative_to(ROOT).as_posix(): sha256(target)
                   for target in [ROOT / "src/preprocessing_diagnostics.py",
                                  ROOT / "src/duplicate_aware_lof.py",
                                  ROOT / "src/preprocessing_workflow.py", Path(__file__),
                                  *before, *written]},
        "cell_source_sha256": {c["id"]: hashlib.sha256("".join(c["source"]).encode()).hexdigest()
                               for c in [*selected, next(c for c in notebook["cells"]
                                                        if c.get("id") == "1e93ad25")]},
    }
    (results / "lof_sensitivity_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance_rows = [
        {"record_kind": "source" if name.endswith(".py") else "evidence",
         "path": name, "sha256": digest, "value": ""}
        for name, digest in provenance["sha256"].items()]
    provenance_rows.append({"record_kind": "protocol", "path": "lof_sensitivity",
                            "sha256": "", "value": json.dumps(
                                {key: value for key, value in provenance.items() if key != "sha256"},
                                sort_keys=True)})
    pd.DataFrame(provenance_rows).to_csv(results / "lof_sensitivity_provenance.csv", index=False)
    print(outliers["lof_duplicate_audit"].to_string(index=False))
    print(outliers["lof_audit"][["method", "n_neighbors", "outlier_pct", "status"]].to_string(index=False))
    print(f"Refreshed two executed cells, coverage display and {len(written)} tables "
          f"in {provenance['seconds']:.1f}s; no test evaluation.")


if __name__ == "__main__":
    main()
