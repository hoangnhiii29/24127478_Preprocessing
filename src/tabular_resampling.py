"""Fixed, train-only class-resampling supplement to the frozen tabular study."""
from __future__ import annotations

import warnings
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, f1_score

from preprocessing_core import make_pipeline, metrics, VALIDATION_END
from tabular_stability import full_history_windows


METHODS = ("none", "smote", "adasyn", "random_under")


class ResamplingUnavailable(ValueError):
    """A declared sampler cannot generate observations under its fixed settings."""


class AuditedSampler(BaseEstimator):
    """Resample only fit input, retaining ACTUAL output counts (including ADASYN rounding)."""
    def __init__(self, method="none", random_state=42):
        self.method = method
        self.random_state = random_state

    def fit_resample(self, X, y):
        labels = np.asarray(y)
        if self.method not in METHODS or labels.ndim != 1 or set(np.unique(labels)) != {0, 1}:
            raise ValueError("Supply a declared method and complete binary 0/1 training labels.")
        if X.shape[0] != len(labels):
            raise ValueError("Training features and labels must align.")
        self.before_counts_ = np.bincount(labels.astype(int), minlength=2)
        self.input_rows_ = len(labels)
        self.n_features_in_ = X.shape[1]
        self.sampler_ = None
        if self.method == "none" or self.before_counts_[0] == self.before_counts_[1]:
            output, target = X, labels.copy()
        else:
            factories = {"smote": lambda: SMOTE(k_neighbors=5, random_state=self.random_state),
                         "adasyn": lambda: ADASYN(n_neighbors=5, random_state=self.random_state),
                         "random_under": lambda: RandomUnderSampler(random_state=self.random_state)}
            self.sampler_ = factories[self.method]()
            try:
                output, target = self.sampler_.fit_resample(X, labels)
            except (ValueError, RuntimeError) as error:
                if self.method == "adasyn" and ("No samples will be generated" in str(error)
                        or "Not any neigbours belong" in str(error)):
                    raise ResamplingUnavailable(str(error)) from error
                raise
        self.after_counts_ = np.bincount(np.asarray(target, dtype=int), minlength=2)
        return output, target


def make_resampling_pipeline(method, configuration, seed=42):
    """Fit preprocessing -> resample -> classifier; inference skips resampling."""
    reference = make_pipeline(**configuration, random_state=seed)
    return Pipeline([*reference.steps[:-1], ("resample", AuditedSampler(method, seed)),
                     reference.steps[-1]])


def evaluate_resampling_candidate(method, configuration, Xtrain, ytrain, Xeval, yeval, seed=42):
    if (not Xtrain.index.equals(ytrain.index) or not Xeval.index.equals(yeval.index)
            or not Xtrain.index.is_unique or not Xeval.index.is_unique
            or len(Xtrain.index.intersection(Xeval.index))):
        raise ValueError("Supply aligned, unique and disjoint training/evaluation IDs.")
    model = make_resampling_pipeline(method, configuration, seed)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(Xtrain, ytrain)
        probabilities = model.predict_proba(Xeval)[:, 1]
    if any(issubclass(w.category, ConvergenceWarning) for w in captured):
        raise RuntimeError("Fixed classifier failed to converge; no score accepted.")
    predictions = (probabilities >= .5).astype(int)
    sampler = model.named_steps["resample"]
    row = {"method": method, "status": "executed", "train_rows": len(ytrain),
           "resampled_rows": int(sampler.after_counts_.sum()),
           "before_class_0": int(sampler.before_counts_[0]),
           "before_class_1": int(sampler.before_counts_[1]),
           "after_class_0": int(sampler.after_counts_[0]),
           "after_class_1": int(sampler.after_counts_[1]),
           "eval_rows": len(yeval), "eval_class_0": int(yeval.eq(0).sum()),
           "eval_class_1": int(yeval.eq(1).sum()),
           "design_columns": sampler.n_features_in_,
           **metrics(yeval, predictions, probabilities),
           "f1_macro": f1_score(yeval, predictions, average="macro", labels=[0, 1], zero_division=0),
           "warnings": "; ".join(sorted({str(w.message) for w in captured}))}
    prediction_table = pd.DataFrame({"record_id": Xeval.index, "method": method,
        "is_canceled": np.asarray(yeval), "prediction": predictions, "probability": probabilities})
    per_class = pd.DataFrame(classification_report(yeval, predictions, labels=[0, 1],
        output_dict=True, zero_division=0)).T.loc[["0", "1"]].reset_index(names="class_label")
    per_class.insert(0, "method", method)
    return row, prediction_table, per_class


def resampling_experiment(X, y, meta, splits, schedule, configuration, seed=42):
    """Twenty full-history CV fits plus four fixed comparisons on unchanged test.

    The test was inspected by the original study: these are post-hoc comparisons,
    not a new independent benchmark, and do not select or replace its pipeline.
    """
    if not X.index.equals(y.index) or not X.index.equals(meta.index):
        raise ValueError("Predictors, labels and metadata must align.")
    train_ids = splits["train"]
    test_ids = splits["test"]
    if len(pd.Index(train_ids).intersection(test_ids)):
        raise ValueError("Original train and test IDs overlap.")
    final_ids = meta.index[(meta.booking_date < VALIDATION_END) & (meta.outcome_date < VALIDATION_END)]
    if len(final_ids.intersection(test_ids)) or not meta.loc[test_ids, "booking_date"].ge(VALIDATION_END).all():
        raise ValueError("Final mature training and original test must be chronologically disjoint.")
    Xt, yt, mt = X.loc[train_ids], y.loc[train_ids], meta.loc[train_ids]
    folds, windows = full_history_windows(mt, yt, schedule)
    rows = []
    for number, train, valid in folds:
        for method in METHODS:
            print(f"Resampling CV fold {number}: {method}", flush=True)
            try:
                result, _, _ = evaluate_resampling_candidate(method, configuration,
                    Xt.iloc[train], yt.iloc[train], Xt.iloc[valid], yt.iloc[valid], seed)
            except ResamplingUnavailable as error:
                result = {"method": method, "status": "not_estimable", "reason": str(error),
                    "train_rows": len(train), "eval_rows": len(valid),
                    "precision": np.nan, "recall": np.nan, "f1_macro": np.nan, "roc_auc": np.nan}
            rows.append({"fold": number, **result})
    cv = pd.DataFrame(rows)
    summary = cv.loc[cv.status.eq('executed')].groupby("method", sort=False).agg(
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        f1_macro_mean=("f1_macro", "mean"), f1_macro_fold_sd=("f1_macro", "std"),
        roc_auc_mean=("roc_auc", "mean"), evaluated_folds=("fold", "nunique")).reset_index()
    summary = pd.DataFrame({'method': METHODS}).merge(summary, on='method', how='left')
    summary['evaluated_folds'] = summary.evaluated_folds.fillna(0).astype(int)
    summary['attempted_folds'] = len(folds)
    paired = cv.pivot(index="fold", columns="method", values="f1_macro")
    paired = pd.DataFrame([{ "fold": number, "method": method,
        "delta_f1_macro": float(paired.loc[number, method] - paired.loc[number, "none"])}
        for number in paired.index for method in METHODS if method != "none"
        and np.isfinite(paired.loc[number, method])])
    test_metrics, test_predictions, test_per_class = [], [], []
    for method in METHODS:
        print(f"Fixed full-development/test comparison: {method}", flush=True)
        result, predictions, per_class = evaluate_resampling_candidate(method, configuration,
            X.loc[final_ids], y.loc[final_ids], X.loc[test_ids], y.loc[test_ids], seed)
        test_metrics.append(result)
        test_predictions.append(predictions)
        test_per_class.append(per_class)
    counts = []
    for name, ids in {"original_train": train_ids, "final_mature_train": final_ids,
                      "untouched_test": test_ids}.items():
        counts.append({"cohort": name, "rows": len(ids), "class_0": int(y.loc[ids].eq(0).sum()),
            "class_1": int(y.loc[ids].eq(1).sum()), "canceled_fraction": float(y.loc[ids].mean()),
            "imbalance_ratio": float(y.loc[ids].value_counts().max() / y.loc[ids].value_counts().min())})
    return {"resampling_cohorts.csv": pd.DataFrame(counts), "resampling_cv_windows.csv": windows,
            "resampling_cv_folds.csv": cv, "resampling_cv_summary.csv": summary,
            "resampling_cv_paired.csv": paired,
            "resampling_test_metrics.csv": pd.DataFrame(test_metrics),
            "resampling_test_predictions.csv": pd.concat(test_predictions, ignore_index=True),
            "resampling_test_per_class.csv": pd.concat(test_per_class, ignore_index=True)}


def resampling_discussion(tables):
    cohort = tables["resampling_cohorts.csv"].set_index("cohort")
    test = tables["resampling_test_metrics.csv"].set_index("method")
    base = test.loc["none"]
    statements = [f"**Computed class-resampling results.** Original training imbalance ratio "
        f"is {cohort.loc['original_train', 'imbalance_ratio']:.3f}; final mature-training ratio "
        f"is {cohort.loc['final_mature_train', 'imbalance_ratio']:.3f}. This is mild imbalance. "
        f"All four candidates predict the same {int(base.eval_rows):,} unresampled test bookings. "
        f"Baseline macro F1 is {base.f1_macro:.4f}, ROC-AUC {base.roc_auc:.4f}."]
    for method in METHODS[1:]:
        row = test.loc[method]
        statements.append(f"**{method}:** precision {row.precision:.4f}, recall {row.recall:.4f}, "
            f"macro F1 {row.f1_macro:.4f} (difference {row.f1_macro-base.f1_macro:+.4f}), "
            f"ROC-AUC {row.roc_auc:.4f}; actual fitting class counts "
            f"{int(row.after_class_0):,}/{int(row.after_class_1):,}.")
    paired = tables["resampling_cv_paired.csv"]
    for method, group in paired.groupby("method", sort=False):
        statements.append(f"Training-only temporal audit, **{method}**: mean paired macro-F1 "
            f"difference {group.delta_f1_macro.mean():+.4f}; positive in "
            f"{int(group.delta_f1_macro.gt(0).sum())}/{len(group)} evaluable windows.")
    unavailable = tables['resampling_cv_folds.csv'].query("status != 'executed'")
    if len(unavailable):
        statements.append(f"**Unavailable CV cases: {len(unavailable)}.** ADASYN's fixed "
            "per-observation rounding can generate no samples in nearly balanced windows. "
            "These folds retain their reason and missing scores; no other sampler or adjusted "
            "ratio replaces ADASYN. Its mean therefore covers only the explicitly evaluable windows "
            "and cannot be compared as a five-fold mean with the other methods.")
    statements.append("Precision/recall refer to cancellation class 1. Different metrics may favor "
        "different trade-offs. Overlapping temporal folds are descriptive, not independent replications. "
        "Synthetic interpolation can fractionalize one-hot indicators, count and cyclic coordinates; "
        "it creates feature-space points, not verified new bookings. Fixed regularization and changed "
        "sample size also affect the comparison. "
        "Balanced fitting also changes class priors, so the resulting probabilities are not assumed "
        "calibrated to the original prevalence. These post-hoc test comparisons do not select a new "
        "winner, change the threshold or overwrite the original final model/test evidence.")
    return "\n\n".join(statements)


def protected_resampling_evidence(root):
    root = Path(root)
    paths = [p for p in (root / "results/tabular").iterdir()
             if p.is_file() and not p.name.startswith("resampling_")]
    paths += [root / "data/raw/hotel_bookings.csv",
              root / "data/processed/hotel_cancellation_pipeline.pkl",
              root / "book/01_EDA_tabular.ipynb"]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file()}


def export_resampling_evidence(root, tables, configuration, protected, seed=42):
    root = Path(root)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if not all(sha(root / name) == digest for name, digest in protected.items()):
        raise ValueError("Original evidence changed during the resampling supplement.")
    output = root / "results/tabular"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if Path(name).name != name or not name.startswith('resampling_') or not name.endswith('.csv'):
            raise ValueError("Only named resampling CSV evidence can be exported.")
        table.to_csv(output / name, index=False)
    manifest = {"seed": seed, "python": platform.python_version(),
        "libraries": {name: version(name) for name in
                      ['numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn', 'sklearn-compat']},
        "configuration": configuration, "methods": list(METHODS),
        "policy": {"neighbors": 5, "sampling_strategy": "auto", "threshold": .5,
            "cv": "Same five saved temporal windows; full eligible outcome-purged history; train-only sampler in each fit.",
            "test": "Four fixed post-hoc comparisons on the original unresampled test; no tuning or re-selection.",
            "official_test_evaluations": 4, "changes_original_selection": False,
            "synthetic_space": "Post-imputation, Min-Max, one-hot design; fractional indicators/counts/cyclic features permitted and disclosed.",
            "ADASYN": "Actual output counts exported; library rounding can differ from exact balance."},
        "protected_sha256": protected,
        "source_sha256": {name: sha(root / name) for name in
            ['src/tabular_resampling.py', 'src/preprocessing_core.py', 'src/tabular_stability.py',
             'scripts/run_tabular_resampling.py', 'requirements.txt']},
        "result_sha256": {name: sha(output / name) for name in tables}}
    baseline = tables['resampling_test_metrics.csv'].query("method == 'none'").iloc[0]
    original = pd.read_csv(output / 'final_test_metrics.csv').iloc[0]
    manifest['baseline_minus_original_test_metrics'] = {
        metric: float(baseline[metric] - original[metric]) for metric in
        ['precision', 'recall', 'f1_macro', 'roc_auc']}
    (output / 'resampling_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest
