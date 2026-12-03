"""Reporting and evaluation helpers for the executable preprocessing chapter."""
from __future__ import annotations

import time
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone

from preprocessing_core import make_pipeline, metrics


def evaluate_configuration(config, Xtrain, ytrain, Xvalidation, yvalidation):
    """Fit only development training rows; return metrics, pipeline and warnings."""
    estimator = make_pipeline(**config)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(Xtrain, ytrain)
        probability = estimator.predict_proba(Xvalidation)[:, 1]
    result = metrics(yvalidation, probability >= .5, probability)
    result.update(seconds=time.perf_counter() - started, train_rows=len(Xtrain),
                  canceled_train_fraction=ytrain.mean(),
                  warnings="; ".join(sorted({str(w.message) for w in caught})))
    return result, estimator


def compare_component(component, values, Xtrain, ytrain, Xvalidation, yvalidation,
                      base=None):
    rows, estimators = [], {}
    for value in values:
        config = dict(base or {})
        config[component] = value
        result, estimator = evaluate_configuration(
            config, Xtrain, ytrain, Xvalidation, yvalidation)
        rows.append({"component": component, "choice": str(value), **result})
        estimators[str(value)] = estimator
    return pd.DataFrame(rows).sort_values("f1", ascending=False, kind="stable"), estimators


def evaluate_outlier_removal(outliers, Xtrain, ytrain, Xvalidation, yvalidation):
    """Compare eligible masks on one training sample and unchanged validation.

    Failed LOF diagnostics remain explicit skipped rows, with no model fit or
    validation metric. Repeated masks reuse the same evaluation rather than
    fitting identical models. This diagnostic never selects a final pipeline.
    """
    flags = outliers["flags"]
    sample_index = outliers["sample"].index
    if not flags.index.equals(sample_index) or not sample_index.isin(Xtrain.index).all():
        raise ValueError("Outlier masks must align with the original training sample.")
    audit = outliers["summary"].set_index("method")
    rows, evaluated = [], {}
    for method in ["keep", *flags.columns]:
        if method != "keep" and not audit.loc[method, "eligible_for_comparison"]:
            rows.append({"policy": method, "status": "skipped: " + audit.loc[method, "status"],
                         "sample_rows": len(sample_index)})
            continue
        mask = np.zeros(len(sample_index), dtype=bool) if method == "keep" else flags[method].to_numpy()
        retained = sample_index[~mask]
        if len(retained) < 20 or ytrain.loc[retained].nunique() < 2:
            rows.append({"policy": method, "status": "not_estimable: insufficient class support",
                         "sample_rows": len(sample_index), "train_rows": len(retained)})
            continue
        key = mask.tobytes()
        reused = evaluated.get(key)
        if reused is None:
            result, _ = evaluate_configuration(
                {}, Xtrain.loc[retained], ytrain.loc[retained], Xvalidation, yvalidation)
            evaluated[key] = (method, result)
        else:
            result = {**reused[1], "seconds": 0.0}
        rows.append({"policy": method, "status": "executed", "sample_rows": len(sample_index),
                     "removed_rows": int(mask.sum()),
                     "fit_reused_from": reused[0] if reused is not None else "", **result})
    return pd.DataFrame(rows)


def outlier_comparison_coverage(outliers):
    """Report status/reason, requiring usable masks, cross-method Jaccard and KS.

    A successful distinct-neighbor variant is qualified explicitly; merely
    executing a failed sklearn configuration never counts as completed coverage.
    """
    summary = outliers["summary"].set_index("method")
    required = ["iqr", "zscore", "iforest_0.01", "iforest_0.05", "iforest_0.1", "dbscan"]
    adjusted, missing = [], []
    for k in (10, 20, 50):
        original, variant = f"lof_{k}", f"lof_kdistinct_{k}"
        if original not in summary.index:
            missing.append(f"original {original} was not executed")
        if original in summary.index and bool(summary.loc[original, "eligible_for_comparison"]):
            required.append(original)
        elif variant in summary.index and bool(summary.loc[variant, "eligible_for_comparison"]):
            required.append(variant)
            adjusted.append(variant)
        else:
            missing.append(f"no valid original or k-distinct LOF for k={k}")
    jaccard = outliers["jaccard"]
    ks = outliers["ks"]
    features = set(outliers["sample"].columns)
    for method in required:
        if method not in summary.index or not bool(summary.loc[method, "eligible_for_comparison"]):
            missing.append(f"{method}: no valid detection result")
            continue
        if method not in jaccard.index or method not in jaccard.columns:
            missing.append(f"{method}: missing Jaccard comparisons")
        else:
            peers = [name for name in required if name in jaccard.columns]
            if len(peers) != len(required) or not np.isfinite(jaccard.loc[method, peers].to_numpy()).all():
                missing.append(f"{method}: incomplete cross-method Jaccard")
        method_ks = ks.loc[ks.method.eq(method)]
        if (set(method_ks.feature) != features or method_ks.feature.duplicated().any()
                or not np.isfinite(method_ks.ks_d).all() or not np.isfinite(method_ks.nominal_p).all()):
            missing.append(f"{method}: missing or nonfinite per-feature KS")
    if missing:
        return {"status": "incomplete", "reason": "; ".join(missing)}
    if adjusted:
        return {"status": "complete_with_adjustment", "reason":
                "Original sklearn 10/20/50 fits remain separately audited. Valid alternatives: "
                + ", ".join(adjusted) + ". k counts distinct OTHER vectors; inclusive boundary ties "
                "and original multiplicities; all passed 20 permutations. Detection rates, "
                "cross-method Jaccard and per-feature descriptive KS are present. "
                "The variant changes the neighborhood definition; it is not the original sklearn fit."}
    return {"status": "complete", "reason":
            "Required original grids have valid detection rates, cross-method Jaccard and per-feature KS."}


def cross_validate_pipeline(estimator, X, y, meta, folds):
    """Clone a complete estimator for each purged, date-grouped training fold."""
    rows = []
    for number, (train, valid) in enumerate(folds, 1):
        cutoff = meta.iloc[valid].booking_date.min()
        assert meta.iloc[train].booking_date.max() < cutoff
        assert meta.iloc[train].outcome_date.max() < cutoff
        started = time.perf_counter()
        model = clone(estimator)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X.iloc[train], y.iloc[train])
            probability = model.predict_proba(X.iloc[valid])[:, 1]
        rows.append({"fold": number, "train_rows": len(train), "validation_rows": len(valid),
                     "validation_start": cutoff, **metrics(y.iloc[valid], probability >= .5, probability),
                     "seconds": time.perf_counter() - started,
                     "warnings": "; ".join(sorted({str(w.message) for w in caught}))})
    return pd.DataFrame(rows)


def _full_design_vif(values):
    """Compute full-design VIF with an intercept, reporting numerical dependence.

    Centering removes the intercept and column normalization makes the Gram
    matrix a correlation matrix. For full column rank, its inverse diagonal is
    VIF. For deficient rank, a column with nonzero numerical-null-space
    participation can be reconstructed exactly from the others, so its VIF is
    infinite. Columns outside that null space remain individually identifiable;
    the corresponding pseudoinverse diagonal gives their auxiliary-regression
    VIF. In particular, a finite pseudoinverse diagonal must NOT be reported for
    a dependent column. Numerical rank follows the standard SVD tolerance.

    Constants have undefined VIF and remain explicit NaN rows in the report.
    This is one SVD of all sampled columns, not many bounded regressions.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("VIF requires at least three rows of finite design values.")
    rows, columns = values.shape
    constant_tolerance = 100 * np.finfo(float).eps * np.maximum(1., np.abs(values).max(axis=0))
    varying = np.ptp(values, axis=0) > constant_tolerance
    vif = np.full(columns, np.nan)
    dependent = np.zeros(columns, dtype=bool)
    if not varying.any():
        return {"vif": vif, "varying": varying, "dependent": dependent,
                "rank": 0, "condition": np.nan, "rank_tolerance": np.nan,
                "null_tolerance": np.nan}
    centered = values[:, varying] - values[:, varying].mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=0)
    # The usual reduced SVD already contains all right directions for tall
    # designs. A wide design needs full right vectors to expose its null space.
    _, singular_values, right_vectors = np.linalg.svd(
        normalized, full_matrices=normalized.shape[1] > normalized.shape[0])
    rank_tolerance = max(normalized.shape) * np.finfo(float).eps * singular_values[0]
    keep = singular_values > rank_tolerance
    rank = int(keep.sum())
    row_basis = right_vectors[:len(singular_values)][keep]
    # Read participation directly from null vectors. Subtracting a row-space
    # projector from one would lose small genuine dependencies by cancellation.
    null_participation = np.linalg.norm(right_vectors[rank:], axis=0)
    null_tolerance = 100 * max(normalized.shape) * np.finfo(float).eps
    local_dependent = null_participation > null_tolerance
    inverse_diagonal = ((row_basis / singular_values[keep, None])**2).sum(axis=0)
    local_vif = np.maximum(inverse_diagonal, 1.)
    local_vif[local_dependent] = np.inf
    vif[varying], dependent[varying] = local_vif, local_dependent
    condition = (float(singular_values[0] / singular_values[-1])
                 if rank == varying.sum() else np.inf)
    return {"vif": vif, "varying": varying, "dependent": dependent,
            "rank": rank, "condition": condition,
            "rank_tolerance": float(rank_tolerance),
            "null_tolerance": float(null_tolerance)}


def encoding_diagnostics(estimators, Xtrain, n=1200, seed=42):
    """Report storage, full-design VIF and rank on a uniform training-row sample.

    Every encoded design column is included. Constants are explicitly marked
    undefined; VIF for other columns conditions on ALL nonconstant columns plus
    an intercept. A fixed uniform sample avoids choosing only the oldest rows,
    but rare categories absent from that sample still limit the diagnostic.
    No labels select rows, and no preprocessing/model state is changed.
    """
    rows, vif_rows = [], []
    positions = np.sort(np.random.default_rng(seed).choice(len(Xtrain), min(n, len(Xtrain)), replace=False))
    sample = Xtrain.iloc[positions]
    for name, estimator in estimators.items():
        prep = estimator.named_steps["preprocess"]
        matrix = prep.transform(sample)
        names = np.asarray(prep.get_feature_names_out())
        if sparse.issparse(matrix):
            matrix = matrix.tocsr()
            memory = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            nonzero = matrix.nnz
            dense = matrix.toarray()
        else:
            dense = np.asarray(matrix)
            memory, nonzero = dense.nbytes, np.count_nonzero(dense)
        diagnostics = _full_design_vif(dense)
        varying = diagnostics["varying"]
        rank = diagnostics["rank"]
        rows.append({"encoding": name, "rows_measured": len(sample),
                     "features": matrix.shape[1], "density": nonzero / matrix.size if not sparse.issparse(matrix)
                     else nonzero / (matrix.shape[0] * matrix.shape[1]),
                     "storage_kib": memory / 1024, "nonconstant_columns": int(varying.sum()),
                     "constant_columns": int((~varying).sum()),
                     "sampled_full_rank": rank,
                     "sampled_design_rank_with_intercept": rank + 1,
                     "sampled_rank_deficient": rank < varying.sum(),
                     "infinite_vif_columns": int(diagnostics["dependent"].sum()),
                     "sample_seed": seed})
        for position, feature in enumerate(names):
            if not varying[position]:
                status = "undefined: numerically constant in the diagnostic sample"
            elif diagnostics["dependent"][position]:
                status = "infinite: participates in a numerical linear dependence"
            elif rank < varying.sum():
                status = "finite: individually identifiable despite other dependent columns"
            else:
                status = "finite: full column rank on this sample"
            vif_rows.append({"encoding": name, "feature": feature,
                             "vif": diagnostics["vif"][position],
                             "diagnostic_columns": int(varying.sum()),
                             "diagnostic_rank_with_intercept": rank + 1,
                             "condition_number": diagnostics["condition"],
                             "rank_tolerance": diagnostics["rank_tolerance"],
                             "null_space_tolerance": diagnostics["null_tolerance"],
                             "warnings": "Numerical dependence uses the reported SVD tolerances"
                             if diagnostics["dependent"][position] else "",
                             "status": status,
                             "scope": "full encoded design on a uniform training-row sample; intercept included"})
    return pd.DataFrame(rows), pd.DataFrame(vif_rows)


def duplicate_overlap(raw, X, splits):
    """Audit identities without treating hashes as real booking identifiers."""
    full_hash = pd.util.hash_pandas_object(raw, index=False)
    feature_hash = pd.util.hash_pandas_object(X, index=False)
    rows = []
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for kind, hashed in [("complete raw record", full_hash), ("conservative predictors", feature_hash)]:
            reference = set(hashed.loc[splits[first]])
            matches = hashed.loc[splits[second]].isin(reference)
            rows.append({"reference": first, "evaluated": second, "identity": kind,
                         "matching_rows": int(matches.sum()),
                         "matching_percent": 100 * matches.mean()})
    return pd.DataFrame(rows)
