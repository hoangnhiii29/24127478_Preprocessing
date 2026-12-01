"""Training-only diagnostics for the tabular preprocessing chapter.

The caller supplies an already separated training frame containing quantitative
features only.  These helpers never read the target or the evaluation sets.
Resource caps apply to exploratory diagnostics, not the final model fit.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import (
    MinMaxScaler,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)


def _numeric_sample(numeric: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample rows without replacement, retaining their supplied temporal order."""
    if not isinstance(numeric, pd.DataFrame) or numeric.empty:
        raise ValueError("Supply a nonempty quantitative training DataFrame.")
    if not numeric.columns.is_unique or not numeric.index.is_unique:
        raise ValueError("Diagnostic frames require unique columns and row indexes.")
    values = numeric.astype(float).replace([np.inf, -np.inf], np.nan)
    if len(values) > n:
        positions = np.sort(np.random.default_rng(seed).choice(len(values), n, replace=False))
        values = values.iloc[positions]
    if values.notna().sum().lt(2).any():
        bad = values.columns[values.notna().sum().lt(2)].tolist()
        raise ValueError(f"Insufficient observed numerical values for: {bad}")
    return values.copy()


def _holm(pvalues: pd.Series) -> np.ndarray:
    """Holm adjustment, retaining missing values and original ordering."""
    values = pvalues.to_numpy(dtype=float)
    adjusted = np.full(len(values), np.nan)
    usable = np.flatnonzero(np.isfinite(values))
    order = usable[np.argsort(values[usable])]
    corrected = np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
    adjusted[order] = np.minimum(corrected, 1.0)
    return adjusted


def mice_reconstruct(
    corrupted: np.ndarray, n_imputations: int = 5, seed: int = 42,
    max_iter: int = 10,
) -> dict:
    """Create independently seeded posterior chained-equation completions.

    Standardization is fitted only to the supplied corrupted observations. Each
    BayesianRidge chained-equation run samples its Gaussian predictive posterior,
    yielding a separate completed dataset. The point reconstruction is their
    arithmetic mean, suitable for the RMSE comparison under squared-error loss.
    Between-completion variation describes imputation variability; no Rubin-rule
    parameter pooling or calibrated inferential interval is claimed.

    Gaussian conditionals are an approximation for skewed, zero-inflated counts.
    Posterior values are deliberately neither rounded nor clipped: those changes
    would change the stated imputation model and its error distribution. The
    experiment separately reports negative masked values and draw variability.
    Observed values are restored exactly, avoiding numerical scaling round trips.
    """
    values = np.asarray(corrupted, dtype=float)
    if values.ndim != 2 or not len(values) or not np.isnan(values).any():
        raise ValueError("Supply a nonempty numerical matrix with missing cells.")
    if np.isinf(values).any() or np.isnan(values).all(axis=0).any():
        raise ValueError("Each feature needs an observed finite reference value.")
    if n_imputations < 2 or max_iter < 1:
        raise ValueError("Multiple imputation requires at least two draws and one round.")
    scaler = StandardScaler().fit(values)
    standardized = scaler.transform(values)
    observed = np.isfinite(values)
    seeds = [int(value) for value in np.random.SeedSequence(seed).generate_state(n_imputations)]
    completions, messages, iterations = [], [], []
    for draw_seed in seeds:
        imputer = IterativeImputer(
            estimator=BayesianRidge(), sample_posterior=True,
            random_state=draw_seed, max_iter=max_iter, initial_strategy="mean",
            skip_complete=True, keep_empty_features=True,
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            completed = scaler.inverse_transform(imputer.fit_transform(standardized))
        completed[observed] = values[observed]
        if not np.isfinite(completed).all():
            raise ValueError("MICE produced nonfinite completions; inspect its input and model.")
        completions.append(completed)
        iterations.append(int(imputer.n_iter_))
        messages.extend(str(item.message) for item in captured)
    completed_datasets = np.stack(completions, axis=0)
    point = completed_datasets.mean(axis=0)
    point[observed] = values[observed]
    between_variance = np.var(completed_datasets, axis=0, ddof=1)
    between_variance[observed] = 0.0
    return {
        "completed_datasets": completed_datasets, "point_reconstruction": point,
        "between_imputation_variance": between_variance, "draw_seeds": seeds,
        "m": n_imputations, "iterations": iterations,
        "observed_values_preserved": bool(np.all(completed_datasets[:, observed] == values[observed])),
        "warnings": sorted(set(messages)),
    }


def imputation_experiment(
    numeric: pd.DataFrame, n: int = 2400, repeats: int = 3, seed: int = 42,
    mice_imputations: int = 5,
) -> dict:
    """Compare numerical imputers using repeated 10% MCAR masking.

    Within each feature, observed cells have the same masking probability; a
    fixed-size random subset makes the fraction as close to 10% as integer counts
    allow. The identical corrupted matrix is supplied to every method in a
    repetition. Real missing entries are imputed but never scored. Standard
    deviations used to normalize errors and scalers used for KNN/iterative
    regression are fitted to corrupted observations, after masking.

    ``iterative`` retains the deterministic single-completion comparator. The
    required ``mice`` strategy generates ``mice_imputations`` posterior Bayesian
    chained-equation completions for each mask. The main RMSE scores their mean
    point reconstruction; ``mice_draws`` scores every individual completion and
    ``mice_variability`` records between-imputation spread at masked cells. The
    mean of predictions is not the mean of draw-specific RMSEs. Neither quantity
    is a Rubin-rule inferential analysis.
    """
    original = _numeric_sample(numeric, n, seed)
    if len(original) < 20 or repeats < 1:
        raise ValueError("Use at least twenty rows and one mask repetition.")
    truth = original.to_numpy(dtype=float)
    names = list(original.columns)
    records, audit, repeat_records = [], [], []
    draw_records, variability_records, mice_audit = [], [], []
    for repetition in range(repeats):
        rng = np.random.default_rng(seed + repetition)
        mask = np.zeros(truth.shape, dtype=bool)
        for column in range(truth.shape[1]):
            observed = np.flatnonzero(np.isfinite(truth[:, column]))
            count = max(1, int(round(0.10 * len(observed))))
            count = min(count, len(observed) - 1)
            mask[rng.choice(observed, count, replace=False), column] = True
        corrupted = truth.copy()
        corrupted[mask] = np.nan
        # Unknown masked truth is deliberately absent from all fitted statistics.
        scaler = StandardScaler().fit(corrupted)
        standardized = scaler.transform(corrupted)
        denominator = np.nanstd(corrupted, axis=0)
        denominator = np.where(denominator > 0, denominator, np.nan)
        methods = {
            "mean": SimpleImputer(strategy="mean"),
            "median": SimpleImputer(strategy="median"),
            "mode": SimpleImputer(strategy="most_frequent"),
            "knn3": KNNImputer(n_neighbors=3),
            "knn5": KNNImputer(n_neighbors=5),
            "knn10": KNNImputer(n_neighbors=10),
            "iterative": IterativeImputer(
                max_iter=15, tol=1e-3, random_state=seed + repetition,
                sample_posterior=False, skip_complete=True,
            ),
            "mice": None,
        }
        for method, imputer in methods.items():
            started = time.perf_counter()
            use_standardized = method.startswith("knn") or method == "iterative"
            multiple = None
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                if method == "mice":
                    multiple = mice_reconstruct(
                        corrupted, n_imputations=mice_imputations,
                        seed=seed + 10000 + repetition, max_iter=10,
                    )
                    reconstructed = multiple["point_reconstruction"]
                else:
                    reconstructed = imputer.fit_transform(
                        standardized if use_standardized else corrupted
                    )
            if use_standardized:
                reconstructed = scaler.inverse_transform(reconstructed)
            feature_errors = []
            for column, feature in enumerate(names):
                selected = mask[:, column]
                differences = reconstructed[selected, column] - truth[selected, column]
                rmse = float(np.sqrt(np.mean(differences**2)))
                nrmse = rmse / denominator[column]
                feature_errors.append(nrmse)
                records.append({
                    "method": method, "repeat": repetition + 1,
                    "feature": feature, "rmse": rmse, "nrmse": nrmse,
                    "n_masked": int(selected.sum()),
                    "normalizing_observed_sd": denominator[column],
                    "m": mice_imputations if method == "mice" else 1,
                })
                if multiple is not None:
                    between_variance = multiple["between_imputation_variance"][selected, column]
                    variability_records.append({
                        "method": "mice", "repeat": repetition + 1, "feature": feature,
                        "m": mice_imputations, "n_masked": int(selected.sum()),
                        "mean_between_imputation_sd": float(np.sqrt(between_variance).mean()),
                        "rms_between_imputation_sd": float(np.sqrt(between_variance.mean())),
                        "point_rmse": rmse, "point_nrmse": nrmse,
                    })
                    for draw, (completed, draw_seed) in enumerate(zip(
                        multiple["completed_datasets"], multiple["draw_seeds"]
                    ), start=1):
                        errors = completed[selected, column] - truth[selected, column]
                        draw_rmse = float(np.sqrt(np.mean(errors ** 2)))
                        draw_records.append({
                            "method": "mice", "repeat": repetition + 1, "draw": draw,
                            "draw_seed": draw_seed, "m": mice_imputations,
                            "feature": feature, "rmse": draw_rmse,
                            "nrmse": draw_rmse / denominator[column],
                            "n_masked": int(selected.sum()),
                            "negative_masked_values": int((completed[selected, column] < 0).sum()),
                        })
            residuals = (reconstructed - truth)[mask]
            messages = [str(item.message) for item in captured]
            if multiple is not None:
                messages.extend(multiple["warnings"])
                mice_audit.append({
                    "repeat": repetition + 1, "m": mice_imputations,
                    "mice_seed": seed + 10000 + repetition,
                    "draw_seeds": ",".join(map(str, multiple["draw_seeds"])),
                    "rounds_per_draw": ",".join(map(str, multiple["iterations"])),
                    "observed_values_preserved": multiple["observed_values_preserved"],
                    "masked_cells_with_positive_between_variance": int(
                        (multiple["between_imputation_variance"][mask] > 0).sum()),
                    "masked_cells": int(mask.sum()),
                })
            repeat_records.append({
                "method": method, "repeat": repetition + 1,
                "pooled_rmse": float(np.sqrt(np.mean(residuals**2))),
                "normalized_rmse": float(np.nanmean(feature_errors)),
                "seconds": time.perf_counter() - started,
                "warnings": "; ".join(sorted(set(messages))),
                "m": mice_imputations if method == "mice" else 1,
            })
        audit.append({
            "repeat": repetition + 1, "sample_rows": len(original),
            "mask_seed": seed + repetition,
            "observed_cells": int(np.isfinite(truth).sum()),
            "artificially_masked_cells": int(mask.sum()),
            "masked_observed_pct": 100 * mask.sum() / np.isfinite(truth).sum(),
        })
    per_feature = pd.DataFrame(records)
    by_repeat = pd.DataFrame(repeat_records)
    summary = by_repeat.groupby("method", sort=False).agg(
        pooled_rmse=("pooled_rmse", "mean"),
        normalized_rmse=("normalized_rmse", "mean"),
        normalized_rmse_sd=("normalized_rmse", "std"),
        seconds=("seconds", "sum"),
        m=("m", "first"),
    ).reset_index().sort_values("normalized_rmse")
    summary["repeats"] = repeats
    return {
        "per_feature": per_feature, "summary": summary,
        "by_repeat": by_repeat, "mask_audit": pd.DataFrame(audit),
        "sample_index": original.index.copy(),
        "mice_draws": pd.DataFrame(draw_records),
        "mice_variability": pd.DataFrame(variability_records),
        "mice_audit": pd.DataFrame(mice_audit),
    }


def outlier_experiment(numeric: pd.DataFrame, n: int = 4000, seed: int = 42) -> dict:
    """Detect and describe outliers on one common, bounded training sample.

    IQR uses original units and deliberately skips zero-IQR variables. Z-scores
    use population standard deviations. Distance/forest methods use median
    imputation followed by StandardScaler over the supplied quantitative features.
    DBSCAN's epsilon is the training sample's 90th percentile ten-neighbour
    distance (including the point itself); it is an exploratory density setting.
    """
    sample = _numeric_sample(numeric, n, seed)
    imputer = SimpleImputer(strategy="median")
    raw_imputed = imputer.fit_transform(sample)
    representation = StandardScaler().fit_transform(raw_imputed)
    q1, q3 = sample.quantile(0.25), sample.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    eligible = iqr.gt(0)
    iqr_flags = ((sample.lt(lower) | sample.gt(upper)) & eligible).any(axis=1)
    iqr_audit = pd.DataFrame({
        "q1": q1, "q3": q3, "iqr": iqr,
        "lower_fence": lower, "upper_fence": upper,
        "used_for_iqr": eligible,
        "decision": np.where(eligible, "Apply 1.5-IQR fences", "Skip: zero IQR; rare values need domain review"),
    }).rename_axis("feature").reset_index()
    flags = pd.DataFrame(index=sample.index)
    flags["iqr"] = iqr_flags
    flags["zscore"] = (np.abs(representation) > 3).any(axis=1)
    for contamination in (0.01, 0.05, 0.10):
        detector = IsolationForest(
            n_estimators=100, contamination=contamination,
            max_samples=min(256, len(sample)), random_state=seed, n_jobs=1,
        )
        flags[f"iforest_{contamination:g}"] = detector.fit_predict(representation) == -1
    for neighbors in (10, 20, 50):
        detector = LocalOutlierFactor(
            n_neighbors=min(neighbors, len(sample) - 1),
            contamination=0.05, n_jobs=1,
        )
        flags[f"lof_{neighbors}"] = detector.fit_predict(representation) == -1
    min_samples = min(10, len(sample))
    distances = NearestNeighbors(n_neighbors=min_samples, n_jobs=1).fit(
        representation
    ).kneighbors(representation, return_distance=True)[0][:, -1]
    eps = max(float(np.quantile(distances, 0.90)), 1e-8)
    flags["dbscan"] = DBSCAN(
        eps=eps, min_samples=min_samples, n_jobs=1
    ).fit_predict(representation) == -1
    summary = pd.DataFrame({
        "method": flags.columns,
        "sample_rows": len(sample),
        "outliers": flags.sum(axis=0).to_numpy(dtype=int),
        "outlier_pct": flags.mean(axis=0).to_numpy() * 100,
    })
    jaccard = pd.DataFrame(index=flags.columns, columns=flags.columns, dtype=float)
    for first in flags:
        for second in flags:
            union = (flags[first] | flags[second]).sum()
            jaccard.loc[first, second] = (
                (flags[first] & flags[second]).sum() / union if union else 1.0
            )
    ks_records = []
    for method in flags:
        for feature in sample:
            before = sample[feature].dropna().to_numpy()
            after = sample.loc[~flags[method], feature].dropna().to_numpy()
            if len(after) < 2:
                ks_d, p_value = np.nan, np.nan
            else:
                test = stats.ks_2samp(before, after, method="asymp")
                ks_d, p_value = float(test.statistic), float(test.pvalue)
            ks_records.append({
                "method": method, "feature": feature,
                "n_before": len(before), "n_after": len(after),
                "ks_d": ks_d, "nominal_p": p_value,
            })
    ks = pd.DataFrame(ks_records)
    ks["holm_nominal_p"] = _holm(ks["nominal_p"])
    return {
        "summary": summary, "flags": flags, "jaccard": jaccard,
        "sample": sample,
        "representation": pd.DataFrame(representation, index=sample.index, columns=sample.columns),
        "iqr_audit": iqr_audit, "ks": ks,
        "settings": {
            "sample_rows": len(sample), "training_input_rows": len(numeric),
            "features": list(sample.columns), "seed": seed,
            "distance_preprocessing": "Median imputation then StandardScaler fitted on this training-only sample",
            "dbscan_eps": eps, "dbscan_min_samples": min_samples,
            "dbscan_eps_rule": "90th percentile of training sample ten-neighbour distance",
            "lof_contamination": 0.05,
            "ks_interpretation": "Subset-versus-full comparisons are dependent; p-values and Holm adjustment are nominal exploratory descriptions, not calibrated evidence of data quality.",
        },
    }


def scaling_experiment(numeric: pd.DataFrame, n: int = 5000, seed: int = 42) -> dict:
    """Describe scalers fitted to an earlier training block, evaluated on a later one.

    Input order must be chronological. A row sample retains that order; its first
    half is the fit block and the second half is the comparison block. Levene's
    median-centred test compares these disjoint groups in the same transformed
    units. It does not compare a variable against an affine copy of itself.
    """
    sample = _numeric_sample(numeric, n, seed)
    midpoint = len(sample) // 2
    if midpoint < 10:
        raise ValueError("Scaling diagnostics require at least twenty training rows.")
    earlier, later = sample.iloc[:midpoint], sample.iloc[midpoint:]
    imputer = SimpleImputer(strategy="median").fit(earlier)
    earlier_array, later_array = imputer.transform(earlier), imputer.transform(later)
    scalers = {
        "minmax": MinMaxScaler(),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "quantile_uniform": QuantileTransformer(
            n_quantiles=min(1000, len(earlier)), output_distribution="uniform",
            random_state=seed,
        ),
        "quantile_normal": QuantileTransformer(
            n_quantiles=min(1000, len(earlier)), output_distribution="normal",
            random_state=seed,
        ),
    }
    transformed = {
        "original": pd.DataFrame(
            np.vstack([earlier_array, later_array]),
            index=sample.index, columns=sample.columns,
        )
    }
    fitted = {}
    for method, scaler in scalers.items():
        scaler.fit(earlier_array)
        transformed[method] = pd.DataFrame(
            np.vstack([scaler.transform(earlier_array), scaler.transform(later_array)]),
            index=sample.index, columns=sample.columns,
        )
        fitted[method] = scaler
    descriptive, levene = [], []
    for method, values in transformed.items():
        for feature in values:
            column = values[feature]
            first = column.iloc[:midpoint].to_numpy()
            second = column.iloc[midpoint:].to_numpy()
            descriptive.append({
                "method": method, "feature": feature, "rows": len(column),
                "mean": column.mean(), "std": column.std(ddof=0),
                "median": column.median(), "iqr": column.quantile(0.75) - column.quantile(0.25),
                "min": column.min(), "max": column.max(), "skew": column.skew(),
            })
            deviations_first = np.abs(first - np.median(first))
            deviations_second = np.abs(second - np.median(second))
            denominator = np.var(deviations_first) + np.var(deviations_second)
            if denominator == 0:
                statistic, p_value, status = np.nan, np.nan, "Undefined: constant absolute deviations"
            else:
                test = stats.levene(first, second, center="median")
                statistic, p_value, status = float(test.statistic), float(test.pvalue), "Exploratory; temporal dependence may invalidate nominal inference"
            levene.append({
                "method": method, "feature": feature,
                "n_earlier": len(first), "n_later": len(second),
                "statistic": statistic, "nominal_p": p_value,
                "earlier_variance": np.var(first), "later_variance": np.var(second),
                "status": status,
            })
    levene = pd.DataFrame(levene)
    levene["holm_nominal_p"] = _holm(levene["nominal_p"])
    return {
        "transformed": transformed, "statistics": pd.DataFrame(descriptive),
        "levene": levene, "sample": sample, "fitted_scalers": fitted,
        "settings": {
            "training_input_rows": len(numeric), "sample_rows": len(sample),
            "earlier_rows": midpoint, "later_rows": len(sample) - midpoint,
            "fit_policy": "All imputers/scalers fit only on the earlier half of a temporally ordered training-only sample",
            "seed": seed,
        },
    }
