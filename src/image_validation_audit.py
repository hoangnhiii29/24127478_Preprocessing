"""Post-selection, training-only uncertainty and split-stability diagnostics.

The original configuration and official test result remain frozen. The five
folds overlap in their training histories and were not nested around the earlier
search, so their variation is descriptive, not an independent test-set estimate.
"""
from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from image_preprocessing_workflow import ImageExperimentRunner
from image_transforms import ImageConfig
from image_uncertainty import paired_scene_bootstrap


def run_validation_audit(project_root: Path, train_records: pd.DataFrame, *,
                         seed: int = 42, n_bootstrap: int = 2000,
                         initial_runner: ImageExperimentRunner | None = None,
                         configurations: dict[str, ImageConfig] | None = None,
                         comparisons: dict[str, tuple[str, str]] | None = None) -> dict:
    """Compare fixed candidates on all five original scene-group folds.

    Percentile intervals resample complete validation scene groups on the first
    fold only, conditional on its fitted models. The other folds assess changes
    in the observed comparison when training and validation membership change.
    No test paths, test labels, final model refit, or configuration selection is
    performed. During a full notebook run, the three first-fold models can be
    reused after verifying their exact source membership and fitting settings.
    Explicit configurations/comparisons support a separate component study;
    omitting both retains the original three-candidate uncertainty audit.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral)
            or n_bootstrap < 2):
        raise ValueError("n_bootstrap must be an integer of at least two.")
    required = {"relative_path", "path", "class_label", "scene_group", "split"}
    if not required.issubset(train_records.columns) or train_records.empty:
        raise ValueError("The audit needs nonempty, scene-grouped training records.")
    if not train_records["split"].eq("train").all():
        raise ValueError("Only official training observations may enter this audit.")
    if "training_keep" in train_records and not train_records["training_keep"].eq(True).all():
        raise ValueError("Excluded training observations cannot enter the audit.")
    if (not train_records["relative_path"].is_unique
            or train_records[["relative_path", "class_label", "scene_group"]].isna().any().any()
            or train_records[["relative_path", "class_label", "scene_group"]].eq("").any().any()):
        raise ValueError("Training paths must be unique, with nonempty classes and scene groups.")
    ordered = train_records.sort_values("relative_path").reset_index(drop=True).copy()
    classes = sorted(ordered["class_label"].unique())
    if len(classes) < 2 or ordered["class_label"].value_counts().min() < 5:
        raise ValueError("The five-fold audit requires at least five images per class.")
    if configurations is None and comparisons is None:
        baseline = ImageConfig()
        configs = {"baseline": baseline, "color_LAB": replace(baseline, color_space="LAB"),
                   "augmentation": replace(baseline, augment=True)}
        comparisons = {"LAB_minus_RGB": ("color_LAB", "baseline"),
                       "augmentation_minus_baseline": ("augmentation", "baseline")}
    else:
        reserved = {"fold", "relative_path", "class_label", "scene_group"}
        if (not isinstance(configurations, dict) or not configurations
                or not isinstance(comparisons, dict) or not comparisons
                or any(not isinstance(name, str) or not name.isidentifier() or name in reserved
                       or not isinstance(config, ImageConfig)
                       for name, config in configurations.items())):
            raise ValueError("Supply valid fixed configurations and named comparisons together.")
        configs = configurations.copy()
        for name, pair in comparisons.items():
            if (not isinstance(name, str) or not name.strip()
                    or not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(column not in configs for column in pair)
                    or configs[pair[0]] == configs[pair[1]]):
                raise ValueError("Each audit comparison must name two different effective configurations.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    metric_rows, prediction_parts, paired_rows = [], [], []
    for fold, (fit_index, validation_index) in enumerate(
            splitter.split(ordered, ordered["class_label"], ordered["scene_group"]), 1):
        fit = ordered.iloc[fit_index].reset_index(drop=True)
        validation = ordered.iloc[validation_index].reset_index(drop=True)
        if set(fit["scene_group"]) & set(validation["scene_group"]):
            raise ValueError("Scene groups crossed an audit fold boundary.")
        if set(fit["class_label"]) != set(classes) or set(validation["class_label"]) != set(classes):
            raise ValueError("Every audit fold must retain all classes on both sides.")
        if fold == 1 and initial_runner is not None:
            runner = initial_runner
            columns = ["relative_path", "path", "class_label", "scene_group"]
            if "pixel_sha256" in fit.columns:
                columns.append("pixel_sha256")
            if (runner.seed != seed or runner.pca_components != 50
                    or Path(getattr(runner, "project_root", project_root)).resolve()
                    != Path(project_root).resolve()
                    or not set(columns).issubset(runner.fit_records.columns)
                    or not set(columns).issubset(runner.validation_records.columns)
                    or not runner.fit_records[columns].equals(fit[columns])
                    or not runner.validation_records[columns].equals(validation[columns])):
                raise ValueError("Reused first-fold models must match the original audit split/settings.")
        else:
            runner = ImageExperimentRunner(project_root, fit, validation, seed=seed)
        predictions = validation[["relative_path", "class_label", "scene_group"]].copy()
        predictions.insert(0, "fold", fold)
        fold_scores = {}
        for name, config in configs.items():
            print(f"Training-only image audit: fold {fold}/5, {name}", flush=True)
            if name not in runner.models:
                runner.evaluate(config, name, "stability_audit")
            model = runner.models[name]
            if model.config != config:
                raise ValueError("Reused models must have the fixed audit configuration.")
            predicted = model.predict(validation)
            predictions[name] = predicted
            score = f1_score(validation["class_label"], predicted, labels=classes,
                             average="macro", zero_division=0)
            original = next(row for row in runner.metrics if row["name"] == name)
            if not np.isclose(score, original["f1_macro"], rtol=0, atol=1e-12):
                raise ValueError("Recomputed audit predictions disagree with their saved model score.")
            metric_rows.append({"fold": fold, **original, "stage": "stability_audit",
                                "n_fit_scene_groups": fit["scene_group"].nunique(),
                                "n_validation_scene_groups": validation["scene_group"].nunique()})
            fold_scores[name] = float(score)
        for comparison, (candidate, reference) in comparisons.items():
            paired_rows.append({"fold": fold, "comparison": comparison,
                                "candidate": candidate, "reference": reference,
                                "n_train": len(fit), "n_validation": len(validation),
                                "candidate_f1_macro": fold_scores[candidate],
                                "reference_f1_macro": fold_scores[reference],
                                "delta_f1_macro": fold_scores[candidate] - fold_scores[reference]})
        prediction_parts.append(predictions)
    all_predictions = pd.concat(prediction_parts, ignore_index=True)
    if (not all_predictions["relative_path"].is_unique
            or set(all_predictions["relative_path"]) != set(ordered["relative_path"])
            or all_predictions.groupby("scene_group")["fold"].nunique().gt(1).any()):
        raise ValueError("Each training source and its scene group must be validated in exactly one fold.")
    paired = pd.DataFrame(paired_rows)
    summary_rows = []
    for comparison, group in paired.groupby("comparison", sort=False):
        delta = group["delta_f1_macro"]
        summary_rows.append({"comparison": comparison, "folds": len(group),
                             "candidate_mean_f1_macro": group["candidate_f1_macro"].mean(),
                             "reference_mean_f1_macro": group["reference_f1_macro"].mean(),
                             "mean_delta_f1_macro": delta.mean(), "sd_delta_f1_macro": delta.std(ddof=1),
                             "min_delta_f1_macro": delta.min(), "max_delta_f1_macro": delta.max(),
                             "positive_folds": int(delta.gt(0).sum()),
                             "negative_folds": int(delta.lt(0).sum()),
                             "zero_folds": int(delta.eq(0).sum())})
    bootstrap = paired_scene_bootstrap(
        all_predictions.loc[all_predictions["fold"].eq(1)].drop(columns="fold"),
        comparisons, classes=classes, n_bootstrap=n_bootstrap, seed=seed)
    return {"validation_stability_folds.csv": pd.DataFrame(metric_rows),
            "validation_stability_predictions.csv": all_predictions,
            "validation_stability_paired.csv": paired,
            "validation_stability_summary.csv": pd.DataFrame(summary_rows),
            "validation_bootstrap.csv": bootstrap}


def validation_audit_interpretation(tables: dict, reference_metrics: pd.DataFrame | None = None) -> str:
    """Bind conclusions to computed intervals and fold comparisons on each run."""
    bootstrap = tables["validation_bootstrap.csv"].set_index("comparison")
    summary = tables["validation_stability_summary.csv"].set_index("comparison")
    titles = {"LAB_minus_RGB": "LAB versus RGB",
              "augmentation_minus_baseline": "Augmentation versus the baseline"}
    paragraphs = []
    if reference_metrics is not None:
        reference = reference_metrics.set_index("name")
        first_fold = tables["validation_stability_folds.csv"].query("fold == 1").set_index("name")
        differences = [name for name in ("baseline", "color_LAB", "augmentation")
                       if not np.isclose(first_fold.loc[name, "f1_macro"],
                                         reference.loc[name, "f1_macro"], rtol=0, atol=1e-12)]
        if differences:
            comparisons = "; ".join(
                f"{name}: **{first_fold.loc[name, 'f1_macro']:.6f}** in the audit "
                f"versus **{reference.loc[name, 'f1_macro']:.6f}** in the core tables"
                for name in differences)
            paragraphs.append(
                "**Fresh refits and retained results.** The first audit fold uses the same "
                "source partition, settings and seed, but its models are freshly fitted. "
                f"Their scores differ slightly from the retained run ({comparisons}). "
                "For context, the retained augmentation-minus-baseline difference is "
                f"**{reference.loc['augmentation', 'f1_macro'] - reference.loc['baseline', 'f1_macro']:+.6f}** "
                "and retained LAB-minus-RGB is "
                f"**{reference.loc['color_LAB', 'f1_macro'] - reference.loc['baseline', 'f1_macro']:+.6f}**. "
                "The intervals below use the actual paired predictions of the fresh "
                "audit models. They are not uncertainty intervals reconstructed for "
                "the older models from their aggregate scores. The core CSVs and "
                "official-test result are preserved. This discrepancy also limits "
                "claims of bit-identical refitting from a seed alone.")
    for comparison, title in titles.items():
        interval, folds = bootstrap.loc[comparison], summary.loc[comparison]
        if interval.ci_lower <= 0 <= interval.ci_upper:
            interval_conclusion = "The conditional interval includes zero."
        elif interval.ci_lower > 0:
            interval_conclusion = "The conditional interval lies above zero."
        else:
            interval_conclusion = "The conditional interval lies below zero."
        paragraphs.append(
            f"**{title}.** On fresh refits of the original validation partition, the observed macro-F1 "
            f"difference is **{interval.observed_delta:+.4f}**; its "
            f"**{interval.confidence:.0%} paired scene-group percentile interval** "
            f"is **[{interval.ci_lower:+.4f}, {interval.ci_upper:+.4f}]**, from "
            f"**{int(interval.n_bootstrap):,}** resamples of "
            f"**{int(interval.n_groups):,} groups** covering "
            f"**{int(interval.n_images):,} validation originals**. {interval_conclusion} "
            f"Across all five refitted folds, mean candidate/reference macro F1 is "
            f"**{folds.candidate_mean_f1_macro:.4f}/{folds.reference_mean_f1_macro:.4f}**; "
            f"the mean paired difference is **{folds.mean_delta_f1_macro:+.6f}**, "
            f"with fold SD **{folds.sd_delta_f1_macro:.4f}** and range "
            f"**[{folds.min_delta_f1_macro:+.4f}, {folds.max_delta_f1_macro:+.4f}]**. "
            f"The candidate wins **{int(folds.positive_folds)}/{int(folds.folds)}** "
            f"folds, loses **{int(folds.negative_folds)}**, and ties "
            f"**{int(folds.zero_folds)}**.")
    paragraphs.append(
        "**What this adds, and what remains uncertain.** The paired bootstrap "
        "measures evaluation-scene sampling variation conditional on the first-fold "
        "audit models. It does not refit those models within resamples, correct the earlier search, "
        "or provide a calibrated significance test. The five refits show whether "
        "the observed comparison persists when fit/validation membership changes, "
        "but their training sets overlap and fold SD is not a confidence interval. "
        "The three candidates and original split were already inspected during "
        "selection, so this is a post-selection descriptive audit, not nested CV "
        "of the complete search. Scene groups are a pHash-based safeguard rather "
        "than verified independent acquisition units. These additional tables "
        "quantify the small gains while keeping the original configuration, "
        "final fitted artifact and official-test metrics frozen; no new test "
        "evaluation or selection is performed.")
    return "\n\n".join(paragraphs)
