"""Controlled component removal and resolution sensitivity, separate from selection."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from image_transforms import ImageConfig
from image_validation_audit import run_validation_audit


def combined_contrasts(reference: ImageConfig):
    """Declare baseline resets; an already-absent step is not a measurement."""
    return {
        "size_reference_32": (replace(reference, size=32), "resize_sensitivity", "size"),
        "without_color": (replace(reference, color_space="RGB"), "component_removal", "color_space"),
        "without_normalization": (replace(reference, normalization="raw"), "component_removal", "normalization"),
        "without_augmentation": (replace(reference, augment=False), "component_removal", "augment"),
    }


def ablation_design():
    """A declared reference with all optional tested components enabled.

    Resize always provides a fixed input grid; changing its resolution is a
    sensitivity comparison, never a claim to have removed resizing.
    """
    reference = ImageConfig(size=32, color_space="LAB", normalization="minmax01", augment=True)
    contrasts = {
        "without_normalization": (replace(reference, normalization="raw"), "component_removal", "normalization"),
        "without_color_conversion": (replace(reference, color_space="RGB"), "component_removal", "color_space"),
        "without_augmentation": (replace(reference, augment=False), "component_removal", "augment"),
        "size_64": (replace(reference, size=64), "resize_sensitivity", "size"),
        "size_128": (replace(reference, size=128), "resize_sensitivity", "size"),
    }
    return reference, contrasts


def contrast_summary(metrics: pd.DataFrame, reference_name: str, reference: ImageConfig,
                     contrasts: dict) -> pd.DataFrame:
    """Verify one changed factor and distinguish absent components from zero effects.

    Metrics must describe the declared configurations. Identical resets need no
    fit or saved candidate metric; their score and delta are missing, not zero.
    """
    if not metrics["name"].is_unique or reference_name not in set(metrics["name"]):
        raise ValueError("Contrast metrics require unique names and the reference measurement.")
    indexed = metrics.set_index("name", drop=False)
    fields = asdict(reference)

    def checked_metric(name, config):
        if name not in indexed.index:
            raise ValueError(f"Missing measured contrast: {name}")
        metric = indexed.loc[name].to_dict()
        if any(metric.get(field) != value for field, value in asdict(config).items()):
            raise ValueError(f"Measured configuration disagrees with declared contrast: {name}")
        return metric

    original = checked_metric(reference_name, reference)
    rows = [{**original, "reference": reference_name, "comparison_type": "reference",
             "changed_factor": "", "comparison_status": "reference", "reason": "",
             "delta_from_reference": 0.0}]
    for name, (config, kind, factor) in contrasts.items():
        changed = [field for field, value in asdict(config).items() if fields[field] != value]
        if factor not in fields or kind not in {"component_removal", "resize_sensitivity"}:
            raise ValueError(f"Invalid contrast specification: {name}")
        if kind == "resize_sensitivity" and factor != "size":
            raise ValueError("Resolution sensitivity must change size.")
        if kind == "component_removal" and factor == "size":
            raise ValueError("Changing a fixed image size is not removal of resizing.")
        if changed and changed != [factor]:
            raise ValueError(f"A contrast must change exactly its declared factor: {name}")
        if not changed:
            metric = {**original, "name": name, "stage": "not_applicable", "reused_from": ""}
            for column in ("accuracy", "f1_macro", "fit_seconds", "predict_seconds",
                           "original_fit_seconds", "original_predict_seconds", "iterations", "converged"):
                if column in metric:
                    metric[column] = np.nan
            status, delta = "not_applicable", np.nan
            reason = "Same effective configuration as reference; no contrast was measured."
        else:
            metric = checked_metric(name, config)
            status = "measured"
            delta = metric["f1_macro"] - original["f1_macro"]
            reason = ""
        rows.append({**metric, "reference": reference_name, "comparison_type": kind,
                     "changed_factor": factor, "comparison_status": status, "reason": reason,
                     "delta_from_reference": delta})
    return pd.DataFrame(rows)


def run_ablation_study(project_root: Path, train_records: pd.DataFrame, *,
                       seed: int = 42, n_bootstrap: int = 2000,
                       initial_runner=None) -> dict[str, pd.DataFrame]:
    """Refit six fixed configurations on five train-only scene-group folds.

    All pairs use the same reference and fold memberships. Paired first-fold
    bootstrap draws condition on those fitted models. These results never rank
    selection candidates or evaluate/refit the frozen official-test pipeline.
    """
    reference, contrasts = ablation_design()
    configs = {"full_reference": reference, **{name: item[0] for name, item in contrasts.items()}}
    # Validate effective contrasts before any images are loaded or fitted.
    declared = pd.DataFrame([{"name": name, **asdict(config), "f1_macro": 0.0}
                             for name, config in configs.items()])
    design = contrast_summary(declared, "full_reference", reference, contrasts)
    if not design.loc[design.name.ne("full_reference"), "comparison_status"].eq("measured").all():
        raise ValueError("Every planned component/resolution contrast must change a factor.")
    comparisons = {name: (name, "full_reference") for name in contrasts}
    audit = run_validation_audit(project_root, train_records, seed=seed,
                                 n_bootstrap=n_bootstrap, initial_runner=initial_runner,
                                 configurations=configs, comparisons=comparisons)
    folds = audit["validation_stability_folds.csv"].copy()
    for name, config in configs.items():
        for field, value in asdict(config).items():
            if not folds.loc[folds.name.eq(name), field].eq(value).all():
                raise ValueError("Fold metrics disagree with the fixed ablation design.")
    summary = contrast_summary(folds.loc[folds.fold.eq(1)].drop(columns="fold"),
                               "full_reference", reference, contrasts)
    metadata = design[["name", "comparison_type", "changed_factor"]].rename(columns={"name": "comparison"})
    result = {"ablation_summary.csv": summary, "ablation_folds.csv": folds,
              "ablation_predictions.csv": audit["validation_stability_predictions.csv"]}
    for source, target in (("validation_stability_paired.csv", "ablation_paired.csv"),
                           ("validation_stability_summary.csv", "ablation_stability_summary.csv"),
                           ("validation_bootstrap.csv", "ablation_bootstrap.csv")):
        result[target] = audit[source].merge(metadata, on="comparison", validate="many_to_one")
    return result


def ablation_interpretation(tables: dict[str, pd.DataFrame]) -> str:
    """Generate conclusions from the actual paired results, including zero/negative effects."""
    intervals = tables["ablation_bootstrap.csv"].set_index("comparison")
    stability = tables["ablation_stability_summary.csv"].set_index("comparison")
    paragraphs = [
        "The reference is **32x32 LAB, Min-Max [0,1], augmentation on, PCA50 and "
        "fixed Logistic Regression**. Each candidate changes exactly one declared factor. "
        "The three removals measure effects in this reference context; the two size changes "
        "measure resolution sensitivity and retain resizing. Scores are fresh refits, "
        "not replacements for the older selection measurements."]
    for name, interval in intervals.iterrows():
        folds = stability.loc[name]
        conclusion = ("includes zero" if interval.ci_lower <= 0 <= interval.ci_upper
                      else "lies above zero" if interval.ci_lower > 0 else "lies below zero")
        paragraphs.append(
            f"**{name}** ({interval.comparison_type}): original-fold candidate-minus-reference "
            f"macro F1 **{interval.observed_delta:+.6f}**; conditional 95% scene-bootstrap "
            f"interval **[{interval.ci_lower:+.6f}, {interval.ci_upper:+.6f}]** ({conclusion}). "
            f"Five-fold mean paired difference **{folds.mean_delta_f1_macro:+.6f}**, "
            f"SD **{folds.sd_delta_f1_macro:.6f}**; higher F1 in "
            f"**{int(folds.positive_folds)}/{int(folds.folds)}** folds.")
    paragraphs.append(
        "A positive difference favors the modified candidate, including when a component is "
        "removed. This is a post-selection descriptive study: overlapping fitting folds "
        "are not independent replications, and first-fold intervals are conditional on fitted "
        "models, without fitting uncertainty or selection/multiplicity adjustment. "
        "The study does not reselect the final configuration or use the official test. "
        "It establishes no universal or additive contribution for an individual step.")
    return "\n\n".join(paragraphs)


def ablation_notes(seed: int = 42, n_bootstrap: int = 2000) -> dict:
    reference, contrasts = ablation_design()
    return {
        "reference": {"name": "full_reference", **asdict(reference)},
        "configurations": {name: {**asdict(config), "comparison_type": kind, "changed_factor": factor}
                           for name, (config, kind, factor) in contrasts.items()},
        "validation": f"All five original StratifiedGroupKFold(5, shuffle=True, random_state={seed}) folds; fresh train-only fits.",
        "bootstrap": f"{n_bootstrap} shared paired scene-group draws on the first fold only; conditional descriptive 95% intervals.",
        "delta": "Candidate minus full_reference macro F1; positive favors the modified candidate.",
        "identical_resets": "not_applicable with missing scores/delta in combined_ablation_summary.csv; never treated as zero effects.",
        "resize": "32/64/128 resolution sensitivity in a common LAB/Min-Max/augmented context; resizing remains enabled.",
        "selection": "Separate fixed-reference post-selection study; does not reselect the final configuration or use the official test.",
    }
