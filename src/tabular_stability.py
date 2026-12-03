"""Supplementary, frozen-policy walk-forward audit of the original training pool.

This diagnostic neither selects a pipeline nor evaluates the official test set.
Its six controls vary only scaling and company representation. The original
sampled-CV results and frozen model selection remain separate evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing_core import TRAIN_END
from preprocessing_workflow import evaluate_configuration


def stability_configurations(selected_configuration):
    """Return a fixed 3-by-2 control design around the already-frozen candidate."""
    expected = {"imputation": "median", "scaling": "minmax", "encoding": "onehot",
                "company": "category", "country": "unknown", "outlier": "none",
                "selection": None}
    if dict(selected_configuration) != expected:
        raise ValueError("This supplementary audit requires the recorded frozen configuration; "
                         "review the control design explicitly if that configuration changes.")
    policies = {
        "minimal": ("none", "drop"),
        "default": ("standard", "category"),
        "selected": ("minmax", "category"),
        "unscaled_keep_company": ("none", "category"),
        "standard_drop_company": ("standard", "drop"),
        "minmax_drop_company": ("minmax", "drop"),
    }
    return {name: {**expected, "scaling": scaling, "company": company}
            for name, (scaling, company) in policies.items()}


def full_history_windows(meta, y, schedule, pool_cutoff=TRAIN_END):
    """Use every eligible row within the original sampled-CV date boundaries.

    The supplied pool must be the original outcome-mature training snapshot.
    Training rows additionally need an outcome strictly before each window's
    start. Validation keeps the original snapshot's label-maturity convention;
    it does not require outcomes before the beginning of its own window.
    Returned arrays are positional indices into this pool.
    """
    required = {"fold", "validation_booking_min", "validation_booking_max"}
    if not required.issubset(schedule.columns) or schedule.empty:
        raise ValueError("Supply the original CV schedule with explicit dated windows.")
    if not meta.index.is_unique or not meta.index.equals(y.index) or meta.empty:
        raise ValueError("Metadata and labels need identical unique nonempty indices.")
    if not {"booking_date", "outcome_date"}.issubset(meta.columns):
        raise ValueError("Booking and outcome dates are required for purging.")
    cutoff = pd.Timestamp(pool_cutoff)
    booking = pd.to_datetime(meta.booking_date)
    outcome = pd.to_datetime(meta.outcome_date)
    if booking.isna().any() or outcome.isna().any():
        raise ValueError("Complete booking/outcome metadata is required.")
    if not ((booking < cutoff) & (outcome < cutoff)).all():
        raise ValueError("Only the original outcome-mature training snapshot is permitted.")
    if schedule.fold.duplicated().any():
        raise ValueError("Each fold must have one declared window.")
    previous_end = None
    folds, audit = [], []
    for row in schedule.sort_values("fold").itertuples(index=False):
        lower = pd.Timestamp(row.validation_booking_min)
        upper = pd.Timestamp(row.validation_booking_max)
        if pd.isna(lower) or pd.isna(upper) or lower > upper or upper >= cutoff:
            raise ValueError("Every validation window must lie inside the original training period.")
        if previous_end is not None and lower <= previous_end:
            raise ValueError("Validation windows must be ordered and nonoverlapping.")
        previous_end = upper
        train = np.flatnonzero(((booking < lower) & (outcome < lower)).to_numpy())
        valid = np.flatnonzero(((booking >= lower) & (booking <= upper)).to_numpy())
        if not len(train) or not len(valid) or y.iloc[train].nunique() != 2 or y.iloc[valid].nunique() != 2:
            raise ValueError("Every window needs nonempty two-class train and validation sets.")
        folds.append((int(row.fold), train, valid))
        audit.append({
            "fold": int(row.fold), "train_rows": len(train), "validation_rows": len(valid),
            "training_booking_min": booking.iloc[train].min(),
            "training_booking_max": booking.iloc[train].max(),
            "training_outcome_max": outcome.iloc[train].max(),
            "validation_booking_min": lower, "validation_booking_max": upper,
            "training_class_0": int(y.iloc[train].eq(0).sum()),
            "training_class_1": int(y.iloc[train].eq(1).sum()),
            "validation_class_0": int(y.iloc[valid].eq(0).sum()),
            "validation_class_1": int(y.iloc[valid].eq(1).sum()),
            "validation_canceled_fraction": float(y.iloc[valid].mean()),
            "outcome_purged_rows": int(((booking < lower) & (outcome >= lower)).sum()),
            "pool_rows": len(meta), "pool_cutoff": cutoff,
        })
    return folds, pd.DataFrame(audit)


def full_history_stability(X, y, meta, schedule, selected_configuration):
    """Fit fixed policies on full mature histories; return all paired evidence."""
    if not X.index.equals(meta.index):
        raise ValueError("Predictors and metadata must have identical row indices.")
    configurations = stability_configurations(selected_configuration)
    folds, windows = full_history_windows(meta, y, schedule)
    rows = []
    for number, train, valid in folds:
        for name, config in configurations.items():
            result, _ = evaluate_configuration(config, X.iloc[train], y.iloc[train],
                                               X.iloc[valid], y.iloc[valid])
            rows.append({"fold": number, "configuration": name,
                         "scaling": config["scaling"], "company": config["company"],
                         "validation_rows": len(valid), **result})
    scores = pd.DataFrame(rows)
    summary = scores.groupby("configuration", sort=False).agg(
        f1_mean=("f1", "mean"), f1_fold_sd=("f1", "std"),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        accuracy_mean=("accuracy", "mean"), roc_auc_mean=("roc_auc", "mean"),
        windows=("fold", "nunique")).reset_index()
    paired = windows.copy()
    wide = scores.pivot(index="fold", columns="configuration", values="f1")
    for name in configurations:
        paired[f"{name}_f1"] = paired.fold.map(wide[name])
    contrasts = {
        "selected_minus_minimal": ("selected", "minimal"),
        "selected_minus_default": ("selected", "default"),
        "minmax_minus_none_company_kept": ("selected", "unscaled_keep_company"),
        "minmax_minus_none_company_dropped": ("minmax_drop_company", "minimal"),
        "keep_minus_drop_unscaled": ("unscaled_keep_company", "minimal"),
        "keep_minus_drop_standard": ("default", "standard_drop_company"),
        "keep_minus_drop_minmax": ("selected", "minmax_drop_company"),
    }
    controls = []
    for label, (left, right) in contrasts.items():
        delta = paired[f"{left}_f1"] - paired[f"{right}_f1"]
        paired[f"{label}_f1"] = delta
        controls.append({"contrast": label, "left": left, "right": right,
                         "mean_f1_difference": float(delta.mean()),
                         "min_f1_difference": float(delta.min()),
                         "max_f1_difference": float(delta.max()),
                         "wins": int(delta.gt(1e-12).sum()),
                         "losses": int(delta.lt(-1e-12).sum()),
                         "ties": int(delta.abs().le(1e-12).sum()), "windows": len(delta)})
    return {"folds": scores, "windows": windows, "summary": summary,
            "paired": paired, "controls": pd.DataFrame(controls),
            "configurations": configurations}


def stability_interpretation(result):
    """Bind the cautious report to measured supplementary results on every run."""
    summary = result["summary"].set_index("configuration")
    controls = result["controls"].set_index("contrast")
    windows = result["windows"]
    comparison = controls.loc["selected_minus_minimal"]
    words = [
        "**Supplementary full-history result.** The original pre-2016 training pool has "
        f"**{int(windows.pool_rows.iloc[0]):,}** outcome-mature rows. Across the same five "
        f"dated windows, each fit now uses **{int(windows.train_rows.min()):,}–"
        f"{int(windows.train_rows.max()):,}** training rows and each validation window "
        f"contains **{int(windows.validation_rows.min()):,}–"
        f"{int(windows.validation_rows.max()):,}** rows. Mean F1 is "
        f"**{summary.loc['selected', 'f1_mean']:.4f}** for the frozen selected policy, "
        f"**{summary.loc['minimal', 'f1_mean']:.4f}** for minimal, and "
        f"**{summary.loc['default', 'f1_mean']:.4f}** for default. Selected wins "
        f"**{int(comparison.wins)}/{int(comparison.windows)}** windows against minimal, "
        f"loses **{int(comparison.losses)}**, and ties **{int(comparison.ties)}**; its "
        f"mean paired F1 difference is **{comparison.mean_f1_difference:+.4f}** "
        f"(range **{comparison.min_f1_difference:+.4f}** to "
        f"**{comparison.max_f1_difference:+.4f}**).",
        "**One-component controls.** Changing only unscaled numerical inputs to Min-Max "
        "changes mean F1 by "
        f"**{controls.loc['minmax_minus_none_company_kept', 'mean_f1_difference']:+.4f}** "
        "with company retained and "
        f"**{controls.loc['minmax_minus_none_company_dropped', 'mean_f1_difference']:+.4f}** "
        "with company dropped. Retaining rather than dropping company changes mean F1 "
        "by "
        f"**{controls.loc['keep_minus_drop_unscaled', 'mean_f1_difference']:+.4f}** "
        "without scaling, "
        f"**{controls.loc['keep_minus_drop_standard', 'mean_f1_difference']:+.4f}** "
        "under StandardScaler, and "
        f"**{controls.loc['keep_minus_drop_minmax', 'mean_f1_difference']:+.4f}** "
        "under Min-Max. These are conditional model comparisons on identical rows, "
        "not causal effects of company information or scaling in the booking population.",
        "**Scope of the conclusion.** "
        + ("Selected does not consistently beat minimal even with full available histories. "
           if comparison.losses else
           "Selected matches or exceeds minimal in these full-history windows. ")
        + "This supplement removes the 6,000-row pool restriction, but also expands "
        "the validation rows inside each date window; comparison with sampled CV "
        "cannot isolate training size alone. The overlapping histories and five "
        "nonindependent windows do not establish statistical superiority. All labels "
        "belong to the original outcome-mature training snapshot, and every fit "
        "additionally purges outcomes unavailable at that window's start. The original "
        "mature-validation selection, fitted final artifact, and official-test results "
        "remain frozen; this historical diagnostic does not reselect them."
    ]
    return "\n\n".join(words)
