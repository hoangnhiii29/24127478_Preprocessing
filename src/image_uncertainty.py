"""Paired scene-group bootstrap uncertainty for fixed image classifiers.

The bootstrap changes evaluation scene groups, preserving every image in each
drawn group and using the same draws for every prediction column. It does not
refit models or measure training, split-selection, or deployment uncertainty.
Percentile intervals are descriptive, marginal intervals conditional on the
supplied fitted models, observations, and heuristic scene groups. They are not
selection-adjusted confidence guarantees or calibrated significance tests.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd


_METADATA = ("relative_path", "class_label", "scene_group")
VALIDATION_AUDIT_FILENAMES = frozenset({
    "validation_stability_folds.csv", "validation_stability_predictions.csv",
    "validation_stability_paired.csv", "validation_stability_summary.csv",
    "validation_bootstrap.csv",
})


def _label_values(values, description: str) -> list:
    """Validate scalar, nonmissing labels without silently coercing their types."""
    result = list(values)
    for value in result:
        try:
            missing = pd.isna(value)
            valid = (isinstance(missing, (bool, np.bool_)) and not missing
                     and not (isinstance(value, str) and not value.strip()))
            hash(value)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"{description} must contain nonmissing, nonempty scalar labels.")
    return result


def _macro_f1(confusion: np.ndarray) -> np.ndarray:
    """Fixed-label macro F1; zero when a class has no true or predicted examples."""
    true_positive = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    per_class = np.divide(2 * true_positive, denominator,
                          out=np.zeros_like(true_positive, dtype=np.float64),
                          where=denominator > 0)
    return per_class.mean(axis=-1)


def paired_scene_bootstrap(
        predictions: pd.DataFrame,
        comparisons: Mapping[str, tuple[str, str]], *,
        classes: Sequence | None = None,
        n_bootstrap: int = 2000,
        seed: int = 42,
        confidence: float = .95) -> pd.DataFrame:
    """Summarize paired candidate-minus-reference macro-F1 bootstrap differences.

    ``predictions`` contains one aligned row per source image, the required
    ``relative_path``, ``class_label`` and ``scene_group`` metadata, and a
    prediction column for each compared model. ``comparisons`` maps a result
    name to ``(candidate_column, reference_column)``. Every declared class must
    occur in the complete evaluation truth. Bootstrap draws can omit classes;
    those classes remain in the macro average with ``zero_division=0``.

    Scene groups are sampled uniformly with replacement, using as many draws
    as there are original groups. All members of a group receive its draw
    multiplicity, so unequal group sizes can change a replicate's image count.
    Multinomial group counts are equivalent to drawing group IDs independently.
    A shared set of draws preserves paired comparisons across all models.

    Per-group confusion counts avoid rebuilding expanded image samples. Group
    counts are processed in bounded batches rather than materializing all
    bootstrap draws at once. Sorting scene IDs makes results independent of
    input row order. The input frame is never modified.

    The output contains observed model scores/difference, a two-sided percentile
    interval for that difference, its bootstrap sample SD, and sampling metadata.
    Intervals are marginal and descriptive; fitting variation, validation reuse,
    and multiple-comparison selection are not captured.
    """
    if not isinstance(predictions, pd.DataFrame) or predictions.empty:
        raise ValueError("predictions must be a nonempty aligned DataFrame.")
    if not predictions.columns.is_unique:
        raise ValueError("Prediction table column names must be unique.")
    missing_metadata = set(_METADATA) - set(predictions.columns)
    if missing_metadata:
        raise ValueError(f"Missing prediction metadata: {sorted(missing_metadata)}")
    for name in ("relative_path", "scene_group"):
        values = predictions[name]
        if (values.isna().any()
                or not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all()):
            raise ValueError(f"{name} must contain nonmissing, nonempty strings.")
    if not predictions["relative_path"].is_unique:
        raise ValueError("relative_path must identify each source image uniquely.")
    if not isinstance(comparisons, Mapping) or not comparisons:
        raise ValueError("comparisons must be a nonempty mapping of named prediction-column pairs.")
    for name, pair in comparisons.items():
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(not isinstance(column, str) or not column.strip() for column in pair)):
            raise ValueError("Each comparison needs a nonempty name and two prediction column names.")
    model_columns = sorted({column for pair in comparisons.values() for column in pair})
    if set(model_columns) & set(_METADATA):
        raise ValueError("Prediction columns must be distinct from truth and source metadata.")
    missing_predictions = set(model_columns) - set(predictions.columns)
    if missing_predictions:
        raise ValueError(f"Missing aligned prediction columns: {sorted(missing_predictions)}")
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral)
            or n_bootstrap < 2):
        raise ValueError("n_bootstrap must be an integer of at least two.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not np.isfinite(confidence) or not 0 < confidence < 1):
        raise ValueError("confidence must be finite and strictly between zero and one.")

    truth = _label_values(predictions["class_label"], "class_label")
    if classes is None:
        # Avoid scalar type coercion while fixing the summation order under row
        # reordering, including numeric or string class labels.
        class_values = sorted(set(truth), key=lambda value: (
            type(value).__module__, type(value).__qualname__, repr(value)))
    else:
        if isinstance(classes, (str, bytes)):
            raise ValueError("classes must be a sequence of distinct class labels.")
        class_values = _label_values(classes, "classes")
    if len(class_values) < 2 or len(set(class_values)) != len(class_values):
        raise ValueError("classes must contain at least two distinct labels.")
    class_index = {label: index for index, label in enumerate(class_values)}
    if set(truth) != set(class_values):
        raise ValueError("Each fixed class must have truth support, and truth must contain no unknown class.")
    model_values = []
    for column in model_columns:
        values = _label_values(predictions[column], f"Prediction column {column!r}")
        if not set(values).issubset(class_index):
            raise ValueError(f"Prediction column {column!r} contains an unknown class label.")
        model_values.append(values)

    group_values = sorted(predictions["scene_group"].unique())
    n_groups, n_classes, n_models = len(group_values), len(class_values), len(model_columns)
    if n_groups < 2:
        raise ValueError("At least two scene groups are required for group-bootstrap uncertainty.")
    group_index = {name: index for index, name in enumerate(group_values)}
    group_codes = predictions["scene_group"].map(group_index).to_numpy(dtype=np.intp)
    truth_codes = np.fromiter((class_index[label] for label in truth), dtype=np.intp)
    group_confusions = np.zeros((n_groups, n_models, n_classes, n_classes), dtype=np.float64)
    for model, values in enumerate(model_values):
        predicted_codes = np.fromiter((class_index[label] for label in values), dtype=np.intp)
        np.add.at(group_confusions[:, model], (group_codes, truth_codes, predicted_codes), 1)
    observed_scores = _macro_f1(group_confusions.sum(axis=0))
    group_features = group_confusions.reshape(n_groups, -1)
    model_index = {name: index for index, name in enumerate(model_columns)}
    candidate_indices = np.array([model_index[pair[0]] for pair in comparisons.values()])
    reference_indices = np.array([model_index[pair[1]] for pair in comparisons.values()])
    differences = np.empty((n_bootstrap, len(comparisons)), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    probabilities = np.full(n_groups, 1.0 / n_groups)
    # Bound the draw matrix to roughly 8 MB as the dataset grows.
    batch_size = min(128, max(1, 1_000_000 // n_groups))
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        multiplicities = rng.multinomial(n_groups, probabilities, size=stop - start)
        confusions = (multiplicities @ group_features).reshape(
            stop - start, n_models, n_classes, n_classes)
        scores = _macro_f1(confusions)
        differences[start:stop] = scores[:, candidate_indices] - scores[:, reference_indices]
    alpha = (1 - confidence) / 2
    intervals = np.quantile(differences, (alpha, 1 - alpha), axis=0)
    group_sizes = np.bincount(group_codes, minlength=n_groups)
    records = []
    for index, (name, (candidate, reference)) in enumerate(comparisons.items()):
        candidate_score = float(observed_scores[model_index[candidate]])
        reference_score = float(observed_scores[model_index[reference]])
        records.append({
            "comparison": name, "candidate": candidate, "reference": reference,
            "candidate_f1_macro": candidate_score, "reference_f1_macro": reference_score,
            "observed_delta": candidate_score - reference_score,
            "ci_lower": float(intervals[0, index]), "ci_upper": float(intervals[1, index]),
            "bootstrap_sd": float(differences[:, index].std(ddof=1)),
            "confidence": float(confidence), "n_bootstrap": int(n_bootstrap), "seed": int(seed),
            "n_images": len(predictions), "n_groups": n_groups, "n_classes": n_classes,
            "multi_image_groups": int((group_sizes > 1).sum()),
            "max_group_size": int(group_sizes.max()),
        })
    result = pd.DataFrame(records)
    result.attrs["interpretation"] = (
        "Paired scene-group percentile bootstrap conditional on fixed fitted models and this evaluation set; "
        "marginal descriptive intervals, without training/split-selection uncertainty or significance guarantees.")
    result.attrs["class_labels"] = class_values
    return result


def export_validation_audit(project_root: Path, tables: Mapping[str, pd.DataFrame], *,
                            seed: int = 42, n_bootstrap: int = 2000) -> dict:
    """Append the five supplemental validation tables to an existing run manifest.

    Call after the image chapter's original evidence export. This function never
    writes any core result CSV or changes the selected configuration. Existing
    manifest fields and notes are preserved, with one ``uncertainty_audit`` note
    added and checksums merged for these supplemental tables and their two
    helpers. The note retains the exact pre-audit manifest checksum on repeated
    exports; that checksum describes the core manifest preceding the first audit.

    Every table and destination is validated before writing. Plain, fixed CSV
    filenames, portable source identifiers, and resolved path bounds prevent a
    caller from using this export to write arbitrary paths or publish absolute
    source paths. Each file is replaced atomically after its full content exists.
    """
    project_root = Path(project_root).resolve()
    destination = project_root / "results" / "image_preprocessing"
    resolved_destination = destination.resolve()
    if not resolved_destination.is_relative_to(project_root):
        raise ValueError("Image audit output directory must remain inside the project.")
    if not isinstance(tables, Mapping) or set(tables) != VALIDATION_AUDIT_FILENAMES:
        raise ValueError("Export requires exactly the five declared validation audit CSV filenames.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral)
            or n_bootstrap < 2):
        raise ValueError("n_bootstrap must be an integer of at least two.")

    def bounded(path: Path) -> Path:
        if not path.resolve().is_relative_to(resolved_destination):
            raise ValueError("Image audit output file must remain inside its evidence directory.")
        return path

    manifest_path = bounded(destination / "run_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError("Export the original image preprocessing evidence before its validation audit.")
    original_manifest = manifest_path.read_bytes()
    source = json.loads(original_manifest)
    if (not isinstance(source, dict) or "selected_config" not in source
            or not all(isinstance(source.get(key), dict)
                       for key in ("notes", "result_sha256", "helper_sha256"))):
        raise ValueError("The existing image preprocessing manifest has an invalid schema.")

    encoded_tables = {}
    for name in sorted(tables):
        if Path(name).name != name or not name.endswith(".csv"):
            raise ValueError("Audit result names must be plain CSV filenames.")
        table = tables[name]
        if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
            raise ValueError(f"Audit result {name} must be a DataFrame with unique columns.")
        if "path" in table.columns:
            raise ValueError(f"Do not export absolute source paths in {name}.")
        if "relative_path" in table.columns:
            for value in table["relative_path"]:
                if (not isinstance(value, str) or not value.strip()
                        or PureWindowsPath(value).drive
                        or PureWindowsPath(value).is_absolute()
                        or PurePosixPath(value).is_absolute()
                        or ".." in PureWindowsPath(value).parts
                        or ".." in PurePosixPath(value).parts):
                    raise ValueError(f"Source identifiers in {name} must be portable relative paths.")
        bounded(destination / name)
        bounded(destination / (name + ".audit.pending"))
        encoded_tables[name] = table.to_csv(index=False, lineterminator="\n").encode("utf-8")

    helper_hashes = {}
    for name in ("image_uncertainty.py", "image_validation_audit.py"):
        helper = project_root / "src" / name
        if not helper.resolve().is_relative_to(project_root):
            raise ValueError("Validation audit helpers must remain inside the project.")
        if not helper.is_file():
            raise FileNotFoundError(f"Validation audit helper is missing: {name}")
        helper_hashes[name] = hashlib.sha256(helper.read_bytes()).hexdigest()
    updated = copy.deepcopy(source)
    previous_note = source["notes"].get("uncertainty_audit", {})
    if not isinstance(previous_note, dict):
        raise ValueError("The existing uncertainty audit note must be a mapping.")
    updated["notes"]["uncertainty_audit"] = {
        "source_manifest_sha256_before_audit": previous_note.get(
            "source_manifest_sha256_before_audit", hashlib.sha256(original_manifest).hexdigest()),
        "seed": int(seed), "n_bootstrap": int(n_bootstrap),
        "first_fold_model_policy": (
            "Fresh refits, as on the other four folds. The report compares their scores with "
            "the retained core tables and discloses any discrepancy; bootstrap intervals use "
            "the actual paired predictions of these audit models, not reconstructed older-model predictions."),
        "training_validation": (
            f"All five StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={int(seed)}) folds "
            "of retained training originals; fixed baseline RGB/Min-Max[0,1], LAB/Min-Max[0,1], "
            "and RGB/Min-Max[0,1] with augmentation; common train-only unwhitened PCA50 "
            "and fixed Logistic Regression."),
        "paired_bootstrap": (
            "Original first validation fold only; paired resampling of whole scene groups, "
            "shared draws across the fixed candidates; fixed-class macro-F1 candidate-minus-baseline "
            "differences, two-sided 95% percentile intervals, conditional on the fitted models."),
        "interpretation": (
            "Post-hoc descriptive audit. Five-fold variability covers these overlapping-training "
            "fits and evaluation partitions; folds are not independent replications. Bootstrap "
            "intervals are marginal, without selection/multiplicity adjustment or calibrated "
            "significance guarantees, and omit fitting uncertainty. This audit does not select "
            "a new configuration or use the official test for selection."),
        "result_files": sorted(encoded_tables),
    }
    updated["helper_sha256"].update(helper_hashes)
    updated["result_sha256"].update({
        name: hashlib.sha256(payload).hexdigest() for name, payload in encoded_tables.items()})
    manifest_payload = (json.dumps(updated, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    pending_manifest = bounded(destination / "run_manifest.json.audit.pending")
    # Core CSVs are never opened for writing; only the allowlisted additions and
    # the merged manifest are replaced.
    for name, payload in encoded_tables.items():
        pending = destination / (name + ".audit.pending")
        pending.write_bytes(payload)
        pending.replace(destination / name)
    pending_manifest.write_bytes(manifest_payload)
    pending_manifest.replace(manifest_path)
    return updated
