"""Audited image handoff, group-aware validation, and controlled experiments.

The canonical image cache contains only deterministic derived arrays. Fitted
normalizers, PCA bases and classifiers never use validation/test observations.
A fixed, unwhitened PCA adapter bounds classifier cost across all comparisons.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from image_inspection import build_file_inventory
from image_transforms import ImageConfig, PixelNormalizer, load_image_array


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _boolean_column(frame: pd.DataFrame, name: str) -> pd.Series:
    mapping = {True: True, False: False, "True": True, "False": False}
    values = frame[name].map(mapping)
    if values.isna().any():
        raise ValueError(f"Invalid boolean values in EDA column {name}.")
    return values.astype(bool)


def conservative_scene_groups(manifest: pd.DataFrame, candidates: pd.DataFrame) -> pd.Series:
    """Union all pHash candidate links for splitting, without excluding images.

    Even a pair reviewed as distinct can depict adjacent frames from one scene.
    These groups are conservative validation safeguards, not duplicate findings.
    Unique images always receive distinct nonempty group IDs.
    """
    paths = manifest["relative_path"].astype(str).tolist()
    parent = {path: path for path in paths}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        if left not in parent or right not in parent:
            raise ValueError("A duplicate candidate refers to an unknown EDA image.")
        first, second = find(left), find(right)
        if first != second:
            parent[max(first, second)] = min(first, second)

    for _, members in manifest.loc[manifest["duplicate_group"].fillna("").ne("")].groupby(
            "duplicate_group", sort=True):
        first, *others = members["relative_path"].tolist()
        for other in others:
            union(first, other)
    for row in candidates.itertuples(index=False):
        union(row.left_path, row.right_path)
    return pd.Series([find(path) for path in paths], index=manifest.index, name="scene_group")


def prepare_image_records(project_root: Path, dataset_location: dict) -> dict:
    """Verify retained EDA evidence and resolve its paths against the dataset.

    Missing/stale artifacts fail explicitly; this function does not run EDA or
    silently change its keep/exclude decisions. Test observations stay intact.
    """
    project_root = Path(project_root)
    evidence = project_root / "results" / "image_eda"
    filenames = ("duplicate_manifest.csv", "duplicate_candidates.csv",
                 "near_duplicate_visual_review.csv")
    required = [evidence / "run_manifest.json", *(evidence / name for name in filenames)]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Run book/03_EDA_image.ipynb first: required image EDA evidence is missing.")
    source = json.loads(required[0].read_text(encoding="utf-8"))
    if source["dataset_integrity_manifest_sha256"] != _sha256(Path(dataset_location["manifest_path"])):
        raise ValueError("EDA evidence describes a different dataset integrity manifest. Rerun image EDA.")
    for filename in filenames:
        if source.get("result_sha256", {}).get(filename) != _sha256(evidence / filename):
            raise ValueError(f"EDA evidence checksum mismatch: {filename}. Rerun image EDA.")
    manifest = pd.read_csv(evidence / filenames[0], keep_default_na=False)
    candidates = pd.read_csv(evidence / filenames[1], keep_default_na=False)
    review = pd.read_csv(evidence / filenames[2], keep_default_na=False)
    required_columns = {"relative_path", "split", "class_label", "duplicate_group", "training_keep",
                        "analysis_keep", "review_required", "label_conflict", "status"}
    if not required_columns.issubset(manifest.columns) or not manifest["relative_path"].is_unique:
        raise ValueError("Invalid image EDA manifest schema or nonunique paths.")
    if len(manifest) != source["image_count"]:
        raise ValueError("EDA manifest observation count is inconsistent.")
    for name in ("training_keep", "analysis_keep", "review_required", "label_conflict"):
        manifest[name] = _boolean_column(manifest, name)
    if (manifest["training_keep"] & ~manifest["split"].eq("train")).any():
        raise ValueError("EDA training_keep includes a nontraining observation.")
    if (manifest["training_keep"] & (manifest["label_conflict"] | manifest["status"].ne("ok"))).any():
        raise ValueError("EDA retained training observations contain invalid labels or decoding errors.")
    if not manifest.loc[manifest["split"].eq("test"), "analysis_keep"].all():
        raise ValueError("The official test set must be preserved by EDA.")

    inventory = build_file_inventory(dataset_location["split_dirs"])
    joined = manifest.merge(inventory[["relative_path", "path", "class_label"]],
                            on="relative_path", how="left", validate="one_to_one", suffixes=("", "_disk"))
    if joined["path"].isna().any():
        raise ValueError("EDA paths are missing from the verified dataset.")
    labeled = joined["split"].isin(["train", "test"])
    if not joined.loc[labeled, "class_label"].eq(joined.loc[labeled, "class_label_disk"]).all():
        raise ValueError("EDA labels disagree with dataset class directories.")
    joined = joined.drop(columns="class_label_disk")
    joined["scene_group"] = conservative_scene_groups(joined, candidates)
    test_scene_groups = set(joined.loc[joined["split"].eq("test"), "scene_group"])
    joined["candidate_test_overlap"] = joined["scene_group"].isin(test_scene_groups)
    test_duplicate_groups = set(joined.loc[joined["split"].eq("test"), "duplicate_group"]) - {""}
    train = joined.loc[joined["training_keep"]].copy().reset_index(drop=True)
    test = joined.loc[joined["split"].eq("test")].copy().reset_index(drop=True)
    if set(train["duplicate_group"]) & test_duplicate_groups:
        raise ValueError("Confirmed duplicate groups overlap retained training and test data.")
    if set(train["class_label"]) != set(test["class_label"]):
        raise ValueError("Retained training and test class sets differ.")
    audits = []
    for split, group in joined.groupby("split", sort=True):
        kept = group["training_keep"] if split == "train" else group["analysis_keep"]
        audits.append({"split": split, "source_images": len(group), "retained_images": int(kept.sum()),
                       "excluded_images": int((~kept).sum()),
                       "review_flagged_images": int(group["review_required"].sum()),
                       "retained_candidate_test_overlap": int((kept & group["candidate_test_overlap"]).sum())})
    review_audit = review.groupby("decision", sort=True).size().rename("pairs").reset_index()
    return {"train_records": train, "test_records": test, "all_records": joined,
            "split_audit": pd.DataFrame(audits),
            "review_audit": review_audit, "source_manifest": source}


def assign_validation_split(records: pd.DataFrame, seed: int = 42):
    """Take one fixed five-way stratified group fold as approximately 20% validation."""
    if not records["relative_path"].is_unique:
        raise ValueError("Input training paths must be unique.")
    ordered = records.sort_values("relative_path").reset_index(drop=True).copy()
    if "scene_group" not in ordered:
        ordered["scene_group"] = ordered["relative_path"]
    empty = ordered["scene_group"].isna() | ordered["scene_group"].eq("")
    ordered.loc[empty, "scene_group"] = ordered.loc[empty, "relative_path"]
    if ordered["class_label"].value_counts().min() < 5:
        raise ValueError("At least five observations per class are required for the declared split.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_index, validation_index = next(splitter.split(ordered, ordered["class_label"], ordered["scene_group"]))
    fit = ordered.iloc[fit_index].copy().reset_index(drop=True)
    validation = ordered.iloc[validation_index].copy().reset_index(drop=True)
    if set(fit["scene_group"]) & set(validation["scene_group"]):
        raise ValueError("Scene groups cross the train/validation boundary.")
    if set(fit["class_label"]) != set(validation["class_label"]):
        raise ValueError("The group-aware split did not retain every class on both sides.")
    audit = pd.concat([fit.assign(evaluation_split="fit"),
                       validation.assign(evaluation_split="validation")], ignore_index=True)
    columns = ["relative_path", "class_label", "scene_group", "evaluation_split"]
    columns += [name for name in ("review_required", "candidate_test_overlap") if name in audit]
    return fit, validation, audit[columns]


def _classification_tables(labels, predictions, classes, name: str):
    report = classification_report(labels, predictions, labels=classes, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([{"name": name, "class_label": label, **report[label]} for label in classes])
    confusion = pd.DataFrame(confusion_matrix(labels, predictions, labels=classes),
                             index=pd.Index(classes, name="actual"), columns=classes)
    return per_class, confusion


@dataclass
class ImageClassifier:
    """A portable fitted pipeline; image transforms are applied during prediction."""

    config: ImageConfig
    normalizer: PixelNormalizer
    pca: PCA
    classifier: LogisticRegression
    seed: int

    def transform(self, images: np.ndarray) -> np.ndarray:
        normalized = self.normalizer.transform(images)
        return self.pca.transform(normalized.reshape(len(images), -1))

    def predict(self, records: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
        predictions = []
        for start in range(0, len(records), batch_size):
            images = load_image_array(records.iloc[start:start + batch_size], self.config.size,
                                      self.config.color_space)
            predictions.append(self.classifier.predict(self.transform(images)))
        return np.concatenate(predictions) if predictions else np.array([], dtype=str)


class ImageExperimentRunner:
    """Compare one factor at a time on fixed observations and a common classifier.

    Canonical arrays are cached on disk in batches. Models retain fitted objects,
    not pixel arrays. PCA is unwhitened and fitted after the tested normalization;
    no common scaler erases the normalization comparisons.
    """

    def __init__(self, project_root: Path, fit_records: pd.DataFrame,
                 validation_records: pd.DataFrame, seed: int = 42, pca_components: int = 50):
        self.project_root = Path(project_root).resolve()
        self.fit_records = fit_records.reset_index(drop=True).copy()
        self.validation_records = validation_records.reset_index(drop=True).copy()
        if set(fit_records["relative_path"]) & set(validation_records["relative_path"]):
            raise ValueError("Training and validation paths overlap.")
        if "scene_group" in fit_records and "scene_group" in validation_records:
            fit_groups = set(fit_records["scene_group"].dropna()) - {""}
            validation_groups = set(validation_records["scene_group"].dropna()) - {""}
            if fit_groups & validation_groups:
                raise ValueError("Training and validation scene groups overlap.")
        self.seed = seed
        self.pca_components = pca_components
        self.metrics = []
        self.per_class = []
        self.models = {}
        self._config_results = {}
        self.cache_root = self.project_root / ".cache" / "image_preprocessing"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        if not self.cache_root.resolve().is_relative_to(self.project_root):
            raise ValueError("Derived image cache must remain inside the project.")

    def _cached_images(self, records: pd.DataFrame, config: ImageConfig, augment: bool = False):
        identity = {"schema": 1, "size": config.size, "color_space": config.color_space,
                    "augment": augment, "seed": self.seed,
                    "transforms_sha256": _sha256(Path(__file__).with_name("image_transforms.py")),
                    "records": [(str(row.relative_path), str(getattr(row, "pixel_sha256", "")),
                                 Path(row.path).stat().st_size, Path(row.path).stat().st_mtime_ns)
                                for row in records.itertuples(index=False)]}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        destination = self.cache_root / f"{key}.npy"
        channels = 1 if config.color_space == "GRAY" else 3
        shape = (len(records), config.size, config.size, channels)
        if destination.is_file():
            array = np.load(destination, mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"Invalid derived image cache: {destination.name}")
            return array
        temporary = destination.with_suffix(".pending.npy")
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
        for start in range(0, len(records), 64):
            array[start:start + 64] = load_image_array(records.iloc[start:start + 64], config.size,
                                                      config.color_space, augment=augment, seed=self.seed)
        array.flush()
        del array
        temporary.replace(destination)
        return np.load(destination, mmap_mode="r", allow_pickle=False)

    def _fit(self, config: ImageConfig, records: pd.DataFrame):
        images = self._cached_images(records, config)
        normalizer = PixelNormalizer(config.normalization).fit(images)
        normalized = normalizer.transform(images).reshape(len(images), -1)
        if config.augment:
            augmented = self._cached_images(records, config, augment=True)
            augmented_features = normalizer.transform(augmented).reshape(len(augmented), -1)
            normalized = np.concatenate([normalized, augmented_features], axis=0)
            del augmented_features, augmented
        labels = records["class_label"].to_numpy(dtype=str)
        if config.augment:
            labels = np.tile(labels, 2)
        components = min(self.pca_components, normalized.shape[0] - 1, normalized.shape[1])
        if components < 1:
            raise ValueError("Insufficient training observations for PCA.")
        pca = PCA(n_components=components, svd_solver="randomized", whiten=False,
                  random_state=self.seed, iterated_power=3)
        scores = pca.fit_transform(normalized)
        del normalized, images
        # Refit from scratch at a larger iteration limit if convergence fails.
        for max_iter in (1000, 4000, 10000):
            classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=max_iter,
                                            tol=1e-4, random_state=self.seed)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                classifier.fit(scores, labels)
            convergence = any(issubclass(item.category, ConvergenceWarning) for item in captured)
            for item in captured:
                if not issubclass(item.category, ConvergenceWarning):
                    warnings.warn(item.message, item.category, stacklevel=2)
            if not convergence:
                break
        if convergence:
            raise RuntimeError("Logistic Regression failed to converge after 10,000 iterations.")
        return ImageClassifier(config, normalizer, pca, classifier, self.seed), len(labels)

    def evaluate(self, config: ImageConfig, name: str, stage: str = "comparison") -> dict:
        """Evaluate a configuration, reusing identical earlier fits and scores.

        Repeated configurations have zero incremental fit/prediction time;
        ``original_*_seconds`` and ``reused_from`` retain the source timing and
        identity so reuse cannot appear to be a faster independently fitted model.
        """
        if name in self.models:
            raise ValueError(f"Experiment name already exists: {name}")
        print(f"Starting image experiment: {name}", flush=True)
        if config in self._config_results:
            original_metric, model, original_per_class = self._config_results[config]
            metric = {**original_metric, "name": name, "stage": stage,
                      "fit_seconds": 0.0, "predict_seconds": 0.0,
                      "reused_from": original_metric["name"]}
            self.metrics.append(metric)
            self.per_class.extend({**row, "name": name} for row in original_per_class)
            self.models[name] = model
            print(f"Completed {name}: reused {metric['reused_from']}; "
                  f"validation F1-macro={metric['f1_macro']:.4f}", flush=True)
            return metric
        started = perf_counter()
        model, fit_count = self._fit(config, self.fit_records)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predictions = model.predict(self.validation_records)
        predict_seconds = perf_counter() - started
        labels = self.validation_records["class_label"].to_numpy(dtype=str)
        metric = {"name": name, "stage": stage, **asdict(config),
                  "n_train_original": len(self.fit_records), "n_train_fit": fit_count,
                  "n_validation": len(labels), "n_pixel_features": model.pca.n_features_in_,
                  "n_pca_components": model.pca.n_components_,
                  "accuracy": accuracy_score(labels, predictions),
                  "f1_macro": f1_score(labels, predictions, average="macro"),
                  "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                  "original_fit_seconds": fit_seconds, "original_predict_seconds": predict_seconds,
                  "reused_from": "",
                  "iterations": int(model.classifier.n_iter_.max()), "converged": True}
        per_class, _ = _classification_tables(labels, predictions, model.classifier.classes_, name)
        self.metrics.append(metric)
        per_class_records = per_class.to_dict("records")
        self.per_class.extend(per_class_records)
        self.models[name] = model
        self._config_results[config] = (metric.copy(), model, per_class_records)
        print(f"Completed {name}: validation F1-macro={metric['f1_macro']:.4f}; "
              f"fit={fit_seconds:.1f}s, prediction={predict_seconds:.1f}s", flush=True)
        return metric

    def final_evaluation(self, config: ImageConfig, train_records: pd.DataFrame,
                         test_records: pd.DataFrame) -> dict:
        """Refit the frozen configuration on all retained training images, test once."""
        if set(train_records["relative_path"]) & set(test_records["relative_path"]):
            raise ValueError("Final training and test paths overlap.")
        started = perf_counter()
        pipeline, fit_count = self._fit(config, train_records)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predictions = pipeline.predict(test_records)
        labels = test_records["class_label"].to_numpy(dtype=str)
        metrics = pd.DataFrame([{"name": "final_test", **asdict(config),
                                 "n_train_original": len(train_records), "n_train_fit": fit_count,
                                 "n_test": len(test_records),
                                 "accuracy": accuracy_score(labels, predictions),
                                 "f1_macro": f1_score(labels, predictions, average="macro"),
                                 "fit_seconds": fit_seconds,
                                 "predict_seconds": perf_counter() - started,
                                 "iterations": int(pipeline.classifier.n_iter_.max()),
                                 "converged": True}])
        per_class, confusion = _classification_tables(labels, predictions, pipeline.classifier.classes_, "final_test")
        prediction_table = test_records[["relative_path", "class_label"]].copy()
        prediction_table["prediction"] = predictions
        for column in ("review_required", "candidate_test_overlap", "duplicate_group"):
            if column in test_records:
                prediction_table[column] = test_records[column].to_numpy()
        output = self.project_root / "data" / "processed"
        output.mkdir(parents=True, exist_ok=True)
        if not output.resolve().is_relative_to(self.project_root):
            raise ValueError("Fitted pipeline output must remain inside the project.")
        with (output / "intel_image_pipeline.pkl").open("wb") as stream:
            pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return {"metrics": metrics, "per_class": per_class, "confusion_matrix": confusion.reset_index(),
                "predictions": prediction_table, "pipeline": pipeline}
