"""Regression checks for real contrasts and paired scene-fold evaluation."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_ablation import ablation_design, combined_contrasts, contrast_summary, run_ablation_study
from image_transforms import ImageConfig
from image_validation_audit import run_validation_audit


class _Model:
    def __init__(self, config):
        self.config = config

    def predict(self, records):
        return np.full(len(records), "a" if self.config.normalization == "raw" else "b")


class _Runner:
    instances = []

    def __init__(self, project_root, fit_records, validation_records, seed=42):
        self.fit_records, self.validation_records = fit_records, validation_records
        self.models, self.metrics = {}, []
        self.instances.append(self)

    def evaluate(self, config, name, stage):
        self.models[name] = _Model(config)
        score = f1_score(self.validation_records.class_label,
                         self.models[name].predict(self.validation_records), average="macro")
        self.metrics.append({"name": name, "stage": stage, **asdict(config), "f1_macro": score,
                             "n_train_original": len(self.fit_records),
                             "n_validation": len(self.validation_records)})


class ImageAblationTests(unittest.TestCase):
    def test_absent_steps_have_missing_scores_and_deltas_without_candidate_measurements(self):
        reference = ImageConfig(color_space="LAB", normalization="raw", augment=True)
        contrasts = combined_contrasts(reference)
        metrics = pd.DataFrame([
            {"name": name, **asdict(config), "f1_macro": score}
            for name, config, score in [("combined", reference, .55),
                                        ("without_color", contrasts["without_color"][0], .56),
                                        ("without_augmentation", contrasts["without_augmentation"][0], .54)]])
        table = contrast_summary(metrics, "combined", reference, contrasts).set_index("name")
        for name in ("size_reference_32", "without_normalization"):
            self.assertEqual(table.loc[name, "comparison_status"], "not_applicable")
            self.assertTrue(pd.isna(table.loc[name, "f1_macro"]))
            self.assertTrue(pd.isna(table.loc[name, "delta_from_reference"]))
        self.assertAlmostEqual(table.loc["without_color", "delta_from_reference"], .01)
        self.assertAlmostEqual(table.loc["without_augmentation", "delta_from_reference"], -.01)

    def test_multiple_changes_and_resize_removal_labels_are_rejected(self):
        reference = ImageConfig()
        metrics = pd.DataFrame([{"name": "reference", **asdict(reference), "f1_macro": .5}])
        for config, kind, factor in [(replace(reference, size=64, color_space="LAB"), "resize_sensitivity", "size"),
                                     (replace(reference, size=64), "component_removal", "size")]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                contrast_summary(metrics, "reference", reference, {"candidate": (config, kind, factor)})

    def test_mislabeled_measurement_is_rejected(self):
        reference, contrasts = ablation_design()
        name = "without_normalization"
        metrics = pd.DataFrame([{"name": label, **asdict(reference), "f1_macro": .5}
                                for label in ("full_reference", name)])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            contrast_summary(metrics, "full_reference", reference, {name: contrasts[name]})

    def test_five_fold_study_covers_sources_once_and_keeps_all_contrasts_paired(self):
        records = pd.DataFrame([
            {"relative_path": f"train/{label}/{index}.png", "path": Path("unused") / f"{label}{index}.png",
             "class_label": label, "scene_group": f"{label}-{index // 2}", "split": "train", "training_keep": True}
            for label in ("a", "b") for index in range(30)])
        _Runner.instances = []
        with patch("image_validation_audit.ImageExperimentRunner", _Runner), redirect_stdout(io.StringIO()):
            result = run_ablation_study(Path.cwd(), records, n_bootstrap=30)
        predictions = result["ablation_predictions.csv"]
        self.assertEqual(set(predictions.relative_path), set(records.relative_path))
        self.assertTrue(predictions.relative_path.is_unique)
        self.assertTrue(predictions.groupby("scene_group").fold.nunique().eq(1).all())
        self.assertEqual(len(result["ablation_folds.csv"]), 30)
        self.assertEqual(len(result["ablation_paired.csv"]), 25)
        self.assertEqual(len(result["ablation_summary.csv"]), 6)
        self.assertEqual(len(_Runner.instances), 5)
        for runner in _Runner.instances:
            self.assertFalse(set(runner.fit_records.scene_group) & set(runner.validation_records.scene_group))
            self.assertEqual(len(runner.models), 6)
        bootstrap = result["ablation_bootstrap.csv"]
        self.assertTrue(bootstrap.n_images.eq(predictions.fold.eq(1).sum()).all())
        summary = result["ablation_summary.csv"]
        self.assertEqual(summary.comparison_type.value_counts().to_dict(),
                         {"component_removal": 3, "resize_sensitivity": 2, "reference": 1})
        self.assertTrue(summary.loc[summary.name.ne("full_reference"), "comparison_status"].eq("measured").all())
        paired = result["ablation_paired.csv"]
        self.assertTrue(paired.reference.eq("full_reference").all())
        np.testing.assert_allclose(paired.delta_f1_macro, paired.candidate_f1_macro - paired.reference_f1_macro)

    def test_identical_custom_audit_pair_is_rejected_before_fitting(self):
        records = pd.DataFrame([
            {"relative_path": f"train/{label}/{index}", "path": Path("unused"), "class_label": label,
             "scene_group": f"{label}-{index}", "split": "train"}
            for label in ("a", "b") for index in range(6)])
        with patch("image_validation_audit.ImageExperimentRunner") as runner:
            with self.assertRaisesRegex(ValueError, "different effective configurations"):
                run_validation_audit(Path.cwd(), records, configurations={"one": ImageConfig(), "two": ImageConfig()},
                                     comparisons={"duplicate": ("one", "two")})
            runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
