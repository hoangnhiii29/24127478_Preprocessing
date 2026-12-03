"""Check scene separation and provenance without reading images or fitting models."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_preprocessing_workflow import assign_validation_split
from image_transforms import ImageConfig
from image_uncertainty import paired_scene_bootstrap
from image_validation_audit import run_validation_audit


class _FixedModel:
    def __init__(self, config):
        self.config = config

    def predict(self, records):
        if self.config.augment:
            indices = records["relative_path"].str.rsplit("/", n=1).str[-1].str[:-4].astype(int)
            return np.where(indices.mod(2).eq(0), "a", "b")
        return np.full(len(records), "b" if self.config.color_space == "LAB" else "a")


class _FakeRunner:
    """Expose only the runner contract needed by the audit; touch no files."""

    def __init__(self, project_root, fit_records, validation_records, seed=42, pca_components=50):
        self.fit_records = fit_records.reset_index(drop=True).copy()
        self.validation_records = validation_records.reset_index(drop=True).copy()
        self.seed = seed
        self.pca_components = pca_components
        self.models = {}
        self.metrics = []
        self.evaluated = []

    def evaluate(self, config, name, stage="comparison"):
        self.models[name] = _FixedModel(config)
        predicted = self.models[name].predict(self.validation_records)
        score = f1_score(self.validation_records["class_label"], predicted,
                         average="macro", zero_division=0)
        metric = {"name": name, "stage": stage, "f1_macro": score,
                  "n_train_original": len(self.fit_records),
                  "n_validation": len(self.validation_records)}
        self.metrics.append(metric)
        self.evaluated.append(name)
        return metric


class ImageValidationAuditTests(unittest.TestCase):
    def setUp(self):
        self.records = pd.DataFrame([
            {"relative_path": f"train/{label}/{index:02d}.png",
             "path": Path("unused-images") / label / f"{index:02d}.png",
             "class_label": label, "scene_group": f"{label}-scene-{index // 2:02d}",
             "split": "train", "training_keep": True}
            for label in ("a", "b") for index in range(30)])

    def run_audit(self, records=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_validation_audit(Path.cwd(), self.records if records is None else records,
                                        n_bootstrap=40, **kwargs)

    def first_fold_runner(self):
        fit, validation, _ = assign_validation_split(self.records)
        return _FakeRunner(Path.cwd(), fit, validation)

    def test_oof_coverage_keeps_scenes_whole_and_bootstraps_only_original_validation(self):
        instances = []

        def make_runner(*args, **kwargs):
            runner = _FakeRunner(*args, **kwargs)
            instances.append(runner)
            return runner

        with patch("image_validation_audit.ImageExperimentRunner", side_effect=make_runner), \
                patch("image_validation_audit.paired_scene_bootstrap",
                      wraps=paired_scene_bootstrap) as bootstrap:
            result = self.run_audit(self.records.sample(frac=1, random_state=91))

        predictions = result["validation_stability_predictions.csv"]
        self.assertEqual(len(predictions), len(self.records))
        self.assertTrue(predictions["relative_path"].is_unique)
        self.assertEqual(set(predictions["relative_path"]), set(self.records["relative_path"]))
        self.assertTrue(predictions.groupby("scene_group")["fold"].nunique().eq(1).all())
        self.assertEqual(set(predictions["fold"]), {1, 2, 3, 4, 5})
        self.assertEqual(len(instances), 5)
        for runner in instances:
            self.assertFalse(set(runner.fit_records["scene_group"])
                             & set(runner.validation_records["scene_group"]))
            self.assertEqual(runner.evaluated, ["baseline", "color_LAB", "augmentation"])
        self.assertEqual(len(result["validation_stability_folds.csv"]), 15)
        self.assertEqual(len(result["validation_stability_paired.csv"]), 10)
        bootstrap.assert_called_once()
        bootstrap_input = bootstrap.call_args.args[0]
        first_paths = set(predictions.loc[predictions["fold"].eq(1), "relative_path"])
        self.assertEqual(set(bootstrap_input["relative_path"]), first_paths)
        self.assertEqual(bootstrap_input["relative_path"].nunique(), len(bootstrap_input))
        self.assertTrue(result["validation_bootstrap.csv"]["n_images"].eq(len(first_paths)).all())
        self.assertTrue(result["validation_bootstrap.csv"]["multi_image_groups"].gt(0).all())

    def test_test_unlabeled_and_excluded_sources_are_rejected_before_fitting(self):
        for column, value, message in [("split", "test", "official training"),
                                       ("split", "pred", "official training"),
                                       ("training_keep", False, "Excluded")]:
            with self.subTest(column=column, value=value):
                records = self.records.copy()
                records.loc[0, column] = value
                with patch("image_validation_audit.ImageExperimentRunner") as runner:
                    with self.assertRaisesRegex(ValueError, message):
                        self.run_audit(records)
                    runner.assert_not_called()

    def test_ambiguous_source_identity_is_rejected_before_fitting(self):
        for column, value in [("relative_path", self.records.loc[1, "relative_path"]),
                              ("scene_group", ""), ("class_label", None)]:
            with self.subTest(column=column):
                records = self.records.copy()
                records.loc[0, column] = value
                with patch("image_validation_audit.ImageExperimentRunner") as runner:
                    with self.assertRaisesRegex(ValueError, "unique|nonempty"):
                        self.run_audit(records)
                    runner.assert_not_called()

    def test_reused_first_fold_rejects_changed_membership_or_fit_settings(self):
        for mutation in ("fit_path", "physical_path", "validation_label", "seed", "pca_components"):
            with self.subTest(mutation=mutation):
                initial = self.first_fold_runner()
                if mutation == "fit_path":
                    initial.fit_records.loc[0, "relative_path"] = "train/other.png"
                elif mutation == "physical_path":
                    initial.fit_records.loc[0, "path"] = Path("different-source.png")
                elif mutation == "validation_label":
                    initial.validation_records.loc[0, "class_label"] = "other"
                elif mutation == "seed":
                    initial.seed += 1
                else:
                    initial.pca_components = 49
                with patch("image_validation_audit.ImageExperimentRunner") as runner:
                    with self.assertRaisesRegex(ValueError, "original audit split/settings"):
                        self.run_audit(initial_runner=initial)
                    runner.assert_not_called()
                self.assertEqual(initial.evaluated, [])

    def test_invalid_sampling_options_are_rejected_before_fitting(self):
        for options in ({"n_bootstrap": 1}, {"n_bootstrap": True},
                        {"seed": -1}, {"seed": True}):
            with self.subTest(options=options), \
                    patch("image_validation_audit.ImageExperimentRunner") as runner:
                with self.assertRaises(ValueError):
                    run_validation_audit(Path.cwd(), self.records, **options)
                runner.assert_not_called()

    def test_exact_first_fold_models_are_reused_without_refitting(self):
        initial = self.first_fold_runner()
        baseline = ImageConfig()
        for name, config in [("baseline", baseline),
                             ("color_LAB", replace(baseline, color_space="LAB")),
                             ("augmentation", replace(baseline, augment=True))]:
            initial.evaluate(config, name)
        before = initial.evaluated.copy()
        with patch("image_validation_audit.ImageExperimentRunner", side_effect=_FakeRunner) as constructor:
            result = self.run_audit(initial_runner=initial)
        self.assertEqual(initial.evaluated, before)
        self.assertEqual(constructor.call_count, 4)
        self.assertEqual(len(result["validation_stability_folds.csv"]), 15)

    def test_reused_model_configuration_and_saved_score_must_match(self):
        for mismatch in ("config", "score"):
            with self.subTest(mismatch=mismatch):
                initial = self.first_fold_runner()
                initial.evaluate(ImageConfig(), "baseline")
                if mismatch == "config":
                    initial.models["baseline"].config = ImageConfig(color_space="HSV")
                    message = "fixed audit configuration"
                else:
                    initial.metrics[0]["f1_macro"] += .1
                    message = "disagree"
                with self.assertRaisesRegex(ValueError, message):
                    self.run_audit(initial_runner=initial)


if __name__ == "__main__":
    unittest.main()
