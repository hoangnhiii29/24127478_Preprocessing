"""Checks for EDA provenance, conservative grouping and train-only model fitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_preprocessing_workflow import (ImageExperimentRunner, assign_validation_split,
                                           conservative_scene_groups, prepare_image_records)
from image_transforms import ImageConfig, load_image_array


class SceneGroupTests(unittest.TestCase):
    def test_transitive_candidates_include_unlabeled_bridges_without_merging_singletons(self):
        frame = pd.DataFrame({"relative_path": ["train/a", "train/b", "pred/c", "train/d", "train/e"],
                              "duplicate_group": ["", "", "", "", ""]})
        pairs = pd.DataFrame({"left_path": ["train/a", "pred/c"],
                              "right_path": ["pred/c", "train/b"]})
        groups = conservative_scene_groups(frame, pairs)
        self.assertEqual(groups.iloc[0], groups.iloc[1])
        self.assertEqual(groups.iloc[0], groups.iloc[2])
        self.assertNotEqual(groups.iloc[3], groups.iloc[4])
        with self.assertRaisesRegex(ValueError, "unknown"):
            conservative_scene_groups(frame, pd.DataFrame({"left_path": ["missing"], "right_path": ["train/a"]}))

    def test_validation_preserves_group_members_and_is_reproducible(self):
        frame = pd.DataFrame([{"relative_path": f"train/{label}/{i}", "class_label": label,
                               "scene_group": f"{label}-{i // 2}"}
                              for label in ("a", "b") for i in range(30)])
        fit, validation, audit = assign_validation_split(frame, seed=7)
        repeated = assign_validation_split(frame.sample(frac=1, random_state=9), seed=7)
        self.assertFalse(set(fit.scene_group) & set(validation.scene_group))
        self.assertEqual(set(fit.relative_path), set(repeated[0].relative_path))
        self.assertEqual(len(audit), len(frame))
        self.assertEqual(set(validation.class_label), {"a", "b"})


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.rng = np.random.default_rng(13)

    def tearDown(self):
        self.temporary.cleanup()

    def make_records(self, split, per_class):
        rows = []
        for label_index, label in enumerate(("a", "b")):
            for index in range(per_class):
                path = self.root / split / label / f"{index}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = self.rng.integers(0, 25, (8, 8, 3), dtype=np.uint8)
                pixels[:, :, label_index] += 170
                Image.fromarray(pixels).save(path)
                relative = f"{split}/{label}/{index}.png"
                rows.append({"relative_path": relative, "path": path, "class_label": label,
                             "scene_group": relative})
        return pd.DataFrame(rows)

    def test_heldout_pixels_do_not_fit_normalization_or_pca_and_pipeline_roundtrips(self):
        train = self.make_records("train", 12)
        validation = self.make_records("validation", 3)
        config = ImageConfig(size=8, normalization="channel_z")
        runner = ImageExperimentRunner(self.root, train, validation, pca_components=4)
        result = runner.evaluate(config, "baseline")
        model = runner.models["baseline"]
        train_pixels = load_image_array(train, 8, "RGB")
        np.testing.assert_allclose(model.normalizer.channel_mean_, train_pixels.mean(axis=(0, 1, 2), dtype=np.float64), atol=1e-6)
        normalized = model.normalizer.transform(train_pixels).reshape(len(train), -1)
        np.testing.assert_allclose(model.pca.mean_, normalized.mean(axis=0), atol=1e-6)
        self.assertTrue(result["converged"])
        self.assertGreater(result["f1_macro"], 0.9)
        final = runner.final_evaluation(config, train, validation)
        self.assertEqual(len(final["predictions"]), len(validation))
        self.assertEqual(final["confusion_matrix"].columns[0], "actual")
        self.assertEqual(final["confusion_matrix"].iloc[:, 1:].to_numpy().sum(), len(validation))
        with (self.root / "data/processed/intel_image_pipeline.pkl").open("rb") as stream:
            restored = pickle.load(stream)
        np.testing.assert_array_equal(restored.predict(validation), final["predictions"]["prediction"])
        for row in validation.itertuples():
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(row.path)
        np.testing.assert_allclose(model.normalizer.channel_mean_, train_pixels.mean(axis=(0, 1, 2), dtype=np.float64), atol=1e-6)
        np.testing.assert_allclose(model.pca.mean_, normalized.mean(axis=0), atol=1e-6)

    def test_split_overlap_is_rejected(self):
        records = self.make_records("train", 3)
        with self.assertRaisesRegex(ValueError, "overlap"):
            ImageExperimentRunner(self.root, records, records)

    def test_scene_overlap_is_rejected_for_distinct_image_paths(self):
        fit = self.make_records("train", 3)
        validation = self.make_records("validation", 2)
        validation.loc[0, "scene_group"] = fit.loc[0, "scene_group"]
        with self.assertRaisesRegex(ValueError, "scene groups overlap"):
            ImageExperimentRunner(self.root, fit, validation)

    def test_identical_configuration_reuses_model_and_scores_with_explicit_timing(self):
        fit = self.make_records("train", 6)
        validation = self.make_records("validation", 2)
        runner = ImageExperimentRunner(self.root, fit, validation, pca_components=3)
        config = ImageConfig(size=8)
        original = runner.evaluate(config, "baseline", "baseline")
        with patch.object(runner, "_fit", side_effect=AssertionError("A reused config must not refit")):
            with patch.object(runner.models["baseline"], "predict",
                              side_effect=AssertionError("A reused config must not predict again")):
                reused = runner.evaluate(config, "ablation_baseline", "ablation")
        self.assertIs(runner.models["baseline"], runner.models["ablation_baseline"])
        self.assertEqual(reused["f1_macro"], original["f1_macro"])
        self.assertEqual(reused["reused_from"], "baseline")
        self.assertEqual(reused["fit_seconds"], 0)
        self.assertEqual(reused["predict_seconds"], 0)
        self.assertEqual(reused["original_fit_seconds"], original["fit_seconds"])
        self.assertEqual(len(runner.per_class), 4)

    def test_eda_checksum_mismatch_fails_before_loading_images(self):
        evidence = self.root / "results/image_eda"
        evidence.mkdir(parents=True)
        integrity = self.root / "integrity.json"
        integrity.write_text("{}", encoding="utf-8")
        for filename in ("duplicate_manifest.csv", "duplicate_candidates.csv", "near_duplicate_visual_review.csv"):
            (evidence / filename).write_text("bad", encoding="utf-8")
        manifest = {"dataset_integrity_manifest_sha256": hashlib.sha256(integrity.read_bytes()).hexdigest(),
                    "result_sha256": {}}
        (evidence / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare_image_records(self.root, {"manifest_path": integrity})

    def test_eda_handoff_keeps_uncertain_candidates_and_flags_test_overlap(self):
        train = self.make_records("train", 1)
        test = self.make_records("test", 1)
        pred_root = self.root / "pred"
        pred_root.mkdir()
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(pred_root / "unlabeled.png")
        records = pd.concat([train.assign(split="train"), test.assign(split="test"),
                             pd.DataFrame([{"relative_path": "pred/unlabeled.png", "split": "pred",
                                            "class_label": ""}])], ignore_index=True)
        records["duplicate_group"] = ""
        records["training_keep"] = records["split"].eq("train")
        records["analysis_keep"] = True
        records["review_required"] = False
        records["label_conflict"] = False
        records["status"] = "ok"
        records = records.drop(columns=["path", "scene_group"])
        evidence = self.root / "results/image_eda"
        evidence.mkdir(parents=True)
        records.to_csv(evidence / "duplicate_manifest.csv", index=False)
        pair = pd.DataFrame([{"left_path": "train/a/0.png", "right_path": "test/a/0.png",
                              "decision": "uncertain"}])
        pair.to_csv(evidence / "duplicate_candidates.csv", index=False)
        pair.to_csv(evidence / "near_duplicate_visual_review.csv", index=False)
        integrity = self.root / "integrity.json"
        integrity.write_text("{}", encoding="utf-8")
        filenames = ("duplicate_manifest.csv", "duplicate_candidates.csv", "near_duplicate_visual_review.csv")
        manifest = {"dataset_integrity_manifest_sha256": hashlib.sha256(integrity.read_bytes()).hexdigest(),
                    "image_count": len(records),
                    "result_sha256": {name: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
                                      for name in filenames}}
        (evidence / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        result = prepare_image_records(self.root, {"manifest_path": integrity,
                                      "split_dirs": {key: self.root / key for key in ("train", "test", "pred")}})
        self.assertEqual(len(result["train_records"]), 2)
        self.assertEqual(len(result["test_records"]), 2)
        self.assertEqual(len(result["all_records"]), 5)
        self.assertEqual(result["train_records"]["candidate_test_overlap"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
