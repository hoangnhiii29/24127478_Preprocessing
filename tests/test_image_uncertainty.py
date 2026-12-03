"""Paired group-bootstrap checks against expanded source-image resampling."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_uncertainty import (VALIDATION_AUDIT_FILENAMES, export_validation_audit,
                               paired_scene_bootstrap)


class PairedSceneBootstrapTests(unittest.TestCase):
    def setUp(self):
        # Unequal group sizes and a mixed-label group exercise source-preserving
        # cluster sampling rather than independent image resampling.
        self.frame = pd.DataFrame({
            "relative_path": [f"validation/{index}.jpg" for index in range(8)],
            "scene_group": ["g0", "g0", "g0", "g1", "g2", "g2", "g3", "g3"],
            "class_label": ["a", "a", "b", "b", "c", "c", "a", "c"],
            "baseline": ["a", "b", "a", "b", "a", "c", "b", "c"],
            "candidate": ["a", "a", "b", "a", "c", "c", "b", "a"],
            "other": ["b", "b", "b", "b", "c", "a", "a", "c"],
        })
        self.classes = ["a", "b", "c"]

    def test_matches_independent_expanded_group_resampling_reference(self):
        seed, repetitions = 14, 73
        comparisons = {"candidate_gain": ("candidate", "baseline"),
                       "other_gain": ("other", "baseline")}
        measured = paired_scene_bootstrap(self.frame, comparisons, classes=self.classes,
                                           n_bootstrap=repetitions, seed=seed)
        groups = sorted(self.frame.scene_group.unique())
        weights = np.random.default_rng(seed).multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=repetitions)
        deltas = {name: [] for name in comparisons}
        sample_sizes = []
        for drawn_counts in weights:
            indices = np.concatenate([
                np.tile(np.flatnonzero(self.frame.scene_group.eq(group)), count)
                for group, count in zip(groups, drawn_counts)])
            drawn = self.frame.iloc[indices]
            sample_sizes.append(len(drawn))
            for name, (candidate, reference) in comparisons.items():
                deltas[name].append(
                    f1_score(drawn.class_label, drawn[candidate], labels=self.classes,
                             average="macro", zero_division=0)
                    - f1_score(drawn.class_label, drawn[reference], labels=self.classes,
                               average="macro", zero_division=0))
        self.assertGreater(len(set(sample_sizes)), 1)
        for row in measured.itertuples():
            expected = np.asarray(deltas[row.comparison])
            low, high = np.quantile(expected, [.025, .975])
            self.assertAlmostEqual(row.ci_lower, low)
            self.assertAlmostEqual(row.ci_upper, high)
            self.assertAlmostEqual(row.bootstrap_sd, expected.std(ddof=1))
            expected_observed = (
                f1_score(self.frame.class_label, self.frame[row.candidate], labels=self.classes,
                         average="macro", zero_division=0)
                - f1_score(self.frame.class_label, self.frame[row.reference], labels=self.classes,
                           average="macro", zero_division=0))
            self.assertAlmostEqual(row.observed_delta, expected_observed)
            self.assertEqual((row.n_images, row.n_groups, row.n_classes), (8, 4, 3))
            self.assertEqual((row.multi_image_groups, row.max_group_size), (3, 3))

    def test_identical_predictions_have_exactly_zero_paired_uncertainty(self):
        frame = self.frame.assign(same=self.frame.baseline)
        result = paired_scene_bootstrap(frame, {"identical": ("same", "baseline")},
                                        classes=self.classes, n_bootstrap=60).iloc[0]
        for name in ("observed_delta", "ci_lower", "ci_upper", "bootstrap_sd"):
            self.assertEqual(result[name], 0)

    def test_reproducible_under_row_reordering_without_mutating_input(self):
        before = self.frame.copy(deep=True)
        options = dict(classes=self.classes, seed=91, n_bootstrap=200)
        first = paired_scene_bootstrap(self.frame, {"gain": ("candidate", "baseline")}, **options)
        repeated = paired_scene_bootstrap(self.frame.sample(frac=1, random_state=10),
                                           {"gain": ("candidate", "baseline")}, **options)
        pd.testing.assert_frame_equal(first, repeated)
        pd.testing.assert_frame_equal(self.frame, before)

    def test_reversed_comparisons_share_draws_and_negate_the_interval(self):
        result = paired_scene_bootstrap(
            self.frame, {"forward": ("candidate", "baseline"),
                         "reverse": ("baseline", "candidate")},
            classes=self.classes, n_bootstrap=200, seed=12).set_index("comparison")
        forward, reverse = result.loc["forward"], result.loc["reverse"]
        self.assertAlmostEqual(forward.observed_delta, -reverse.observed_delta)
        self.assertAlmostEqual(forward.ci_lower, -reverse.ci_upper)
        self.assertAlmostEqual(forward.ci_upper, -reverse.ci_lower)
        self.assertAlmostEqual(forward.bootstrap_sd, reverse.bootstrap_sd)

    def test_replicates_without_a_class_keep_the_fixed_macro_denominator(self):
        frame = pd.DataFrame({"relative_path": ["a.jpg", "b.jpg"],
                              "scene_group": ["one", "two"],
                              "class_label": ["a", "b"],
                              "perfect": ["a", "b"], "wrong": ["b", "a"]})
        result = paired_scene_bootstrap(frame, {"gain": ("perfect", "wrong")},
                                        classes=["a", "b"], n_bootstrap=200, seed=2).iloc[0]
        self.assertEqual(result.observed_delta, 1)
        self.assertEqual(result.ci_lower, .5)
        self.assertEqual(result.ci_upper, 1)

    def test_missing_misaligned_unknown_or_unsupported_labels_fail(self):
        cases = [
            (self.frame.drop(columns="baseline"), "Missing aligned"),
            (self.frame.assign(relative_path="duplicate.jpg"), "uniquely"),
            (self.frame.assign(scene_group="one"), "At least two scene"),
            (self.frame.assign(scene_group=""), "scene_group"),
            (self.frame.assign(candidate="new_class"), "unknown class"),
            (self.frame.assign(candidate=np.nan), "nonmissing"),
            (self.frame.assign(class_label="a"), "truth support"),
            (self.frame.assign(class_label=""), "nonmissing"),
        ]
        for frame, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                paired_scene_bootstrap(frame, {"gain": ("candidate", "baseline")},
                                       classes=self.classes, n_bootstrap=10)
        with self.assertRaisesRegex(ValueError, "distinct labels"):
            paired_scene_bootstrap(self.frame, {"gain": ("candidate", "baseline")}, classes=["a", "a"])
        with self.assertRaisesRegex(ValueError, "distinct from truth"):
            paired_scene_bootstrap(self.frame, {"bad": ("class_label", "baseline")})

    def test_invalid_sampling_and_comparison_options_fail(self):
        for options in ({"n_bootstrap": 1}, {"n_bootstrap": 2.5}, {"n_bootstrap": True},
                        {"seed": -1}, {"seed": True}, {"confidence": 0},
                        {"confidence": 1}, {"confidence": np.nan}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                paired_scene_bootstrap(self.frame, {"gain": ("candidate", "baseline")}, **options)
        for comparisons in ({}, {"bad": "candidate"}, {"bad": ("candidate",)},
                            {"": ("candidate", "baseline")}):
            with self.subTest(comparisons=comparisons), self.assertRaises(ValueError):
                paired_scene_bootstrap(self.frame, comparisons)


class ValidationAuditExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.destination = self.root / "results" / "image_preprocessing"
        self.destination.mkdir(parents=True)
        helpers = self.root / "src"
        helpers.mkdir()
        for name in ("image_uncertainty.py", "image_validation_audit.py"):
            (helpers / name).write_text(f'"""Fixture for {name}."""\n', encoding="utf-8")
        self.core_path = self.destination / "experiment_metrics.csv"
        self.core_bytes = b"name,f1_macro\r\nbaseline,0.5439366041921834\r\n"
        self.core_path.write_bytes(self.core_bytes)
        self.source = {
            "selected_config": {"size": 32, "color_space": "RGB", "normalization": "minmax01",
                                "augment": True},
            "notes": {"selection": {"experiment": "augmentation"}, "ks": "Original note"},
            "result_sha256": {self.core_path.name: hashlib.sha256(self.core_bytes).hexdigest()},
            "helper_sha256": {"image_transforms.py": "retained-original-helper-hash"},
            "seed": 42, "dataset_version": 2,
        }
        self.manifest_path = self.destination / "run_manifest.json"
        self.original_manifest = (json.dumps(self.source) + "\n").encode("utf-8")
        self.manifest_path.write_bytes(self.original_manifest)
        self.tables = {name: pd.DataFrame({"fold": [0, 1], "metric": [.5, .6]})
                       for name in VALIDATION_AUDIT_FILENAMES}

    def test_merges_evidence_without_changing_core_data_or_selection(self):
        updated = export_validation_audit(self.root, self.tables)
        self.assertEqual(self.core_path.read_bytes(), self.core_bytes)
        self.assertEqual(updated["selected_config"], self.source["selected_config"])
        for name, value in self.source["notes"].items():
            self.assertEqual(updated["notes"][name], value)
        self.assertEqual(updated["helper_sha256"]["image_transforms.py"],
                         self.source["helper_sha256"]["image_transforms.py"])
        self.assertEqual(updated["result_sha256"][self.core_path.name],
                         self.source["result_sha256"][self.core_path.name])
        self.assertEqual(json.loads(self.manifest_path.read_bytes()), updated)
        note = updated["notes"]["uncertainty_audit"]
        self.assertEqual(note["source_manifest_sha256_before_audit"],
                         hashlib.sha256(self.original_manifest).hexdigest())
        self.assertEqual(note["n_bootstrap"], 2000)
        self.assertIn("conditional on the fitted models", note["paired_bootstrap"])
        self.assertIn("Post-hoc", note["interpretation"])
        self.assertIn("not independent", note["interpretation"])
        for name in VALIDATION_AUDIT_FILENAMES:
            self.assertEqual(updated["result_sha256"][name],
                             hashlib.sha256((self.destination / name).read_bytes()).hexdigest())
        for name in ("image_uncertainty.py", "image_validation_audit.py"):
            self.assertEqual(updated["helper_sha256"][name],
                             hashlib.sha256((self.root / "src" / name).read_bytes()).hexdigest())
        self.assertFalse(list(self.destination.glob("*.pending")))

    def test_identical_reexport_preserves_original_manifest_provenance(self):
        first = export_validation_audit(self.root, self.tables)
        first_bytes = self.manifest_path.read_bytes()
        second = export_validation_audit(self.root, self.tables)
        self.assertEqual(first, second)
        self.assertEqual(self.manifest_path.read_bytes(), first_bytes)

    def test_nondefault_sampling_metadata_is_recorded_without_changing_the_core_seed(self):
        updated = export_validation_audit(self.root, self.tables, seed=19, n_bootstrap=100)
        self.assertEqual(updated["seed"], 42)
        note = updated["notes"]["uncertainty_audit"]
        self.assertEqual((note["seed"], note["n_bootstrap"]), (19, 100))
        self.assertIn("random_state=19", note["training_validation"])

    def test_disallowed_names_and_absolute_paths_fail_before_any_write(self):
        bad_name = dict(self.tables)
        del bad_name[next(iter(bad_name))]
        bad_name["../outside.csv"] = pd.DataFrame({"x": [1]})
        absolute_column = dict(self.tables)
        absolute_column["validation_stability_predictions.csv"] = pd.DataFrame({"path": ["C:/secret.jpg"]})
        absolute_relative = dict(self.tables)
        absolute_relative["validation_stability_predictions.csv"] = pd.DataFrame({"relative_path": ["C:/secret.jpg"]})
        traversal_relative = dict(self.tables)
        traversal_relative["validation_stability_predictions.csv"] = pd.DataFrame({"relative_path": ["../secret.jpg"]})
        for tables in (bad_name, absolute_column, absolute_relative, traversal_relative):
            with self.subTest(keys=list(tables)), self.assertRaises(ValueError):
                export_validation_audit(self.root, tables)
            self.assertEqual(self.manifest_path.read_bytes(), self.original_manifest)
            self.assertEqual(self.core_path.read_bytes(), self.core_bytes)
            self.assertFalse(any((self.destination / name).exists()
                                 for name in VALIDATION_AUDIT_FILENAMES))

    def test_missing_helper_fails_before_any_supplemental_write(self):
        (self.root / "src" / "image_validation_audit.py").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "helper is missing"):
            export_validation_audit(self.root, self.tables)
        self.assertEqual(self.manifest_path.read_bytes(), self.original_manifest)
        self.assertFalse(any((self.destination / name).exists()
                             for name in VALIDATION_AUDIT_FILENAMES))


if __name__ == "__main__":
    unittest.main()
