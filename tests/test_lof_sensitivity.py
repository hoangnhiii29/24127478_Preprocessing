"""Focused regression checks for duplicated-vector LOF and its removal gate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing_diagnostics import lof_duplicate_sensitivity, outlier_experiment
from preprocessing_workflow import evaluate_outlier_removal


class LOFSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A frequent identical, distant pattern exposes both degenerate density
        # and the difference between a vector-weighted and row-weighted cutoff.
        x = np.r_[np.arange(19, dtype=float), 900., np.repeat(1000., 60)]
        cls.sample = pd.DataFrame({"x": x, "y": 2 * x},
                                  index=pd.Index(np.arange(80) * 7, name="booking"))
        cls.result = outlier_experiment(cls.sample, n=80)

    def test_real_duplicate_warning_excludes_baselines_from_primary_statistics(self):
        result = self.result
        audit = result["lof_audit"].set_index("method")
        for method in ("lof_10", "lof_20", "lof_50"):
            self.assertIn("Duplicate values", audit.loc[method, "warnings"])
            self.assertFalse(audit.loc[method, "eligible_for_comparison"])
            self.assertNotIn(method, result["jaccard"].index)
            self.assertNotIn(method, set(result["ks"].method))
            self.assertIn(method, result["flags"])
        duplicate = result["lof_duplicate_audit"].iloc[0]
        self.assertEqual(duplicate.largest_group, 60)
        self.assertEqual(duplicate.extra_duplicate_rows, 59)
        self.assertEqual(duplicate.unique_vectors_after_preprocessing, 21)
        adaptive = audit.loc[audit.index.str.startswith("lof_full_")]
        self.assertTrue(adaptive.n_neighbors.ge(60).all())
        self.assertTrue(adaptive.zero_k_distance_fit_rows.eq(0).all())

    def test_unique_scores_match_independent_reference_and_threshold_original_rows(self):
        result = self.result
        values = result["representation"].to_numpy()
        unique, inverse = np.unique(values, axis=0, return_inverse=True)
        reference = LocalOutlierFactor(n_neighbors=10, contamination=.05).fit(unique)
        expected = reference.negative_outlier_factor_[inverse]
        np.testing.assert_allclose(result["lof_scores"].lof_unique_10, expected)
        threshold = np.percentile(expected, 5)
        actual = result["flags"].lof_unique_10
        np.testing.assert_array_equal(actual, expected < threshold)
        self.assertFalse(np.array_equal(actual, reference.negative_outlier_factor_[inverse]
                                        < reference.offset_))
        self.assertEqual(actual.iloc[20:].nunique(), 1)
        self.assertTrue(result["lof_scores"].index.equals(self.sample.index))
        self.assertEqual(result["lof_duplicate_membership"].group_size.iloc[-1], 60)

    def test_audit_counts_duplicates_created_by_median_imputation(self):
        sample = pd.DataFrame({"x": [0., 0., 0., 1.], "y": [0., np.nan, 0., 0.]})
        representation = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(sample))
        result = lof_duplicate_sensitivity(sample, representation)
        audit = result["duplicates"].iloc[0]
        self.assertEqual(audit.unique_vectors_before_imputation, 3)
        self.assertEqual(audit.unique_vectors_after_preprocessing, 2)
        self.assertEqual(audit.largest_group, 3)
        self.assertTrue(result["audit"].n_neighbors.lt(result["audit"].fit_rows).all())

    def test_one_distinct_vector_is_not_reported_as_reliable_lof(self):
        sample = pd.DataFrame({"x": [1., 1., 1.]})
        result = lof_duplicate_sensitivity(sample, np.zeros((3, 1)))
        self.assertFalse(result["audit"].estimable.any())
        self.assertFalse(result["audit"].eligible_for_comparison.any())
        self.assertTrue(result["audit"].outlier_pct.isna().all())

    def test_order_sensitive_neighbor_results_are_excluded(self):
        def order_dependent(values, neighbors):
            return -np.arange(1, len(values) + 1, dtype=float), "", 0

        with patch("preprocessing_diagnostics._lof_fit", side_effect=order_dependent):
            result = lof_duplicate_sensitivity(self.sample, self.result["representation"])
        self.assertFalse(result["audit"].eligible_for_comparison.any())
        self.assertTrue(result["order_stability"].changed_labels.gt(0).any())

    def test_nonfinite_scores_cannot_enter_comparisons(self):
        def nonfinite(values, neighbors):
            return np.full(len(values), np.nan), "", 0

        with patch("preprocessing_diagnostics._lof_fit", side_effect=nonfinite):
            result = lof_duplicate_sensitivity(self.sample, self.result["representation"])
        self.assertFalse(result["audit"].eligible_for_comparison.any())
        self.assertFalse(result["audit"].finite_scores.any())
        self.assertTrue(result["pairs"].jaccard.isna().all())

    def test_removal_gate_skips_warned_methods_and_preserves_validation(self):
        validation = self.sample.iloc[:4].copy()
        labels = pd.Series(np.arange(len(self.sample)) % 2, index=self.sample.index)
        calls = []

        def evaluate(config, train, target, valid, valid_target):
            self.assertIs(valid, validation)
            calls.append(train.index.copy())
            return {"f1": .5, "train_rows": len(train), "seconds": 1.}, None

        with patch("preprocessing_workflow.evaluate_configuration", side_effect=evaluate):
            table = evaluate_outlier_removal(self.result, self.sample, labels,
                                             validation, labels.iloc[:4])
        table = table.set_index("policy")
        for method in ("lof_10", "lof_20", "lof_50"):
            self.assertTrue(table.loc[method, "status"].startswith("skipped:"))
            self.assertTrue(pd.isna(table.loc[method, "f1"]))
        self.assertTrue(calls[0].equals(self.sample.index))
        for indices in calls:
            self.assertTrue(indices.isin(self.sample.index).all())
        self.assertLessEqual(len(calls), self.result["summary"].eligible_for_comparison.sum() + 1)


if __name__ == "__main__":
    unittest.main()
