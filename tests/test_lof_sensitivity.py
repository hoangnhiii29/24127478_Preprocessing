"""Focused regression checks for duplicated-vector LOF and its removal gate."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from preprocessing_diagnostics import lof_duplicate_sensitivity, outlier_experiment
from preprocessing_workflow import evaluate_outlier_removal, outlier_comparison_coverage
from run_lof_sensitivity import refresh_coverage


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
        used = result["audit"].loc[result["audit"].estimable]
        self.assertTrue(used.n_neighbors.lt(used.fit_rows).all())
        distinct = result["audit"].query("branch == 'distinct_weighted'")
        self.assertFalse(distinct.estimable.any())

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
        legacy = result["audit"].query("branch != 'distinct_weighted'")
        self.assertFalse(legacy.eligible_for_comparison.any())
        self.assertTrue(result["order_stability"].changed_labels.gt(0).any())

    def test_nonfinite_scores_cannot_enter_comparisons(self):
        def nonfinite(values, neighbors):
            return np.full(len(values), np.nan), "", 0

        with patch("preprocessing_diagnostics._lof_fit", side_effect=nonfinite):
            result = lof_duplicate_sensitivity(self.sample, self.result["representation"])
        legacy = result["audit"].query("branch != 'distinct_weighted'")
        self.assertFalse(legacy.eligible_for_comparison.any())
        self.assertFalse(legacy.finite_scores.any())
        pairs = result["pairs"].loc[~(result["pairs"]['first'].str.startswith('lof_kdistinct_')
                                    & result["pairs"]['second'].str.startswith('lof_kdistinct_'))]
        self.assertTrue(pairs.jaccard.isna().all())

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

    def test_tie_evidence_is_row_aligned_and_permutations_are_predeclared(self):
        result = self.result
        for method, group in result["lof_tie_per_row"].groupby("method"):
            self.assertEqual(group.record_id.tolist(), self.sample.index.tolist())
            orders = result["lof_order_stability"].query('method == @method')
            self.assertEqual(len(orders), 20)
            self.assertTrue((orders.boundary_changed_labels + orders.nonboundary_changed_labels
                             == orders.changed_labels).all())
        variants = result["lof_audit"].query("branch == 'distinct_weighted' and estimable")
        self.assertTrue(variants.eligible_for_comparison.all())
        self.assertTrue(variants.minimum_mean_reachability.gt(0).all())


class OutlierCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = outlier_experiment(pd.DataFrame(
            np.random.default_rng(9).normal(size=(70, 3)), columns=list('abc')), n=70)

    def test_valid_original_comparisons_have_status_and_reason_only(self):
        coverage = outlier_comparison_coverage(self.result)
        self.assertEqual(set(coverage), {'status', 'reason'})
        self.assertEqual(coverage['status'], 'complete')

    def test_variants_are_qualified_and_missing_jaccard_or_ks_prevents_completion(self):
        summary = self.result['summary'].copy()
        summary.loc[summary.method.isin(['lof_10', 'lof_20', 'lof_50']),
                    'eligible_for_comparison'] = False
        result = {**self.result, 'summary': summary}
        coverage = outlier_comparison_coverage(result)
        self.assertEqual(coverage['status'], 'complete_with_adjustment')
        self.assertIn('distinct OTHER vectors', coverage['reason'])
        for altered in [
            {**result, 'jaccard': result['jaccard'].drop(columns='lof_kdistinct_20')},
            {**result, 'ks': result['ks'].loc[~(result['ks'].method.eq('lof_kdistinct_50')
                                             & result['ks'].feature.eq('a'))]},
        ]:
            self.assertEqual(outlier_comparison_coverage(altered)['status'], 'incomplete')

    def test_invalid_originals_do_not_complete_coverage_without_valid_variants(self):
        summary = self.result['summary'].copy()
        summary.loc[summary.method.str.startswith('lof_'), 'eligible_for_comparison'] = False
        self.assertEqual(outlier_comparison_coverage({**self.result, 'summary': summary})['status'], 'incomplete')

    def test_focused_refresh_changes_only_coverage_output_without_executing_final_cell(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            pd.DataFrame([
                ['Other retained comparison', True],
                ['IQR, Z-score, Isolation Forest grids, LOF grids, DBSCAN', True],
            ], columns=['mandatory_tabular_group', 'executed']).to_csv(
                results / 'mandatory_coverage.csv', index=False)
            before, after = {'text': 'frozen final metrics'}, {'text': 'pipeline integrity passed'}
            cell = {'id': '1e93ad25', 'metadata': {}, 'execution_count': 99,
                    'source': ["raise AssertionError('must not execute final-test cell')"],
                    'outputs': [before, {'data': {'text/plain': 'mandatory_tabular_group executed'}}, after]}
            notebook = {'cells': [cell]}
            def save(frame, name):
                frame.to_csv(results / f'{name}.csv', index=False)
            coverage = refresh_coverage(notebook, results, self.result, save)
            self.assertEqual(list(coverage.columns), ['mandatory_tabular_group', 'status', 'reason'])
            self.assertEqual(cell['execution_count'], 99)
            self.assertEqual(cell['outputs'][0], before)
            self.assertEqual(cell['outputs'][2], after)
            self.assertEqual(cell['metadata']['coverage_output_refresh']['official_test_evaluations'], 0)
            self.assertFalse(cell['metadata']['coverage_output_refresh']['full_cell_executed'])
            self.assertIn('not rerun', coverage.iloc[0].reason)


if __name__ == "__main__":
    unittest.main()
