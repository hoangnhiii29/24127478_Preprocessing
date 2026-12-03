"""Independent expanded-record checks for weighted k-distinct LOF."""
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplicate_aware_lof import (ORDER_REPETITIONS, distance_shells,
                                 euclidean_distances, weighted_distinct_lof)


def expanded_reference(support, counts, k):
    """Slow record-level definition; no compressed weighted averaging or cdist."""
    rows = np.repeat(support, counts, axis=0)
    distances = np.array([[np.linalg.norm(p - q) for q in rows] for p in rows])
    radii = []
    for point in rows:
        # Count other COORDINATES for the radius, not their record multiplicity.
        other = [np.linalg.norm(point - q) for q in support if not np.array_equal(point, q)]
        radii.append(sorted(other)[k - 1])
    radii = np.array(radii)
    neighborhoods = []
    for i, radius in enumerate(radii):
        neighbors = [j for j in range(len(rows)) if j != i
                     and distances[i, j] <= radius + 1e-12 + 1e-10 * abs(radius)]
        neighborhoods.append(neighbors)
    density = np.array([1 / np.mean([max(radii[j], distances[i, j]) for j in neighbors])
                        for i, neighbors in enumerate(neighborhoods)])
    scores = np.array([-np.mean([density[j] / density[i] for j in neighbors])
                       for i, neighbors in enumerate(neighborhoods)])
    return scores, np.array([len(neighbors) for neighbors in neighborhoods])


class WeightedDistinctLOFTests(unittest.TestCase):
    def setUp(self):
        self.support = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.],
                                 [0., 0.], [2., 0.], [0., 3.]])
        self.counts = np.array([3, 2, 4, 1, 5, 2, 1])

    def test_matches_expanded_record_definition_with_duplicates_and_boundary_ties(self):
        for k in (1, 2, 4, 6):
            with self.subTest(k=k):
                result = weighted_distinct_lof(self.support, self.counts, k)
                scores, neighbors = expanded_reference(self.support, self.counts, k)
                np.testing.assert_allclose(np.repeat(result["negative_scores"], self.counts), scores,
                                           rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(np.repeat(result["record_neighbors"], self.counts), neighbors)
                self.assertTrue((result["mean_reachability"] > 0).all())
                self.assertTrue(np.isfinite(result["negative_scores"]).all())

    def test_includes_every_tied_neighbor_and_subtracts_query_record_once(self):
        result = weighted_distinct_lof(self.support, self.counts, 2)
        self.assertTrue(result["boundary_cut_tie"][4])
        self.assertEqual(result["inclusive_distinct_neighbors"][4], 4)
        self.assertEqual(result["record_neighbors"][4], 5 - 1 + 3 + 2 + 4 + 1)
        unweighted = weighted_distinct_lof(self.support, np.ones(7, dtype=int), 2)
        self.assertFalse(np.allclose(result["negative_scores"], unweighted["negative_scores"]))

    def test_support_order_invariance_without_canonical_sorting(self):
        reference = weighted_distinct_lof(self.support, self.counts, 2)
        for seed in range(ORDER_REPETITIONS):
            order = np.random.default_rng(seed).permutation(len(self.support))
            reordered = weighted_distinct_lof(self.support[order], self.counts[order], 2)
            restored = np.empty(len(order))
            restored[order] = reordered["negative_scores"]
            np.testing.assert_allclose(restored, reference["negative_scores"], rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(
                restored < np.percentile(restored, 5),
                reference["negative_scores"] < np.percentile(reference["negative_scores"], 5))

    def test_original_row_permutations_recover_scores_and_keep_duplicate_groups_together(self):
        rows = np.repeat(self.support, self.counts, axis=0)
        expected, _ = expanded_reference(self.support, self.counts, 2)
        for seed in range(ORDER_REPETITIONS):
            order = np.random.default_rng(seed).permutation(len(rows))
            unique, inverse, counts = np.unique(rows[order], axis=0, return_inverse=True, return_counts=True)
            result = weighted_distinct_lof(unique, counts, 2)
            restored = np.empty(len(rows))
            restored[order] = result["negative_scores"][inverse]
            np.testing.assert_allclose(restored, expected, rtol=1e-12, atol=1e-12)

    def test_matches_sklearn_when_no_duplicates_or_boundary_ties(self):
        points = np.random.default_rng(17).normal(size=(31, 3))
        for k in (3, 10, 20):
            result = weighted_distinct_lof(points, np.ones(len(points), dtype=int), k)
            self.assertFalse(result["boundary_cut_tie"].any())
            expected = LocalOutlierFactor(n_neighbors=k, algorithm="brute").fit(points).negative_outlier_factor_
            # sklearn adds 1e-10 to the reachability denominator; this variant
            # requires positive denominators rather than regularizing them.
            np.testing.assert_allclose(result["negative_scores"], expected, rtol=1e-8, atol=1e-10)

    def test_distance_audit_handles_duplicate_radius_zero_and_last_neighbor(self):
        distances = euclidean_distances(np.array([[0.], [0.], [0.], [1.]]))
        first = distance_shells(distances, 1)
        self.assertTrue(first["boundary_cut_tie"][:3].all())
        np.testing.assert_array_equal(first["k_distance"][:3], 0)
        last = distance_shells(distances, 3)
        self.assertTrue(np.isnan(last["next_distance"]).all())
        self.assertFalse(last["boundary_cut_tie"].any())

    def test_invalid_support_counts_and_k_fail_explicitly(self):
        for counts in ([1.5] * 7, [0] * 7, [True] * 7, [1, 2]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                weighted_distinct_lof(self.support, counts, 2)
        for k in (0, 7, 2.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                weighted_distinct_lof(self.support, self.counts, k)
        with self.assertRaises(ValueError):
            weighted_distinct_lof(np.zeros((7, 2)), self.counts, 2)
        with self.assertRaises(ValueError):
            weighted_distinct_lof(np.full((7, 2), np.nan), self.counts, 2)


if __name__ == "__main__":
    unittest.main()
