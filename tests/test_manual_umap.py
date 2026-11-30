"""Check the manually implemented UMAP's graph, geometry and reproducibility."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
import warnings

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "2")

import numpy as np
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import trustworthiness

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "book"))

from manual_umap import ManualUMAP  # noqa: E402


class ManualUMAPTests(unittest.TestCase):
    def test_fuzzy_memberships_calibrate_neighbourhood_mass_and_union(self):
        values = np.random.default_rng(42).normal(size=(80, 5))
        model = ManualUMAP(n_neighbors=10, n_epochs=1)
        model.fit_transform(values)
        directed = model.directed_graph_.toarray()
        graph = model.graph_.toarray()
        np.testing.assert_allclose(directed.sum(axis=1), np.log2(10), atol=1e-8)
        np.testing.assert_allclose(graph, graph.T, atol=1e-12)
        np.testing.assert_allclose(graph, directed + directed.T - directed * directed.T)
        np.testing.assert_array_equal(np.diag(graph), 0)
        self.assertTrue(np.all((graph >= 0) & (graph <= 1)))
        self.assertTrue(np.all(model.sigma_ > 0))
        # Local connectivity gives every row at least one certain edge.
        np.testing.assert_allclose(directed.max(axis=1), 1)

    def test_nonlinear_neighbourhoods_preserved_better_than_random_coordinates(self):
        values, _ = make_swiss_roll(n_samples=250, noise=0.03, random_state=42)
        embedding = ManualUMAP(n_neighbors=12, n_epochs=180).fit_transform(values)
        baseline = np.random.default_rng(42).normal(size=embedding.shape)
        score = trustworthiness(values, embedding, n_neighbors=8)
        random_score = trustworthiness(values, baseline, n_neighbors=8)
        self.assertEqual(embedding.shape, (250, 2))
        self.assertTrue(np.isfinite(embedding).all())
        self.assertGreater(score, 0.9)
        self.assertGreater(score, random_score + 0.25)

    def test_same_seed_reproduces_embedding_and_does_not_mutate_input(self):
        values = np.random.default_rng(10).normal(size=(60, 4))
        snapshot = values.copy()
        first = ManualUMAP(n_neighbors=8, n_epochs=35, random_state=7).fit_transform(values)
        repeat = ManualUMAP(n_neighbors=8, n_epochs=35, random_state=7).fit_transform(values)
        changed = ManualUMAP(n_neighbors=8, n_epochs=35, random_state=8).fit_transform(values)
        np.testing.assert_array_equal(values, snapshot)
        np.testing.assert_allclose(first, repeat, atol=1e-12, rtol=0)
        self.assertFalse(np.allclose(first, changed))

    def test_duplicate_points_and_disconnected_components_remain_finite(self):
        # Repeated rows in separate groups produce disconnected fuzzy components.
        values = np.repeat(np.array([[0., 0.], [100., 0.], [0., 100.]]), 12, axis=0)
        model = ManualUMAP(n_neighbors=5, n_epochs=25)
        embedding = model.fit_transform(values)
        self.assertTrue(np.isfinite(embedding).all())
        self.assertTrue(np.isfinite(model.sigma_).all())
        self.assertGreater(np.ptp(embedding), 0)

    def test_small_samples_reduce_neighbour_count_explicitly(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = ManualUMAP(n_epochs=5)
            embedding = model.fit_transform(np.array([[0., 0.], [1., 0.], [0., 1.]]))
        self.assertEqual(model.n_neighbors_, 2)
        self.assertEqual(embedding.shape, (3, 2))
        self.assertTrue(np.isfinite(embedding).all())
        self.assertTrue(any("n_neighbors reduced" in str(item.message) for item in caught))

    def test_invalid_inputs_and_hyperparameters_are_rejected(self):
        values = np.arange(20, dtype=float).reshape(10, 2)
        for invalid in (np.ones((2, 3)), np.array([1., 2., 3.]),
                        np.array([[1., 2.], [3., np.nan], [4., 5.]])):
            with self.subTest(input=invalid.shape), self.assertRaises(ValueError):
                ManualUMAP().fit_transform(invalid)
        for parameters in ({"n_neighbors": 1}, {"n_neighbors": 3.5},
                           {"n_components": 10}, {"n_epochs": 0},
                           {"negative_sample_rate": 0}, {"min_dist": -0.1},
                           {"min_dist": 2., "spread": 1.}, {"spread": 0},
                           {"learning_rate": np.inf}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                ManualUMAP(**parameters).fit_transform(values)


if __name__ == "__main__":
    unittest.main()
