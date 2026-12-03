"""Independent numerical references for the image preprocessing diagnostics."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_preprocessing_diagnostics import (edge_diagnostics, edge_mask, full_pca_analysis,
                                              image_quality, normalization_diagnostics,
                                              original_augmentation_embedding,
                                              pca_variance, resize_quality)


class ImageQualityTests(unittest.TestCase):
    def test_identity_and_known_constant_shift(self):
        image = np.full((17, 19, 3), 50, dtype=np.uint8)
        same = image_quality(image, image)
        self.assertAlmostEqual(same["ssim"], 1)
        self.assertEqual(same["psnr"], float("inf"))
        shifted = image_quality(image, image + 10)
        expected_ssim = (2 * 50 * 60 + (.01 * 255)**2) / (50**2 + 60**2 + (.01 * 255)**2)
        self.assertAlmostEqual(shifted["ssim"], expected_ssim, places=10)
        self.assertAlmostEqual(shifted["psnr"], 20 * np.log10(255 / 10), places=10)

    def test_local_structure_changes_even_when_global_moments_match(self):
        image = np.zeros((32, 32), dtype=np.uint8)
        image[:, 16:] = 255
        changed = image.T
        self.assertEqual(image.mean(), changed.mean())
        self.assertEqual(image.std(), changed.std())
        self.assertLess(image_quality(image, changed)["ssim"], .6)

    def test_shape_and_range_validation(self):
        for left, right in ((np.zeros((2, 2)), np.zeros((3, 3))),
                            (np.array([[np.nan]]), np.zeros((1, 1))),
                            (np.array([[256]]), np.zeros((1, 1)))):
            with self.assertRaises(ValueError):
                image_quality(left, right)

    def test_native_shape_roundtrip_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "constant.png"
            Image.new("RGB", (19, 13), color=(40, 80, 120)).save(path)
            records = pd.DataFrame([{"path": path, "relative_path": "train/a/constant.png",
                                     "class_label": "a"}])
            progress = []
            results = resize_quality(records, sizes=(4, 8), progress=progress.append)
        self.assertEqual(results["size"].tolist(), [4, 8])
        self.assertTrue(results["class_label"].eq("a").all())
        np.testing.assert_allclose(results["ssim"], 1)
        self.assertTrue(np.isposinf(results["psnr"]).all())
        self.assertEqual(progress, ["Resize quality: 1/1 images"])


class ProjectionTests(unittest.TestCase):
    def test_embedding_preserves_balanced_pairs_labels_and_seed(self):
        rng = np.random.default_rng(73)
        images = rng.random((13, 3, 3, 3), dtype=np.float32)
        augmented = np.clip(images + .04, 0, 1)
        labels = np.array(["forest"] * 9 + ["sea"] * 4)
        fitted_inputs = []

        class StubTSNE:
            def __init__(self, **options):
                self.options = options

            def fit_transform(self, matrix):
                fitted_inputs.append(matrix.copy())
                return np.arange(len(matrix) * 2).reshape(-1, 2)

        with patch("image_preprocessing_diagnostics.TSNE", StubTSNE):
            first = original_augmentation_embedding(images, augmented, labels,
                                                     seed=6, max_per_class=3)
            repeated = original_augmentation_embedding(images, augmented, labels,
                                                        seed=6, max_per_class=3)
        pd.testing.assert_frame_equal(first, repeated)
        self.assertEqual(first.groupby(["variant", "class_label"]).size().tolist(), [3] * 4)
        self.assertEqual(len(fitted_inputs), 2)
        self.assertEqual(len(fitted_inputs[0]), 12)
        np.testing.assert_allclose(fitted_inputs[0], fitted_inputs[1])
        for source_index, rows in first.groupby("source_index"):
            self.assertEqual(set(rows["variant"]), {"original", "augmented"})
            self.assertTrue(rows["class_label"].eq(labels[source_index]).all())
        self.assertEqual(first["source_index"].nunique(), 6)

    def test_rank_one_variance_and_full_thresholds(self):
        x = np.arange(12, dtype=np.float32)
        matrix = np.stack([x, x * 2, -x], axis=1)
        model, table = pca_variance(matrix, n_components=2)
        self.assertAlmostEqual(table.loc[0, "explained_variance_ratio"], 1, places=5)
        self.assertEqual(model.n_samples_, 12)
        _, scree, thresholds = full_pca_analysis(matrix)
        self.assertTrue(thresholds["components_required"].eq(1).all())
        self.assertAlmostEqual(scree["cumulative_variance_ratio"].iloc[-1], 1, places=5)

    def test_invalid_projection_cannot_generate_nan_results(self):
        with self.assertRaises(ValueError):
            pca_variance(np.ones((5, 3)), 2)
        with self.assertRaises(ValueError):
            pca_variance(np.arange(6).reshape(2, 3), 50)

    def test_ks_uses_original_units_and_identical_coordinate_samples(self):
        class RawNormalizer:
            def transform(self, pixels):
                return pixels * 255

        class UnitNormalizer:
            def transform(self, pixels):
                return pixels

        images = np.linspace(0, 1, 600, dtype=np.float32).reshape(2, 10, 10, 3)
        measured = normalization_diagnostics(images, {"raw": RawNormalizer(), "unit": UnitNormalizer()},
                                             seed=7, max_pixels=70)
        self.assertTrue(measured.loc[measured["normalization"].eq("raw"), "ks_d"].eq(0).all())
        self.assertTrue(measured.loc[measured["normalization"].eq("raw"), "p_value"].eq(1).all())
        self.assertTrue(measured.loc[measured["normalization"].eq("unit"), "ks_d"].gt(.9).all())
        self.assertTrue(measured["sample_pixels"].eq(70).all())


class EdgeTests(unittest.TestCase):
    def test_nonfinite_edge_parameters_fail_explicitly(self):
        for name in ("sigma", "low"):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    edge_mask(np.zeros((12, 12)), **{name: value})

    def test_constant_images_have_no_edges_for_any_method(self):
        for method in ("sobel", "prewitt", "canny"):
            with self.subTest(method=method):
                self.assertFalse(edge_mask(np.full((32, 32), .5), method).any())

    def test_canny_thins_step_edge_and_does_not_mark_borders(self):
        image = np.zeros((48, 48))
        image[:, 24:] = 1
        edges = edge_mask(image)
        self.assertGreater(edges.sum(), 0)
        self.assertLessEqual(edges.sum(), 2 * 48)
        self.assertFalse(edges[[0, -1], :].any())
        self.assertFalse(edges[:, [0, -1]].any())
        self.assertTrue(np.all(np.argwhere(edges)[:, 1] >= 22))
        self.assertTrue(np.all(np.argwhere(edges)[:, 1] <= 25))

    def test_small_class_samples_explicitly_disable_anova(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = []
            for index, label in enumerate(("a", "b")):
                path = Path(folder) / f"{index}.png"
                Image.new("RGB", (20, 20), color=(index * 255,) * 3).save(path)
                rows.append({"path": path, "relative_path": f"train/{label}/{index}.png",
                             "class_label": label})
            densities, anova = edge_diagnostics(pd.DataFrame(rows), size=16)
        self.assertEqual(len(densities), 12)
        self.assertTrue(densities["edge_density"].eq(0).all())
        self.assertFalse(anova["anova_supported"].any())
        self.assertTrue(anova["p_value"].isna().all())


if __name__ == "__main__":
    unittest.main()
