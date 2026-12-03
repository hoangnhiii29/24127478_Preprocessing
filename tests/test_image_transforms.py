"""Independent color references and leakage/reproducibility safeguards."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_transforms import (AUGMENTATION_OPERATIONS, ImageConfig, PixelNormalizer,
                              apply_augmentation, convert_color, load_image_array,
                              resize_rgb)


class ColorReferenceTests(unittest.TestCase):
    def test_hsv_primary_colors_and_achromatic_values(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255],
                         [255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
        expected = [[[0, 1, 1], [1 / 3, 1, 1], [2 / 3, 1, 1], [0, 0, 1], [0, 0, 0]]]
        np.testing.assert_allclose(convert_color(rgb, "HSV"), expected, atol=1e-7)

    def test_lab_red_matches_cie_d65_reference(self):
        rgb = np.array([[[255, 0, 0], [255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
        encoded = convert_color(rgb, "LAB")[0]
        lab = encoded * [100, 255, 255] - [0, 128, 128]
        np.testing.assert_allclose(lab[0], [53.2408, 80.0925, 67.2032], atol=0.002)
        np.testing.assert_allclose(lab[1], [100, 0, 0], atol=0.002)
        np.testing.assert_allclose(lab[2], [0, 0, 0], atol=0.002)

    def test_grayscale_luma_and_shape(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        gray = convert_color(rgb, "GRAY")
        self.assertEqual(gray.shape, (1, 3, 1))
        self.assertEqual(gray.dtype, np.float32)
        np.testing.assert_allclose(gray.ravel(), [.299, .587, .114], atol=1e-7)


class TrainingNormalizationTests(unittest.TestCase):
    def test_channel_training_statistics_do_not_change_on_validation(self):
        train = np.array([[[[.1, .4, .6], [.3, .8, .6]]]], dtype=np.float32)
        validation = np.array([[[[.9, .4, .6]]]], dtype=np.float32)
        normalizer = PixelNormalizer("channel_z").fit(train)
        means = normalizer.channel_mean_.copy()
        transformed = normalizer.transform(validation)
        np.testing.assert_allclose(transformed.ravel(), [7, -1, 0], atol=2e-6)
        np.testing.assert_array_equal(normalizer.channel_mean_, means)
        self.assertEqual(normalizer.n_pixels_per_channel_, 2)

    def test_global_statistics_pool_all_channels(self):
        train = np.array([[[[0, .5, 1], [.2, .4, .9]]]], dtype=np.float32)
        normalizer = PixelNormalizer("global_z").fit(train)
        self.assertAlmostEqual(normalizer.mean_, float(train.mean()), places=7)
        self.assertAlmostEqual(normalizer.std_, float(train.std()), places=7)
        output = normalizer.transform(train)
        self.assertAlmostEqual(float(output.mean()), 0, places=6)
        self.assertAlmostEqual(float(output.std()), 1, places=6)

    def test_fixed_encoding_bounds_are_not_fitted_sample_extrema(self):
        train = np.array([[[[.25], [.5]]]], dtype=np.float32)
        test = np.array([[[[0], [1]]]], dtype=np.float32)
        for method, expected in (("raw", [0, 255]), ("minmax01", [0, 1]),
                                 ("minmax11", [-1, 1])):
            with self.subTest(method=method):
                output = PixelNormalizer(method).fit(train).transform(test)
                np.testing.assert_array_equal(output.ravel(), expected)
                self.assertEqual(output.dtype, np.float32)

    def test_invalid_shapes_and_unfitted_transform_fail(self):
        with self.assertRaises(RuntimeError):
            PixelNormalizer().transform(np.ones((1, 2, 2, 3)))
        for bad in (np.empty((0, 2, 2, 3)), np.ones((2, 2, 3)),
                    np.full((1, 2, 2, 3), np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                PixelNormalizer("global_z").fit(bad)


class AugmentationTests(unittest.TestCase):
    def test_each_operation_preserves_pixels_contract_and_is_seeded(self):
        rgb = np.arange(19 * 23 * 3, dtype=np.uint8).reshape(19, 23, 3)
        source = rgb.copy()
        for operation in AUGMENTATION_OPERATIONS:
            with self.subTest(operation=operation):
                first = apply_augmentation(rgb, operation, np.random.default_rng(42))
                second = apply_augmentation(rgb, operation, np.random.default_rng(42))
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.shape, rgb.shape)
                self.assertEqual(first.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, source)

    def test_flip_has_known_spatial_result(self):
        rgb = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
        result = apply_augmentation(rgb, "horizontal_flip", np.random.default_rng(1))
        np.testing.assert_array_equal(result, rgb[:, ::-1])

    def test_loading_order_does_not_change_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("one.png", "two.png")]
            for index, path in enumerate(paths):
                pixels = np.arange(16 * 19 * 3, dtype=np.uint8).reshape(16, 19, 3)
                Image.fromarray(np.roll(pixels, index, axis=0)).save(path)
            records = pd.DataFrame({"path": paths, "relative_path": ["one.png", "two.png"]})
            forward = load_image_array(records, 12, "RGB", augment=True, seed=42)
            backward = load_image_array(records.iloc[::-1], 12, "RGB", augment=True, seed=42)
            np.testing.assert_array_equal(forward, backward[::-1])
            self.assertEqual(forward.shape, (2, 12, 12, 3))
            self.assertTrue(((forward >= 0) & (forward <= 1)).all())

    def test_resize_and_configuration_validation(self):
        pixels = np.zeros((2, 7, 3), dtype=np.uint8)
        self.assertEqual(resize_rgb(pixels, 4).shape, (4, 4, 3))
        for kwargs in ({"size": 0}, {"color_space": "invalid"},
                       {"normalization": "invalid"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ImageConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
