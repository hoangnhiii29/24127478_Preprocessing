"""Numerical checks for image EDA against small independently known pixels."""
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

from image_statistics import (histogram_gaussian_kde, scan_pixel_statistics,
                              summarize_channel_histograms)


def metadata_row(path, split="train", label="forest", status="ok"):
    return {"path": path, "relative_path": f"{split}/{path.name}", "split": split,
            "class_label": label, "status": status}


class PixelStatisticsTests(unittest.TestCase):
    def test_known_rgb_pixels_and_population_luminance_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pixels.png"
            pixels = np.array([[[255, 0, 0], [0, 255, 128]]], dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            bad = Path(directory) / "unreadable.png"
            metadata = pd.DataFrame([metadata_row(path), metadata_row(bad, status="error")])
            measured, histograms = scan_pixel_statistics(metadata)
        self.assertEqual(len(measured), 1)
        values = pixels.reshape(-1, 3).astype(float)
        luminance = values @ np.array([0.299, 0.587, 0.114])
        self.assertEqual(measured.loc[0, "pixel_count"], 2)
        for index, channel in enumerate("rgb"):
            self.assertAlmostEqual(measured.loc[0, f"mean_{channel}"], values[:, index].mean())
            self.assertAlmostEqual(measured.loc[0, f"std_{channel}"], values[:, index].std(ddof=0))
        self.assertAlmostEqual(measured.loc[0, "mean_intensity"], luminance.mean())
        self.assertAlmostEqual(measured.loc[0, "std_intensity"], luminance.std(ddof=0))
        self.assertEqual(len(histograms), 4 * 3 * 256)
        counts = histograms.groupby(["scope", "channel"])["count"].sum()
        for channel in "RGB":
            self.assertEqual(counts.loc[("all", channel)], 2)
            self.assertEqual(counts.loc[("train", channel)], 2)
            self.assertEqual(counts.loc[("test", channel)], 0)

    def test_full_pixel_distribution_weights_different_image_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            dark, bright = Path(directory) / "dark.png", Path(directory) / "bright.png"
            Image.new("RGB", (1, 1), (0, 0, 0)).save(dark)
            Image.new("RGB", (3, 1), (255, 255, 255)).save(bright)
            _, histograms = scan_pixel_statistics(pd.DataFrame([
                metadata_row(dark), metadata_row(bright, split="test"),
            ]))
        summary = summarize_channel_histograms(histograms)
        pooled = summary.loc[(summary["scope"] == "all") & (summary["channel"] == "R")].iloc[0]
        self.assertEqual(pooled["n_pixels"], 4)
        self.assertEqual(pooled["mean"], 191.25)
        expanded = np.array([0, 255, 255, 255])
        self.assertAlmostEqual(pooled["std"], expanded.std(ddof=0))
        for column, probability in (("min", 0), ("q01", .01), ("q25", .25),
                                    ("q50", .5), ("q75", .75), ("q99", .99), ("max", 1)):
            self.assertAlmostEqual(pooled[column], np.quantile(expanded, probability))

    def test_grayscale_and_unlabeled_predictions_are_measured_consistently(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.png"
            Image.new("L", (2, 3), 77).save(path)
            measured, histograms = scan_pixel_statistics(pd.DataFrame([
                metadata_row(path, split="pred", label=pd.NA),
            ]))
        self.assertTrue(pd.isna(measured.loc[0, "class_label"]))
        self.assertAlmostEqual(measured.loc[0, "mean_intensity"], 77)
        self.assertAlmostEqual(measured.loc[0, "std_intensity"], 0)
        summary = summarize_channel_histograms(histograms)
        pred = summary.loc[summary["scope"].eq("pred")]
        self.assertTrue(pred["mean"].eq(77).all())
        self.assertTrue(pred["std"].eq(0).all())
        self.assertTrue(pred["n_pixels"].eq(6).all())
        self.assertTrue(summary.loc[summary["scope"].eq("train"), "mean"].isna().all())

    def test_empty_metadata_still_has_explicit_empty_scope_histograms(self):
        metadata = pd.DataFrame(columns=["path", "relative_path", "split", "class_label", "status"])
        measured, histograms = scan_pixel_statistics(metadata)
        self.assertTrue(measured.empty)
        self.assertIn("mean_intensity", measured.columns)
        self.assertEqual(histograms["count"].sum(), 0)
        self.assertEqual(len(histograms), 3072)
        self.assertTrue(histogram_gaussian_kde(histograms)["density"].isna().all())


class FullCountKDETests(unittest.TestCase):
    def test_count_weighted_kde_equals_direct_full_sample_kde(self):
        observations = np.array([0, 0, 31, 128, 255, 255, 255], dtype=float)
        histograms = pd.DataFrame({"scope": "all", "channel": "R", "intensity": np.arange(256),
                                   "count": np.bincount(observations.astype(int), minlength=256)})
        grid, bandwidth = np.linspace(-40, 295, 4000), 3.0
        result = histogram_gaussian_kde(histograms, bandwidth=bandwidth, grid=grid)
        expected = (np.exp(-0.5 * ((grid[:, None] - observations) / bandwidth) ** 2)
                    / (bandwidth * np.sqrt(2 * np.pi))).mean(axis=1)
        np.testing.assert_allclose(result["density"], expected, atol=1e-16)
        self.assertAlmostEqual(np.trapezoid(result["density"], grid), 1, places=10)
        self.assertFalse(result.attrs["pixel_sampling"])
        self.assertFalse(result.attrs["boundary_correction"])

    def test_kde_rejects_invalid_bandwidth_and_grid(self):
        histogram = pd.DataFrame({"scope": ["all"], "channel": ["R"],
                                  "intensity": [1], "count": [2]})
        for bandwidth in (0, -1, np.nan, np.inf):
            with self.subTest(bandwidth=bandwidth), self.assertRaises(ValueError):
                histogram_gaussian_kde(histogram, bandwidth=bandwidth)
        for grid in ([], [[1, 2]], [np.nan]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                histogram_gaussian_kde(histogram, grid=grid)

    def test_invalid_histogram_counts_cannot_create_false_statistics(self):
        for intensity, count in ((-1, 2), (256, 2), (.5, 2), (1, -2), (1, 1.5)):
            histogram = pd.DataFrame({"scope": ["all"], "channel": ["R"],
                                      "intensity": [intensity], "count": [count]})
            with self.subTest(intensity=intensity, count=count), self.assertRaises(ValueError):
                summarize_channel_histograms(histogram)


if __name__ == "__main__":
    unittest.main()
