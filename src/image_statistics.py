"""Streaming statistics of original image pixels for the image EDA chapter.

Images are decoded one at a time. RGB histograms use every original pixel, so
larger images contribute proportionally more pixels; image-level brightness and
contrast give every image one observation in the class-wise boxplots. RGB
conversion is only an in-memory measurement convention and writes no images.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image


CHANNELS = ("R", "G", "B")
SCOPES = ("train", "test", "pred", "all")
LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)
_METRICS = ("pixel_count", "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
            "mean_intensity", "std_intensity")


def scan_pixel_statistics(metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure every readable original image and accumulate exact RGB counts.

    Returns ``(per_image, histograms)``. The first table preserves metadata and
    adds per-image channel means/stds, luminance mean/std, and pixel count. The
    second has ``scope, channel, intensity, count`` with all 256 integer bins
    represented for each channel and each of train/test/pred/all. ``all`` pools
    pixels from the three splits, including the unlabeled prediction images.

    Intensity is Y = 0.299 R + 0.587 G + 0.114 B on the 0--255 encoded RGB
    scale. Standard deviations are population values (ddof=0). These are
    descriptive measurements of encoded images, not linear-light photometry.
    A previously readable file that now fails raises its error rather than
    silently changing the sample size.
    """
    required = {"path", "relative_path", "split", "class_label", "status"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Image metadata is missing columns: {sorted(missing)}")
    candidates = metadata.loc[metadata["status"].eq("ok")]
    unknown = set(candidates["split"].unique()).difference(SCOPES[:-1])
    if unknown:
        raise ValueError(f"Unknown image splits: {sorted(unknown)}")
    histograms = {scope: np.zeros((3, 256), dtype=np.int64) for scope in SCOPES}
    records = []
    for row in candidates.to_dict("records"):
        with Image.open(row["path"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        pixels = rgb.reshape(-1, 3)
        channel_counts = np.stack([
            np.bincount(pixels[:, channel], minlength=256) for channel in range(3)
        ])
        histograms[row["split"]] += channel_counts
        histograms["all"] += channel_counts
        means = pixels.mean(axis=0, dtype=np.float64)
        stds = pixels.std(axis=0, dtype=np.float64, ddof=0)
        luminance = pixels.astype(np.float64) @ LUMINANCE_WEIGHTS
        records.append({
            **row, "pixel_count": len(pixels),
            **{f"mean_{name.lower()}": float(means[i]) for i, name in enumerate(CHANNELS)},
            **{f"std_{name.lower()}": float(stds[i]) for i, name in enumerate(CHANNELS)},
            "mean_intensity": float(luminance.mean()),
            "std_intensity": float(luminance.std(ddof=0)),
        })
    per_image = pd.DataFrame(records, columns=[*metadata.columns, *_METRICS])
    counts = pd.DataFrame([
        {"scope": scope, "channel": channel, "intensity": value,
         "count": int(histograms[scope][channel_index, value])}
        for scope in SCOPES for channel_index, channel in enumerate(CHANNELS)
        for value in range(256)
    ])
    return per_image, counts


def _groups(histogram_counts: pd.DataFrame):
    required = {"scope", "channel", "intensity", "count"}
    missing = required.difference(histogram_counts.columns)
    if missing:
        raise ValueError(f"Histogram table is missing columns: {sorted(missing)}")
    values = histogram_counts["intensity"].to_numpy(dtype=np.float64)
    counts = histogram_counts["count"].to_numpy(dtype=np.float64)
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 255).any()
            or not np.equal(values, np.floor(values)).all()):
        raise ValueError("Histogram intensity bins must be integers in [0, 255].")
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all()):
        raise ValueError("Histogram counts must be non-negative integers.")
    for (scope, channel), group in histogram_counts.groupby(["scope", "channel"], sort=False):
        pooled = group.groupby("intensity")["count"].sum().reindex(range(256), fill_value=0)
        yield scope, channel, pooled.to_numpy(dtype=np.int64)


def _count_quantile(counts: np.ndarray, probability: float) -> float:
    """NumPy's default linear quantile, evaluated without expanding pixels."""
    count = int(counts.sum())
    if not count:
        return float("nan")
    rank = (count - 1) * probability
    low, high = int(np.floor(rank)), int(np.ceil(rank))
    cumulative = counts.cumsum()
    low_value = np.searchsorted(cumulative, low, side="right")
    high_value = np.searchsorted(cumulative, high, side="right")
    return float(low_value + (rank - low) * (high_value - low_value))


def summarize_channel_histograms(histogram_counts: pd.DataFrame) -> pd.DataFrame:
    """Return full-pixel moments and linear quantiles for each scope/channel."""
    records = []
    intensities = np.arange(256, dtype=np.float64)
    for scope, channel, counts in _groups(histogram_counts):
        count = int(counts.sum())
        mean = float(np.dot(intensities, counts) / count) if count else float("nan")
        std = (float(np.sqrt(np.dot((intensities - mean) ** 2, counts) / count))
               if count else float("nan"))
        record = {"scope": scope, "channel": channel, "n_pixels": count,
                  "mean": mean, "std": std}
        record.update({name: _count_quantile(counts, probability) for name, probability in (
            ("min", 0), ("q01", 0.01), ("q25", 0.25), ("q50", 0.5),
            ("q75", 0.75), ("q99", 0.99), ("max", 1),
        )})
        records.append(record)
    return pd.DataFrame(records, columns=["scope", "channel", "n_pixels", "mean", "std",
                                          "min", "q01", "q25", "q50", "q75", "q99", "max"])


def histogram_gaussian_kde(histogram_counts: pd.DataFrame, bandwidth: float = 3.0,
                           grid=None) -> pd.DataFrame:
    r"""Evaluate the exact full-count Gaussian KDE of integer-valued RGB pixels.

    f(x) = sum_v count[v] exp(-0.5 ((x-v)/h)^2) / (N h sqrt(2 pi)).

    This is the same fixed-bandwidth KDE as expanding every observed pixel;
    no sampling or image resizing is used. ``bandwidth`` h is in intensity
    units, not a Scott/Silverman multiplier. The default grid is 512 positions
    between 0 and 255. Gaussian kernels are not boundary-corrected: their tails
    extend outside that interval, so the visible density need not integrate
    to one. Empty scopes have undefined (NaN) density.
    """
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("KDE bandwidth must be finite and positive.")
    grid_values = np.linspace(0, 255, 512) if grid is None else np.asarray(grid, dtype=np.float64)
    if (grid_values.ndim != 1 or not len(grid_values)
            or not np.isfinite(grid_values).all()):
        raise ValueError("KDE grid must be a nonempty, finite one-dimensional array.")
    distances = (grid_values[:, None] - np.arange(256)[None, :]) / bandwidth
    kernels = np.exp(-0.5 * distances ** 2) / (bandwidth * np.sqrt(2 * np.pi))
    tables = []
    for scope, channel, counts in _groups(histogram_counts):
        count = int(counts.sum())
        density = kernels @ (counts / count) if count else np.full(len(grid_values), np.nan)
        tables.append(pd.DataFrame({"scope": scope, "channel": channel,
                                    "intensity": grid_values, "density": density}))
    result = (pd.concat(tables, ignore_index=True) if tables else
              pd.DataFrame(columns=["scope", "channel", "intensity", "density"]))
    result.attrs.update(bandwidth=float(bandwidth), bandwidth_units="encoded pixel intensity",
                        kernel="Gaussian", boundary_correction=False,
                        pixel_sampling=False)
    return result
