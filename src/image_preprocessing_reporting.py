"""Plots and portable evidence exports for the image preprocessing chapter."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from image_transforms import (AUGMENTATION_OPERATIONS, apply_augmentation,
                              convert_color, read_rgb, resize_rgb)


def summarize_resize(quality: pd.DataFrame) -> pd.DataFrame:
    """Keep infinite perfect-reconstruction PSNR visible in a separate count."""
    finite = quality.assign(psnr_finite=quality.psnr.where(np.isfinite(quality.psnr)),
                            perfect_reconstruction=np.isposinf(quality.psnr))
    return finite.groupby("size", as_index=False).agg(
        images=("ssim", "size"), ssim_mean=("ssim", "mean"),
        ssim_median=("ssim", "median"), ssim_q10=("ssim", lambda x: x.quantile(.1)),
        psnr_finite_mean=("psnr_finite", "mean"),
        perfect_reconstructions=("perfect_reconstruction", "sum"))


def plot_resize(summary: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(summary["size"], summary.ssim_mean, "o-", label="Mean")
    axes[0].plot(summary["size"], summary.ssim_q10, "o--", label="10th percentile")
    axes[0].set(ylabel="Round-trip SSIM", xlabel="Square side (pixels)")
    axes[0].legend()
    axes[1].plot(summary["size"], summary.psnr_finite_mean, "o-")
    axes[1].set(ylabel="Mean finite PSNR (dB)", xlabel="Square side (pixels)")
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def plot_resize_examples(records: pd.DataFrame) -> None:
    examples = records.groupby("class_label", sort=True).head(1)
    figure, axes = plt.subplots(len(examples), 4, figsize=(10, 2 * len(examples)), squeeze=False)
    for row, record in enumerate(examples.itertuples()):
        original = read_rgb(record.path)
        pictures = [original] + [resize_rgb(original, size) for size in (32, 64, 128)]
        for column, picture in enumerate(pictures):
            axes[row, column].imshow(picture, interpolation="nearest")
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(("Original", "32×32", "64×64", "128×128")[column])
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def plot_scores(metrics: pd.DataFrame, title: str) -> None:
    figure, axis = plt.subplots(figsize=(10, max(3, len(metrics) * .35)))
    axis.barh(metrics.name, metrics.f1_macro, color="#287d8e")
    axis.set(xlim=(0, 1), xlabel="Validation macro F1", title=title)
    axis.invert_yaxis()
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def plot_color_channels(path: Path) -> None:
    """Show numerical channels, rather than treating HSV/LAB as RGB pixels."""
    rgb = read_rgb(path)
    figure, axes = plt.subplots(4, 3, figsize=(9, 10))
    channel_labels = {"RGB": ("R", "G", "B"), "GRAY": ("Luma",),
                      "HSV": ("Hue", "Saturation", "Value"),
                      "LAB": ("L*/100", "(a*+128)/255", "(b*+128)/255")}
    for row, space in enumerate(channel_labels):
        channels = convert_color(rgb, space)
        for column in range(3):
            axis = axes[row, column]
            if column < channels.shape[-1]:
                axis.imshow(channels[..., column], cmap="gray", vmin=0, vmax=1)
                axis.set_title(f"{space}: {channel_labels[space][column]}")
            axis.axis("off")
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def plot_augmentation_gallery(records: pd.DataFrame, seed: int = 42) -> None:
    examples = records.groupby("class_label", sort=True).head(1)
    figure, axes = plt.subplots(len(examples), 7, figsize=(15, 2 * len(examples)),
                               squeeze=False)
    for row, record in enumerate(examples.itertuples()):
        rgb = read_rgb(record.path)
        pictures = [rgb] + [apply_augmentation(rgb, op, np.random.default_rng(seed + row))
                            for op in AUGMENTATION_OPERATIONS]
        for column, pixels in enumerate(pictures):
            axes[row, column].imshow(pixels)
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(("Original", *AUGMENTATION_OPERATIONS)[column],
                                            fontsize=9)
        axes[row, 0].set_ylabel(record.class_label)
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def augmentation_intensity(original: np.ndarray, augmented: np.ndarray,
                           records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, images in (("original", original), ("augmented", augmented)):
        luma = images @ np.array([.299, .587, .114], dtype=np.float32)
        rows.append(pd.DataFrame({"relative_path": records.relative_path.to_numpy(),
                                  "class_label": records.class_label.to_numpy(),
                                  "view": name,
                                  "brightness": luma.mean(axis=(1, 2)) * 255,
                                  "contrast": luma.std(axis=(1, 2)) * 255}))
    return pd.concat(rows, ignore_index=True)


def export_evidence(project_root: Path, tables: dict[str, pd.DataFrame], *,
                    selected_config, seed: int, source_manifest: dict,
                    notes: dict) -> dict:
    """Export relative-path tables with exact checksums and execution settings."""
    project_root = Path(project_root)
    destination = project_root / "results" / "image_preprocessing"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if Path(name).name != name or not name.endswith(".csv"):
            raise ValueError(f"Result name must be a plain CSV filename: {name}")
        if "path" in table.columns:
            raise ValueError(f"Do not export absolute source paths in {name}")
        table.to_csv(destination / name, index=False)
    helpers = sorted((project_root / "src").glob("image_*.py"))
    manifest = {
        "schema_version": 1, "seed": seed,
        "selected_config": asdict(selected_config), "notes": notes,
        "dataset_handle": source_manifest["dataset_handle"],
        "dataset_version": source_manifest["dataset_version"],
        "dataset_integrity_manifest_sha256": source_manifest[
            "dataset_integrity_manifest_sha256"],
        "eda_manifest_sha256": hashlib.sha256((project_root / "results" / "image_eda"
                                               / "run_manifest.json").read_bytes()).hexdigest(),
        "libraries": {name: version(name) for name in
                      ("numpy", "pandas", "scipy", "scikit-learn", "Pillow", "matplotlib")},
        "helper_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in helpers},
        "result_sha256": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                          for name in tables},
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    return manifest
