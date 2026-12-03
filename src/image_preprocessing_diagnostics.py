"""Image-quality and distribution evidence for the preprocessing chapter.

The routines operate on explicit observations supplied by the caller. They do
not choose experiments from held-out test results or persist transformed images.
SSIM and edge detection use only NumPy/SciPy, within the assignment's library list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from image_transforms import read_rgb, resize_rgb


def _image_matrix(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim < 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite image observations are required.")
    return values.reshape(len(values), -1)


def image_quality(original: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    """Return SSIM and PSNR for aligned images in the fixed 0--255 range.

    SSIM averages channel-wise local statistics with an 11-pixel Gaussian
    window (sigma=1.5), population covariance and constants K1=.01, K2=.03.
    The five-pixel border is excluded. Tiny images use the largest odd window
    fitting their spatial dimensions. PSNR uses all pixels and channels; exact
    reconstruction legitimately yields positive infinity.
    """
    left, right = np.asarray(original, dtype=float), np.asarray(reconstructed, dtype=float)
    if (left.shape != right.shape or left.ndim not in (2, 3)
            or not left.size or min(left.shape[:2]) < 1):
        raise ValueError("Quality metrics require nonempty, identically shaped HW/HWC images.")
    if (not np.isfinite(left).all() or not np.isfinite(right).all()
            or min(left.min(), right.min()) < 0 or max(left.max(), right.max()) > 255):
        raise ValueError("Quality metric inputs must be finite and within [0, 255].")
    if left.ndim == 2:
        left, right = left[..., None], right[..., None]
    radius = min(5, (min(left.shape[:2]) - 1) // 2)
    sigma = 1.5
    # No filtering across channels; sigma=0 leaves the channel axis untouched.
    options = dict(sigma=(sigma, sigma, 0), radius=(radius, radius, 0), mode="reflect")
    mean_left = ndimage.gaussian_filter(left, **options)
    mean_right = ndimage.gaussian_filter(right, **options)
    var_left = np.maximum(ndimage.gaussian_filter(left * left, **options) - mean_left**2, 0)
    var_right = np.maximum(ndimage.gaussian_filter(right * right, **options) - mean_right**2, 0)
    covariance = ndimage.gaussian_filter(left * right, **options) - mean_left * mean_right
    c1, c2 = (.01 * 255)**2, (.03 * 255)**2
    similarity = ((2 * mean_left * mean_right + c1) * (2 * covariance + c2)
                  / ((mean_left**2 + mean_right**2 + c1) * (var_left + var_right + c2)))
    if radius:
        similarity = similarity[radius:-radius, radius:-radius]
    mse = float(np.mean((left - right)**2))
    return {"ssim": float(similarity.mean()),
            "psnr": float(10 * np.log10(255**2 / mse)) if mse else float("inf")}


def resize_quality(records: pd.DataFrame, sizes=(32, 64, 128), progress=None) -> pd.DataFrame:
    """Measure bicubic square downsample/reconstruction on every supplied image.

    Reconstruction returns to each original native shape. Scores therefore
    describe this declared round trip, including possible aspect distortion;
    they are not comparisons of differently shaped arrays.
    """
    required = {"path", "relative_path", "class_label"}
    if not required.issubset(records.columns) or records.empty:
        raise ValueError("Resize records need path, relative_path and class_label observations.")
    sizes = tuple(sizes)
    if not sizes or any(not isinstance(size, int) or size < 1 for size in sizes):
        raise ValueError("Resize sizes must be positive integers.")
    if progress is not None and not callable(progress):
        raise ValueError("Resize progress must be a callable or None.")
    result = []
    for index, row in enumerate(records.itertuples(index=False), 1):
        original = read_rgb(row.path)
        height, width = original.shape[:2]
        for size in sizes:
            resized = resize_rgb(original, size)
            restored = np.asarray(Image.fromarray(resized).resize(
                (width, height), resample=Image.Resampling.BICUBIC), dtype=np.uint8)
            result.append({"relative_path": row.relative_path, "class_label": row.class_label,
                           "size": size, **image_quality(original, restored)})
        if progress is not None and (index % 250 == 0 or index == len(records)):
            progress(f"Resize quality: {index:,}/{len(records):,} images")
    return pd.DataFrame(result)


def pca_variance(images: np.ndarray, n_components=50, seed=42):
    """Fit unwhitened training-only PCA and retain each component's variance."""
    matrix = _image_matrix(images)
    if not 1 <= n_components <= min(matrix.shape):
        raise ValueError("PCA component count must fit the supplied observation/feature dimensions.")
    if not np.any(np.var(matrix, axis=0) > 0):
        raise ValueError("PCA needs at least one varying image feature.")
    model = PCA(n_components=n_components, svd_solver="randomized", random_state=seed,
                iterated_power=3)
    model.fit(matrix)
    table = pd.DataFrame({"component": np.arange(1, n_components + 1),
                          "explained_variance": model.explained_variance_,
                          "explained_variance_ratio": model.explained_variance_ratio_,
                          "cumulative_variance_ratio": model.explained_variance_ratio_.cumsum()})
    return model, table


def normalization_diagnostics(train_images, normalizers, seed=42, max_pixels=20_000):
    """KS evidence on identical sampled coordinates before/after normalization.

    Input images use canonical channel units [0,1]. The before scale is those
    encoded values times 255; after values follow each fitted normalizer.
    Conventional two-sample KS p-values are retained as requested by the rubric,
    but paired/spatially dependent pixels violate their independence assumption.
    A scale change is expected and supplies no evidence of better classification.
    """
    values = np.asarray(train_images, dtype=np.float32)
    if (values.ndim != 4 or not values.size or not np.isfinite(values).all()
            or max_pixels < 1):
        raise ValueError("Normalization diagnostics require finite NHWC images and a positive sample cap.")
    pixels = values.reshape(-1, values.shape[-1])
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(pixels), min(len(pixels), max_pixels), replace=False)
    sampled = pixels[indices, None, None, :]
    before = pixels[indices] * 255
    rows = []
    for name, normalizer in normalizers.items():
        after = np.asarray(normalizer.transform(sampled)).reshape(before.shape)
        for channel in range(before.shape[-1]):
            statistic, pvalue = stats.ks_2samp(before[:, channel], after[:, channel], method="asymp")
            rows.append({"normalization": name, "channel": channel,
                         "sample_pixels": len(indices), "ks_d": float(statistic),
                         "p_value": float(pvalue),
                         "before_mean": float(before[:, channel].mean()),
                         "before_std": float(before[:, channel].std()),
                         "after_mean": float(after[:, channel].mean()),
                         "after_std": float(after[:, channel].std())})
    result = pd.DataFrame(rows)
    result.attrs["limitation"] = (
        "Paired and spatially correlated pixels; affine changes of units. "
        "KS p-values are descriptive and do not rank preprocessing quality.")
    return result


def original_augmentation_embedding(images, augmented, labels, seed=42, max_per_class=60):
    """Embed balanced original/augmented pairs together in one descriptive t-SNE.

    PCA is fitted jointly here solely for this descriptive training-data plot;
    this projection is never an input to validation/test classification.
    """
    original, changed = _image_matrix(images), _image_matrix(augmented)
    labels = np.asarray(labels)
    if original.shape != changed.shape or labels.shape != (len(original),) or max_per_class < 1:
        raise ValueError("Embedding needs aligned original/augmented images, labels and a positive cap.")
    rng = np.random.default_rng(seed)
    chosen = np.concatenate([np.sort(rng.choice(indices, min(len(indices), max_per_class), replace=False))
                             for label in np.unique(labels)
                             for indices in [np.flatnonzero(labels == label)]])
    joint = np.concatenate([original[chosen], changed[chosen]])
    if len(joint) < 4:
        raise ValueError("At least two original/augmented pairs are required for t-SNE.")
    dimensions = min(50, joint.shape[1], len(joint) - 1)
    reduced = PCA(n_components=dimensions, random_state=seed,
                  svd_solver="randomized").fit_transform(joint)
    coordinates = TSNE(n_components=2, random_state=seed, init="pca",
                       learning_rate="auto", perplexity=min(30, (len(joint) - 1) / 3),
                       max_iter=750).fit_transform(reduced)
    return pd.DataFrame({"source_index": np.tile(chosen, 2),
                         "class_label": np.tile(labels[chosen], 2),
                         "variant": np.repeat(["original", "augmented"], len(chosen)),
                         "x": coordinates[:, 0], "y": coordinates[:, 1]})


def full_pca_analysis(images, seed=42):
    """Full-rank PCA on an explicitly declared feature space, without subsampling.

    Use compact images (e.g. 16x16 RGB) for this optional descriptive analysis.
    The caller supplies all retained training observations and discloses this
    lower spatial resolution. Returned thresholds are exact for that space.
    """
    matrix = _image_matrix(images)
    if not np.any(np.var(matrix, axis=0) > 0):
        raise ValueError("Full PCA needs at least one varying image feature.")
    model = PCA(svd_solver="full", random_state=seed).fit(matrix)
    ratios = model.explained_variance_ratio_
    scree = pd.DataFrame({"component": np.arange(1, len(ratios) + 1),
                          "explained_variance_ratio": ratios,
                          "cumulative_variance_ratio": np.cumsum(ratios)})
    cumulative = np.cumsum(ratios)
    thresholds = pd.DataFrame([
        {"target_variance": target,
         "components_required": min(int(np.searchsorted(cumulative, target)) + 1, len(ratios)),
         "observations": len(matrix), "input_features": matrix.shape[1]}
        for target in (.90, .95, .99)])
    return model, scree, thresholds


EDGE_CONFIGURATIONS = (
    ("sobel", 1.0, .08, np.nan), ("sobel", 2.0, .06, np.nan),
    ("prewitt", 1.0, .08, np.nan), ("prewitt", 2.0, .06, np.nan),
    ("canny", 1.0, .08, .16), ("canny", 2.0, .05, .10),
)


def edge_mask(gray, method="canny", sigma=1., low=.08, high=.16):
    """Gradient thresholding or Canny with nonmaximum suppression/hysteresis.

    Gray values are [0,1]. Sobel/Prewitt derivatives are divided by their
    positive-kernel sum (4/3) so each derivative measures an intensity change.
    Canny thresholds are absolute normalized-gradient magnitudes, not quantiles.
    """
    gray = np.asarray(gray, dtype=float)
    if (gray.ndim != 2 or not gray.size or not np.isfinite(gray).all()
            or gray.min() < 0 or gray.max() > 1
            or not np.isfinite(sigma) or not np.isfinite(low) or sigma <= 0 or low < 0):
        raise ValueError("Edges require finite [0,1] grayscale pixels and valid smoothing/thresholds.")
    if method not in {"sobel", "prewitt", "canny"}:
        raise ValueError(f"Unknown edge method: {method}")
    blurred = ndimage.gaussian_filter(gray, sigma=sigma, mode="reflect")
    derivative = ndimage.prewitt if method == "prewitt" else ndimage.sobel
    denominator = 3 if method == "prewitt" else 4
    gx = derivative(blurred, axis=1, mode="reflect") / denominator
    gy = derivative(blurred, axis=0, mode="reflect") / denominator
    magnitude = np.hypot(gx, gy)
    if method != "canny":
        return magnitude > low
    if high < low or not np.isfinite(high):
        raise ValueError("Canny high threshold must be finite and at least its low threshold.")
    direction = np.mod(np.rad2deg(np.arctan2(gy, gx)), 180)
    sector = np.floor((direction + 22.5) / 45).astype(int) % 4
    padded = np.pad(magnitude, 1, mode="constant")
    height, width = magnitude.shape
    retained = np.zeros_like(magnitude)
    for code, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        ahead = padded[1+dy:1+dy+height, 1+dx:1+dx+width]
        behind = padded[1-dy:1-dy+height, 1-dx:1-dx+width]
        keep = (sector == code) & (magnitude >= ahead) & (magnitude >= behind)
        retained[keep] = magnitude[keep]
    retained[[0, -1], :] = 0
    retained[:, [0, -1]] = 0
    return ndimage.binary_propagation(retained > high,
                                     structure=np.ones((3, 3), dtype=bool),
                                     mask=retained > low)


def edge_diagnostics(records: pd.DataFrame, size=64):
    """Return per-image edge densities and one-way class ANOVA for six settings.

    Pass all training records or a separately declared balanced sample. ANOVA
    p-values are descriptive: bounded densities can violate its assumptions,
    and testing six settings introduces multiple comparisons.
    """
    if records.empty or not {"path", "relative_path", "class_label"}.issubset(records.columns):
        raise ValueError("Edge records need path, relative_path and class_label observations.")
    rows = []
    for row in records.itertuples(index=False):
        rgb = resize_rgb(read_rgb(row.path), size).astype(float) / 255
        gray = rgb @ np.array([.299, .587, .114])
        for method, sigma, low, high in EDGE_CONFIGURATIONS:
            edges = edge_mask(gray, method, sigma, low, high)
            rows.append({"relative_path": row.relative_path, "class_label": row.class_label,
                         "method": method, "sigma": sigma, "low_threshold": low,
                         "high_threshold": high, "edge_density": float(edges.mean())})
    densities = pd.DataFrame(rows)
    summaries = []
    for (method, sigma), group in densities.groupby(["method", "sigma"], sort=False):
        arrays = [rows["edge_density"].to_numpy() for _, rows in group.groupby("class_label")]
        supported = len(arrays) > 1 and all(len(values) >= 2 for values in arrays)
        if supported and np.ptp(np.concatenate(arrays)) > 0:
            test = stats.f_oneway(*arrays)
            statistic, pvalue = float(test.statistic), float(test.pvalue)
        else:
            statistic, pvalue = float("nan"), float("nan")
        summaries.append({"method": method, "sigma": sigma, "classes": len(arrays),
                          "images": len(group), "f_statistic": statistic,
                          "p_value": pvalue, "anova_supported": supported})
    anova = pd.DataFrame(summaries)
    anova["p_value_bonferroni"] = np.minimum(anova["p_value"] * len(anova), 1)
    return densities, anova
