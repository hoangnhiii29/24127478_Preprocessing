"""Deterministic image representation and training-only pixel normalization.

Resizing uses bicubic interpolation and stretches to a square. Native aspect
ratios are not silently cropped. Color representations have explicit canonical
units in [0, 1], making a change of encoding distinguishable from normalization.
No operation rewrites the source image.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance


COLOR_SPACES = ("RGB", "GRAY", "HSV", "LAB")
NORMALIZATION_METHODS = ("raw", "minmax01", "minmax11", "global_z", "channel_z")
AUGMENTATION_OPERATIONS = (
    "horizontal_flip", "rotation", "crop", "gaussian_noise", "brightness", "contrast",
)
AUGMENTATION_PARAMETERS = {
    "horizontal_flip": {"probability": 0.5},
    "rotation": {"probability": 0.5, "degrees": [-10.0, 10.0]},
    "crop": {"probability": 0.5, "side_fraction": [0.8, 1.0]},
    "gaussian_noise": {"probability": 0.5, "sigma_255": [2.0, 10.0]},
    "brightness": {"probability": 0.5, "factor": [0.8, 1.2]},
    "contrast": {"probability": 0.5, "factor": [0.8, 1.2]},
}


@dataclass(frozen=True)
class ImageConfig:
    """The four independently controlled image preprocessing choices."""

    size: int = 32
    color_space: str = "RGB"
    normalization: str = "minmax01"
    augment: bool = False

    def __post_init__(self):
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("size must be a positive integer")
        if self.color_space not in COLOR_SPACES:
            raise ValueError(f"color_space must be one of {COLOR_SPACES}")
        if self.normalization not in NORMALIZATION_METHODS:
            raise ValueError(f"normalization must be one of {NORMALIZATION_METHODS}")


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[-1] != 3 or min(pixels.shape[:2]) < 1:
        raise ValueError("An RGB image must have nonempty shape (height, width, 3)")
    if pixels.dtype != np.uint8:
        raise ValueError("RGB image inputs must use uint8 values in [0, 255]")
    return pixels


def read_rgb(path: str | Path) -> np.ndarray:
    """Decode a source image using the same RGB convention as the EDA."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def resize_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize to a square using Pillow's downsampling-aware bicubic filter."""
    _validate_rgb(rgb)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    return np.asarray(Image.fromarray(rgb).resize(
        (size, size), resample=Image.Resampling.BICUBIC), dtype=np.uint8).copy()


def _rgb_to_hsv(values: np.ndarray) -> np.ndarray:
    maximum, minimum = values.max(axis=-1), values.min(axis=-1)
    difference = maximum - minimum
    saturation = np.divide(difference, maximum, out=np.zeros_like(maximum),
                           where=maximum > 0)
    hue = np.zeros_like(maximum)
    red, green, blue = np.moveaxis(values, -1, 0)
    red_max = (maximum == red) & (difference > 0)
    green_max = (maximum == green) & ~red_max & (difference > 0)
    blue_max = (maximum == blue) & ~red_max & ~green_max & (difference > 0)
    hue[red_max] = ((green[red_max] - blue[red_max]) / difference[red_max]) % 6
    hue[green_max] = (blue[green_max] - red[green_max]) / difference[green_max] + 2
    hue[blue_max] = (red[blue_max] - green[blue_max]) / difference[blue_max] + 4
    return np.stack((hue / 6, saturation, maximum), axis=-1)


def _rgb_to_lab(values: np.ndarray) -> np.ndarray:
    """Convert gamma-encoded sRGB through CIE XYZ D65 to CIE 1976 L*a*b*."""
    linear = np.where(values <= 0.04045, values / 12.92,
                      ((values + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = (linear @ matrix.T) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6 / 29
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    lightness = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    # Fixed representation ranges, never data-fitted extrema. sRGB L*a*b*
    # values lie inside the conventional encoded a/b interval [-128, 127].
    return np.stack((lightness / 100, (a + 128) / 255, (b + 128) / 255), axis=-1)


def convert_color(rgb: np.ndarray, space: str) -> np.ndarray:
    """Return float32 HWC canonical units; grayscale retains a singleton channel.

    RGB is sRGB/255; grayscale is 0.299R+0.587G+0.114B in those units;
    HSV is (hue/360, saturation, value). LAB encodes (L/100, (a+128)/255,
    (b+128)/255), using the sRGB D65 white point. Hue is circular although its
    numeric encoding is linear; PCA interpretation must acknowledge this.
    """
    values = _validate_rgb(rgb).astype(np.float32) / 255
    if space == "RGB":
        converted = values
    elif space == "GRAY":
        converted = (values @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    elif space == "HSV":
        converted = _rgb_to_hsv(values)
    elif space == "LAB":
        converted = _rgb_to_lab(values)
    else:
        raise ValueError(f"space must be one of {COLOR_SPACES}")
    return np.clip(converted, 0, 1).astype(np.float32, copy=False)


class PixelNormalizer:
    """Fit global/per-channel population statistics on NHWC training images.

    Input is the canonical representation from ``convert_color``. ``raw``
    expresses every channel in encoded 0..255 units. The two Min-Max methods
    use fixed encoding bounds, not fitted sample extrema. Constant dimensions
    use scale=1. Transform never updates the fitted training statistics.
    """

    def __init__(self, method: str = "minmax01"):
        if method not in NORMALIZATION_METHODS:
            raise ValueError(f"method must be one of {NORMALIZATION_METHODS}")
        self.method = method

    @staticmethod
    def _array(images: np.ndarray) -> np.ndarray:
        values = np.asarray(images)
        if values.ndim != 4 or any(length == 0 for length in values.shape):
            raise ValueError("images must be a nonempty NHWC array")
        return values

    def fit(self, images: np.ndarray):
        values = self._array(images)
        self.n_channels_ = values.shape[-1]
        totals = np.zeros(self.n_channels_, dtype=np.float64)
        squared = np.zeros_like(totals)
        count = 0
        for start in range(0, len(values), 64):
            block = np.asarray(values[start:start + 64], dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError("images must contain only finite values")
            totals += block.sum(axis=(0, 1, 2))
            squared += np.square(block).sum(axis=(0, 1, 2))
            count += np.prod(block.shape[:3])
        self.channel_mean_ = totals / count
        self.channel_std_ = np.sqrt(np.maximum(squared / count - self.channel_mean_ ** 2, 0))
        if self.method == "channel_z":
            self.mean_ = self.channel_mean_.reshape(1, 1, 1, -1)
            self.std_ = self.channel_std_.reshape(1, 1, 1, -1)
        else:
            self.mean_ = float(totals.sum() / (count * self.n_channels_))
            self.std_ = float(np.sqrt(max(
                squared.sum() / (count * self.n_channels_) - self.mean_ ** 2, 0)))
        self.scale_ = np.where(np.asarray(self.std_) > 1e-12, self.std_, 1.0)
        self.n_pixels_per_channel_ = int(count)
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        values = self._array(images)
        if not hasattr(self, "n_channels_"):
            raise RuntimeError("Fit PixelNormalizer on training images before transform")
        if values.shape[-1] != self.n_channels_:
            raise ValueError("Channel count differs from fitted training data")
        if self.method == "raw":
            return np.multiply(values, np.float32(255), dtype=np.float32)
        if self.method == "minmax01":
            return values.astype(np.float32, copy=True)
        if self.method == "minmax11":
            return np.subtract(np.multiply(values, np.float32(2), dtype=np.float32),
                               np.float32(1), dtype=np.float32)
        return ((values - np.asarray(self.mean_, dtype=np.float32))
                / np.asarray(self.scale_, dtype=np.float32)).astype(np.float32, copy=False)

    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)


def apply_augmentation(rgb: np.ndarray, operation: str,
                       rng: np.random.Generator) -> np.ndarray:
    """Apply one named operation, preserving uint8 RGB shape.

    Rotation: uniform ±10 degrees, bicubic, median RGB fill. Crop: uniform
    0.8..1.0 of each side with random position, resized to original dimensions.
    Noise sigma: uniform 2..10 intensity units. Brightness/contrast factor:
    uniform 0.8..1.2. All sampled parameters are independent of image labels.
    """
    pixels = _validate_rgb(rgb)
    image = Image.fromarray(pixels)
    if operation == "horizontal_flip":
        result = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif operation == "rotation":
        fill = tuple(int(value) for value in np.median(pixels.reshape(-1, 3), axis=0))
        result = image.rotate(float(rng.uniform(-10, 10)), Image.Resampling.BICUBIC,
                              expand=False, fillcolor=fill)
    elif operation == "crop":
        width, height = image.size
        fraction = float(rng.uniform(0.8, 1.0))
        crop_width = max(1, int(round(width * fraction)))
        crop_height = max(1, int(round(height * fraction)))
        left = int(rng.integers(width - crop_width + 1))
        top = int(rng.integers(height - crop_height + 1))
        result = image.crop((left, top, left + crop_width, top + crop_height)).resize(
            image.size, Image.Resampling.BICUBIC)
    elif operation == "gaussian_noise":
        sigma = float(rng.uniform(2, 10))
        noisy = pixels.astype(np.float32) + rng.normal(0, sigma, pixels.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    elif operation == "brightness":
        result = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.8, 1.2)))
    elif operation == "contrast":
        result = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.8, 1.2)))
    else:
        raise ValueError(f"operation must be one of {AUGMENTATION_OPERATIONS}")
    return np.asarray(result, dtype=np.uint8).copy()


def augment_rgb(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Compose all six operations, each independently enabled with p=0.5."""
    result = _validate_rgb(rgb).copy()
    for operation in AUGMENTATION_OPERATIONS:
        if rng.random() < AUGMENTATION_PARAMETERS[operation]["probability"]:
            result = apply_augmentation(result, operation, rng)
    return result


def load_image_array(records, size: int, color_space: str, augment: bool = False,
                     seed: int = 42) -> np.ndarray:
    """Load records in their given order as canonical float32 NHWC images.

    The DataFrame must have a ``path`` column. Augmentation uses a stable
    SHA-256-derived seed for each relative path (or path fallback), so row
    reordering and Python's randomized hash seed cannot change a descendant.
    """
    ImageConfig(size=size, color_space=color_space)
    if "path" not in records.columns:
        raise ValueError("records must contain a path column")
    channels = 1 if color_space == "GRAY" else 3
    output = np.empty((len(records), size, size, channels), dtype=np.float32)
    for index, row in enumerate(records.itertuples(index=False)):
        pixels = read_rgb(row.path)
        if augment:
            identifier = str(getattr(row, "relative_path", row.path))
            digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            pixels = augment_rgb(pixels, rng)
        output[index] = convert_color(resize_rgb(pixels, size), color_space)
    return output
