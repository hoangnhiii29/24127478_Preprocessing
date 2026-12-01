"""Read-only image inventory, decoding checks, and reproducible sample selection.

No image transformations or pixel arrays are retained by these helpers.  The
notebook owns the interpretation and summary tables; these routines also make
failure cases testable without downloading the real dataset.
"""

from __future__ import annotations

from pathlib import Path
import random
import warnings

import pandas as pd
from PIL import Image


def build_file_inventory(split_dirs: dict[str, Path]) -> pd.DataFrame:
    """List image candidates in stable order; retain unrecognized files separately.

    A damaged file with an image suffix stays in the inventory so decoding can
    report it.  Labels come from the first directory below train/test, never from
    filenames or a predefined list of scene categories.
    """
    Image.init()
    suffixes = set(Image.registered_extensions()) | {".jpg", ".jpeg", ".png"}
    records, ignored = [], []
    for split in ("train", "test", "pred"):
        root = Path(split_dirs[split]).resolve()
        for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
            relative = path.relative_to(root)
            if not path.is_file() or any(part.startswith(".") for part in relative.parts):
                continue
            if path.suffix.lower() not in suffixes:
                ignored.append(f"{split}/{relative.as_posix()}")
                continue
            label = relative.parts[0] if split != "pred" and len(relative.parts) > 1 else pd.NA
            records.append({
                "path": path,
                "relative_path": f"{split}/{relative.as_posix()}",
                "split": split,
                "class_label": label,
            })
    frame = pd.DataFrame(records, columns=["path", "relative_path", "split", "class_label"])
    frame.attrs["ignored_files"] = ignored
    return frame


def scan_image_metadata(split_dirs: dict[str, Path]) -> pd.DataFrame:
    """Verify and fully decode one image at a time, continuing after file errors.

    ``verify`` detects container problems; reopening and ``load`` also detects
    damaged pixel streams (including truncated JPEGs).  Metadata reflects the
    encoded image, without convert/resize/normalization.  ``channels`` counts
    Pillow bands: a palette image therefore has one stored index channel.
    """
    inventory = build_file_inventory(split_dirs)
    records = []
    for row in inventory.to_dict("records"):
        record = {**row, "width": None, "height": None, "format": None,
                  "color_mode": None, "channels": None, "size_bytes": None,
                  "status": "error", "error": None}
        try:
            path = row["path"]
            record["size_bytes"] = path.stat().st_size
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    record.update(width=image.width, height=image.height,
                                  format=image.format, color_mode=image.mode,
                                  channels=len(image.getbands()))
                    image.verify()
                with Image.open(path) as image:
                    image.load()
            record["status"] = "ok"
        except Exception as exc:
            # An individual unreadable image must not discard the other records.
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
    columns = [*inventory.columns, "width", "height", "format", "color_mode",
               "channels", "size_bytes", "status", "error"]
    frame = pd.DataFrame(records, columns=columns)
    for column in ("width", "height", "channels", "size_bytes"):
        frame[column] = pd.array(frame[column], dtype="Int64")
    frame.attrs["ignored_files"] = inventory.attrs["ignored_files"]
    return frame


def sample_train_images(metadata: pd.DataFrame, seed: int = 42,
                        per_class: int = 3) -> pd.DataFrame:
    """Choose up to ``per_class`` readable train images per label, without replacement."""
    if per_class < 1:
        raise ValueError("per_class must be >= 1.")
    candidates = metadata.loc[
        metadata["split"].eq("train") & metadata["status"].eq("ok")
        & metadata["class_label"].notna()
    ].sort_values(["class_label", "relative_path"], kind="stable")
    rng = random.Random(seed)
    indices = []
    for _, group in candidates.groupby("class_label", sort=True):
        indices.extend(rng.sample(group.index.tolist(), min(per_class, len(group))))
    return candidates.loc[indices].reset_index(drop=True)
