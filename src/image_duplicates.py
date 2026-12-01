"""Reproducible image duplicate candidates and conservative filtering decisions.

pHash describes low-frequency appearance and never proves pixel identity.  A
separate SHA-256 of decoded RGB dimensions and pixels confirms exact duplicates.
All operations are read-only: the manifest is a view, never a file deletion.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import struct

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn


PAIR_COLUMNS = [
    "left_path", "right_path", "left_split", "right_split", "left_label",
    "right_label", "hamming_distance", "pixel_identical", "label_conflict", "scope",
]
_REQUIRED = {"relative_path", "split", "class_label"}


def _validate_records(frame: pd.DataFrame) -> pd.DataFrame:
    missing = _REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing image metadata columns: {sorted(missing)}")
    if frame["relative_path"].isna().any() or frame["relative_path"].duplicated().any():
        raise ValueError("Image relative paths must be present and unique.")
    if not frame["split"].isin(["train", "test", "pred"]).all():
        raise ValueError("Image splits must be train, test, or pred.")
    return frame.sort_values("relative_path", kind="stable").reset_index(drop=True).copy()


def compute_image_hashes(metadata: pd.DataFrame, hash_size: int = 8,
                         highfreq_factor: int = 4) -> pd.DataFrame:
    """Hash each readable image, retaining metadata and original image files.

    pHash uses a grayscale Lanczos resize, orthonormal 2D DCT, and the median of
    the top-left low-frequency block excluding DC.  DC is fixed to zero. The
    defaults produce 64 bits from a 32 x 32 grayscale image; hashes are hexadecimal
    strings.  This explicit convention is not claimed to match other libraries'
    pHash variants. RGB pixel identity includes the original width and height.
    """
    if not isinstance(hash_size, int) or hash_size < 2:
        raise ValueError("hash_size must be an integer >= 2.")
    if not isinstance(highfreq_factor, int) or highfreq_factor < 1:
        raise ValueError("highfreq_factor must be a positive integer.")
    frame = metadata.loc[metadata["status"].eq("ok")] if "status" in metadata else metadata
    frame = _validate_records(frame)
    if "path" not in frame:
        raise ValueError("Image metadata requires a path column.")
    hashes, digests = [], []
    resize_shape = (hash_size * highfreq_factor,) * 2
    for row in frame.itertuples(index=False):
        with Image.open(Path(row.path)) as original:
            rgb = original.convert("RGB")
            digest = hashlib.sha256()
            digest.update(struct.pack(">QQ", rgb.width, rgb.height))
            digest.update(rgb.tobytes())
            digests.append(digest.hexdigest())
            gray = rgb.convert("L").resize(resize_shape, Image.Resampling.LANCZOS)
            spectrum = dctn(np.asarray(gray, dtype=np.float64), type=2, norm="ortho")
        low = spectrum[:hash_size, :hash_size].ravel()
        bits = low > np.median(low[1:])
        bits[0] = False  # Overall brightness does not define scene structure.
        value = 0
        for bit in bits:
            value = (value << 1) | bool(bit)
        hashes.append(f"{value:0{(hash_size * hash_size + 3) // 4}x}")
    frame["phash"] = pd.Series(hashes, dtype="str")
    frame["pixel_sha256"] = pd.Series(digests, dtype="str")
    frame.attrs.update(phash_bits=hash_size * hash_size, hash_size=hash_size,
                       highfreq_factor=highfreq_factor,
                       phash_convention="DCT-II ortho; AC median; DC bit zero")
    return frame


def _different_labels(left, right) -> bool:
    return bool(pd.notna(left) and pd.notna(right) and left != right)


def find_duplicate_pairs(hashes: pd.DataFrame, max_distance: int = 4) -> pd.DataFrame:
    """Find every pair at Hamming distance <= max_distance, without approximation.

    Divide the hash into distance+1 disjoint blocks. By the pigeonhole principle,
    any accepted pair has at least one identical block. Candidate intersections
    are deduplicated before the full integer popcount check. Work on repeated
    hash values only once, then expand their image records. A radius covering the
    whole bit width necessarily compares all unique hash pairs.
    """
    frame = _validate_records(hashes)
    if not {"phash", "pixel_sha256"}.issubset(frame):
        raise ValueError("Hash records require phash and pixel_sha256.")
    if not isinstance(max_distance, int) or max_distance < 0:
        raise ValueError("max_distance must be a nonnegative integer.")
    if frame.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    widths = frame["phash"].map(len)
    if widths.nunique() != 1:
        raise ValueError("pHash strings must have a common bit width.")
    bit_width = int(widths.iloc[0]) * 4
    by_hash = defaultdict(list)
    for row in frame.to_dict("records"):
        by_hash[int(row["phash"], 16)].append(row)
    values = sorted(by_hash)
    block_count = min(max_distance + 1, bit_width)
    boundaries = [(i * bit_width // block_count, (i + 1) * bit_width // block_count)
                  for i in range(block_count)]
    indexes = [defaultdict(list) for _ in boundaries]
    rows = []

    def append_pair(left, right, distance):
        if left["relative_path"] > right["relative_path"]:
            left, right = right, left
        split_names = sorted({left["split"], right["split"]})
        scope = (f"within_{split_names[0]}" if len(split_names) == 1
                 else "-".join(split_names))
        rows.append({
            "left_path": left["relative_path"], "right_path": right["relative_path"],
            "left_split": left["split"], "right_split": right["split"],
            "left_label": left["class_label"], "right_label": right["class_label"],
            "hamming_distance": distance,
            "pixel_identical": left["pixel_sha256"] == right["pixel_sha256"],
            "label_conflict": _different_labels(left["class_label"], right["class_label"]),
            "scope": scope,
        })

    for value in values:
        members = by_hash[value]
        for i, left in enumerate(members):
            for right in members[i + 1:]:
                append_pair(left, right, 0)
        if max_distance >= bit_width:
            candidates = (other for other in values if other < value)
        else:
            candidate_set = set()
            for lookup, (start, stop) in zip(indexes, boundaries):
                key = (value >> start) & ((1 << (stop - start)) - 1)
                candidate_set.update(lookup[key])
            candidates = sorted(candidate_set)
        for other in candidates:
            distance = (value ^ other).bit_count()
            if distance <= max_distance:
                for left in members:
                    for right in by_hash[other]:
                        append_pair(left, right, distance)
        for lookup, (start, stop) in zip(indexes, boundaries):
            key = (value >> start) & ((1 << (stop - start)) - 1)
            lookup[key].append(value)
    result = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if not result.empty:
        result = result.sort_values(["hamming_distance", "left_path", "right_path"],
                                    kind="stable").reset_index(drop=True)
    result.attrs.update(max_distance=max_distance, phash_bits=bit_width)
    return result


def build_duplicate_manifest(hashes: pd.DataFrame, pairs: pd.DataFrame,
                             confirmed_near_pairs=(), reviewed_distinct_pairs=()) -> pd.DataFrame:
    """Create deterministic keep/exclude decisions, preserving all official test rows.

    Exact decoded-pixel groups are confirmed automatically. Near-pHash matches
    are kept pending review unless their relative-path pair is explicitly passed
    in ``confirmed_near_pairs`` after visual verification. Confirmed matches form
    connected groups. ``reviewed_distinct_pairs`` records visually rejected
    candidates; these pairs create neither groups nor unresolved review flags.
    With a test member, all train/pred copies are excluded;
    official test images stay present, including repeats. Otherwise one training
    representative is preferred over prediction. Confirmed groups with conflicting
    labels exclude all training members for review instead of selecting a label.
    ``analysis_keep`` applies this policy to all splits; ``training_keep`` is true
    only for retained train rows. Raw files are never changed.
    """
    frame = _validate_records(hashes)
    if not {"phash", "pixel_sha256"}.issubset(frame):
        raise ValueError("Hash records require phash and pixel_sha256.")
    paths = frame["relative_path"].tolist()
    positions = {path: i for i, path in enumerate(paths)}
    parent = list(range(len(frame)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    def pair_key(a, b):
        return tuple(sorted((a, b)))

    confirmed = {pair_key(*pair) for pair in confirmed_near_pairs}
    rejected = {pair_key(*pair) for pair in reviewed_distinct_pairs}
    available = {pair_key(row.left_path, row.right_path)
                 for row in pairs.itertuples(index=False)}
    if (confirmed | rejected) - available:
        raise ValueError("Every reviewed pair must exist in the candidate table.")
    if confirmed & rejected:
        raise ValueError("A reviewed pair cannot be both confirmed and rejected.")
    exact_keys = {pair_key(row.left_path, row.right_path)
                  for row in pairs.itertuples(index=False) if bool(row.pixel_identical)}
    if rejected & exact_keys:
        raise ValueError("A visually rejected pair cannot override confirmed pixel identity.")
    by_digest = defaultdict(list)
    for i, digest in enumerate(frame["pixel_sha256"]):
        by_digest[digest].append(i)
    for members in by_digest.values():
        for i in members[1:]:
            union(members[0], i)

    review_paths, conflict_paths = set(), set()
    candidate_counts = defaultdict(int)
    for row in pairs.itertuples(index=False):
        a, b = row.left_path, row.right_path
        if a not in positions or b not in positions:
            raise ValueError("Candidate paths must exist in the hash table.")
        candidate_counts[a] += 1
        candidate_counts[b] += 1
        if pair_key(a, b) in rejected:
            continue
        if bool(row.label_conflict):
            conflict_paths.update((a, b))
        if pair_key(a, b) in confirmed:
            union(positions[a], positions[b])
        elif not bool(row.pixel_identical):
            review_paths.update((a, b))

    for a, b in rejected:
        if root(positions[a]) == root(positions[b]):
            raise ValueError("Visual decisions conflict: a rejected pair belongs to one confirmed group.")

    groups = defaultdict(list)
    for i in range(len(frame)):
        groups[root(i)].append(i)
    frame["duplicate_group"] = ""
    frame["representative"] = frame["relative_path"]
    frame["analysis_keep"] = True
    frame["duplicate_reason"] = "unique_or_unconfirmed"
    frame["review_required"] = frame["relative_path"].isin(review_paths | conflict_paths)
    frame["label_conflict"] = frame["relative_path"].isin(conflict_paths)
    frame["candidate_count"] = frame["relative_path"].map(candidate_counts).fillna(0).astype(int)
    number = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        number += 1
        group = frame.loc[members]
        test = group.loc[group["split"].eq("test")]
        train = group.loc[group["split"].eq("train")]
        preferred = test if not test.empty else train if not train.empty else group
        representative = preferred.iloc[0]["relative_path"]
        labels = set(group["class_label"].dropna())
        conflict = len(labels) > 1
        frame.loc[members, "duplicate_group"] = f"duplicate_{number:05d}"
        frame.loc[members, "representative"] = representative
        if conflict:
            frame.loc[members, ["label_conflict", "review_required"]] = True
        for i in members:
            split, path = frame.loc[i, ["split", "relative_path"]]
            if split == "test":
                reason, keep = "official_test_preserved", True
            elif not test.empty:
                reason, keep = "confirmed_overlap_with_test", False
            elif split == "train" and conflict:
                reason, keep = "confirmed_label_conflict_review", False
            elif split == "pred" and not train.empty:
                reason, keep = "confirmed_overlap_with_train", False
            elif path == representative:
                reason, keep = "confirmed_group_representative", True
            else:
                reason, keep = f"confirmed_duplicate_within_{split}", False
            frame.loc[i, "analysis_keep"] = keep
            frame.loc[i, "duplicate_reason"] = reason
    frame["training_keep"] = frame["split"].eq("train") & frame["analysis_keep"]
    frame.attrs.update(
        policy="Exact pixels or visually confirmed near matches only; official test preserved; "
               "test > train > pred; conflicting confirmed training labels excluded for review.",
        confirmed_near_pairs=len(confirmed),
        reviewed_distinct_pairs=len(rejected),
    )
    return frame
