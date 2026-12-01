"""Duplicate search and filtering invariants on isolated synthetic image fixtures."""
from __future__ import annotations

import itertools
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_duplicates import (build_duplicate_manifest, compute_image_hashes,
                              find_duplicate_pairs)


def records(items):
    """items: (relative path, split, label, integer hash, decoded pixel digest)."""
    return pd.DataFrame([
        {"relative_path": path, "split": split, "class_label": label,
         "phash": f"{value:016x}", "pixel_sha256": digest}
        for path, split, label, value, digest in items
    ], columns=["relative_path", "split", "class_label", "phash", "pixel_sha256"])


class ImageHashTests(unittest.TestCase):
    def test_decoded_identity_ignores_lossless_encoding_but_includes_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pixels = np.arange(17 * 11 * 3, dtype=np.uint8).reshape(11, 17, 3)
            image = Image.fromarray(pixels)
            image.save(folder / "a.png", compress_level=0)
            image.save(folder / "b.png", compress_level=9)
            image.save(folder / "c.bmp")
            Image.fromarray(pixels.reshape(17, 11, 3)).save(folder / "d.png")
            metadata = pd.DataFrame([
                {"path": folder / name, "relative_path": f"train/coast/{name}",
                 "split": "train", "class_label": "coast", "status": "ok"}
                for name in ["a.png", "b.png", "c.bmp", "d.png"]
            ])
            output = compute_image_hashes(metadata)
            self.assertNotEqual((folder / "a.png").read_bytes(), (folder / "b.png").read_bytes())
            self.assertEqual(output.iloc[:3]["pixel_sha256"].nunique(), 1)
            self.assertEqual(output.iloc[:3]["phash"].nunique(), 1)
            self.assertNotEqual(output.iloc[0]["pixel_sha256"], output.iloc[3]["pixel_sha256"])
            self.assertEqual(output["phash"].map(len).tolist(), [16] * 4)

    def test_phash_collision_does_not_prove_pixel_identity_or_trigger_exclusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rows = []
            for name, color in [("a", "red"), ("b", "blue")]:
                path = folder / f"{name}.png"
                Image.new("RGB", (16, 16), color).save(path)
                rows.append({"path": path, "relative_path": f"train/coast/{name}.png",
                             "split": "train", "class_label": "coast", "status": "ok"})
            hashes = compute_image_hashes(pd.DataFrame(rows))
            self.assertEqual(hashes["phash"].nunique(), 1)
            pairs = find_duplicate_pairs(hashes)
            self.assertEqual(len(pairs), 1)
            self.assertFalse(bool(pairs.iloc[0]["pixel_identical"]))
            manifest = build_duplicate_manifest(hashes, pairs)
            self.assertTrue(manifest["analysis_keep"].all())
            self.assertTrue(manifest["review_required"].all())


class DuplicateSearchTests(unittest.TestCase):
    def test_index_matches_brute_force_including_radius_boundaries_and_repeated_hashes(self):
        rng = random.Random(42)
        values = [rng.getrandbits(64) for _ in range(60)]
        base = values[0]
        values += [base, base ^ 1, base ^ 15, base ^ 31, 0, (1 << 64) - 1]
        frame = records([(f"train/coast/{i:03}.png", "train", "coast", value, f"digest{i}")
                         for i, value in enumerate(values)])
        for radius in [0, 1, 4, 5, 64]:
            with self.subTest(radius=radius):
                expected = {
                    (frame.iloc[i]["relative_path"], frame.iloc[j]["relative_path"])
                    for i, j in itertools.combinations(range(len(values)), 2)
                    if (values[i] ^ values[j]).bit_count() <= radius
                }
                actual = find_duplicate_pairs(frame.sample(frac=1, random_state=3), radius)
                observed = set(zip(actual["left_path"], actual["right_path"]))
                self.assertEqual(observed, expected)
                self.assertEqual(len(actual), len(observed))

    def test_empty_inputs_and_invalid_hashes(self):
        empty = records([])
        pairs = find_duplicate_pairs(empty)
        self.assertTrue(pairs.empty)
        self.assertTrue(build_duplicate_manifest(empty, pairs).empty)
        with self.assertRaises(ValueError):
            find_duplicate_pairs(empty, -1)


class DuplicatePolicyTests(unittest.TestCase):
    def test_exact_duplicate_policy_preserves_test_and_filters_train_and_prediction(self):
        frame = records([
            ("train/coast/b.png", "train", "coast", 0, "group_train"),
            ("train/coast/a.png", "train", "coast", 0, "group_train"),
            ("test/coast/a.png", "test", "coast", 1, "group_test"),
            ("test/coast/b.png", "test", "coast", 1, "group_test"),
            ("train/coast/c.png", "train", "coast", 1, "group_test"),
            ("pred/a.png", "pred", pd.NA, 0, "group_train"),
            ("pred/b.png", "pred", pd.NA, 255, "group_pred"),
            ("pred/c.png", "pred", pd.NA, 255, "group_pred"),
        ])
        result = build_duplicate_manifest(frame, find_duplicate_pairs(frame)).set_index("relative_path")
        self.assertTrue(result.loc["train/coast/a.png", "training_keep"])
        self.assertFalse(result.loc["train/coast/b.png", "training_keep"])
        self.assertFalse(result.loc["train/coast/c.png", "training_keep"])
        self.assertTrue(result.loc[result["split"].eq("test"), "analysis_keep"].all())
        self.assertFalse(result.loc["pred/a.png", "analysis_keep"])
        self.assertTrue(result.loc["pred/b.png", "analysis_keep"])
        self.assertFalse(result.loc["pred/c.png", "analysis_keep"])
        shuffled = frame.sample(frac=1, random_state=5)
        again = build_duplicate_manifest(shuffled, find_duplicate_pairs(shuffled)).set_index("relative_path")
        pd.testing.assert_frame_equal(result, again)

    def test_conflicting_confirmed_training_labels_are_excluded_for_review(self):
        frame = records([
            ("train/coast/a.png", "train", "coast", 0, "same"),
            ("train/forest/a.png", "train", "forest", 0, "same"),
        ])
        pairs = find_duplicate_pairs(frame)
        self.assertTrue(pairs["label_conflict"].all())
        manifest = build_duplicate_manifest(frame, pairs)
        self.assertFalse(manifest["training_keep"].any())
        self.assertTrue(manifest["review_required"].all())
        self.assertTrue(manifest["label_conflict"].all())

    def test_near_candidates_are_retained_until_explicit_confirmation(self):
        frame = records([
            ("train/coast/a.png", "train", "coast", 0, "one"),
            ("train/coast/b.png", "train", "coast", 1, "two"),
        ])
        pairs = find_duplicate_pairs(frame)
        initial = build_duplicate_manifest(frame, pairs)
        self.assertTrue(initial["training_keep"].all())
        confirmed = build_duplicate_manifest(frame, pairs, [tuple(frame["relative_path"])])
        self.assertEqual(int(confirmed["training_keep"].sum()), 1)
        self.assertFalse(confirmed["review_required"].any())
        with self.assertRaises(ValueError):
            build_duplicate_manifest(frame, pairs, [("not_present", "also_missing")])

    def test_visually_rejected_matches_do_not_trigger_review_or_exclusion(self):
        frame = records([
            ("train/coast/a.png", "train", "coast", 0, "one"),
            ("train/forest/a.png", "train", "forest", 1, "two"),
        ])
        pairs = find_duplicate_pairs(frame)
        key = tuple(frame['relative_path'])
        result = build_duplicate_manifest(frame, pairs, reviewed_distinct_pairs=[key])
        self.assertTrue(result['training_keep'].all())
        self.assertFalse(result['review_required'].any())
        self.assertFalse(result['label_conflict'].any())
        with self.assertRaises(ValueError):
            build_duplicate_manifest(frame, pairs, [key], [key])
        exact = frame.copy()
        exact['pixel_sha256'] = 'same'
        with self.assertRaises(ValueError):
            build_duplicate_manifest(exact, find_duplicate_pairs(exact),
                                     reviewed_distinct_pairs=[key])

    def test_review_decisions_cannot_conflict_through_a_confirmed_chain(self):
        frame = records([
            ('train/coast/a.png', 'train', 'coast', 0, 'one'),
            ('train/coast/b.png', 'train', 'coast', 1, 'two'),
            ('train/coast/c.png', 'train', 'coast', 2, 'three'),
        ])
        a, b, c = frame['relative_path']
        with self.assertRaisesRegex(ValueError, 'Visual decisions conflict'):
            build_duplicate_manifest(frame, find_duplicate_pairs(frame),
                                     [(a, b), (b, c)], [(a, c)])


if __name__ == "__main__":
    unittest.main()
