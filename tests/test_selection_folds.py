"""Temporal RFECV folds need enough independent validation and class support."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing_core import (  # noqa: E402
    load_data, prepare_data, sample_indices, split_data, temporal_folds,
)
from preprocessing_selection import (  # noqa: E402
    DEFAULT_RFECV_FOLD_POLICY, RFECVFoldPolicy,
    _inner_temporal_folds, evaluate_selection, selection_temporal_folds,
)


def grouped_history(counts, *, delayed=False):
    """A balanced booking stream with whole-date groups of unequal sizes."""
    dates = pd.date_range("2015-07-01", periods=len(counts), freq="D")
    booking = pd.DatetimeIndex(np.repeat(dates.to_numpy(), counts))
    delays = np.resize(np.array([0, 2, 5]), len(booking)) if delayed else 0
    meta = pd.DataFrame({
        "booking_date": booking,
        "outcome_date": booking + pd.to_timedelta(delays, unit="D"),
    })
    # Restarting within each day makes support predictable despite date groups.
    labels = pd.Series(np.concatenate([np.arange(n) % 2 for n in counts]),
                       index=meta.index, dtype=int)
    return meta, labels


class RFECVInnerFoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = RFECVFoldPolicy(
            min_train_rows=24, min_validation_rows=12,
            min_train_per_class=6, min_validation_per_class=3,
        )

    def assert_valid_inner_folds(self, meta, labels, folds, policy):
        previous_train = set()
        validation_rows, validation_dates = set(), set()
        for train, valid in folds:
            train_meta, valid_meta = meta.iloc[train], meta.iloc[valid]
            cutoff = valid_meta.booking_date.min()
            self.assertGreaterEqual(len(train), policy.min_train_rows)
            self.assertGreaterEqual(len(valid), policy.min_validation_rows)
            for label in (0, 1):
                self.assertGreaterEqual(int(labels.iloc[train].eq(label).sum()),
                                        policy.min_train_per_class)
                self.assertGreaterEqual(int(labels.iloc[valid].eq(label).sum()),
                                        policy.min_validation_per_class)
            self.assertLess(train_meta.booking_date.max(), cutoff)
            self.assertLess(train_meta.outcome_date.max(), cutoff)
            self.assertTrue(previous_train.issubset(set(train)))
            self.assertFalse(set(train) & set(valid))
            self.assertFalse(validation_rows & set(valid))
            self.assertFalse(validation_dates & set(valid_meta.booking_date))
            # All bookings sharing a validation date belong to the same fold.
            expected = set(np.flatnonzero(meta.booking_date.isin(valid_meta.booking_date)))
            self.assertEqual(set(valid), expected)
            previous_train = set(train)
            validation_rows.update(valid)
            validation_dates.update(valid_meta.booking_date)
        # A short final date group must be absorbed rather than silently lost.
        first_validation = meta.iloc[folds[0][1]].booking_date.min()
        expected = set(np.flatnonzero(meta.booking_date.ge(first_validation)))
        self.assertEqual(validation_rows, expected)

    def test_five_folds_have_minimum_support_and_purge_unmatured_outcomes(self):
        meta, labels = grouped_history([6] * 30, delayed=True)
        folds = _inner_temporal_folds(meta, labels, policy=self.policy)
        self.assertEqual(len(folds), 5)
        self.assert_valid_inner_folds(meta, labels, folds, self.policy)
        first_train, first_valid = folds[0]
        first_cutoff = meta.iloc[first_valid].booking_date.min()
        pending = meta.booking_date.lt(first_cutoff) & meta.outcome_date.ge(first_cutoff)
        self.assertTrue(pending.any(), "Fixture must exercise outcome-maturity purging.")
        self.assertFalse(set(np.flatnonzero(pending)) & set(first_train))

    def test_unequal_day_counts_and_tiny_tail_remain_whole_and_large_enough(self):
        meta, labels = grouped_history([4] * 10 + [42] + [4] * 30 + [1])
        folds = _inner_temporal_folds(meta, labels, policy=self.policy)
        self.assertEqual(len(folds), 5)
        self.assert_valid_inner_folds(meta, labels, folds, self.policy)
        self.assertIn(len(meta) - 1, folds[-1][1])

    def test_inner_split_count_decreases_only_when_required_by_support(self):
        for n_days, expected_splits in ((20, 5), (11, 3), (9, 2)):
            with self.subTest(expected_splits=expected_splits):
                meta, labels = grouped_history([6] * n_days)
                folds = _inner_temporal_folds(meta, labels, policy=self.policy)
                self.assertEqual(len(folds), expected_splits)
                self.assert_valid_inner_folds(meta, labels, folds, self.policy)

    def test_insufficient_history_raises_instead_of_returning_small_folds(self):
        meta, labels = grouped_history([6] * 7)
        with self.assertRaises(ValueError):
            _inner_temporal_folds(meta, labels, policy=self.policy)

    def test_many_rows_with_one_class_cannot_satisfy_validation_support(self):
        meta, labels = grouped_history([6] * 30)
        labels.iloc[24:] = 1
        with self.assertRaises(ValueError):
            _inner_temporal_folds(meta, labels, policy=self.policy)

    def test_single_minority_training_example_is_insufficient(self):
        meta, labels = grouped_history([6] * 30)
        labels[:] = 1
        labels.iloc[0] = 0
        with self.assertRaises(ValueError):
            _inner_temporal_folds(meta, labels, policy=self.policy)

    def test_reversed_labels_and_unsorted_dates_are_rejected(self):
        meta, labels = grouped_history([6] * 30)
        with self.assertRaises(ValueError):
            _inner_temporal_folds(meta, labels.iloc[::-1], policy=self.policy)
        with self.assertRaises(ValueError):
            _inner_temporal_folds(meta.iloc[::-1], labels.iloc[::-1], policy=self.policy)

    def test_fractional_split_counts_are_rejected_at_policy_construction(self):
        for counts in ((5, 3.5, 2), (5.5, 3, 2), (5, 3, 2.1)):
            with self.subTest(split_counts=counts), self.assertRaises(ValueError):
                RFECVFoldPolicy(split_counts=counts)


class RFECVOuterScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "data/raw/hotel_bookings.csv").is_file():
            raise unittest.SkipTest("Local Hotel Booking Demand CSV is unavailable.")
        X, labels, meta = prepare_data(load_data(ROOT))
        train = split_data(X, labels, meta)["train"]
        sample = sample_indices(meta.loc[train], n=6000, seed=42)
        cls.features = X.loc[sample]
        cls.meta, cls.labels = meta.loc[sample], labels.loc[sample]
        cls.folds = selection_temporal_folds(cls.meta, cls.labels, n_splits=5)

    def test_shared_outer_schedule_starts_later_and_contains_five_folds(self):
        old_folds = temporal_folds(self.meta, n_splits=5)
        old_start = self.meta.iloc[old_folds[0][1]].booking_date.min()
        new_start = self.meta.iloc[self.folds[0][1]].booking_date.min()
        self.assertGreater(new_start, old_start)
        self.assertEqual(len(self.folds), 5)
        seen_dates = set()
        for train, valid in self.folds:
            cutoff = self.meta.iloc[valid].booking_date.min()
            self.assertLess(self.meta.iloc[train].booking_date.max(), cutoff)
            self.assertLess(self.meta.iloc[train].outcome_date.max(), cutoff)
            self.assertFalse(set(train) & set(valid))
            dates = set(self.meta.iloc[valid].booking_date)
            self.assertFalse(seen_dates & dates)
            seen_dates.update(dates)

    def test_every_outer_training_snapshot_supports_reliable_inner_cv(self):
        check = RFECVInnerFoldTests()
        for number, (train, _) in enumerate(self.folds, 1):
            with self.subTest(outer_fold=number):
                meta, labels = self.meta.iloc[train], self.labels.iloc[train]
                inner = _inner_temporal_folds(meta, labels)
                self.assertEqual(len(inner), 5)
                check.assert_valid_inner_folds(meta, labels, inner,
                                              DEFAULT_RFECV_FOLD_POLICY)

    def test_misaligned_outer_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            selection_temporal_folds(self.meta, self.labels.iloc[::-1], n_splits=5)

    def test_outer_boundaries_do_not_consult_labels_outside_first_training_snapshot(self):
        first_train, _ = self.folds[0]
        changed = self.labels.copy()
        outside_first_train = np.ones(len(changed), dtype=bool)
        outside_first_train[first_train] = False
        changed.iloc[np.flatnonzero(outside_first_train)] = (
            1 - changed.iloc[np.flatnonzero(outside_first_train)]
        )
        self.assertTrue(changed.iloc[first_train].equals(self.labels.iloc[first_train]))
        self.assertFalse(changed.equals(self.labels))
        recomputed = selection_temporal_folds(self.meta, changed, n_splits=5)
        for (train, valid), (other_train, other_valid) in zip(self.folds, recomputed):
            np.testing.assert_array_equal(train, other_train)
            np.testing.assert_array_equal(valid, other_valid)

    def assert_rejected_before_fit(self, folds):
        with patch("preprocessing_core.make_pipeline", side_effect=AssertionError(
                "An invalid fold schedule reached estimator fitting.")) as make_pipeline:
            with self.assertRaises(ValueError):
                evaluate_selection(self.features, self.labels, self.meta, folds=folds)
            make_pipeline.assert_not_called()

    def test_old_tiny_inner_fold_schedule_is_rejected_before_any_fit(self):
        self.assert_rejected_before_fit(temporal_folds(self.meta, n_splits=5))

    def test_supplied_fold_indices_are_unique_bounded_integer_vectors(self):
        first_train, first_valid = self.folds[0]
        invalid_indices = {
            "duplicate_train": (np.r_[first_train, first_train[0]], first_valid),
            "duplicate_validation": (first_train, np.r_[first_valid, first_valid[0]]),
            "negative_train": (np.r_[-1, first_train[1:]], first_valid),
            "negative_validation": (first_train, np.r_[-1, first_valid[1:]]),
            "out_of_bounds_train": (np.r_[len(self.meta), first_train[1:]], first_valid),
            "out_of_bounds_validation": (first_train, np.r_[len(self.meta), first_valid[1:]]),
            "fractional_train": (first_train.astype(float) + .5, first_valid),
            "fractional_validation": (first_train, first_valid.astype(float) + .5),
            "matrix_train": (first_train[:, None], first_valid),
            "matrix_validation": (first_train, first_valid[:, None]),
        }
        for reason, first_fold in invalid_indices.items():
            with self.subTest(reason=reason):
                folds = [first_fold, *self.folds[1:]]
                self.assert_rejected_before_fit(folds)

    def test_supplied_validation_cannot_split_a_booking_date(self):
        train, valid = self.folds[0]
        dates = self.meta.iloc[valid].booking_date
        repeated_date = dates.value_counts().loc[lambda counts: counts.gt(1)].index[0]
        to_remove = np.flatnonzero(dates.eq(repeated_date).to_numpy())[0]
        incomplete = np.delete(valid, to_remove)
        self.assert_rejected_before_fit([(train, incomplete), *self.folds[1:]])

    def test_supplied_validation_cannot_skip_a_date_in_its_window(self):
        train, valid = self.folds[0]
        dates = self.meta.iloc[valid].booking_date
        middle_date = dates.unique()[len(dates.unique()) // 2]
        incomplete = valid[dates.ne(middle_date).to_numpy()]
        self.assert_rejected_before_fit([(train, incomplete), *self.folds[1:]])


if __name__ == "__main__":
    unittest.main()
