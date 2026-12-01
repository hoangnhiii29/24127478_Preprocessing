"""Regression checks on the real local Hotel Booking Demand training sample.

Run from the repository root with:
    python -m unittest discover -s tests -v

The tests intentionally do not assert a desired model score. They check temporal
separation, label isolation, missing/unseen categories and the saved pipeline
contract. If the original CSV is unavailable, the suite reports an explicit skip.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import os
import pickle

# Configure numerical thread pools before importing NumPy/SciPy.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy import sparse
from statsmodels.regression.linear_model import OLS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing_core import (  # noqa: E402
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    CategoricalBlock,
    chronological_sample,
    load_data,
    make_pipeline,
    prepare_data,
    prepare_predictors,
    split_data,
    temporal_folds,
)
from preprocessing_selection import (  # noqa: E402
    DEFAULT_RFECV_FOLD_POLICY, MixedSelector, _inner_temporal_folds, selection_temporal_folds,
)
from preprocessing_diagnostics import mice_reconstruct  # noqa: E402
from preprocessing_workflow import _full_design_vif  # noqa: E402


def as_dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


class PreprocessingRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "data/raw/hotel_bookings.csv").is_file():
            raise unittest.SkipTest("Original data/raw/hotel_bookings.csv is required for real-data tests.")
        cls.raw = load_data(ROOT)
        cls.raw_snapshot = cls.raw.copy(deep=True)
        X, y, meta = prepare_data(cls.raw)
        cls.splits = split_data(X, y, meta)
        train = cls.splits["train"]
        cls.X, cls.y, cls.meta = chronological_sample(
            X.loc[train], y.loc[train], meta.loc[train], n=2000, seed=42,
        )

    def test_prepare_and_pipeline_do_not_mutate_raw_data(self):
        pd.testing.assert_frame_equal(self.raw, self.raw_snapshot)
        feature_snapshot = self.X.copy(deep=True)
        make_pipeline().fit(self.X, self.y)
        pd.testing.assert_frame_equal(self.X, feature_snapshot)
        pd.testing.assert_frame_equal(self.raw, self.raw_snapshot)

    def test_mice_posterior_draws_are_multiple_reproducible_and_preserve_observations(self):
        # Mask actual quantitative training values; no synthetic hotel records
        # or desired imputation/model scores enter this regression check.
        observed_values = self.X[["lead_time", "stays_in_week_nights", "adults", "children"]]
        values = observed_values.dropna().sample(n=200, random_state=13).to_numpy(dtype=float)
        rng = np.random.default_rng(67)
        mask = np.zeros(values.shape, dtype=bool)
        for column in range(values.shape[1]):
            mask[rng.choice(len(values), size=len(values) // 10, replace=False), column] = True
        corrupted = values.copy()
        corrupted[mask] = np.nan
        snapshot = corrupted.copy()
        first = mice_reconstruct(corrupted, n_imputations=5, seed=4242, max_iter=3)
        repeated = mice_reconstruct(corrupted, n_imputations=5, seed=4242, max_iter=3)
        completed = first["completed_datasets"]
        self.assertEqual(completed.shape, (5, *values.shape))
        self.assertEqual(len(set(first["draw_seeds"])), 5)
        self.assertFalse(np.array_equal(completed[0, mask], completed[1, mask]))
        self.assertTrue((first["between_imputation_variance"][mask] > 0).any())
        np.testing.assert_array_equal(completed, repeated["completed_datasets"])
        np.testing.assert_array_equal(completed[:, ~mask], np.tile(values[~mask], (5, 1)))
        np.testing.assert_array_equal(first["point_reconstruction"][~mask], values[~mask])
        self.assertTrue(first["observed_values_preserved"])
        np.testing.assert_equal(corrupted, snapshot)

    def test_deployment_predictors_require_only_initial_booking_fields(self):
        # Reverse both row and raw-column order to test inference's row-preserving
        # contract independently of the time-sorted experimental loader.
        indices = self.X.index[-15:][::-1]
        initial_columns = (
            [name for name in NUMERIC_COLUMNS if name in self.raw.columns]
            + BINARY_COLUMNS + CATEGORICAL_COLUMNS
            + ["arrival_date_month", "arrival_date_day_of_month"]
        )
        initial = self.raw.loc[indices, initial_columns].iloc[:, ::-1].copy(deep=True)
        initial_snapshot = initial.copy(deep=True)
        forbidden = {
            "is_canceled", "reservation_status", "reservation_status_date",
            "assigned_room_type", "booking_changes", "days_in_waiting_list",
            "adr", "required_car_parking_spaces", "total_of_special_requests",
            "arrival_date_week_number",
        }
        self.assertFalse(forbidden & set(initial.columns))
        prepared = prepare_predictors(initial)
        self.assertEqual(list(prepared.index), list(indices))
        self.assertNotIn("outcome_dates", prepared.attrs)
        pd.testing.assert_frame_equal(prepared, self.X.loc[indices])
        pd.testing.assert_frame_equal(initial, initial_snapshot)
        # Target encoding needs maturity metadata while fitting, but inference
        # must work without target, outcome status or an outcome timestamp.
        estimator = make_pipeline(encoding="target").fit(self.X, self.y)
        actual = estimator.predict_proba(prepared)
        expected = estimator.predict_proba(self.X.loc[indices])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_five_outer_folds_purge_future_bookings_and_outcomes(self):
        folds = temporal_folds(self.meta, n_splits=5)
        self.assertEqual(len(folds), 5)
        validation_dates = set()
        for train, valid in folds:
            train_meta, valid_meta = self.meta.iloc[train], self.meta.iloc[valid]
            cutoff = valid_meta.booking_date.min()
            self.assertLess(train_meta.booking_date.max(), cutoff)
            self.assertLess(train_meta.outcome_date.max(), cutoff)
            self.assertFalse(set(train) & set(valid))
            dates = set(valid_meta.booking_date)
            self.assertFalse(validation_dates & dates, "A date group straddles validation folds.")
            validation_dates.update(dates)

    def test_nested_rfecv_folds_preserve_point_in_time_separation(self):
        # The earliest outer history is the most difficult nested-split case:
        # most of its reconstructed early bookings have only canceled outcomes.
        outer_train, _ = selection_temporal_folds(self.meta, self.y, n_splits=5)[0]
        meta, labels = self.meta.iloc[outer_train], self.y.iloc[outer_train]
        folds = _inner_temporal_folds(meta, labels, n_splits=5)
        self.assertEqual(len(folds), 5)
        for train, valid in folds:
            cutoff = meta.iloc[valid].booking_date.min()
            self.assertLess(meta.iloc[train].booking_date.max(), cutoff)
            self.assertLess(meta.iloc[train].outcome_date.max(), cutoff)
            self.assertEqual(labels.iloc[train].nunique(), 2)
            self.assertGreaterEqual(len(train), DEFAULT_RFECV_FOLD_POLICY.min_train_rows)
            self.assertGreaterEqual(len(valid), DEFAULT_RFECV_FOLD_POLICY.min_validation_rows)
            self.assertGreaterEqual(labels.iloc[train].value_counts().min(),
                                    DEFAULT_RFECV_FOLD_POLICY.min_train_per_class)
            self.assertEqual(labels.iloc[valid].nunique(), 2)
            self.assertGreaterEqual(labels.iloc[valid].value_counts().min(),
                                    DEFAULT_RFECV_FOLD_POLICY.min_validation_per_class)

    def test_all_encoders_handle_missing_and_unseen_values(self):
        probe = self.X.iloc[-12:].copy(deep=True)
        probe.loc[probe.index[:4], "children"] = np.nan
        for column in ["country", "agent", "company", "meal", "hotel"]:
            probe[column] = probe[column].astype(object)
            probe.loc[probe.index[:4], column] = np.nan
            probe.loc[probe.index[4:8], column] = "__previously_unseen_category__"
        for encoding in ["onehot", "ordinal", "target", "binary", "frequency"]:
            with self.subTest(encoding=encoding):
                estimator = make_pipeline(encoding=encoding)
                estimator.fit(self.X, self.y)
                with warnings.catch_warnings():
                    # Expected behavior for dropped-reference OHE: unseen values
                    # produce a documented all-zero categorical indicator block.
                    warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
                    matrix = estimator.named_steps["preprocess"].transform(probe)
                    probabilities = estimator.predict_proba(probe)
                self.assertTrue(np.isfinite(as_dense(matrix)).all())
                self.assertEqual(probabilities.shape, (len(probe), 2))
                self.assertTrue(np.isfinite(probabilities).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_temporal_target_crossfit_ignores_latest_block_labels(self):
        categorical = self.X[CATEGORICAL_COLUMNS].copy()
        dates = pd.Index(self.meta.booking_date.unique()).sort_values()
        final_block = np.array_split(dates.to_numpy(), 5)[-1]
        final_rows = self.meta.booking_date.isin(final_block).to_numpy()
        modified_labels = self.y.copy()
        modified_labels.iloc[np.flatnonzero(final_rows)] = 1 - modified_labels.iloc[np.flatnonzero(final_rows)]
        self.assertTrue((modified_labels != self.y).any())
        original_encoder = CategoricalBlock(encoding="target")
        perturbed_encoder = CategoricalBlock(encoding="target")
        original = original_encoder.fit_transform(categorical, self.y)
        perturbed = perturbed_encoder.fit_transform(categorical, modified_labels)
        # The last block is never reference history for another block. Changing
        # its labels therefore must not change ANY cross-fitted training value.
        np.testing.assert_allclose(original, perturbed, rtol=0, atol=0)

    def test_chi_square_selection_preserves_numeric_and_binary_blocks(self):
        preprocess = make_pipeline().named_steps["preprocess"]
        matrix = preprocess.fit_transform(self.X, self.y)
        names = np.asarray(preprocess.get_feature_names_out(), dtype=str)
        selector = MixedSelector(
            method="chi2", k=10, n_numeric=len(NUMERIC_COLUMNS),
            n_binary=len(BINARY_COLUMNS), random_state=42,
        ).fit(matrix, self.y)
        support = selector.get_support()
        protected = np.char.startswith(names, "numeric__") | np.char.startswith(names, "binary__")
        self.assertTrue(support[protected].all())
        self.assertEqual(int(support[~protected].sum()), min(10, int((~protected).sum())))
        self.assertEqual(selector.transform(matrix).shape[1], int(support.sum()))
        np.testing.assert_array_equal(selector.get_feature_names_out(names), names[support])

    def test_pickle_roundtrip_preserves_pipeline_predictions(self):
        estimator = make_pipeline(
            selection=MixedSelector(method="chi2", k=10,
                                    n_numeric=len(NUMERIC_COLUMNS), n_binary=len(BINARY_COLUMNS)),
        ).fit(self.X, self.y)
        probe = self.X.iloc[-20:]
        expected = estimator.predict_proba(probe)
        with tempfile.TemporaryDirectory(prefix="hotel_preprocessing_test_") as directory:
            artifact = Path(directory) / "pipeline.pkl"
            with artifact.open("wb") as stream:
                pickle.dump(estimator, stream, protocol=pickle.HIGHEST_PROTOCOL)
            with artifact.open("rb") as stream:
                reloaded = pickle.load(stream)
            np.testing.assert_allclose(reloaded.predict_proba(probe), expected, rtol=0, atol=0)
            np.testing.assert_array_equal(
                estimator[:-1].get_feature_names_out(), reloaded[:-1].get_feature_names_out(),
            )


class VarianceInflationTests(unittest.TestCase):
    def test_full_design_vif_matches_auxiliary_ols_and_handles_dependence(self):
        # This small synthetic matrix tests linear algebra only. It is not an
        # experiment or a substitute for the real Hotel Booking Demand dataset.
        rng = np.random.default_rng(42)
        first, independent = rng.normal(size=(2, 200))
        values = np.column_stack([first, 3 + 2 * first, independent, np.ones(200)])
        result = _full_design_vif(values)
        self.assertTrue(np.isinf(result["vif"][:2]).all())
        self.assertTrue(np.isnan(result["vif"][3]))
        self.assertFalse(result["varying"][3])
        self.assertEqual(result["rank"], 2)
        # The third column remains identifiable even though the other two
        # are affine duplicates. Its auxiliary regression needs an intercept.
        auxiliary = np.column_stack([np.ones(200), values[:, :2]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_squared = OLS(independent, auxiliary).fit().rsquared
        np.testing.assert_allclose(result["vif"][2], 1 / (1 - r_squared), rtol=1e-10)
        # Centering and scaling do not change VIF or constant-column status.
        transformed = values * np.array([-3., .25, 4., 8.]) + np.array([11., -7., 21., 3.])
        np.testing.assert_allclose(
            _full_design_vif(transformed)["vif"], result["vif"],
            rtol=1e-10, atol=1e-12, equal_nan=True,
        )
        # Check the nonsingular inverse-correlation case using direct OLS.
        full_rank = _full_design_vif(values[:, [0, 2]])
        for position in range(2):
            target = values[:, [0, 2][position]]
            other = values[:, [0, 2][1 - position]]
            r_squared = OLS(target, np.column_stack([np.ones(200), other])).fit().rsquared
            np.testing.assert_allclose(full_rank["vif"][position], 1 / (1 - r_squared), rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
