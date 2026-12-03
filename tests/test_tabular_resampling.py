"""Focused leakage and counting checks for the class-resampling supplement."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing_core import BINARY_COLUMNS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, make_pipeline
from tabular_resampling import (METHODS, AuditedSampler, evaluate_resampling_candidate,
                                make_resampling_pipeline, resampling_experiment)


CONFIGURATION = {
    "imputation": "median", "scaling": "minmax", "encoding": "onehot",
    "company": "category", "country": "unknown", "outlier": "none", "selection": None,
}


def fixture(n=240):
    """Mixed predictor schema with overlapping classes, not actual hotel records."""
    features, labels = make_classification(n_samples=n, n_features=4, n_informative=3,
        n_redundant=0, weights=[.72, .28], class_sep=.6, random_state=17)
    rng = np.random.default_rng(29)
    X = pd.DataFrame({column: features[:, position % 4] + 10 + position
                      for position, column in enumerate(NUMERIC_COLUMNS)})
    for column in BINARY_COLUMNS:
        X[column] = rng.integers(0, 2, n)
    for column in CATEGORICAL_COLUMNS:
        X[column] = rng.choice(["a", "b", "c"], n)
    X.loc[:3, "children"] = np.nan
    X.loc[:3, "company"] = np.nan
    return X, pd.Series(labels, index=X.index, name="is_canceled")


class TabularResamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = fixture()
        cls.Xtrain, cls.ytrain = X.iloc[:180].copy(), y.iloc[:180].copy()
        cls.Xeval, cls.yeval = X.iloc[180:].copy(), y.iloc[180:].copy()

    def test_actual_sampler_counts_match_returned_labels_and_adasyn_reference(self):
        X, y = make_classification(n_samples=200, n_features=3, n_informative=2,
            n_redundant=0, weights=[.73, .27], class_sep=.6, random_state=9)
        snapshot = X.copy()
        for method in METHODS:
            with self.subTest(method=method):
                sampler = AuditedSampler(method, 42)
                output, target = sampler.fit_resample(X, y)
                np.testing.assert_array_equal(sampler.before_counts_, np.bincount(y, minlength=2))
                np.testing.assert_array_equal(sampler.after_counts_, np.bincount(target, minlength=2))
                self.assertEqual(output.shape[0], int(sampler.after_counts_.sum()))
                np.testing.assert_array_equal(X, snapshot)
                if method == "adasyn":
                    expected_X, expected_y = ADASYN(n_neighbors=5, random_state=42).fit_resample(X, y)
                    np.testing.assert_allclose(output, expected_X)
                    np.testing.assert_array_equal(target, expected_y)
                elif method == "smote":
                    self.assertEqual(sampler.after_counts_[0], sampler.after_counts_[1])
                elif method == "random_under":
                    np.testing.assert_array_equal(sampler.after_counts_, [np.bincount(y).min()] * 2)
                else:
                    np.testing.assert_array_equal(output, X)
                    np.testing.assert_array_equal(target, y)

    def test_preprocessing_and_resampling_fit_only_training_then_skip_sampler_at_inference(self):
        probe = self.Xeval.copy()
        probe.loc[:, "lead_time"] = 1e6
        probe.loc[:, "country"] = "eval_only_country"
        train_snapshot, probe_snapshot = self.Xtrain.copy(deep=True), probe.copy(deep=True)
        pipeline = make_resampling_pipeline("smote", CONFIGURATION)
        sampler = pipeline.named_steps["resample"]
        with patch.object(sampler, "fit_resample", wraps=sampler.fit_resample) as resample:
            pipeline.fit(self.Xtrain, self.ytrain)
            before = sampler.after_counts_.copy()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
                probability = pipeline.predict_proba(probe)
                pipeline.predict_proba(probe.iloc[:3])
            self.assertEqual(resample.call_count, 1)
            self.assertEqual(sampler.input_rows_, len(self.ytrain))
            np.testing.assert_array_equal(sampler.after_counts_, before)
        prep = pipeline.named_steps["preprocess"]
        scaler = prep.named_transformers_["numeric"].named_steps["scale"]
        self.assertEqual(scaler.data_max_[NUMERIC_COLUMNS.index("lead_time")], self.Xtrain.lead_time.max())
        categories = prep.named_transformers_["categorical"].encoder_.categories_
        self.assertFalse(any("eval_only_country" in levels for levels in categories))
        self.assertEqual(probability.shape, (len(probe), 2))
        self.assertTrue(np.isfinite(probability).all())
        pd.testing.assert_frame_equal(self.Xtrain, train_snapshot)
        pd.testing.assert_frame_equal(probe, probe_snapshot)

    def test_baseline_matches_original_pipeline_and_metrics_use_unchanged_evaluation_labels(self):
        expected = make_pipeline(**CONFIGURATION, random_state=42).fit(self.Xtrain, self.ytrain)
        probability = expected.predict_proba(self.Xeval)[:, 1]
        row, predictions, per_class = evaluate_resampling_candidate("none", CONFIGURATION,
            self.Xtrain, self.ytrain, self.Xeval, self.yeval)
        np.testing.assert_allclose(predictions.probability, probability, rtol=0, atol=0)
        self.assertEqual(predictions.record_id.tolist(), self.Xeval.index.tolist())
        np.testing.assert_array_equal(predictions.is_canceled, self.yeval)
        self.assertEqual(row["eval_class_0"], int(self.yeval.eq(0).sum()))
        self.assertEqual(row["eval_class_1"], int(self.yeval.eq(1).sum()))
        self.assertEqual(row["f1_macro"], f1_score(self.yeval, probability >= .5,
            labels=[0, 1], average="macro", zero_division=0))
        self.assertEqual(set(per_class.class_label), {"0", "1"})

    def test_evaluation_labels_cannot_change_training_or_predicted_probabilities(self):
        first, probabilities, _ = evaluate_resampling_candidate("adasyn", CONFIGURATION,
            self.Xtrain, self.ytrain, self.Xeval, self.yeval)
        second, changed, _ = evaluate_resampling_candidate("adasyn", CONFIGURATION,
            self.Xtrain, self.ytrain, self.Xeval, 1 - self.yeval)
        np.testing.assert_allclose(probabilities.probability, changed.probability, rtol=0, atol=0)
        self.assertEqual(first["resampled_rows"], second["resampled_rows"])
        self.assertEqual(first["after_class_1"], second["after_class_1"])

    def test_invalid_methods_labels_and_overlapping_or_misaligned_ids_fail(self):
        for method, labels in [("bogus", self.ytrain), ("smote", np.zeros(180)),
                               ("smote", self.ytrain.iloc[:-1])]:
            with self.subTest(method=method), self.assertRaises(ValueError):
                AuditedSampler(method).fit_resample(self.Xtrain, labels)
        for Xeval, yeval in [(self.Xtrain.iloc[:10], self.ytrain.iloc[:10]),
                            (self.Xeval, self.yeval.rename(index=lambda i: i + 1))]:
            with self.assertRaises(ValueError):
                evaluate_resampling_candidate("none", CONFIGURATION,
                    self.Xtrain, self.ytrain, Xeval, yeval)

    def test_temporal_experiment_resamples_each_fit_side_and_preserves_test_membership(self):
        X, y = fixture()
        dates = pd.Series(pd.Timestamp("2015-08-01") + pd.to_timedelta(np.arange(240) // 2, unit="D"), index=X.index)
        dates.iloc[180:] = pd.Timestamp("2016-07-01") + pd.to_timedelta(np.arange(60), unit="D")
        meta = pd.DataFrame({"booking_date": dates, "outcome_date": dates + pd.Timedelta(days=1)})
        splits = {"train": X.index[:180], "test": X.index[180:]}
        schedule = pd.DataFrame([
            {"fold": 1, "validation_booking_min": "2015-09-01", "validation_booking_max": "2015-09-14"},
            {"fold": 2, "validation_booking_min": "2015-09-15", "validation_booking_max": "2015-09-28"},
        ])
        original_X, original_y = X.copy(deep=True), y.copy(deep=True)
        calls = []
        real_evaluate = evaluate_resampling_candidate
        def evaluate(method, configuration, Xtrain, ytrain, Xeval, yeval, seed):
            self.assertTrue(Xtrain.index.intersection(Xeval.index).empty)
            cutoff = meta.loc[Xeval.index, "booking_date"].min()
            self.assertLess(meta.loc[Xtrain.index, "booking_date"].max(), cutoff)
            self.assertLess(meta.loc[Xtrain.index, "outcome_date"].max(), cutoff)
            calls.append((method, Xtrain.index.copy(), Xeval.index.copy()))
            return real_evaluate(method, configuration, Xtrain, ytrain, Xeval, yeval, seed)
        with patch("tabular_resampling.evaluate_resampling_candidate", side_effect=evaluate), redirect_stdout(io.StringIO()):
            result = resampling_experiment(X, y, meta, splits, schedule, CONFIGURATION)
        self.assertEqual(len(calls), 2 * len(METHODS) + len(METHODS))
        folds = result["resampling_cv_folds.csv"]
        self.assertEqual(folds.groupby("fold").eval_rows.nunique().tolist(), [1, 1])
        predictions = result["resampling_test_predictions.csv"]
        for method, group in predictions.groupby("method"):
            self.assertEqual(group.record_id.tolist(), splits["test"].tolist())
            np.testing.assert_array_equal(group.is_canceled, y.loc[splits["test"]])
        pd.testing.assert_frame_equal(X, original_X)
        pd.testing.assert_series_equal(y, original_y)

    def test_experiment_rejects_original_train_test_id_overlap(self):
        X, y = fixture()
        meta = pd.DataFrame({"booking_date": pd.Timestamp("2015-08-01"),
                             "outcome_date": pd.Timestamp("2015-08-02")}, index=X.index)
        with self.assertRaisesRegex(ValueError, "overlap"):
            resampling_experiment(X, y, meta, {"train": X.index[:180], "test": X.index[170:]},
                                  pd.DataFrame(), CONFIGURATION)

    def test_adasyn_zero_allocation_is_explicitly_unavailable_without_fallback(self):
        from tabular_resampling import ResamplingUnavailable
        # One requested synthetic observation is rounded to zero across many
        # overlapping minority neighborhoods. This is a genuine library case,
        # not a fabricated failure or an assertion about a desired model score.
        X = np.random.default_rng(31).normal(size=(199, 4))
        y = np.r_[np.zeros(100, dtype=int), np.ones(99, dtype=int)]
        sampler = AuditedSampler("adasyn", 42)
        with self.assertRaisesRegex(ResamplingUnavailable, "No samples will be generated"):
            sampler.fit_resample(X, y)
        self.assertFalse(hasattr(sampler, "after_counts_"))
        np.testing.assert_array_equal(sampler.before_counts_, [100, 99])
        with patch("tabular_resampling.ADASYN.fit_resample", side_effect=ValueError("invalid distance shape")):
            with self.assertRaises(ValueError) as error:
                AuditedSampler("adasyn", 42).fit_resample(X, y)
            self.assertNotIsInstance(error.exception, ResamplingUnavailable)

    def test_unavailable_cv_adasyn_keeps_missing_metrics_and_does_not_substitute_a_sampler(self):
        from tabular_resampling import ResamplingUnavailable
        X, y = fixture()
        dates = pd.Series(pd.Timestamp("2015-08-01") + pd.to_timedelta(np.arange(240) // 2, unit="D"), index=X.index)
        dates.iloc[180:] = pd.Timestamp("2016-07-01") + pd.to_timedelta(np.arange(60), unit="D")
        meta = pd.DataFrame({"booking_date": dates, "outcome_date": dates + pd.Timedelta(days=1)})
        folds = [(1, np.arange(60), np.arange(60, 90))]
        windows = pd.DataFrame([{"fold": 1, "train_rows": 60, "validation_rows": 30}])
        calls = []
        real_evaluate = evaluate_resampling_candidate
        def evaluate(method, configuration, Xtrain, ytrain, Xeval, yeval, seed):
            calls.append((method, len(Xtrain)))
            if method == "adasyn" and len(Xtrain) == 60:
                raise ResamplingUnavailable("No samples will be generated with the provided ratio settings.")
            return real_evaluate(method, configuration, Xtrain, ytrain, Xeval, yeval, seed)
        with patch("tabular_resampling.full_history_windows", return_value=(folds, windows)), \
                patch("tabular_resampling.evaluate_resampling_candidate", side_effect=evaluate), \
                redirect_stdout(io.StringIO()):
            tables = resampling_experiment(X, y, meta,
                {"train": X.index[:180], "test": X.index[180:]}, pd.DataFrame(), CONFIGURATION)
        cv = tables["resampling_cv_folds.csv"]
        unavailable = cv.loc[cv.method.eq("adasyn")].iloc[0]
        self.assertEqual(unavailable.status, "not_estimable")
        self.assertIn("No samples will be generated", unavailable.reason)
        self.assertTrue(pd.isna(unavailable.f1_macro))
        self.assertTrue(pd.isna(unavailable.roc_auc))
        paired = tables["resampling_cv_paired.csv"]
        self.assertFalse(paired.method.eq("adasyn").any())
        summary = tables["resampling_cv_summary.csv"].set_index("method")
        self.assertEqual(summary.loc["adasyn", "attempted_folds"], 1)
        self.assertEqual(summary.loc["adasyn", "evaluated_folds"], 0)
        self.assertTrue(pd.isna(summary.loc["adasyn", "f1_macro_mean"]))
        self.assertEqual(calls.count(("adasyn", 60)), 1)
        self.assertEqual(calls.count(("smote", 60)), 1)
        self.assertEqual(set(tables["resampling_test_metrics.csv"].method), set(METHODS))

    def test_invalid_test_chronology_fails_before_any_cv_or_test_fitting(self):
        X, y = fixture()
        dates = pd.Series(pd.Timestamp("2015-08-01"), index=X.index)
        dates.iloc[180:] = pd.Timestamp("2016-07-01")
        dates.iloc[180] = pd.Timestamp("2016-06-30")
        meta = pd.DataFrame({"booking_date": dates, "outcome_date": dates + pd.Timedelta(days=1)})
        with patch("tabular_resampling.evaluate_resampling_candidate") as fit:
            with self.assertRaisesRegex(ValueError, "chronologically disjoint"):
                resampling_experiment(X, y, meta,
                    {"train": X.index[:180], "test": X.index[180:]}, pd.DataFrame(), CONFIGURATION)
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
