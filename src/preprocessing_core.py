"""Leakage-aware, reusable preprocessing for the Hotel Booking Demand chapter.

All estimators learn from their fit input only. Date metadata is carried in
``DataFrame.attrs`` for temporal target cross-fitting, never as model columns.
"""
from __future__ import annotations

import calendar
from io import BytesIO
import os
from pathlib import Path
import tempfile
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, StandardScaler, RobustScaler,
                                   QuantileTransformer, OneHotEncoder,
                                   OrdinalEncoder)

SEED = 42
TRAIN_END = pd.Timestamp("2016-01-01")
VALIDATION_END = pd.Timestamp("2016-07-01")
DATASET_PAGE = "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand"
DATASET_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/jessemostipak/hotel-booking-demand"
RAW_COLUMNS = tuple("""hotel is_canceled lead_time arrival_date_year arrival_date_month
arrival_date_week_number arrival_date_day_of_month stays_in_weekend_nights stays_in_week_nights
adults children babies meal country market_segment distribution_channel is_repeated_guest
previous_cancellations previous_bookings_not_canceled reserved_room_type assigned_room_type
booking_changes deposit_type agent company days_in_waiting_list customer_type adr
required_car_parking_spaces total_of_special_requests reservation_status reservation_status_date""".split())
NUMERIC_COLUMNS = [
    "lead_time", "arrival_date_year", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "previous_cancellations", "previous_bookings_not_canceled",
    "arrival_month_sin", "arrival_month_cos", "arrival_dow_sin",
    "arrival_dow_cos", "booking_month_sin", "booking_month_cos",
]
BINARY_COLUMNS = ["is_repeated_guest"]
CATEGORICAL_COLUMNS = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "agent", "company", "customer_type",
]
EXCLUSION_REASONS = {
    "is_canceled": "Prediction target; never a predictor.",
    "reservation_status": "Final status directly reveals the target.",
    "reservation_status_date": "Outcome timestamp, used only to assess label maturity.",
    "assigned_room_type": "Room assignment can change after booking creation.",
    "booking_changes": "Counts changes made after the booking was created.",
    "days_in_waiting_list": "Realized waiting time is unavailable at creation.",
    "adr": "Final recorded average daily rate may reflect later amendments; no initial snapshot.",
    "required_car_parking_spaces": "Requests may change later; initial snapshot unavailable.",
    "total_of_special_requests": "Requests may be added after creation; initial snapshot unavailable.",
    "arrival_date_month": "Replaced by known-at-booking cyclic month features.",
    "arrival_date_week_number": "Redundant calendar code; month/day-of-week cyclic features retained.",
    "arrival_date_day_of_month": "Used to construct arrival date and cyclic day-of-week features.",
}


def ensure_dataset(root=None):
    """Return the existing CSV, or download and validate the public Kaggle copy.

    Existing files are never changed. The ZIP is inspected in memory; only its
    uniquely named ``hotel_bookings.csv`` member is read, never ``extractall``.
    A new CSV is installed atomically using an exclusive hard link, preventing a
    concurrent download from replacing a file that appeared after the first check.
    The notebook records SHA-256 separately because CSV line endings may differ
    across legitimate public copies.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    destination = root / "data/raw/hotel_bookings.csv"
    if destination.is_file():
        return destination
    temporary_path = None
    try:
        request = urllib.request.Request(
            DATASET_DOWNLOAD, headers={"User-Agent": "HotelBookingAcademicProject/1.0"})
        max_download_bytes = 100 * 1024 * 1024
        with urllib.request.urlopen(request, timeout=120) as response:
            archive_bytes = response.read(max_download_bytes + 1)
        if len(archive_bytes) > max_download_bytes:
            raise ValueError("The download exceeds the expected archive size limit.")
        with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
            members = [member for member in archive.infolist()
                       if not member.is_dir()
                       and Path(member.filename.replace("\\", "/")).name == "hotel_bookings.csv"]
            if len(members) != 1:
                raise ValueError("The archive must contain exactly one hotel_bookings.csv.")
            if members[0].file_size > 64 * 1024 * 1024:
                raise ValueError("The uncompressed CSV exceeds the expected size limit.")
            csv_bytes = archive.read(members[0])
        downloaded = pd.read_csv(BytesIO(csv_bytes))
        if downloaded.shape != (119390, 32) or tuple(downloaded.columns) != RAW_COLUMNS:
            raise ValueError("The downloaded CSV does not match the expected 119390-row, 32-column dataset.")
        if downloaded.is_canceled.isna().any() or set(downloaded.is_canceled.unique()) != {0, 1}:
            raise ValueError("The downloaded cancellation target must be complete and binary.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="wb", prefix="hotel_bookings_", suffix=".part",
                                         dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(csv_bytes)
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            os.link(temporary_path, destination)
        except FileExistsError:
            # Another preparation process won the race; preserve its existing CSV.
            if not destination.is_file():
                raise
        return destination
    except Exception as error:
        raise RuntimeError(
            "Automatic dataset preparation failed. Download hotel_bookings.csv from "
            f"{DATASET_PAGE}, place it at {destination}, and rerun. "
            "Kaggle may require authentication or a browser download in your environment. "
            f"Cause: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_data(root=None):
    """Use the EDA's root/notebook-relative local CSV convention."""
    candidates = ([Path(root) / "data/raw/hotel_bookings.csv"] if root else [])
    candidates += [Path("data/raw/hotel_bookings.csv"),
                   Path("../data/raw/hotel_bookings.csv"),
                   Path(__file__).resolve().parents[1] / "data/raw/hotel_bookings.csv"]
    for candidate in candidates:
        if candidate.is_file():
            return pd.read_csv(candidate)
    raise FileNotFoundError("Place the original Hotel Booking Demand CSV at data/raw/hotel_bookings.csv.")


def prepare_predictors(raw):
    """Build deployment predictors from initial booking fields, in input order.

    Neither the target nor any excluded post-booking field is required or read.
    Booking dates are metadata only; an inference call needs no outcome dates.
    """
    months = {name: number for number, name in enumerate(calendar.month_name) if name}
    month = raw["arrival_date_month"].map(months)
    arrival = pd.to_datetime(dict(year=raw.arrival_date_year, month=month,
                                  day=raw.arrival_date_day_of_month), errors="raise")
    booking = arrival - pd.to_timedelta(raw.lead_time, unit="D")
    if not (arrival >= booking).all():
        raise ValueError("Invalid arrival date or lead_time prevents booking-date reconstruction.")
    keep = [c for c in NUMERIC_COLUMNS if c in raw] + BINARY_COLUMNS + CATEGORICAL_COLUMNS
    features = raw[keep].copy(deep=True)
    for name, values, period in [("arrival_month", month, 12),
                                  ("arrival_dow", arrival.dt.day_of_week, 7),
                                  ("booking_month", booking.dt.month, 12)]:
        features[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
        features[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
    features = features[NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS]
    features.attrs["booking_dates"] = booking
    return features


def prepare_data(raw):
    """Return independent features, target, and evaluation metadata, time sorted.

    ``prepare_predictors`` is the outcome-free deployment entry point; this
    wrapper adds labels and timestamps exclusively for experimental evaluation.
    """
    features = prepare_predictors(raw)
    booking = features.attrs["booking_dates"]
    arrival = booking + pd.to_timedelta(raw.lead_time, unit="D")
    outcome = pd.to_datetime(raw.reservation_status_date, errors="raise")
    meta = pd.DataFrame({"arrival_date": arrival, "booking_date": booking,
                         "outcome_date": outcome}, index=raw.index)
    if not (outcome >= booking).all():
        raise ValueError("Outcome precedes booking date; investigate before chronological evaluation.")
    order = meta.sort_values("booking_date", kind="stable").index
    features, meta = features.loc[order], meta.loc[order]
    target = raw.loc[order, "is_canceled"].astype(int).copy()
    features.attrs["booking_dates"] = meta.booking_date
    features.attrs["outcome_dates"] = meta.outcome_date
    return features, target, meta


def split_data(X, y, meta):
    """Return row labels for two mature development snapshots and final test."""
    return {
        "train": meta.index[(meta.booking_date < TRAIN_END) & (meta.outcome_date < TRAIN_END)],
        "validation": meta.index[(meta.booking_date >= TRAIN_END) &
                                  (meta.booking_date < VALIDATION_END) &
                                  (meta.outcome_date < VALIDATION_END)],
        "test": meta.index[meta.booking_date >= VALIDATION_END],
    }


def split_summary(y, meta, splits):
    rows = []
    for name, indices in splits.items():
        part = meta.loc[indices]
        rows.append({"split": name, "rows": len(indices),
                     "canceled_fraction": y.loc[indices].mean(),
                     "booking_min": part.booking_date.min(), "booking_max": part.booking_date.max(),
                     "outcome_max": part.outcome_date.max()})
    return pd.DataFrame(rows).set_index("split")


def sample_indices(meta, n=12000, seed=SEED):
    """Uniform row sample returned in booking-date order; no labels are consulted."""
    if len(meta) <= n:
        return meta.sort_values("booking_date", kind="stable").index
    chosen = np.random.default_rng(seed).choice(len(meta), size=n, replace=False)
    return meta.iloc[np.sort(chosen)].sort_values("booking_date", kind="stable").index


def chronological_sample(X, y, meta, n=12000, seed=SEED):
    indices = sample_indices(meta, n=n, seed=seed)
    return X.loc[indices].copy(), y.loc[indices].copy(), meta.loc[indices].copy()


def temporal_folds(meta, n_splits=5, min_initial_mature=500, *, validation_start=None):
    """Expanding date-group folds with outcome-maturity purging.

    The history is left truncated: noncancelled stays are only observed starting
    July 2015. Reserve an initial period until at least ``min_initial_mature``
    outcomes are available and the first check-out is in the past. This rule uses
    dates only, never target values. Date groups never straddle a fold boundary.
    ``validation_start`` can postpone evaluation while retaining earlier history
    for training; it never admits bookings or outcomes from after a cutoff.
    """
    ordered = meta.sort_values("booking_date", kind="stable")
    unique_dates = pd.Index(ordered.booking_date.unique()).sort_values()
    # Hotel operation history before July 2015 has only observed cancellations.
    # A fixed warm-up date reflects the dataset's documented arrival coverage.
    earliest = max(pd.Timestamp("2015-07-15"), ordered.booking_date.min())
    if validation_start is not None:
        earliest = max(earliest, pd.Timestamp(validation_start))
    start = None
    for date in unique_dates[unique_dates >= earliest]:
        mature = (ordered.booking_date < date) & (ordered.outcome_date < date)
        if mature.sum() >= min_initial_mature:
            start = date
            break
    if start is None:
        raise ValueError("Not enough mature initial history for chronological folds.")
    remaining = ordered.loc[ordered.booking_date >= start, "booking_date"]
    boundaries = [start]
    for fraction in np.arange(1, n_splits) / n_splits:
        boundary = remaining.iloc[min(int(fraction * len(remaining)), len(remaining) - 1)]
        if boundary <= boundaries[-1]:
            raise ValueError("Insufficient distinct dates for requested temporal folds.")
        boundaries.append(boundary)
    boundaries.append(remaining.max() + pd.Timedelta(days=1))
    folds = []
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        train = np.flatnonzero(((meta.booking_date < lower) & (meta.outcome_date < lower)).to_numpy())
        validation = np.flatnonzero(((meta.booking_date >= lower) & (meta.booking_date < upper)).to_numpy())
        if not len(train) or not len(validation):
            raise ValueError("Empty fold after outcome-maturity purging.")
        folds.append((train, validation))
    return folds


class ScaledNumericImputer(TransformerMixin, BaseEstimator):
    """Numeric imputation in standardized distance space, returned in raw units.

    KNN reference sets are deterministically capped at 2,500 training rows.
    IterativeImputer is a single deterministic chained-equations reconstruction,
    not a pooled multiple-imputation inferential analysis.
    """
    def __init__(self, strategy="median", max_reference=2500, random_state=SEED):
        self.strategy = strategy
        self.max_reference = max_reference
        self.random_state = random_state

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns if hasattr(X, "columns")
                                            else [f"x{i}" for i in range(np.asarray(X).shape[1])], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        values = np.asarray(X, dtype=float)
        self.all_missing_ = np.isnan(values).all(axis=0)
        scale_reference = values.copy()
        scale_reference[:, self.all_missing_] = 0.
        self.scaler_ = StandardScaler().fit(scale_reference)
        scaled = self.scaler_.transform(values)
        strategy = "most_frequent" if self.strategy == "mode" else self.strategy
        if strategy.startswith("knn"):
            neighbors = int(strategy.replace("knn", "").replace("_", ""))
            self.imputer_ = KNNImputer(n_neighbors=neighbors, keep_empty_features=True)
            if len(scaled) > self.max_reference:
                selected = np.random.default_rng(self.random_state).choice(
                    len(scaled), self.max_reference, replace=False)
                scaled = scaled[np.sort(selected)]
        elif strategy == "iterative":
            self.imputer_ = IterativeImputer(random_state=self.random_state, max_iter=10,
                                             tol=1e-3, sample_posterior=False,
                                             keep_empty_features=True, skip_complete=True)
        elif strategy in {"mean", "median", "most_frequent"}:
            self.imputer_ = SimpleImputer(strategy=strategy, keep_empty_features=True)
        else:
            raise ValueError(f"Unknown numeric imputation: {strategy}")
        self.imputer_.fit(scaled)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        result = self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(values)))
        # Preserve observations exactly, including count-valued zeros. The
        # standardize/inverse-standardize round trip is needed only for imputes.
        observed = ~np.isnan(values)
        result[observed] = values[observed]
        # Chained conditional regressions can predict negative counts; the
        # physical nonnegative constraint applies only to missing cells.
        for column, name in enumerate(self.feature_names_in_):
            if name in {"lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
                        "adults", "children", "babies", "previous_cancellations",
                        "previous_bookings_not_canceled"}:
                missing = np.isnan(values[:, column])
                result[missing, column] = np.maximum(result[missing, column], 0)
        return result

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


def _as_strings(frame):
    result = frame.copy()
    for column in result:
        if column in {"agent", "company"}:
            def identifier(value):
                if pd.isna(value):
                    return np.nan
                if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
                    return str(int(value))
                return str(value)
            result[column] = result[column].map(identifier)
        else:
            result[column] = result[column].map(lambda value: np.nan if pd.isna(value) else str(value))
    return result


class CategoricalBlock(TransformerMixin, BaseEstimator):
    """Identifier-safe encoding with explicit missing and unseen-level policies."""
    def __init__(self, encoding="onehot", company="category", country="unknown",
                 smoothing=20.0, random_state=SEED):
        self.encoding = encoding
        self.company = company
        self.country = country
        self.smoothing = smoothing
        self.random_state = random_state

    def _frame(self, X):
        frame = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        frame = _as_strings(frame)
        indicator = frame.company.isna().astype(float).to_numpy()[:, None] if self.company == "indicator" else None
        if self.company in {"drop", "indicator"}:
            frame = frame.drop(columns="company")
        if self.country == "mode":
            frame["country"] = frame.country.fillna(self.country_mode_)
        frame = frame.fillna("__Unknown__")
        return frame, indicator

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        country_values = X.country.dropna().astype(str)
        self.country_mode_ = country_values.mode().iloc[0] if len(country_values) else "__Unknown__"
        frame, indicator = self._frame(X)
        self.columns_ = frame.columns.tolist()
        self.prior_ = float(np.mean(y)) if y is not None else .5
        self.encoders_, self.maps_, self.names_ = {}, {}, []
        if self.encoding == "onehot":
            self.encoder_ = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=True)
            self.encoder_.fit(frame)
            self.names_ = self.encoder_.get_feature_names_out(self.columns_).tolist()
        elif self.encoding == "ordinal":
            self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder_.fit(frame)
            self.names_ = [f"{c}_ordinal" for c in self.columns_]
        elif self.encoding in {"frequency", "target"}:
            y_array = np.asarray(y) if y is not None else None
            if self.encoding == "target" and y is None:
                raise ValueError("Target encoder requires training labels.")
            for column in self.columns_:
                if self.encoding == "frequency":
                    self.maps_[column] = frame[column].value_counts(normalize=True).to_dict()
                else:
                    self.maps_[column] = self._target_map(frame[column], y_array, self.prior_)
            self.names_ = [f"{c}_{self.encoding}" for c in self.columns_]
        elif self.encoding == "binary":
            for column in self.columns_:
                categories = sorted(frame[column].unique())
                if len(categories) > 20:
                    self.maps_[column] = {value: position + 1 for position, value in enumerate(categories)}
                    bits = int(np.ceil(np.log2(len(categories) + 1)))
                    self.encoders_[column] = bits
                    self.names_ += [f"{column}_bit{i}" for i in range(bits)]
                else:
                    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=True)
                    encoder.fit(frame[[column]])
                    self.encoders_[column] = encoder
                    self.names_ += encoder.get_feature_names_out([column]).tolist()
        else:
            raise ValueError(f"Unknown categorical encoding: {self.encoding}")
        if indicator is not None:
            self.names_.append("company_missing_indicator")
        return self

    def _target_map(self, column, y, prior):
        table = pd.DataFrame({"category": np.asarray(column), "label": y}).groupby("category").label.agg(["sum", "count"])
        return ((table["sum"] + self.smoothing * prior) /
                (table["count"] + self.smoothing)).to_dict()

    def transform(self, X):
        frame, indicator = self._frame(X)
        if self.encoding in {"onehot", "ordinal"}:
            result = self.encoder_.transform(frame)
        elif self.encoding in {"frequency", "target"}:
            fallback = self.prior_ if self.encoding == "target" else 0.
            result = np.column_stack([frame[c].map(self.maps_[c]).fillna(fallback).to_numpy(float)
                                      for c in self.columns_])
        else:
            blocks = []
            for column in self.columns_:
                encoder = self.encoders_[column]
                if isinstance(encoder, int):
                    codes = frame[column].map(self.maps_[column]).fillna(0).to_numpy(np.int64)
                    blocks.append(sparse.csr_matrix(((codes[:, None] >> np.arange(encoder)) & 1).astype(float)))
                else:
                    blocks.append(encoder.transform(frame[[column]]))
            result = sparse.hstack(blocks, format="csr")
        if indicator is not None:
            result = sparse.hstack([result, sparse.csr_matrix(indicator)], format="csr") if sparse.issparse(result) else np.column_stack([result, indicator])
        return result

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if self.encoding != "target":
            return self.transform(X)
        if "booking_dates" not in X.attrs or "outcome_dates" not in X.attrs:
            raise ValueError("Temporal target encoding requires booking_dates and outcome_dates DataFrame attrs.")
        booking = X.attrs["booking_dates"].reindex(X.index)
        outcome = X.attrs["outcome_dates"].reindex(X.index)
        if booking.isna().any() or outcome.isna().any():
            raise ValueError("Target-encoding metadata did not align to training row indexes.")
        frame, indicator = self._frame(X)
        labels = np.asarray(y)
        output = np.full((len(frame), len(self.columns_)), .5, dtype=float)
        # Ordered blocks preserve ties; historical encodings only use labels
        # whose outcome timestamps precede the first date of their block.
        dates = pd.Index(booking.unique()).sort_values()
        self.crossfit_audit_ = []
        for block in np.array_split(dates.to_numpy(), min(5, len(dates))):
            if not len(block):
                continue
            lower, upper = pd.Timestamp(block[0]), pd.Timestamp(block[-1])
            validation = ((booking >= lower) & (booking <= upper)).to_numpy()
            reference = ((booking < lower) & (outcome < lower)).to_numpy()
            self.crossfit_audit_.append({"booking_min": lower, "booking_max": upper,
                                         "encoded_rows": int(validation.sum()),
                                         "mature_reference_rows": int(reference.sum())})
            if not reference.any():
                continue
            prior = float(labels[reference].mean())
            for position, column in enumerate(self.columns_):
                mapping = self._target_map(frame.loc[reference, column], labels[reference], prior)
                output[validation, position] = frame.loc[validation, column].map(mapping).fillna(prior).to_numpy(float)
        return np.column_stack([output, indicator]) if indicator is not None else output

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names_, dtype=object)


def make_scaler(scaling="standard", random_state=SEED):
    scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(),
               "robust": RobustScaler(),
               "quantile_uniform": QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=random_state),
               "quantile_normal": QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=random_state),
               "none": "passthrough"}
    if scaling not in scalers:
        raise ValueError(f"Unknown scaling: {scaling}")
    return scalers[scaling]


class NumericClipper(TransformerMixin, BaseEstimator):
    """Training-fitted winsorization of three defensible quantitative inputs.

    Clipping retains every booking at fit and inference. Zero-IQR inputs are
    explicitly skipped: a rare count is not automatically an invalid value.
    Calendar coordinates, identifiers and binary indicators are never clipped.
    """
    def __init__(self, columns=("lead_time", "adults", "stays_in_week_nights"),
                 lower_quantile=.01, upper_quantile=.99):
        self.columns = columns
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Clipping quantiles must satisfy 0 <= lower < upper <= 1.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.bounds_, records = {}, []
        for column in self.columns:
            values = X[column].dropna().astype(float)
            iqr = values.quantile(.75) - values.quantile(.25)
            if not len(values) or not np.isfinite(iqr) or iqr <= 0:
                records.append({"feature": column, "iqr": iqr,
                                "lower": np.nan, "upper": np.nan,
                                "decision": "skip: zero or undefined IQR"})
                continue
            lower, upper = values.quantile([self.lower_quantile, self.upper_quantile])
            self.bounds_[column] = (float(lower), float(upper))
            records.append({"feature": column, "iqr": iqr,
                            "lower": lower, "upper": upper,
                            "decision": "clip using training quantiles"})
        self.audit_ = pd.DataFrame(records)
        return self

    def transform(self, X):
        result = X.copy(deep=True)
        for column, (lower, upper) in self.bounds_.items():
            result[column] = result[column].clip(lower=lower, upper=upper)
        return result

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


def make_pipeline(imputation="median", scaling="standard", encoding="onehot",
                  company="category", country="unknown", selection=None,
                  random_state=SEED, outlier="none"):
    """Return an unfitted scikit-learn classifier pipeline.

    Imputation, scaling, category statistics, and optional feature selection are
    learned only when the pipeline is fitted. No raw-data mutation occurs.
    """
    numeric = Pipeline([("impute", ScaledNumericImputer(imputation, random_state=random_state)),
                        ("scale", make_scaler(scaling, random_state=random_state))])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), BINARY_COLUMNS),
        ("categorical", CategoricalBlock(encoding, company, country, random_state=random_state), CATEGORICAL_COLUMNS),
    ], remainder="drop", sparse_threshold=.3, n_jobs=1)
    if outlier not in {"none", "winsor", "clip"}:
        raise ValueError(f"Unknown outlier policy: {outlier}")
    steps = [("clip", NumericClipper() if outlier in {"winsor", "clip"} else "passthrough"),
             ("preprocess", preprocess)]
    if selection is not None:
        steps.append(("selection", selection))
    steps.append(("model", LogisticRegression(solver="liblinear", max_iter=1000,
                                               random_state=random_state)))
    return Pipeline(steps)


def metrics(y_true, y_pred, y_score=None):
    result = {"accuracy": accuracy_score(y_true, y_pred),
              "precision": precision_score(y_true, y_pred, zero_division=0),
              "recall": recall_score(y_true, y_pred, zero_division=0),
              "f1": f1_score(y_true, y_pred, zero_division=0)}
    result["roc_auc"] = (roc_auc_score(y_true, y_score)
                          if y_score is not None and len(np.unique(y_true)) == 2 else np.nan)
    return result


def evaluate_holdout(pipeline, Xtrain, ytrain, Xval, yval):
    start = time.perf_counter()
    pipeline.fit(Xtrain, ytrain)
    probability = pipeline.predict_proba(Xval)[:, 1]
    result = metrics(yval, probability >= .5, probability)
    result["seconds"] = time.perf_counter() - start
    return result
