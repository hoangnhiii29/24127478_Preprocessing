"""Fold-contained feature selection and training-only dimension-reduction tools.

This module supplements 02_preprocessing_tabular.ipynb.  The notebook explains the
experimental design; functions here keep repeated five-fold loops readable.
Neither validation nor test labels are accepted by the exploratory fit functions.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV, chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _classification_metrics(y, predictions, probabilities):
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities) if len(np.unique(y)) == 2 else np.nan,
    }


def _classifier(seed):
    return LogisticRegression(solver="liblinear", max_iter=1500, random_state=seed)


def _ranking_scores(matrix, y, method, numeric_mask, binary_mask, seed=42):
    """Return a score and eligibility mask for every transformed column.

    ANOVA is restricted to quantitative/cyclic numerical inputs. Chi-square is
    restricted to nonnegative one-hot indicators. Neither statistic is applied to
    standardized negative values or arbitrary country/agent/company integer IDs.
    """
    values = _dense(matrix)
    p = values.shape[1]
    scores = np.full(p, -np.inf)
    eligible = np.ones(p, dtype=bool)
    if method == "anova":
        eligible = numeric_mask.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            scores[eligible] = f_classif(values[:, eligible], y)[0]
    elif method == "chi2":
        eligible = ~(numeric_mask | binary_mask)
        if np.nanmin(values[:, eligible]) < 0:
            raise ValueError("Chi-square candidates must be nonnegative dummy indicators.")
        scores[eligible] = chi2(values[:, eligible], y)[0]
    elif method == "mutual_info":
        # Numeric counts/year have a finite discrete support; only the six
        # trigonometric calendar coordinates are treated as continuous here.
        discrete = ~numeric_mask.copy()
        numeric_positions = np.flatnonzero(numeric_mask)
        discrete[numeric_positions[:-6]] = True
        mi_values = values.copy()
        for position in np.flatnonzero(discrete):
            # Standardized counts retain their categories but cease to be
            # integer-valued; bijective recoding avoids pretending they are
            # continuous measurements in the discrete MI estimator.
            mi_values[:, position] = np.unique(values[:, position], return_inverse=True)[1]
        scores = mutual_info_classif(
            mi_values, y, discrete_features=discrete, random_state=seed,
            n_neighbors=3, n_jobs=1,
        )
    elif method == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=60, max_depth=9, min_samples_leaf=4,
            max_features="sqrt", n_jobs=2, random_state=seed,
        ).fit(values, y)
        scores = estimator.feature_importances_
    elif method == "gradient_boosting":
        estimator = GradientBoostingClassifier(
            n_estimators=40, max_depth=2, min_samples_leaf=8,
            learning_rate=0.08, random_state=seed,
        ).fit(values, y)
        scores = estimator.feature_importances_
    else:
        raise ValueError(f"Unknown selection method: {method}")
    # Constant columns produce undefined univariate scores; rank these last.
    scores = np.nan_to_num(scores, nan=-np.inf, neginf=-np.inf, posinf=np.finfo(float).max)
    return scores, eligible


class MixedSelector(TransformerMixin, BaseEstimator):
    """Reusable selector for a numerical/binary/categorical ColumnTransformer.

    The core preprocessor emits columns in that exact order. ANOVA selects among
    the first n_numeric columns and preserves the remaining blocks. Chi-square
    selects among categorical dummies and preserves numeric/binary columns. Other
    methods select globally. Set n_numeric and n_binary to the core schema sizes.
    For RFECV, use the raw-numeric nested procedure in evaluate_selection instead.
    """

    def __init__(self, method="mutual_info", k=25, n_numeric=15, n_binary=1, random_state=42):
        self.method = method
        self.k = k
        self.n_numeric = n_numeric
        self.n_binary = n_binary
        self.random_state = random_state

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        positions = np.arange(self.n_features_in_)
        numeric = positions < self.n_numeric
        binary = (positions >= self.n_numeric) & (positions < self.n_numeric + self.n_binary)
        self.scores_, self.eligible_ = _ranking_scores(
            X, y, self.method, numeric, binary, self.random_state,
        )
        self.support_ = _select_support(self.scores_, self.eligible_, self.k)
        return self

    def transform(self, X):
        return X[:, self.support_]

    def get_support(self, indices=False):
        return np.flatnonzero(self.support_) if indices else self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)[self.support_]


class DensePCA(TransformerMixin, BaseEstimator):
    """Reusable centered PCA that explicitly densifies a bounded-width design.

    This is PCA, not uncentered TruncatedSVD. Memory use is O(rows * encoded
    columns); inspect the encoding memory table before using it on wide data.
    """

    def __init__(self, n_components=0.95, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full",
                        random_state=self.random_state).fit(_dense(X))
        return self

    def transform(self, X):
        return self.pca_.transform(_dense(X))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"pca_{i + 1}" for i in range(self.pca_.n_components_)], dtype=object)


def _select_support(scores, eligible, k):
    eligible_indices = np.flatnonzero(eligible)
    k = min(int(k), len(eligible_indices))
    order = eligible_indices[np.argsort(-scores[eligible_indices], kind="stable")]
    support = ~eligible.copy()
    support[order[:k]] = True
    return support


@dataclass(frozen=True)
class RFECVFoldPolicy:
    """Predeclared feasibility thresholds, not guarantees about F1 uncertainty."""

    min_train_rows: int = 200
    min_validation_rows: int = 100
    min_train_per_class: int = 20
    min_validation_per_class: int = 20
    split_counts: tuple[int, ...] = (5, 3, 2)

    def __post_init__(self):
        for name in ("min_train_rows", "min_validation_rows", "min_train_per_class",
                     "min_validation_per_class"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not self.split_counts or any(not isinstance(count, (int, np.integer)) or count < 2
                                        for count in self.split_counts):
            raise ValueError("RFECV requires at least two inner folds.")
        if tuple(sorted(set(self.split_counts), reverse=True)) != self.split_counts:
            raise ValueError("split_counts must be unique and in decreasing order.")


DEFAULT_RFECV_FOLD_POLICY = RFECVFoldPolicy()


def _temporal_inputs(meta, y):
    if len(meta) != len(y) or (isinstance(y, (pd.Series, pd.DataFrame))
                             and not meta.index.equals(y.index)):
        raise ValueError("Labels and temporal metadata must have identical aligned indices.")
    if not meta.index.is_unique or not meta.booking_date.is_monotonic_increasing:
        raise ValueError("Temporal metadata must have unique indices and sorted booking dates.")
    if meta[["booking_date", "outcome_date"]].isna().any().any():
        raise ValueError("Temporal dates cannot be missing.")
    labels = np.asarray(y)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("RFECV requires complete binary labels 0 and 1.")
    if (meta.outcome_date < meta.booking_date).any():
        raise ValueError("An outcome cannot precede its booking.")
    return labels


def _class_counts(labels):
    return np.bincount(np.asarray(labels, dtype=int), minlength=2)


def _row_balanced_groups(day_counts, day_classes, count, policy):
    """Partition whole dates near row quantiles, reserving a feasible tail.

    Class support is a fixed quota, not a model score. Earliest feasible ends
    give a complete feasibility check for the remaining contiguous windows.
    """
    totals = np.r_[0, np.cumsum(day_counts)]
    classes = np.vstack([np.zeros(2, dtype=int), np.cumsum(day_classes, axis=0)])
    n_dates = len(day_counts)

    def earliest_end(start):
        end = max(start + 1, int(np.searchsorted(
            totals, totals[start] + policy.min_validation_rows)))
        for label in (0, 1):
            end = max(end, int(np.searchsorted(
                classes[:, label], classes[start, label] + policy.min_validation_per_class)))
        return end

    def tail_fits(start, remaining):
        for _ in range(remaining):
            start = earliest_end(start)
            if start > n_dates:
                return False
        return True

    if not tail_fits(0, count):
        return None
    boundaries, start = [0], 0
    for part in range(1, count):
        minimum = earliest_end(start)
        # Feasibility is monotone in the end position: a later boundary only
        # removes samples from the remaining tail. Find its last feasible end.
        low, high = minimum, n_dates - (count - part)
        while low < high:
            middle = (low + high + 1) // 2
            if tail_fits(middle, count - part):
                low = middle
            else:
                high = middle - 1
        target = totals[-1] * part / count
        quantile = int(np.searchsorted(totals, target))
        options = {min(max(quantile, minimum), low), min(max(quantile - 1, minimum), low)}
        start = min(options, key=lambda end: (abs(totals[end] - target), end))
        boundaries.append(start)
    boundaries.append(n_dates)
    return list(zip(boundaries[:-1], boundaries[1:]))


def _inner_temporal_folds(meta, y, n_splits=5, *, policy=DEFAULT_RFECV_FOLD_POLICY):
    """Row-balanced whole-date windows with mature training and class quotas.

    Try the requested count followed by smaller policy counts. Neither model
    predictions nor F1 participate in the choice of warm-up or boundaries.
    Every eligible date after warm-up is validated once, including the tail.
    """
    labels = _temporal_inputs(meta, y)
    if n_splits < 2:
        raise ValueError("RFECV requires at least two inner folds.")
    booking, outcome = meta.booking_date, meta.outcome_date
    dates = pd.Index(booking.unique())
    day_codes = dates.get_indexer(booking)
    day_counts = np.bincount(day_codes, minlength=len(dates))
    day_classes = np.column_stack([
        np.bincount(day_codes[labels == label], minlength=len(dates)) for label in (0, 1)
    ])
    # Mature training only grows, so the earliest quota-satisfying warm-up
    # leaves the largest possible validation history for every split count.
    mature_counts = np.column_stack([
        np.searchsorted(np.sort(outcome.to_numpy()[labels == label]), dates.to_numpy(), side="left")
        for label in (0, 1)
    ])
    eligible = np.flatnonzero((mature_counts.sum(axis=1) >= policy.min_train_rows)
                              & (mature_counts.min(axis=1) >= policy.min_train_per_class))
    first = int(eligible[0]) if len(eligible) else None
    if first is not None:
        counts = [n_splits, *(count for count in policy.split_counts if count < n_splits)]
        for count in counts:
            groups = _row_balanced_groups(day_counts[first:], day_classes[first:], count, policy)
            if groups is None:
                continue
            folds = []
            for begin, end in groups:
                lower, upper = dates[first + begin], dates[first + end - 1]
                train = np.flatnonzero(((booking < lower) & (outcome < lower)).to_numpy())
                valid = np.flatnonzero(((booking >= lower) & (booking <= upper)).to_numpy())
                folds.append((train, valid))
            return folds
    raise ValueError(
        "Insufficient mature history for nested RFECV: each train needs "
        f">={policy.min_train_rows} rows and >={policy.min_train_per_class} per class; "
        f"each validation needs >={policy.min_validation_rows} rows and "
        f">={policy.min_validation_per_class} per class, in at least two folds."
    )


def selection_temporal_folds(meta, y, n_splits=5, *, policy=DEFAULT_RFECV_FOLD_POLICY):
    """Postpone a common outer schedule until nested RFECV is feasible.

    Wait for the largest declared inner count (five by default). Each candidate
    cutoff is checked using only its mature outer training rows. After choosing
    the first cutoff, outer boundaries depend on dates/row counts alone. A later
    history failure raises instead of moving that cutoff using future labels.
    """
    from preprocessing_core import temporal_folds

    labels = _temporal_inputs(meta, y)
    if n_splits != 5:
        raise ValueError("Feature selection requires exactly five common outer folds.")
    original = temporal_folds(meta, n_splits=n_splits)
    earliest = meta.iloc[original[0][1]].booking_date.min()
    dates = pd.Index(meta.booking_date.unique())
    count = policy.split_counts[0]
    fixed_policy = replace(policy, split_counts=(count,))
    for candidate in dates[dates >= earliest]:
        train = np.flatnonzero(((meta.booking_date < candidate)
                               & (meta.outcome_date < candidate)).to_numpy())
        if len(train) < policy.min_train_rows:
            continue
        try:
            _inner_temporal_folds(meta.iloc[train], labels[train], count, policy=fixed_policy)
        except ValueError:
            continue
        folds = temporal_folds(meta, n_splits=n_splits, validation_start=candidate)
        for outer_train, _ in folds:
            _inner_temporal_folds(meta.iloc[outer_train], labels[outer_train], policy=policy)
        return folds
    raise ValueError("Training snapshot cannot support five outer folds with eligible nested RFECV.")


def _fit_numeric_rfecv(X, y, meta, seed, *, policy=DEFAULT_RFECV_FOLD_POLICY, inner_folds=None):
    from preprocessing_core import NUMERIC_COLUMNS

    # RFECV receives raw numeric values. Imputation/scaling is refitted inside
    # every inner fold and every feature subset, including children missingness.
    numeric_columns = [name for name in NUMERIC_COLUMNS if name in X.columns]
    if inner_folds is None:
        inner_folds = _inner_temporal_folds(meta, y, n_splits=5, policy=policy)
    estimator = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", _classifier(seed)),
    ])
    selector = RFECV(
        estimator, step=3, min_features_to_select=min(2, len(numeric_columns)),
        cv=inner_folds, scoring="f1", n_jobs=1,
        importance_getter="named_steps.model.coef_",
    )
    selector.fit(X[numeric_columns].to_numpy(dtype=float), np.asarray(y))
    selector.inner_folds_ = inner_folds
    selected = set(np.asarray(numeric_columns)[selector.support_])
    return selector, selected, numeric_columns


def evaluate_selection(X, y, meta, folds=None, seed=42, *, policy=DEFAULT_RFECV_FOLD_POLICY,
                       sensitivity_validation_rows=(200,)):
    """Evaluate selectors on the supplied training-only, time-sorted sample.

    Call with at most about 6,000 rows to control repeated MI/tree/PCA/RFECV cost.
    The same input rows and five outer folds are used by every candidate. Result
    keys: summary, fold_metrics, ranks, subset_jaccard, subsets, rfecv_curves,
    pca_variance, n_rows. No fitted choice sees an outer-fold validation label.
    Summary tuning across k is exploratory, so its maximum is not an unbiased
    final generalization estimate; the separate chronological validation/test
    stages remain necessary.
    """
    from preprocessing_core import make_pipeline, temporal_folds

    if len(X) > 8000:
        raise ValueError("Pass an explicitly documented training-only sample <=8,000 rows.")
    if not X.index.equals(y.index) or not X.index.equals(meta.index):
        raise ValueError("X, y and metadata must preserve identical sorted row indices.")
    _temporal_inputs(meta, y)
    folds = selection_temporal_folds(meta, y, policy=policy) if folds is None else list(folds)
    if len(folds) != 5:
        raise ValueError("This experiment requires exactly five outer folds.")
    normalized_folds = []
    for train, valid in folds:
        positions = []
        for indices in (train, valid):
            indices = np.asarray(indices)
            if (indices.ndim != 1 or not len(indices)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or (indices < 0).any() or (indices >= len(meta)).any()
                    or (np.diff(indices) <= 0).any()):
                raise ValueError("Outer indices must be unique, sorted integer positions within the sample.")
            positions.append(indices)
        normalized_folds.append(tuple(positions))
    folds = normalized_folds
    # Preflight every supplied outer history before fitting any candidate. A
    # caller cannot accidentally reuse the old tiny-inner-validation schedule.
    nested_folds, outer_audit, seen_valid = [], [], set()
    original_start = meta.iloc[temporal_folds(meta)[0][1]].booking_date.min()
    first_start = meta.iloc[folds[0][1]].booking_date.min()
    for number, (train, valid) in enumerate(folds, 1):
        if not len(train) or not len(valid) or set(train) & set(valid) or seen_valid & set(valid):
            raise ValueError("Outer train/validation indices must be nonempty and disjoint.")
        cutoff = meta.iloc[valid].booking_date.min()
        upper = meta.iloc[valid].booking_date.max()
        expected = np.flatnonzero(((meta.booking_date >= cutoff) & (meta.booking_date <= upper)).to_numpy())
        if not np.array_equal(valid, expected):
            raise ValueError("Outer validation must contain consecutive whole booking-date groups.")
        if (meta.iloc[train].booking_date.max() >= cutoff
                or meta.iloc[train].outcome_date.max() >= cutoff):
            raise ValueError("Outer training bookings and outcomes must precede validation.")
        nested = _inner_temporal_folds(meta.iloc[train], y.iloc[train], policy=policy)
        nested_folds.append(nested)
        seen_valid.update(valid)
        train_counts, valid_counts = _class_counts(y.iloc[train]), _class_counts(y.iloc[valid])
        outer_audit.append({
            "outer_fold": number, "train_rows": len(train), "validation_rows": len(valid),
            "train_booking_min": meta.iloc[train].booking_date.min(),
            "train_booking_max": meta.iloc[train].booking_date.max(),
            "train_outcome_max": meta.iloc[train].outcome_date.max(),
            "validation_booking_min": cutoff,
            "validation_booking_max": meta.iloc[valid].booking_date.max(),
            "train_class_0": int(train_counts[0]), "train_class_1": int(train_counts[1]),
            "validation_class_0": int(valid_counts[0]), "validation_class_1": int(valid_counts[1]),
            "inner_folds": len(nested), "status": "selected", "fallback_used": False,
            "original_first_validation": original_start, "first_validation": first_start,
            "evaluation_delay_days": (first_start - original_start).days,
            "schedule_reason": "postponed_until_nested_history_sufficient",
        })
    rows, rfecv_rows, inner_audit, subsets_by_fold = [], [], [], {}
    split_scores, fold_selections, sensitivity_rows, sensitivity_selections = [], [], [], []
    methods = ["anova", "chi2", "mutual_info", "random_forest", "gradient_boosting"]
    for fold_number, (train, valid) in enumerate(folds, start=1):
        started = time.perf_counter()
        preprocess = make_pipeline().named_steps["preprocess"]
        train_matrix = preprocess.fit_transform(X.iloc[train], y.iloc[train])
        valid_matrix = preprocess.transform(X.iloc[valid])
        preprocess_seconds = time.perf_counter() - started
        names = np.asarray(preprocess.get_feature_names_out(), dtype=str)
        numeric = np.char.startswith(names, "numeric__")
        binary = np.char.startswith(names, "binary__")
        dense_train, dense_valid = _dense(train_matrix), _dense(valid_matrix)

        def record(config, method, k, selected_train, selected_valid, fit_seconds=0.0):
            fit_start = time.perf_counter()
            estimator = _classifier(seed).fit(selected_train, y.iloc[train])
            predictions = estimator.predict(selected_valid)
            probabilities = estimator.predict_proba(selected_valid)[:, 1]
            rows.append({
                "fold": fold_number, "config": config, "method": method, "k": str(k),
                "n_features": selected_train.shape[1], "train_rows": len(train),
                "validation_rows": len(valid),
                "fit_seconds": preprocess_seconds + fit_seconds + time.perf_counter() - fit_start,
                **_classification_metrics(y.iloc[valid], predictions, probabilities),
            })

        record("all", "all", "all", train_matrix, valid_matrix)
        subsets_by_fold[(fold_number, "all")] = set(names)
        for method in methods:
            ranking_start = time.perf_counter()
            scores, eligible = _ranking_scores(
                dense_train, y.iloc[train], method, numeric, binary, seed,
            )
            ranking_seconds = time.perf_counter() - ranking_start
            candidates = [5, 10, int(eligible.sum())] if method == "anova" else [10, 25, 50]
            candidates = sorted({min(k, int(eligible.sum())) for k in candidates if k > 0})
            for k in candidates:
                support = _select_support(scores, eligible, k)
                config = f"{method}:k={k}"
                record(config, method, k, train_matrix[:, support], valid_matrix[:, support], ranking_seconds)
                subsets_by_fold[(fold_number, config)] = set(names[support])

        rfecv_start = time.perf_counter()
        rfecv, selected_numeric, numeric_names = _fit_numeric_rfecv(
            X.iloc[train], y.iloc[train], meta.iloc[train], seed,
            policy=policy, inner_folds=nested_folds[fold_number - 1],
        )
        inner_meta = meta.iloc[train]
        for inner_number, (inner_train, inner_valid) in enumerate(rfecv.inner_folds_, start=1):
            cutoff = inner_meta.iloc[inner_valid].booking_date.min()
            train_booking_max = inner_meta.iloc[inner_train].booking_date.max()
            train_outcome_max = inner_meta.iloc[inner_train].outcome_date.max()
            assert train_booking_max < cutoff and train_outcome_max < cutoff
            inner_labels = y.iloc[train]
            train_counts = _class_counts(inner_labels.iloc[inner_train])
            valid_counts = _class_counts(inner_labels.iloc[inner_valid])
            inner_audit.append({
                "outer_fold": fold_number, "inner_fold": inner_number,
                "train_rows": len(inner_train), "validation_rows": len(inner_valid),
                "train_booking_max": train_booking_max, "train_outcome_max": train_outcome_max,
                "validation_booking_min": cutoff,
                "train_booking_min": inner_meta.iloc[inner_train].booking_date.min(),
                "validation_booking_max": inner_meta.iloc[inner_valid].booking_date.max(),
                "train_classes": int(np.count_nonzero(train_counts)),
                "validation_classes": int(np.count_nonzero(valid_counts)),
                "train_class_0": int(train_counts[0]), "train_class_1": int(train_counts[1]),
                "validation_class_0": int(valid_counts[0]), "validation_class_1": int(valid_counts[1]),
                "inner_folds": len(rfecv.inner_folds_), "requested_inner_folds": 5,
                "min_train_rows": policy.min_train_rows,
                "min_validation_rows": policy.min_validation_rows,
                "min_train_per_class": policy.min_train_per_class,
                "min_validation_per_class": policy.min_validation_per_class,
                "status": "selected", "fallback_used": False,
                "reduction_reason": ("" if len(rfecv.inner_folds_) == 5
                                     else "insufficient_history_for_more_inner_folds"),
            })
        rfecv_support = np.array([
            (not name.startswith("numeric__")) or name.split("__", 1)[1] in selected_numeric
            for name in names
        ])
        record("rfecv", "rfecv", "inner-selected", train_matrix[:, rfecv_support],
               valid_matrix[:, rfecv_support], time.perf_counter() - rfecv_start)
        outer_audit[fold_number - 1].update(selected_numeric_features=len(selected_numeric),
                                          outer_f1=rows[-1]["f1"])
        subsets_by_fold[(fold_number, "rfecv")] = set(names[rfecv_support])
        for name in numeric_names:
            fold_selections.append({"outer_fold": fold_number, "feature": f"numeric__{name}",
                                    "selected": name in selected_numeric})
        for count, score, std in zip(
            rfecv.cv_results_["n_features"], rfecv.cv_results_["mean_test_score"],
            rfecv.cv_results_["std_test_score"],
        ):
            rfecv_rows.append({"outer_fold": fold_number, "numeric_features": int(count),
                               "inner_f1": score, "inner_f1_std": std})
        for inner_number in range(len(rfecv.inner_folds_)):
            for count, score in zip(rfecv.cv_results_["n_features"],
                                    rfecv.cv_results_[f"split{inner_number}_test_score"]):
                split_scores.append({"outer_fold": fold_number, "inner_fold": inner_number + 1,
                                     "numeric_features": int(count), "inner_f1": float(score)})

        # A predeclared sensitivity analysis uses exactly the same outer rows.
        # Its F1 values never feed back into the splitter or summary ranking.
        for minimum in sorted({policy.min_validation_rows, *sensitivity_validation_rows}):
            alternative_policy = replace(policy, min_validation_rows=minimum)
            sensitivity = {"policy_min_validation_rows": minimum, "outer_fold": fold_number}
            try:
                alternative_folds = (rfecv.inner_folds_ if minimum == policy.min_validation_rows
                                     else _inner_temporal_folds(meta.iloc[train], y.iloc[train],
                                                                 policy=alternative_policy))
            except ValueError as error:
                sensitivity.update(inner_folds=0, status="insufficient_history",
                                   selected_numeric_features=np.nan, outer_f1=np.nan,
                                   baseline_selected_jaccard=np.nan, min_validation_rows=np.nan,
                                   min_validation_class_count=np.nan, reason=str(error))
                sensitivity_rows.append(sensitivity)
                continue
            if minimum == policy.min_validation_rows:
                alternative, chosen = rfecv, selected_numeric
                score = rows[-1]["f1"]
            else:
                alternative, chosen, _ = _fit_numeric_rfecv(
                    X.iloc[train], y.iloc[train], meta.iloc[train], seed,
                    policy=alternative_policy, inner_folds=alternative_folds,
                )
                mask = np.array([not name.startswith("numeric__")
                                 or name.split("__", 1)[1] in chosen for name in names])
                model = _classifier(seed).fit(train_matrix[:, mask], y.iloc[train])
                score = f1_score(y.iloc[valid], model.predict(valid_matrix[:, mask]), zero_division=0)
            union = chosen | selected_numeric
            sensitivity.update(
                inner_folds=len(alternative.inner_folds_), status="selected",
                selected_numeric_features=len(chosen), outer_f1=score,
                baseline_selected_jaccard=len(chosen & selected_numeric) / len(union) if union else 1.,
                min_validation_rows=min(len(iv) for _, iv in alternative.inner_folds_),
                min_validation_class_count=min(
                    _class_counts(y.iloc[train].iloc[iv]).min() for _, iv in alternative.inner_folds_),
                reason="",
            )
            for name in numeric_names:
                sensitivity_selections.append({
                    "policy_min_validation_rows": minimum, "outer_fold": fold_number,
                    "feature": f"numeric__{name}", "selected": name in chosen})
            sensitivity_rows.append(sensitivity)

        pca_start = time.perf_counter()
        pca = PCA(n_components=0.95, svd_solver="full", random_state=seed)
        train_pca = pca.fit_transform(dense_train)
        valid_pca = pca.transform(dense_valid)
        record("pca95", "pca", "95% variance", train_pca, valid_pca,
               time.perf_counter() - pca_start)

    fold_metrics = pd.DataFrame(rows)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    grouped = fold_metrics.groupby(["config", "method", "k"], as_index=False)
    summary = grouped[metric_names].mean()
    extras = grouped.agg(
        f1_std=("f1", "std"), n_features_mean=("n_features", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"), folds=("fold", "nunique"),
    )
    summary = summary.merge(extras, on=["config", "method", "k"]).sort_values(
        ["f1", "n_features_mean"], ascending=[False, True], ignore_index=True,
    )
    if not summary["folds"].eq(5).all():
        raise AssertionError("Every selected-feature configuration must have five folds.")

    # These rankings are descriptive fits to the full development sample,
    # AFTER cross-validation. They never define any outer-fold feature set.
    final_preprocess = make_pipeline().named_steps["preprocess"]
    full_matrix = final_preprocess.fit_transform(X, y)
    full_names = np.asarray(final_preprocess.get_feature_names_out(), dtype=str)
    numeric = np.char.startswith(full_names, "numeric__")
    binary = np.char.startswith(full_names, "binary__")
    rank_rows, descriptive_subsets = [], {}
    for method in methods:
        scores, eligible = _ranking_scores(full_matrix, y, method, numeric, binary, seed)
        best_row = summary[summary["method"].eq(method)].iloc[0]
        support = _select_support(scores, eligible, int(best_row["k"]))
        descriptive_subsets[method] = set(full_names[support])
        eligible_positions = np.flatnonzero(eligible)
        order = eligible_positions[np.argsort(-scores[eligible_positions], kind="stable")]
        for rank, position in enumerate(order, start=1):
            rank_rows.append({"method": method, "feature": full_names[position],
                              "score": scores[position], "rank": rank,
                              "selected": bool(support[position])})
    full_rfecv, selected_numeric, numeric_names = _fit_numeric_rfecv(X, y, meta, seed, policy=policy)
    rfecv_support = np.array([
        not name.startswith("numeric__") or name.split("__", 1)[1] in selected_numeric
        for name in full_names
    ])
    descriptive_subsets["rfecv"] = set(full_names[rfecv_support])
    for name, rank, selected in zip(numeric_names, full_rfecv.ranking_, full_rfecv.support_):
        rank_rows.append({"method": "rfecv", "feature": f"numeric__{name}",
                          "score": 1.0 / rank, "rank": int(rank), "selected": bool(selected)})
    descriptive_subsets["all"] = set(full_names)
    labels = list(descriptive_subsets)
    jaccard = pd.DataFrame(index=labels, columns=labels, dtype=float)
    for first in labels:
        for second in labels:
            union = descriptive_subsets[first] | descriptive_subsets[second]
            jaccard.loc[first, second] = (
                len(descriptive_subsets[first] & descriptive_subsets[second]) / len(union)
                if union else 1.0
            )
    full_pca = PCA(svd_solver="full", random_state=seed).fit(_dense(full_matrix))
    pca_variance = pd.DataFrame({
        "component": np.arange(1, len(full_pca.explained_variance_ratio_) + 1),
        "explained_variance_ratio": full_pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(full_pca.explained_variance_ratio_),
    })
    selections = pd.DataFrame(fold_selections)
    frequency = selections.groupby("feature", as_index=False).agg(selected_folds=("selected", "sum"))
    frequency["total_folds"] = len(folds)
    frequency["selection_frequency"] = frequency.selected_folds / len(folds)
    frequency = frequency.sort_values(["selection_frequency", "feature"], ascending=[False, True], ignore_index=True)
    numeric_sets = {
        number: set(frame.loc[frame.selected, "feature"])
        for number, frame in selections.groupby("outer_fold")
    }
    numeric_jaccard = pd.DataFrame(index=list(numeric_sets), columns=list(numeric_sets), dtype=float)
    numeric_jaccard.index.name = "outer_fold"
    for first, first_set in numeric_sets.items():
        for second, second_set in numeric_sets.items():
            union = first_set | second_set
            numeric_jaccard.loc[first, second] = len(first_set & second_set) / len(union) if union else 1.
    policy_record = asdict(policy)
    policy_record["split_counts"] = ",".join(map(str, policy.split_counts))
    policy_record.update(outer_folds=len(folds), original_first_validation=original_start,
                         first_validation=first_start, evaluation_delay_days=(first_start - original_start).days,
                         fallback_allowed=False, scope="later_period_with_sufficient_mature_history")
    return {
        "summary": summary, "fold_metrics": fold_metrics,
        "ranks": pd.DataFrame(rank_rows), "subset_jaccard": jaccard,
        "subsets": descriptive_subsets, "fold_subsets": subsets_by_fold,
        "rfecv_curves": pd.DataFrame(rfecv_rows), "pca_variance": pca_variance,
        "rfecv_inner_audit": pd.DataFrame(inner_audit),
        "rfecv_outer_audit": pd.DataFrame(outer_audit),
        "rfecv_fold_selections": selections, "rfecv_selection_frequency": frequency,
        "rfecv_numeric_jaccard": numeric_jaccard, "rfecv_split_scores": pd.DataFrame(split_scores),
        "rfecv_policy": pd.DataFrame([policy_record]),
        "rfecv_policy_sensitivity": pd.DataFrame(sensitivity_rows),
        "rfecv_sensitivity_selections": pd.DataFrame(sensitivity_selections),
        "n_rows": len(X), "pca95_components": int((pca_variance.cumulative_variance < .95).sum() + 1),
    }


def dimensionality_visualizations(X, y, n=1200, seed=42):
    """Training-only PCA/t-SNE/UMAP; labels color plots after fitting.

    UMAP is implemented locally in manual_umap.py using NumPy/SciPy/sklearn.
    All embeddings are unsupervised. The reported trustworthiness compares each
    2D layout with the same PCA-reduced input (up to 30 components), without
    using cancellation labels.
    This is a neighborhood diagnostic, with neither class-separation scoring nor
    test-set fitting.
    t-SNE has no transform here and is not a deployable preprocessing stage.
    """
    from preprocessing_core import make_pipeline

    positions = np.sort(np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False))
    sample = X.iloc[positions]
    labels = np.asarray(y.iloc[positions])
    preprocess = make_pipeline().named_steps["preprocess"]
    values = _dense(preprocess.fit_transform(sample, labels))
    pre_pca_model = PCA(n_components=min(30, values.shape[1], len(values) - 1),
                        svd_solver="full", random_state=seed)
    pre_pca = pre_pca_model.fit_transform(values)
    pca_embedding = pre_pca[:, :2]
    tsne_embedding = TSNE(
        n_components=2, perplexity=min(30, max(2, (len(sample) - 1) // 3)),
        max_iter=700, init="pca", learning_rate="auto", n_jobs=2, random_state=seed,
    ).fit_transform(pre_pca)
    frames = []
    for method, embedding in [("PCA", pca_embedding), ("t-SNE", tsne_embedding)]:
        frames.append(pd.DataFrame({
            "method": method, "component_1": embedding[:, 0], "component_2": embedding[:, 1],
            "is_canceled": labels, "row_index": sample.index,
        }))
    from manual_umap import ManualUMAP
    embedding = ManualUMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                           n_epochs=250, random_state=seed).fit_transform(pre_pca)
    frames.append(pd.DataFrame({
        "method": "UMAP", "component_1": embedding[:, 0], "component_2": embedding[:, 1],
        "is_canceled": labels, "row_index": sample.index,
    }))
    umap_status = ("Executed: manual UMAP with exact Euclidean neighbors, adaptive fuzzy union, "
                   "spectral initialization and 250 epochs of negative-sampling optimization; "
                   "same disclosed training-only pre-PCA sample. No out-of-sample transform; "
                   "coordinates differ from umap-learn.")
    # Identical reference rows and neighborhood sizes make the three layouts
    # comparable. Use several local scales rather than equating one visually
    # clean group with faithful preservation of the original neighborhoods.
    neighborhood_sizes = sorted({min(k, (len(sample) - 1) // 2) for k in (5, 15, 30)})
    fidelity = []
    for frame in frames:
        layout = frame[["component_1", "component_2"]].to_numpy()
        for neighbors in neighborhood_sizes:
            fidelity.append({
                "method": frame.method.iloc[0], "rows": len(sample),
                "reference_components": pre_pca.shape[1], "n_neighbors": neighbors,
                "trustworthiness": trustworthiness(pre_pca, layout, n_neighbors=neighbors),
            })
    return {"embedding": pd.concat(frames, ignore_index=True), "n_rows": len(sample),
            "umap_status": umap_status, "pre_pca_components": pre_pca.shape[1],
            "pca2_sample_variance": float(pre_pca_model.explained_variance_ratio_[:2].sum()),
            "neighborhood_fidelity": pd.DataFrame(fidelity)}
