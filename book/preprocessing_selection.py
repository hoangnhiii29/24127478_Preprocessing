"""Fold-contained feature selection and training-only dimension-reduction tools.

This module supplements 02_preprocessing_tabular.ipynb.  The notebook explains the
experimental design; functions here keep repeated five-fold loops readable.
Neither validation nor test labels are accepted by the exploratory fit functions.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV, chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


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


def _inner_temporal_folds(meta, y, n_splits=5):
    """Date-grouped, label-mature inner folds within an outer training period.

    The dataset has only cancellations in its earliest reconstructed history.
    Use class labels solely to establish the first estimable two-class training
    window, analogous to checking class support in a stratified splitter. They
    never rank features or tune a date to optimize scores. Later folds expand
    that history; validation windows are consecutive, unshuffled date groups.
    """
    booking = meta.booking_date
    outcome = meta.outcome_date
    labels = np.asarray(y)
    dates = pd.Index(booking.unique()).sort_values()
    lower = None
    for candidate in dates:
        train = ((booking < candidate) & (outcome < candidate)).to_numpy()
        if train.sum() < 30 or len(np.unique(labels[train])) < 2:
            continue
        remaining = dates[dates >= candidate]
        if len(remaining) >= n_splits:
            lower = candidate
            break
    if lower is None:
        raise ValueError("Outer history cannot support five estimable nested temporal RFECV folds.")
    date_groups = np.array_split(dates[dates >= lower].to_numpy(), n_splits)
    folds = []
    for group in date_groups:
        lower, upper = pd.Timestamp(group[0]), pd.Timestamp(group[-1])
        train = np.flatnonzero(((booking < lower) & (outcome < lower)).to_numpy())
        valid = np.flatnonzero(((booking >= lower) & (booking <= upper)).to_numpy())
        if not len(train) or not len(valid) or len(np.unique(labels[train])) != 2:
            raise ValueError("Invalid nested RFECV temporal fold.")
        folds.append((train, valid))
    return folds


def _fit_numeric_rfecv(X, y, meta, seed):
    from preprocessing_core import NUMERIC_COLUMNS

    # RFECV receives raw numeric values. Imputation/scaling is refitted inside
    # every inner fold and every feature subset, including children missingness.
    numeric_columns = [name for name in NUMERIC_COLUMNS if name in X.columns]
    inner_folds = _inner_temporal_folds(meta, y, n_splits=5)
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


def evaluate_selection(X, y, meta, folds=None, seed=42):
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
    folds = temporal_folds(meta, n_splits=5) if folds is None else folds
    if len(folds) != 5:
        raise ValueError("This experiment requires exactly five outer folds.")
    rows, rfecv_rows, inner_audit, subsets_by_fold = [], [], [], {}
    methods = ["anova", "chi2", "mutual_info", "random_forest", "gradient_boosting"]
    with threadpool_limits(limits=2):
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
            )
            inner_meta = meta.iloc[train]
            for inner_number, (inner_train, inner_valid) in enumerate(rfecv.inner_folds_, start=1):
                cutoff = inner_meta.iloc[inner_valid].booking_date.min()
                train_booking_max = inner_meta.iloc[inner_train].booking_date.max()
                train_outcome_max = inner_meta.iloc[inner_train].outcome_date.max()
                assert train_booking_max < cutoff and train_outcome_max < cutoff
                inner_audit.append({
                    "outer_fold": fold_number, "inner_fold": inner_number,
                    "train_rows": len(inner_train), "validation_rows": len(inner_valid),
                    "train_booking_max": train_booking_max, "train_outcome_max": train_outcome_max,
                    "validation_booking_min": cutoff,
                    "train_classes": len(np.unique(y.iloc[train].iloc[inner_train])),
                })
            rfecv_support = np.array([
                (not name.startswith("numeric__")) or name.split("__", 1)[1] in selected_numeric
                for name in names
            ])
            record("rfecv", "rfecv", "inner-selected", train_matrix[:, rfecv_support],
                   valid_matrix[:, rfecv_support], time.perf_counter() - rfecv_start)
            subsets_by_fold[(fold_number, "rfecv")] = set(names[rfecv_support])
            for count, score, std in zip(
                rfecv.cv_results_["n_features"], rfecv.cv_results_["mean_test_score"],
                rfecv.cv_results_["std_test_score"],
            ):
                rfecv_rows.append({"outer_fold": fold_number, "numeric_features": int(count),
                                   "inner_f1": score, "inner_f1_std": std})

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
        full_rfecv, selected_numeric, numeric_names = _fit_numeric_rfecv(X, y, meta, seed)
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
    return {
        "summary": summary, "fold_metrics": fold_metrics,
        "ranks": pd.DataFrame(rank_rows), "subset_jaccard": jaccard,
        "subsets": descriptive_subsets, "fold_subsets": subsets_by_fold,
        "rfecv_curves": pd.DataFrame(rfecv_rows), "pca_variance": pca_variance,
        "rfecv_inner_audit": pd.DataFrame(inner_audit),
        "n_rows": len(X), "pca95_components": int((pca_variance.cumulative_variance < .95).sum() + 1),
    }


def dimensionality_visualizations(X, y, n=1200, seed=42):
    """Training-only PCA/t-SNE/UMAP; labels color plots after fitting.

    All embeddings are unsupervised. The embedding neighborhood structure is a
    visualization, with neither class-separation scoring nor test-set fitting.
    t-SNE has no transform here and is not a deployable preprocessing stage.
    """
    from preprocessing_core import make_pipeline

    positions = np.sort(np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False))
    sample = X.iloc[positions]
    labels = np.asarray(y.iloc[positions])
    with threadpool_limits(limits=2):
        preprocess = make_pipeline().named_steps["preprocess"]
        values = _dense(preprocess.fit_transform(sample, labels))
        pre_pca = PCA(n_components=min(30, values.shape[1], len(values) - 1),
                      svd_solver="full", random_state=seed).fit_transform(values)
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
        from umap import UMAP
        embedding = UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                         n_jobs=1, random_state=seed).fit_transform(pre_pca)
        frames.append(pd.DataFrame({
            "method": "UMAP", "component_1": embedding[:, 0], "component_2": embedding[:, 1],
            "is_canceled": labels, "row_index": sample.index,
        }))
        umap_status = "Executed: large-dataset requirement, training-only UMAP on the same disclosed pre-PCA visualization sample."
    return {"embedding": pd.concat(frames, ignore_index=True), "n_rows": len(sample),
            "umap_status": umap_status, "pre_pca_components": pre_pca.shape[1]}
