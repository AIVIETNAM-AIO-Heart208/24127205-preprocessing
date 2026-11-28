"""Quy ước phân loại cho Rain in Australia."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, f_classif, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from .config import KNN_REFERENCE_N, RANDOM_STATE, TARGET_SMOOTHING
from .data import expanding

TARGET = "RainTomorrow"
DATE_COLUMN = "Date"


def little_mcar(
    frame: pd.DataFrame, tolerance: float = 1e-7, max_iter: int = 500
) -> dict:
    """Fit a Gaussian mean and covariance by EM, then compare missingness patterns.

    Each supplied column must contain variation among observed values. Entirely
    missing rows supply no moments. The nominal chi-square reference assumes
    independent rows and a correctly specified normal model.
    """
    scale = frame.std(ddof=0)
    if frame.empty or scale.isna().any() or (scale <= 0).any():
        raise ValueError(
            "Little's MCAR test requires observed variation in every column"
        )
    values = ((frame - frame.mean()) / scale).dropna(how="all").to_numpy()
    n, p = values.shape
    patterns, groups = np.unique(~np.isnan(values), axis=0, return_inverse=True)
    if patterns.sum() <= p:
        raise ValueError("Missingness patterns provide no test degrees of freedom")
    moments = []
    for i, pattern in enumerate(patterns):
        observed = np.flatnonzero(pattern)
        x = values[groups == i][:, observed]
        moments.append(
            (
                observed,
                len(x),
                x.mean(axis=0),
                (x - x.mean(axis=0)).T @ (x - x.mean(axis=0)),
            )
        )
    mu, covariance = np.zeros(p), np.eye(p)
    for iteration in range(1, max_iter + 1):
        first, second = np.zeros(p), np.zeros((p, p))
        for obs, count, avg, scatter in moments:
            gain = np.linalg.solve(covariance[np.ix_(obs, obs)], covariance[obs]).T
            center = mu + gain @ (avg - mu[obs])
            conditional = covariance - gain @ covariance[obs]
            first += count * center
            second += (
                count * (conditional + np.outer(center, center))
                + gain @ scatter @ gain.T
            )
        updated = first / n
        cov = second / n - np.outer(updated, updated)
        delta = max(np.abs(mu - updated).max(), np.abs(covariance - cov).max())
        mu, covariance = updated, (cov + cov.T) / 2
        if delta < tolerance:
            break
    else:
        raise RuntimeError("EM failed to converge")
    statistic = 0.0
    for obs, count, avg, _ in moments:
        d = avg - mu[obs]
        statistic += count * d @ np.linalg.solve(covariance[np.ix_(obs, obs)], d)
    df = sum(len(obs) for obs, *_ in moments) - p
    return {
        "statistic": statistic,
        "df": df,
        "p_value": stats.chi2.sf(statistic, df),
        "iterations": iteration,
        "max_change": delta,
        "records": n,
        "patterns": len(patterns),
        "smallest_pattern": min(g[1] for g in moments),
        "condition": np.linalg.cond(covariance),
    }


class WeatherEncoder(BaseEstimator, TransformerMixin):
    """Fit numeric imputation and scaling with a train-fitted category representation."""

    def __init__(self, method="ordinal", imputation="median", scaling="standard"):
        self.method = method
        self.imputation = imputation
        self.scaling = scaling

    def fit(self, X: pd.DataFrame, y=None) -> "WeatherEncoder":
        if self.method not in {"onehot", "ordinal", "frequency", "binary", "target"}:
            raise ValueError(f"Unknown encoding method: {self.method}")
        self.numeric_ = X.select_dtypes("number").columns.tolist()
        self.cats_ = [c for c in X if c not in self.numeric_ + ["Date"]]
        numeric = X[self.numeric_]
        if self.imputation == "knn":
            self.distance_scaler_ = StandardScaler().fit(numeric)
            reference = numeric.sample(
                n=min(KNN_REFERENCE_N, len(numeric)), random_state=RANDOM_STATE
            )
            self.imputer_ = KNNImputer(n_neighbors=10).fit(
                self.distance_scaler_.transform(reference)
            )
        else:
            self.imputer_ = SimpleImputer(strategy=self.imputation).fit(numeric)
        scalers = {
            "standard": StandardScaler(),
            "robust": RobustScaler(),
            "minmax": MinMaxScaler(),
            **{
                kind: QuantileTransformer(
                    output_distribution=kind, random_state=RANDOM_STATE
                )
                for kind in ("uniform", "normal")
            },
        }
        self.numeric_scaler_ = scalers[self.scaling].fit(self.impute_numeric(numeric))
        cat = X[self.cats_].fillna("Missing")
        self.ordinal_ = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).fit(cat)
        self.names_ = self.numeric_ + self.cats_
        if self.method == "onehot":
            self.onehot_ = OneHotEncoder(
                drop="first", handle_unknown="ignore", sparse_output=False
            ).fit(cat)
            self.names_ = self.numeric_ + list(
                self.onehot_.get_feature_names_out(self.cats_)
            )
        if self.method == "binary":
            self.widths_ = [
                len(values).bit_length() for values in self.ordinal_.categories_
            ]
            self.names_ = self.numeric_ + [
                f"{c}_bit{bit}"
                for c, w in zip(self.cats_, self.widths_)
                for bit in range(w)
            ]
        if self.method == "frequency":
            self.maps_ = {c: cat[c].value_counts(normalize=True) for c in self.cats_}
        if self.method == "target":
            self.prior_ = np.mean(y)
            self.maps_ = {}
            for col in self.cats_:
                grouped = (
                    pd.Series(np.asarray(y), index=cat.index)
                    .groupby(cat[col])
                    .agg(["sum", "count"])
                )
                self.maps_[col] = (grouped["sum"] + TARGET_SMOOTHING * self.prior_) / (
                    grouped["count"] + TARGET_SMOOTHING
                )
        return self

    def impute_numeric(self, numeric):
        if self.imputation == "knn":
            standardized = self.distance_scaler_.transform(numeric)
            return self.distance_scaler_.inverse_transform(
                self.imputer_.transform(standardized)
            )
        return self.imputer_.transform(numeric)

    def encode_categories(self, cat):
        if self.method == "onehot":
            values = self.onehot_.transform(cat)
        elif self.method in {"ordinal", "binary"}:
            values = self.ordinal_.transform(cat)
            if self.method == "binary":
                codes = values.astype(int) + 1
                values = np.column_stack(
                    [
                        (codes[:, j] >> bit) & 1
                        for j, w in enumerate(self.widths_)
                        for bit in range(w)
                    ]
                )
        else:
            fallback = self.prior_ if self.method == "target" else 0.0
            values = np.column_stack(
                [cat[c].map(self.maps_[c]).fillna(fallback) for c in self.cats_]
            )
        return values

    def temporal_categories(self, X: pd.DataFrame, y) -> np.ndarray:
        """Encode each training block from labels before its temporal embargo."""
        values = np.full((len(X), len(self.cats_)), 0.5)
        cat = X[self.cats_].fillna("Missing")
        labels = np.asarray(y)
        for train, valid in expanding(X.Date):
            historical = cat.iloc[train]
            prior = labels[train].mean()
            for j, col in enumerate(self.cats_):
                summary = (
                    pd.Series(labels[train], index=historical.index)
                    .groupby(historical[col])
                    .agg(["sum", "count"])
                )
                mapping = (summary["sum"] + TARGET_SMOOTHING * prior) / (
                    summary["count"] + TARGET_SMOOTHING
                )
                values[valid, j] = cat[col].iloc[valid].map(mapping).fillna(prior)
        return values

    def combine(self, X, values):
        numeric = self.numeric_scaler_.transform(self.impute_numeric(X[self.numeric_]))
        return np.column_stack([numeric, values])

    def transform(self, X):
        return self.combine(X, self.encode_categories(X[self.cats_].fillna("Missing")))

    def fit_transform(self, X, y=None, **kwargs):
        self.fit(X, y)
        if self.method == "target":
            return self.combine(X, self.temporal_categories(X, y))
        return self.transform(X)


def log_tail(statistic, p, distribution):
    """Recover log survival beyond floating-point probability range."""
    if p > np.finfo(float).tiny:
        return np.log(p)
    at_stat = distribution.logpdf(statistic)
    area, error = quad(
        lambda offset: np.exp(distribution.logpdf(statistic + offset) - at_stat),
        0,
        np.inf,
        epsabs=1e-10,
    )
    if area <= 0 or error > 1e-7 * area:
        raise ArithmeticError("Tail integration did not reach tolerance")
    return at_stat + np.log(area)


def feature_ranks(X, y, names, numeric):
    """Rank original attributes on a one-column-per-attribute representation."""
    n = len(numeric)
    f, fp = f_classif(X[:, :n], y)
    chi = [
        stats.chi2_contingency(pd.crosstab(X[:, j], y))[:3]
        for j in range(n, X.shape[1])
    ]
    stats_table = pd.DataFrame(
        {
            "score": list(f) + [s for s, p, df in chi],
            "p": list(fp) + [p for s, p, df in chi],
        },
        index=names,
    )
    # Compare significance across tests with different degrees of freedom.
    f_dist = stats.f(1, len(y) - 2)
    log_p = [log_tail(score, p, f_dist) for score, p in zip(f, fp)]
    log_p.extend(log_tail(score, p, stats.chi2(df)) for score, p, df in chi)
    stats_table["neg_log10_p"] = -np.asarray(log_p) / np.log(10)
    ranked = {"ANOVA+chi2": np.argsort(log_p, kind="stable")}
    # Discrete MI depends on category membership, not standardized code values.
    mi_input = X.copy()
    for j in range(n, X.shape[1]):
        mi_input[:, j] = np.unique(X[:, j], return_inverse=True)[1]
    mi = mutual_info_classif(
        mi_input,
        y,
        discrete_features=np.arange(X.shape[1]) >= n,
        random_state=RANDOM_STATE,
    )
    models = {
        "RF": RandomForestClassifier(
            n_estimators=40, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "GB": GradientBoostingClassifier(
            n_estimators=30, max_depth=2, random_state=RANDOM_STATE
        ),
    }
    scores = {"MI": mi}
    for name, model in models.items():
        scores[name] = model.fit(X, y).feature_importances_
    for name, score in scores.items():
        ranked[name] = np.argsort(-score, kind="stable")
    return ranked, stats_table.join(pd.DataFrame(scores, index=names))


def classifier():
    return LogisticRegression(
        max_iter=500, solver="liblinear", random_state=RANDOM_STATE
    )


def rfe_order(matrix, y):
    selector = RFE(classifier(), n_features_to_select=1, step=1).fit(matrix, y)
    return np.argsort(selector.ranking_)


def nested_rfe_count(frame, y, counts):
    """RFECV with fresh preprocessing and recursive elimination inside each inner split."""
    scores = {k: [] for k in counts}
    for tr, va in expanding(frame.Date, splits=3):
        encoder = WeatherEncoder()
        x = encoder.fit_transform(frame.iloc[tr], y[tr])
        z = encoder.transform(frame.iloc[va])
        scaler = StandardScaler().fit(x)
        x, z = scaler.transform(x), scaler.transform(z)
        order = rfe_order(x, y[tr])
        for k in counts:
            ix = order[:k]
            pred = classifier().fit(x[:, ix], y[tr]).predict(z[:, ix])
            scores[k].append(f1_score(y[va], pred, average="macro"))
    return max(counts, key=lambda k: np.mean(scores[k]))


class RankedSelector(BaseEstimator, TransformerMixin):
    """Restrict unseen rows to the columns selected from the fitted training partition."""

    def __init__(self, method, count, names, numeric):
        self.method, self.count = method, count
        self.names, self.numeric = names, numeric

    def fit(self, X, y):
        if self.method == "RFE":
            order = rfe_order(X, y)
        elif self.method == "all":
            order = np.arange(X.shape[1])
        else:
            ranks, _ = feature_ranks(X, y, self.names, self.numeric)
            order = ranks[self.method]
        self.indices_ = order[: self.count]
        return self

    def transform(self, X):
        return X[:, self.indices_]
