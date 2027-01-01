"""Model definitions: baselines and the main model.

Every model is a scikit-learn estimator with fit / predict_proba, so CV, test evaluation
and XAI treat them all the same way.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Heavy-tailed positive quantities -> log10; signed heavy-tailed -> arcsinh.
LOG_COLS = ["width_fitb", "bc_width", "flux", "fluence", "dm_exc_ne2001", "bonsai_snr", "scat_time"]
ASINH_COLS = ["sp_idx", "sp_run"]


class SingleFeatureRule(BaseEstimator, ClassifierMixin):
    """Heuristic baseline: score = sign * feature (e.g. narrower bandwidth -> more repeater-like).

    It has no trainable parameters except the median used to fill missing values.
    """

    def __init__(self, feature="bandwidth", sign=-1.0):
        self.feature = feature
        self.sign = sign

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.fill_ = float(X[self.feature].median())
        return self

    def predict_proba(self, X):
        s = self.sign * X[self.feature].fillna(self.fill_).to_numpy(dtype=float)
        p = 1.0 / (1.0 + np.exp(-(s - s.mean()) / (s.std() + 1e-12)))  # monotone map to (0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _apply_transforms(X):
    X = X.copy()
    for c in X.columns:
        if c in LOG_COLS:
            X[c] = np.log10(X[c].clip(lower=1e-6))
        elif c in ASINH_COLS:
            X[c] = np.arcsinh(X[c])
    return X


def _transform(features):
    return FunctionTransformer(_apply_transforms, feature_names_out="one-to-one")


def make_logistic(features, C=1.0, seed=0):
    pre = Pipeline([
        ("transform", _transform(features)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=seed))])


def make_lgbm(seed=0, **params):
    defaults = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=seed, n_jobs=1, verbose=-1)
    defaults.update(params)
    return LGBMClassifier(**defaults)


def make_majority():
    return DummyClassifier(strategy="prior")
