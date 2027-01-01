"""Model definitions: baselines and the main model.

Every model is a scikit-learn estimator with fit / predict_proba, so CV, test evaluation
and XAI treat them all the same way.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Heavy-tailed positive quantities -> log10 (with a floor); signed heavy-tailed -> arcsinh.
LOG_COLS = ["width_fitb", "bc_width", "flux", "fluence", "dm_exc_ne2001", "bonsai_snr", "scat_time"]
ASINH_COLS = ["sp_idx", "sp_run"]
# scat_time == 0 means "scattering not significant" (F-test); 0.1 ms is below CHIME's ~1 ms
# resolution, so it is used as the floor instead of letting zeros become an artificial cluster.
LOG_FLOOR = {"scat_time": 1e-4}
DEFAULT_FLOOR = 1e-6


class SingleFeatureRule(BaseEstimator, ClassifierMixin):
    """Heuristic baseline: score = sign * feature (e.g. narrower bandwidth -> more repeater-like).

    Only the fill value and the scaling are learned, and only on the training data, so the
    score of a source never depends on which other sources are scored with it.
    """

    def __init__(self, feature="bandwidth", sign=-1.0):
        self.feature = feature
        self.sign = sign

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        x = X[self.feature].astype(float)
        self.fill_ = float(x.median())
        s = self.sign * x.fillna(self.fill_).to_numpy()
        self.mu_, self.sd_ = float(s.mean()), float(s.std() + 1e-12)
        return self

    def predict_proba(self, X):
        s = self.sign * X[self.feature].astype(float).fillna(self.fill_).to_numpy()
        p = 1.0 / (1.0 + np.exp(-(s - self.mu_) / self.sd_))  # monotone map to (0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def apply_transforms(X):
    X = X.copy()
    for c in X.columns:
        if c in LOG_COLS:
            X[c] = np.log10(X[c].clip(lower=LOG_FLOOR.get(c, DEFAULT_FLOOR)))
        elif c in ASINH_COLS:
            X[c] = np.arcsinh(X[c])
    return X


def make_logistic(alpha=1.0, seed=0):
    """Logistic regression (sklearn >= 1.10 parametrisation: alpha = 1 / C)."""
    pre = Pipeline([
        ("transform", FunctionTransformer(apply_transforms, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),   # no missing-indicator: missingness is not a signal
        ("scale", StandardScaler()),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(
        alpha=alpha, class_weight="balanced", max_iter=5000, random_state=seed))])


def make_lgbm(seed=0, **params):
    defaults = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=seed, n_jobs=1, verbose=-1)
    defaults.update(params)
    return LGBMClassifier(**defaults)


def make_majority():
    return DummyClassifier(strategy="prior")
