"""Checks of the explanation code on cases with a known answer."""
import numpy as np
import pandas as pd
import pytest

from src.explain import ale_curve, ale_edges, group_shap, tree_shap
from src.explain_quality import deletion_curves, noise_gain_share, row_spearman
from src.models import make_lgbm


@pytest.fixture(scope="module")
def toy():
    """Only `a` matters; `b` and `c` are noise."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(800, 3)), columns=["a", "b", "c"])
    y = (X["a"] + 0.3 * rng.normal(size=800) > 0.8).astype(int).to_numpy()
    return X, y, make_lgbm(seed=0, n_estimators=50, num_leaves=4).fit(X, y)


def test_shap_adds_up_and_finds_the_relevant_feature(toy):
    X, _, m = toy
    v, base = tree_shap(m, X)
    assert np.allclose(v.sum(1) + base, m.predict(X, raw_score=True))
    assert np.abs(v).mean(0).argmax() == 0
    g = group_shap(v, list(X.columns), {"signal": ["a"], "noise": ["b", "c"]})
    assert np.allclose(g.sum(axis=1), v.sum(1))


def test_deletion_in_shap_order_moves_the_score_more(toy):
    X, _, m = toy
    v, _ = tree_shap(m, X)
    top = np.argsort(-np.abs(v), axis=1)
    for similar in (False, True):
        first = deletion_curves(m, X[:100], X, top[:100], similar, 0)[:, 0].mean()
        last = deletion_curves(m, X[:100], X, top[:100, ::-1], similar, 0)[:, 0].mean()
        assert first > 5 * last


def test_ale_recovers_a_linear_effect_despite_correlation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=2000)
    X = pd.DataFrame({"a": a, "b": a + 0.2 * rng.normal(size=2000)})
    e = ale_edges(X["a"])
    c = ale_curve(lambda Z: (2 * Z["a"] + 3 * Z["b"]).to_numpy(), X, "a", e)
    assert np.allclose(np.diff(c) / np.diff(e), 2)


def test_row_spearman():
    a = np.array([[1, 2, 3, 4.0], [1, 2, 3, 4.0]])
    assert np.allclose(row_spearman(a, np.array([[10, 20, 30, 40.0], [4, 3, 2, 1.0]])), [1, -1])


def test_noise_splits_are_detected():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    X = pd.DataFrame({"clean": rng.normal(size=600), "noisy": 1.0 + 1e-8 * y})
    share = noise_gain_share(make_lgbm(seed=0, n_estimators=20, num_leaves=3).fit(X, y), X)
    assert share["noisy"] > 0.99 and share.get("clean", 0) == 0
