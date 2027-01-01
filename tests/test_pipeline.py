"""Invariants of the data pipeline and the evaluation code.

Run with `pytest -q`. Tests that need the catalog are skipped if data/raw is empty.
"""
import numpy as np
import pandas as pd
import pytest

from src import data as D
from src.models import SingleFeatureRule
from src.train import load_train, recall_at_k
from src.utils import ROOT, load_config

cfg = load_config()
needs_data = pytest.mark.skipif(not (ROOT / cfg["paths"]["raw"]).exists(),
                                reason="raw catalog not downloaded (see data/README.md)")


@pytest.fixture(scope="module")
def raw():
    return D.add_source_id(D.load_raw(cfg), cfg)


@pytest.fixture(scope="module")
def table():
    return D.build(cfg)


@needs_data
def test_one_row_per_source(table):
    assert table["source"].is_unique


@needs_data
def test_no_source_in_both_splits(table):
    tr, te = table[table.split == "train"], table[table.split == "test"]
    assert not set(tr.source) & set(te.source)
    assert len(tr) + len(te) == len(table)


@needs_data
def test_split_is_reproducible(table):
    pd.testing.assert_frame_equal(table, D.build(cfg))


@needs_data
def test_split_is_stratified(table):
    prev = table.groupby("split")["is_repeater"].mean()
    assert abs(prev["train"] - prev["test"]) < 0.005


@needs_data
def test_quality_cuts(raw, table):
    kept_events = raw[raw.tns_name.isin(table.tns_name)]
    assert (kept_events[["excluded_flag", "citizen_science_flag", "sidelobe_flag"]] == 0).all().all()


@needs_data
def test_first_burst_is_earliest_clean_detection(raw, table):
    first = D.clean(raw, cfg).groupby("source")["mjd_400"].min()
    assert np.allclose(table.set_index("source")["mjd_400"], first.loc[table.source])


@needs_data
def test_followup_cutoff(raw, table):
    assert table["mjd_400"].max() <= raw["mjd_400"].max() - cfg["population"]["min_followup_days"]


@needs_data
def test_labels_match_catalog(raw, table):
    known = set(raw.repeater_name.dropna())
    assert set(table.loc[table.is_repeater == 1, "source"]) <= known
    assert not set(table.loc[table.is_repeater == 0, "source"]) & known


def test_features_exclude_confounders_and_leaky_columns():
    feats = set(cfg["features"])
    leaky = {"repeater_name", "previous_name", "exp_up", "exp_low", "ra", "dec", "ra_err", "dec_err",
             "gl", "gb", "mjd_400", "mjd_inf", "catalog1_flag", "event_id", "tns_name"}
    assert not feats & set(cfg["confounders"])
    assert not feats & leaky


@needs_data
def test_model_features_are_complete(table):
    assert not table[cfg["features"]].isna().any().any()


@needs_data
def test_train_loader_returns_only_train_rows(table):
    X, y = load_train(cfg)
    assert len(X) == (table.split == "train").sum()
    assert y.sum() == table.loc[table.split == "train", "is_repeater"].sum()


def test_rule_baseline_score_does_not_depend_on_batch():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"bandwidth": rng.uniform(30, 400, 200)})
    m = SingleFeatureRule("bandwidth", -1.0).fit(X, rng.integers(0, 2, 200))
    whole = m.predict_proba(X)[:, 1]
    one_by_one = np.array([m.predict_proba(X.iloc[[i]])[0, 1] for i in range(len(X))])
    assert np.allclose(whole, one_by_one)


def test_recall_at_k():
    y = np.r_[np.ones(100), np.zeros(900)].astype(int)
    assert recall_at_k(y, y.astype(float), 0.10) == 1.0          # perfect ranking
    assert abs(recall_at_k(y, np.zeros(1000), 0.10) - 0.10) < 0.05  # constant score ~ random


def test_point_metrics_on_a_known_case():
    from src.evaluate import point_metrics
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([.9, .2, .8, .1, .1, .1, .1, .1, .1, .1])
    m = point_metrics(y, s, thr=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 7)
    assert m["recall_at_thr"] == 0.5 and m["precision_at_thr"] == 0.5
    assert m["recall_at_10pct"] == 0.5 and m["precision_at_10pct"] == 1.0
