"""Checks of the decision layer: cost, coincidences, tiers and the published priority list."""
import numpy as np
import pandas as pd
import pytest

from src import data as D
from src import stakeholder as S
from src.utils import ROOT, load_config

cfg = load_config()
needs_data = pytest.mark.skipif(not (ROOT / cfg["paths"]["raw"]).exists(), reason="raw catalog not downloaded")
LIST = ROOT / "results" / "priority_list.csv"


def test_tiers():
    t = S.assign_tier(np.array([False, True, True, True]), np.array(["spectrum", S.DISTANCE, "spectrum", "time profile"]),
                      np.array([1.0, 1.0, 0.8, 0.5]), 0.8)
    assert t.tolist() == [0, 3, 1, 2]


def test_close_pairs_equals_brute_force():
    rng = np.random.default_rng(0)
    a, b = ((rng.uniform(0, 360, n), rng.uniform(60, 90, n), rng.uniform(0, 50, n)) for n in (300, 200))
    i, j, sep = S.close_pairs(a, b, 5, 3)
    u = [np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]) for r, d in ((np.deg2rad(x[0]), np.deg2rad(x[1])) for x in (a, b))]
    full = np.rad2deg(np.arccos(np.clip(u[0].T @ u[1], -1, 1)))
    ok = (full < 5) & (np.abs(a[2][:, None] - b[2][None]) < 3)
    assert len(i) > 50 and set(zip(i, j)) == set(zip(*np.nonzero(ok))) and np.allclose(sep, full[i, j])


def test_hours_until_the_second_burst():
    days = 1000.0
    ev = pd.DataFrame({"source": ["A", "A", "A", "B", "C"], "repeater_name": ["A", "A", "A", "B", None], "sub_num": 0,
                       "mjd_400": np.array([10, 30, 500, 40, 50]) + S.EXPOSURE_START, "exp_up": [50.0] * 5, "exp_low": [np.nan] * 5})
    h = S.second_burst(ev, S.EXPOSURE_START + days)
    assert np.isclose(h.loc["A", "hours"], 20 * 50 / days) and np.isnan(h.loc["B", "hours"]) and "C" not in h.index


def test_share_ci_counts_sources_not_rows():
    hit = np.array([True] * 50 + [False] * 50)
    wide = S.share_ci(hit, np.ones(100, bool), np.repeat([0, 1], 50), 0)     # two sources only
    assert wide[0] == 0.5 and wide[1] == 0 and wide[2] == 1


@needs_data
def test_external_table_matches_the_catalog():
    ext = pd.read_csv(S.EXTERNAL)
    raw = D.load_raw(cfg)
    rep = set(raw["repeater_name"].dropna())
    assert ext["source"].is_unique and ext["source"].isin(raw["tns_name"]).all()
    assert ((ext["catalog2_label"] == "repeater") == ext["source"].isin(rep)).all()


@needs_data
@pytest.mark.skipif(not LIST.exists(), reason="run src.stakeholder first")
def test_priority_list_has_no_known_repeaters():
    lst, ext = pd.read_csv(LIST), pd.read_csv(S.EXTERNAL)
    known = set(D.load_raw(cfg)["repeater_name"].dropna()) | set(ext.loc[ext.status == "confirmed", "source"])
    assert lst["source"].is_unique and not set(lst["source"]) & known
    assert lst["score"].is_monotonic_decreasing and (lst["tier"] > 0).sum() == round(0.10 * len(lst))
