"""From the model and its explanations to a decision for the committee that allocates follow-up time.

1. Label update: Cook et al. (2026, arXiv:2605.08410) revised the status of some sources after Catalog 2 was
   released (data/external/). The main results keep the catalog labels; the update is used as a sensitivity
   analysis and as an external check of the model.
2. Reasons: do flagged sources repeat more or less often depending on their main reason? Measured out-of-fold on
   train, so the explained model never saw the source. The test split is reported apart.
3. Cost: hours of CHIME exposure until the second burst of the known repeaters, which of them the model finds, and
   how fast a flag loses its value while the source is observed without a repeat.
4. An intuitive action that the data do not support: tuning the receiver to the peak frequency of the first burst.
5. Label-free check: one-off sources that share position and DM with another one-off are likely unlabelled repeats.
   Are they more common among the sources that the model flags than chance allows?
6. Priority list: every apparent non-repeater, scored by models that did not train on it, with tier and reason.

Hours always mean hours of CHIME exposure, which accumulate in daily transits of a few minutes.

Outputs: results/action_*.csv, results/priority_list.csv and results/figures/action_evidence.png
"""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src import data as D
from src.evaluate import BUDGET, load_split
from src.explain import BLUE, INK, MUTED, ORANGE, bootstrap_models, group_shap, tree_shap
from src.train import corrected_ttest, cv_folds, recall_at_k
from src.utils import ROOT, load_config, save_figure, set_seed

matplotlib.use("Agg")
EXTERNAL = ROOT / "data" / "external" / "repeater_status_cook2026.csv"
DISTANCE = "distance (DM)"
EXPOSURE_START = 58365.0     # MJD of 2018-09-04, from which the catalog counts exposure


# ---------------------------------------------------------------- shared pieces
def top_mask(s, frac=BUDGET):
    """True for the best `frac` of the scores."""
    k = max(1, int(round(frac * len(s))))
    out = np.zeros(len(s), bool)
    out[np.argsort(-np.asarray(s), kind="stable")[:k]] = True
    return out


def explain(model, X, groups):
    """Raw score, contribution of each group and main group of every source."""
    v, base = tree_shap(model, X)
    g = group_shap(v, list(X.columns), groups)
    return v.sum(1) + base, g


def assign_tier(flagged, main, stays, min_stays):
    """1: the burst itself looks repeater-like and the source is a stable choice; 2: the same, but unstable;
    3: flagged mainly because the source is nearby; 0: not flagged."""
    return np.select([~flagged, main == DISTANCE, stays >= min_stays], [0, 3, 1], default=2)


def share_ci(hit, member, cluster, seed, n=2000):
    """Share of `hit` among `member` rows, with a 95 % bootstrap interval that resamples whole sources."""
    t = pd.DataFrame({"c": cluster, "h": hit & member, "m": member}).groupby("c")[["h", "m"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    b = [t[rng.integers(0, len(t), len(t))].sum(0) for _ in range(n)]
    return t[:, 0].sum() / t[:, 1].sum(), *np.percentile([h / max(1, m) for h, m in b], [2.5, 97.5])


# ---------------------------------------------------------------- 2. reasons, out-of-fold
def out_of_fold(model, X, y, folds, cfg):
    """Score, main reason, stability and tier of every held-out source, in every CV fold."""
    groups, act = cfg["xai"]["groups"], cfg["action"]

    def one(i, tr, va):
        m, V = clone(model).fit(X.iloc[tr], y[tr]), X.iloc[va]
        raw, g = explain(m, V, groups)
        flagged = top_mask(raw)
        boot = bootstrap_models_serial(model, X.iloc[tr], y[tr], act["n_refit_cv"], cfg["seed"] + 1000 * i)
        stays = np.mean([top_mask(b.predict(V, raw_score=True)) for b in boot], axis=0)
        main = g.abs().idxmax(axis=1).to_numpy()
        return pd.DataFrame({"fold": i, "i": va, "y": y[va], "raw": raw, "flagged": flagged, "main": main,
                             "stays": stays, "tier": assign_tier(flagged, main, stays, act["min_stays"])})
    return pd.concat(joblib.Parallel(n_jobs=-1)(joblib.delayed(one)(i, tr, va) for i, (tr, va) in enumerate(folds)),
                     ignore_index=True)


def bootstrap_models_serial(model, X, y, n, seed):
    with joblib.parallel_config(backend="sequential"):
        return bootstrap_models(model, X, y, n, seed)


def budget_rules(R):
    """Recall with the same number of observed sources: score only, or burst-driven sources first."""
    rows = []
    for f, z in R.groupby("fold"):
        k, pos = int(z.flagged.sum()), z.y.sum()
        first = z[z.main != DISTANCE].nlargest(k, "raw")
        rows.append({"fold": f, "score_only": z[z.flagged].y.sum() / pos, "burst_driven_first": first.y.sum() / pos})
    return pd.DataFrame(rows)


def same_score_gap(R, seed, n=400):
    """Flagged sources with distance as main reason: share that repeats minus the share expected from their score.

    The expectation is a logistic curve of repeats against score fitted on the other flagged sources.
    """
    F = R[R.flagged]

    def gap(z):
        a, b = z[z.main != DISTANCE], z[z.main == DISTANCE]
        m = LogisticRegression(C=1e6, max_iter=1000).fit(a[["raw"]], a["y"])
        return b["y"].mean(), m.predict_proba(b[["raw"]])[:, 1].mean()
    seen, expected = gap(F)
    rng, by = np.random.default_rng(seed), dict(list(F.groupby("i")))
    ids, diff = list(by), []
    for _ in range(n):
        z = pd.concat([by[ids[j]] for j in rng.integers(0, len(ids), len(ids))])
        if (z.main == DISTANCE).any():
            diff.append(np.subtract(*gap(z)))
    return seen, expected, *np.percentile(diff, [2.5, 97.5])


# ---------------------------------------------------------------- 3. cost
def hours_per_day(ev, catalog_end):
    return (ev["exp_up"].fillna(0) + ev["exp_low"].fillna(0)) / (catalog_end - EXPOSURE_START)


def second_burst(events, catalog_end):
    """Per repeater: days and hours of exposure between the first two detections (NaN: no second clean one)."""
    ev = events[(events["sub_num"] == 0) & events["repeater_name"].notna()].sort_values("mjd_400")
    g = ev.groupby("source")
    first = g.first()
    days = g["mjd_400"].apply(lambda t: t.iloc[1] - t.iloc[0] if len(t) > 1 else np.nan)
    return pd.DataFrame({"days": days, "hours": days * hours_per_day(first, catalog_end)})


def pilot_size(p1, p2, power=0.8, alpha=0.05):
    """Sources per arm needed to detect p1 > p2 (one-sided test of two proportions)."""
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))


# ---------------------------------------------------------------- 5. coincidences in position and DM
def close_pairs(a, b, max_sep, max_ddm):
    """Index pairs (i in a, j in b) closer than `max_sep` degrees and `max_ddm` pc/cc. Inputs: arrays ra, dec, dm."""
    order = np.argsort(b[2])
    lo, hi = (np.searchsorted(b[2][order], a[2] + k * max_ddm) for k in (-1, 1))
    i = np.repeat(np.arange(len(a[2])), hi - lo)
    j = order[np.arange(len(i)) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + np.repeat(lo, hi - lo)]
    ra1, de1, ra2, de2 = np.deg2rad([a[0][i], a[1][i], b[0][j], b[1][j]])
    c = np.sin(de1) * np.sin(de2) + np.cos(de1) * np.cos(de2) * np.cos(ra1 - ra2)
    sep = np.rad2deg(np.arccos(np.clip(c, -1, 1)))
    ok = sep < max_sep
    return i[ok], j[ok], sep[ok]


def coordinates(ev):
    return ev["ra"].to_numpy(), ev["dec"].to_numpy(), ev["dm_fitb"].fillna(ev["bonsai_dm"]).to_numpy()


def coincidences(pool, flagged, max_sep, max_ddm, seed, n_shift=1000):
    """Pairs of one-offs that share position and DM, against the number expected after rotating the sky in RA."""
    c = coordinates(pool)
    i, j, sep = close_pairs(c, c, max_sep, max_ddm)
    k = i < j
    i, j, sep = i[k], j[k], sep[k]
    obs = (len(i), int((flagged[i] | flagged[j]).sum()))
    rng, sky = np.random.default_rng(seed), []
    for shift in rng.uniform(5, 355, n_shift):
        a, b, _ = close_pairs(c, ((c[0] + shift) % 360, c[1], c[2]), max_sep, max_ddm)
        a, b = a[a != b], b[a != b]
        sky.append((len(a) / 2, (flagged[a] | flagged[b]).sum() / 2))
    sky = np.array(sky)
    p = [(1 + (sky[:, q] >= obs[q]).sum()) / (1 + n_shift) for q in (0, 1)]
    return (i, j, sep), obs, sky.mean(0), p


def match_known_repeaters(pool, raw, cfg):
    """Known repeater that matches each one-off source in position and DM ("" if none): bursts that carry no
    repeater name in the catalog but probably come from a known repeater."""
    rep = raw[raw["repeater_name"].notna() & (raw["sub_num"] == 0)]
    rep = rep.assign(dm_fitb=rep["dm_fitb"].fillna(rep["bonsai_dm"])).groupby("repeater_name")[["ra", "dec", "dm_fitb"]].median()
    i, j, _ = close_pairs(coordinates(pool), tuple(rep[c].to_numpy() for c in rep), *cfg["action"]["same_source"])
    name = np.full(len(pool), "", dtype=object)
    name[i] = rep.index.to_numpy()[j]
    return name


# ---------------------------------------------------------------- 6. priority list
def score_pool(cfg, model, d_tr, X_tr, y_tr, folds):
    """Score, main reason and stability of every one-off source of the catalog, recent ones included."""
    groups, feats = cfg["xai"]["groups"], cfg["features"]
    raw = D.add_source_id(D.load_raw(cfg), cfg)
    end = raw["mjd_400"].max()
    open_cfg = {**cfg, "population": {**cfg["population"], "min_followup_days": 0}}
    pool = D.apply_scope(D.one_row_per_source(D.clean(raw, cfg), cfg), open_cfg, end, [])
    pool = pool[pool["is_repeater"] == 0].reset_index(drop=True)
    pos_tr = pd.Series(np.arange(len(d_tr)), index=d_tr["source"]).reindex(pool["source"]).to_numpy()
    in_train = ~np.isnan(pos_tr)
    idx = pos_tr[in_train].astype(int)

    # score and reason: out-of-fold (mean of the repeats) for train sources, the evaluated model for the rest
    score, g = explain(model, pool[feats], groups)
    g = g.to_numpy().copy()
    acc_s, acc_g, cnt = np.zeros(len(y_tr)), np.zeros((len(y_tr), len(groups))), np.zeros(len(y_tr))

    def held_out(tr, va):
        return (*explain(clone(model).fit(X_tr.iloc[tr], y_tr[tr]), X_tr.iloc[va], groups), va)
    for s, gg, va in joblib.Parallel(n_jobs=-1)(joblib.delayed(held_out)(tr, va) for tr, va in folds):
        acc_s[va] += s; acc_g[va] += gg.to_numpy(); cnt[va] += 1
    score[in_train], g[in_train] = (acc_s / cnt)[idx], (acc_g / cnt[:, None])[idx]
    main = np.abs(g).argmax(1)

    # stability: refits on bootstrap resamples; a train source is judged only by refits that did not use it
    boot = bootstrap_models(model, X_tr, y_tr, cfg["xai"]["n_retrain"], cfg["seed"])
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    stays, agree, seen = np.zeros(len(pool)), np.zeros(len(pool)), np.zeros(len(pool))
    for b, m in enumerate(boot):
        rng = np.random.default_rng(cfg["seed"] + b)           # same draws as in bootstrap_models
        used = np.zeros(len(y_tr), bool)
        used[np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]] = True
        out = np.ones(len(pool), bool)
        out[in_train] = ~used[idx]
        s, gb = explain(m, pool.loc[out, feats], groups)
        gb, rows = gb.to_numpy(), np.flatnonzero(out)
        mb = np.abs(gb).argmax(1)
        seen[rows] += 1
        stays[rows] += top_mask(s)
        agree[rows] += (mb == main[rows]) & (np.sign(gb[np.arange(len(mb)), mb]) == np.sign(g[rows, main[rows]]))
    pool["raw"], pool["score"] = score, 1 / (1 + np.exp(-score))
    pool["main_reason"] = np.array(list(groups))[main]
    pool["reason_agreement"], pool["stays_in_list"] = agree / seen, stays / seen
    pool["hours_since_first_burst"] = (end - pool["mjd_400"]) * hours_per_day(pool, end)
    pool["scored_by"] = np.where(in_train, "out-of-fold", "evaluated model")

    pool["known_repeater"] = match_known_repeaters(pool, raw, cfg)
    return pool


# ---------------------------------------------------------------- figure
def plot(reasons, curve, ext, base_rate, path):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.45), width_ratios=[1.1, 1, 1.05])
    ax = axes[0]
    for j, r in enumerate(["spectrum", "time profile", DISTANCE]):
        c = reasons[(reasons.by == "main reason") & (reasons.group == r)].set_index("split")
        cv, te = c.loc["cv"], c.loc["test"]
        ax.plot([100 * cv.lo, 100 * cv.hi], [-j, -j], color=BLUE, lw=1.8)
        ax.plot(100 * cv.share, -j, "o", color=BLUE, ms=6)
        ax.plot(100 * te.share, -j - 0.27, "D", mfc="white", mec=ORANGE, mew=1.4, ms=4.5)
        ax.text(max(100 * te.share, 100 * base_rate) + 1.5, -j - 0.28, f"{'test: ' if j == 0 else ''}{te.repeaters:.0f} of {te.n:.0f}",
                fontsize=6.5, color=MUTED, va="center")
    ax.text(19, 0.24, "cross-validation", fontsize=6.5, color=MUTED, ha="center")
    ax.axvline(100 * base_rate, color=MUTED, lw=1, ls=(0, (5, 3)), ymax=0.9)
    ax.text(100 * base_rate + 0.8, 0.62, "all sources", fontsize=6.5, color=MUTED, va="center")
    ax.set_yticks([0, -1, -2], ["Spectrum", "Time\nprofile", "Distance\n(DM)"], color=INK)
    ax.set(xlabel="Flagged sources that repeat (%)", title="By main reason", xlim=(-1, 35), ylim=(-2.55, 0.85))
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    f, al = curve[curve.who == "flagged"], curve[curve.who == "all"]
    ax.fill_between(f.hours, 100 * f.lo, 100 * f.hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(f.hours, 100 * f.share, color=BLUE, lw=1.8)
    ax.plot(al.hours, 100 * al.share, color=MUTED, lw=1.8)
    ax.text(13, 10.2, "flagged", fontsize=7, color=INK); ax.text(28, 2.6, "all sources", fontsize=7, color=INK)
    ax.set(xlabel="Hours observed without a repeat", ylabel="Will still repeat (%)", title="Value of a flag over time",
           xlim=(0, 50), ylim=(0, None))
    ax = axes[2]
    ax.axvspan(90, 101, color=BLUE, alpha=0.15, lw=0)
    for j, (k, col) in enumerate((("coincident pair", BLUE), ("candidate", BLUE), ("confirmed", ORANGE))):
        p = np.sort(100 * ext[ext.kind == k].percentile.to_numpy())
        ax.plot(p, -j + 0.13 * (np.arange(len(p)) % 3 - 1) * (len(p) > 5), "o", color=col, ms=4.5, mec="white", mew=0.5)
    ax.set_yticks([0, -1, -2], ["Close pair\nin catalog", "Candidate\n(2026)", "Confirmed\n(2026)"], color=INK)
    ax.text(88.5, 0.62, "flagged", fontsize=6.5, color=MUTED, ha="right", va="center")
    ax.set(xlabel="Model rank (percentile)", title="One-offs that may repeat", xlim=(0, 101), ylim=(-2.55, 0.85))
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); save_figure(fig, path); plt.close(fig)


# ---------------------------------------------------------------- main
def label_update(cfg, model, logistic, train, test, folds, status):
    """The main metrics with the catalog labels and with the revised ones."""
    (d_tr, X_tr, y_tr), (d, X, y) = train, test
    rows = []

    def add(check, name, labels, yy, scores):
        m = np.mean([(average_precision_score(yv, s), roc_auc_score(yv, s), recall_at_k(yv, s, BUDGET))
                     for yv, s in scores], axis=0)
        rows.append({"check": check, "model": name, "labels": labels, "sources": len(yy), "repeaters": int(yy.sum()),
                     "pr_auc": m[0], "roc_auc": m[1], "recall_at_10pct": m[2]})
    keep = ~d["source"].isin(status.index).to_numpy()
    for name, est in (("lgbm", model), ("logistic", logistic)):
        s = est.predict_proba(X)[:, 1]
        add("test split", name, "catalog", y, [(y, s)])
        add("test split", name, "without the sources under revision", y[keep], [(y[keep], s[keep])])
    st = d_tr["source"].map(status)
    new, keep = np.where(st == "confirmed", 1, y_tr), ~(st == "candidate").to_numpy()

    def cv(yy, k, tr, va):
        tr, va = tr[k[tr]], va[k[va]]
        return yy[va], clone(model).fit(X_tr.iloc[tr], yy[tr]).predict_proba(X_tr.iloc[va])[:, 1]
    for labels, yy, k in (("catalog", y_tr, np.ones(len(y_tr), bool)), ("revised: confirmed in, candidates out", new, keep)):
        add("cross-validation", "lgbm", labels, yy[k],
            joblib.Parallel(n_jobs=-1)(joblib.delayed(cv)(yy, k, tr, va) for tr, va in folds))
    return pd.DataFrame(rows)


def main():
    cfg = load_config(); set_seed(cfg["seed"]); seed, act = cfg["seed"], cfg["action"]
    out = ROOT / "results"
    model, logistic = (joblib.load(out / "models" / f"{m}.joblib") for m in ("lgbm", "logistic"))
    d_tr, X_tr, y_tr = load_split(cfg, "train")
    d, X, y = load_split(cfg, "test")
    folds, n = cv_folds(X_tr, y_tr, cfg), len(y_tr)
    status = pd.read_csv(EXTERNAL).set_index("source")["status"]
    raw = D.add_source_id(D.load_raw(cfg), cfg)
    clean = D.clean(raw, cfg)
    H = second_burst(clean, raw["mjd_400"].max())

    # 1. label update
    lab = label_update(cfg, model, logistic, (d_tr, X_tr, y_tr), (d, X, y), folds, status)
    lab.to_csv(out / "action_label_update.csv", index=False)

    # 2. reasons and tiers: out-of-fold on train; the test split as evaluated (same threshold, reason and stability)
    R = out_of_fold(model, X_tr, y_tr, folds, cfg)
    te = pd.read_csv(out / "xai_flagged_stability.csv")
    te["tier"] = assign_tier(np.ones(len(te), bool), te["main_group"].to_numpy(), te["stays_in_top_list"].to_numpy(),
                             act["min_stays"])
    rows = []
    for by, col, col_te, values in (("main reason", "main", "main_group", ["spectrum", "time profile", DISTANCE]),
                                    ("tier", "tier", "tier", [1, 2, 3])):
        for v in values:
            m = (R.flagged & (R[col] == v)).to_numpy()
            s, lo, hi = share_ci((R.y == 1).to_numpy(), m, R.i.to_numpy(), seed)
            rows.append({"by": by, "group": v, "split": "cv", "n": m.sum() / len(folds), "share": s, "lo": lo, "hi": hi,
                         "unique_sources": R[m].i.nunique(), "repeaters": R[m & (R.y == 1)].i.nunique()})
            t = te[te[col_te] == v]
            rows.append({"by": by, "group": v, "split": "test", "n": len(t), "share": t.is_repeater.mean(),
                         "unique_sources": len(t), "repeaters": t.is_repeater.sum()})
    reasons = pd.DataFrame(rows); reasons.to_csv(out / "action_reasons.csv", index=False)

    # 3. cost
    cost = []

    def add(measure, split, value, lo=np.nan, hi=np.nan, p=np.nan, n_=np.nan):
        cost.append({"measure": measure, "split": split, "value": value, "lo": lo, "hi": hi, "p": p, "n": n_})
    gap = same_score_gap(R, seed)
    add("flagged for distance: share that repeats", "cv", gap[0])
    add("flagged for distance: share expected from their score", "cv", gap[1])
    add("flagged for distance: difference", "cv", gap[0] - gap[1], *gap[2:])
    rules = budget_rules(R)
    add("recall with the same budget: score only", "cv", rules.score_only.mean())
    add("recall with the same budget: distance-driven sources replaced", "cv", rules.burst_driven_first.mean(),
        p=corrected_ttest((rules.burst_driven_first - rules.score_only).to_numpy(), n * 0.8, n * 0.2)[1])
    h_max = act["hours_per_source"]
    for q in (0.25, 0.5, 0.75):
        add(f"hours until the second burst, quantile {q}", "all", H["hours"].quantile(q), n_=H["hours"].notna().sum())
    add(f"repeaters seen again within {h_max} h", "all", (H["hours"] <= h_max).mean(), n_=len(H))
    add("days until the second burst, median", "all", H["days"].median(), n_=H["days"].notna().sum())
    found_tr = R[R.y == 1].groupby("i").flagged.mean()
    found_tr.index = d_tr["source"].to_numpy()[found_tr.index]
    rep_te = d.loc[y == 1, "source"]
    found = pd.concat([found_tr, pd.Series(rep_te.isin(te["source"]).to_numpy(float), index=rep_te)])
    quick, is_tr = (H["hours"].reindex(found.index) <= h_max).to_numpy(), np.arange(len(found)) < len(found_tr)
    for split, m in (("cv", is_tr), ("test", ~is_tr)):
        add(f"recall, second burst within {h_max} h", split, found[m & quick].mean(), n_=int((m & quick).sum()))
        add(f"recall, second burst after {h_max} h or not seen", split, found[m & ~quick].mean(), n_=int((m & ~quick).sum()))
    add("recall, quick minus slow", "cv", found[is_tr & quick].mean() - found[is_tr & ~quick].mean(),
        p=mannwhitneyu(found[is_tr & quick], found[is_tr & ~quick]).pvalue)
    hours_tr = H["hours"].reindex(d_tr["source"]).to_numpy()[R.i]
    all_cv, all_te = np.ones(len(R), bool), np.ones(len(d), bool)
    quick_te = set(found.index[~is_tr & quick])
    yields = {("cv", "model"): share_ci(hours_tr <= h_max, R.flagged.to_numpy(), R.i.to_numpy(), seed),
              ("cv", "random"): share_ci(hours_tr <= h_max, all_cv, R.i.to_numpy(), seed),
              ("test", "model"): share_ci(te["source"].isin(quick_te).to_numpy(), all_te[:len(te)], te["source"].to_numpy(), seed),
              ("test", "random"): share_ci(d["source"].isin(quick_te).to_numpy(), all_te, d["source"].to_numpy(), seed)}
    for (split, who), (v, lo, hi) in yields.items():
        add(f"share that repeats within {h_max} h, {who} choice", split, v, lo, hi)
        add(f"hours per repeater, {who} choice", split, h_max / v, h_max / hi, h_max / lo if lo > 0 else np.inf)
    for split in ("cv", "test"):
        add("sources per arm to confirm model vs random (80 % power)", split,
            pilot_size(yields[split, "model"][0], yields[split, "random"][0]))

    curve = []
    for e in (0, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50):
        for who, m in (("flagged", R.flagged.to_numpy()), ("all", all_cv)):
            left = m & ~((R.y == 1).to_numpy() & (hours_tr <= e))
            v, lo, hi = share_ci((R.y == 1).to_numpy(), left, R.i.to_numpy(), seed, n=500)
            curve.append({"hours": e, "who": who, "share": v, "lo": lo, "hi": hi})
    curve = pd.DataFrame(curve); curve.to_csv(out / "action_flag_value.csv", index=False)

    # 4. does the first burst tell at which frequency to look for the next ones?
    ev = clean[(clean["sub_num"] == 0) & clean["repeater_name"].notna()].dropna(subset=D.FITBURST_COLS)
    ev = ev.assign(bandwidth=ev["high_freq"] - ev["low_freq"]).sort_values("mjd_400")
    nth = ev.groupby("source").cumcount()
    later = ev[nth > 0].groupby("source")[["peak_freq", "bandwidth"]].median()
    pair = ev[nth == 0].set_index("source")[["peak_freq", "bandwidth"]].join(later, rsuffix="_later", how="inner")
    for c in ("peak_freq", "bandwidth"):
        r = spearmanr(pair[c], pair[f"{c}_later"])
        add(f"{c}: first burst vs median of the later ones (Spearman)", "all", r.statistic, p=r.pvalue, n_=len(pair))

    # 5. coincidences, and where the sources revised later stand
    pool = score_pool(cfg, model, d_tr, X_tr, y_tr, folds)
    known = pool[pool["known_repeater"] != ""]
    pool = pool[pool["known_repeater"] == ""].reset_index(drop=True)
    flagged, pct = top_mask(pool["raw"]), pool["raw"].rank(pct=True)
    for max_sep, max_ddm in act["twins"]:
        (i, j, sep), obs, sky, p = coincidences(pool, flagged, max_sep, max_ddm, seed)
        for q, what in enumerate(("pairs of one-offs", "pairs with a flagged source")):
            add(f"{what} within {max_sep} deg and {max_ddm} pc/cc", "all", obs[q], p=p[q])
            add(f"{what} within {max_sep} deg and {max_ddm} pc/cc, expected by chance", "all", sky[q])
    twin = pd.Series("", index=pool.index)        # from the last, widest criterion
    for a, b in ((i, j), (j, i)):
        twin.iloc[a] = pool["source"].to_numpy()[b]
    st = pool["source"].map(status)
    ext = pd.concat([pd.DataFrame({"kind": k, "source": pool["source"][m], "percentile": pct[m], "twin": twin[m]})
                     for k, m in (("coincident pair", twin != ""), ("confirmed", st == "confirmed"), ("candidate", st == "candidate"))])
    ext.sort_values(["kind", "percentile"], ascending=[True, False]).to_csv(out / "action_external_check.csv", index=False)
    cost = pd.DataFrame(cost); cost.to_csv(out / "action_cost.csv", index=False)

    # 6. priority list: known repeaters out (bursts without their name in the catalog, and those confirmed in 2026)
    keep = (st != "confirmed").to_numpy()
    lst = pool[keep].assign(twin=twin[keep], status_2026=st[keep].fillna("")).sort_values("raw", ascending=False).reset_index(drop=True)
    lst["tier"] = assign_tier(top_mask(lst["raw"]), lst["main_reason"].to_numpy(), lst["stays_in_list"].to_numpy(), act["min_stays"])
    lst["rank"] = lst.index + 1
    lst = lst.rename(columns={"dm_exc_ne2001": "dm_excess", "mjd_400": "first_burst_mjd"})[[
        "rank", "source", "tier", "score", "main_reason", "reason_agreement", "stays_in_list", "hours_since_first_burst",
        "twin", "status_2026", "ra", "dec", "dm_excess", "bandwidth", "first_burst_mjd", "scored_by"]]
    lst.to_csv(out / "priority_list.csv", index=False, float_format="%.5g")

    plot(reasons, curve, ext, y_tr.mean(), ROOT / cfg["paths"]["figures"] / "action_evidence.png")

    pd.set_option("display.width", 230, "display.max_colwidth", 80, "display.max_columns", 20)
    print(lab.round(3).to_string(index=False)); print(); print(reasons.round(3).to_string(index=False)); print()
    print(cost.round(3).to_string(index=False)); print()
    print(curve.pivot(index="hours", columns="who", values="share").round(3).T.to_string()); print()
    rest = pct[~pool["source"].isin(ext["source"])]
    for k, e in ext.groupby("kind"):
        print(f"{k}: {len(e)} sources, {(e.percentile > 1 - BUDGET).sum()} in the top 10 %, mean percentile {e.percentile.mean():.2f}, "
              f"one-sided p = {mannwhitneyu(e.percentile, rest, alternative='greater').pvalue:.3f}")
    print("\nunlabelled bursts of known repeaters (removed):", dict(zip(known.source, known.known_repeater)))
    print(lst.groupby("tier").agg(n=("source", "size"), under_10_h=("hours_since_first_burst", lambda h: (h < h_max).sum())).to_string())
    print(lst[(lst.tier == 1) & (lst.hours_since_first_burst < h_max)].head(10).drop(columns=["ra", "scored_by", "twin"]).round(2).to_string(index=False))
    print(lst[(lst.tier > 0) & (lst.twin != "")].drop(columns=["ra", "scored_by", "dec"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
