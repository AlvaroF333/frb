"""Post-hoc checks that answer questions about the protocol. No model, feature or threshold was changed after them.

1. Unit of analysis: with one row per burst, how much does a random split inflate the result, compared with a split
   that keeps all bursts of a source together? Same rows, features and model (train sources only).
2. Time: does a model trained on the older half of the train sources rank the newer half as well as a model trained
   on a random half ranks the other half?
3. Stronger one-feature rules: the bandwidth rule was fixed in advance; is another single feature a better rule?
4. Subgroups: which repeaters does LightGBM find within the 10 % budget? Out-of-fold on train, and on the test split
   as it was evaluated.

Outputs: results/robustness.csv, results/subgroups.csv
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src import data as D
from src.evaluate import load_split
from src.models import SingleFeatureRule
from src.stakeholder import top_mask
from src.train import corrected_ttest, cv_folds, recall_at_k
from src.utils import ROOT, load_config, set_seed

N_RANDOM = 200
METRICS = ["pr_auc", "roc_auc", "recall_at_10pct"]


def scores(model, X, y, tr, va):
    s = clone(model).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return average_precision_score(y[va], s), roc_auc_score(y[va], s), recall_at_k(y[va], s)


def parallel(model, X, y, folds):
    return np.array(joblib.Parallel(n_jobs=-1)(joblib.delayed(scores)(model, X, y, tr, va) for tr, va in folds))


def burst_table(cfg, sources):
    """One row per clean burst (its first sub-burst) of the given sources."""
    c = cfg["columns"]
    df = D.clean(D.add_source_id(D.load_raw(cfg), cfg), cfg)
    df["n_components"] = df.groupby(c["event_id"])[c["sub_num"]].transform("count")
    df["bandwidth"] = df["high_freq"] - df["low_freq"]
    df = df[(df[c["sub_num"]] == 0) & df["source"].isin(sources)].dropna(subset=D.FITBURST_COLS).reset_index(drop=True)
    return df[cfg["features"]], df["repeater_name"].notna().astype(int).to_numpy(), df["source"].to_numpy()


def random_halves(y, n_old, pos_old, seed):
    """Random splits with the same sizes and the same number of repeaters per side as the chronological one."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for i in range(N_RANDOM):
        rng = np.random.default_rng(seed + i)
        p, q = rng.permutation(pos), rng.permutation(neg)
        k = n_old - pos_old
        yield np.r_[p[:pos_old], q[:k]], np.r_[p[pos_old:], q[k:]]


def subgroups(d, X):
    exposure = d["exp_up"].fillna(0)
    return {"bandwidth < 200 MHz": X["bandwidth"] < 200, "bandwidth >= 200 MHz": X["bandwidth"] >= 200,
            "DM excess < 500": X["dm_exc_ne2001"] < 500, "DM excess >= 500": X["dm_exc_ne2001"] >= 500,
            "exposure < 120 h": exposure < 120, "exposure >= 120 h": exposure >= 120,
            "first seen before 2021": d["mjd_400"] < 59215, "first seen from 2021": d["mjd_400"] >= 59215}


def main():
    cfg = load_config(); set_seed(cfg["seed"]); seed = cfg["seed"]
    d, X, y = load_split(cfg, "train")
    models = {m: joblib.load(ROOT / "results" / "models" / f"{m}.joblib") for m in ("lgbm", "logistic")}
    lgbm, folds, rows = models["lgbm"], cv_folds(X, y, cfg), []

    def add(check, model, setting, values, **extra):
        rows.append({"check": check, "model": model, "setting": setting, **dict(zip(METRICS, values)), **extra})

    # 1. one row per burst
    Xb, yb, src = burst_table(cfg, d["source"])
    for name, cv in (("bursts split at random", StratifiedKFold), ("bursts of a source kept together", StratifiedGroupKFold)):
        f = [(tr, va) for r in range(5) for tr, va in
             cv(5, shuffle=True, random_state=seed + r).split(Xb, yb, groups=src)]
        seen = np.mean([np.isin(src[va][yb[va] == 1], src[tr]).mean() for tr, va in f])
        add("unit of analysis", "lgbm", name, parallel(lgbm, Xb, yb, f).mean(0), n=len(yb), repeaters=int(yb.sum()),
            repeater_bursts_seen_in_training=seen)

    # 2. older half -> newer half
    order = np.argsort(d["mjd_400"].to_numpy(), kind="stable")
    old, new = order[:len(y) // 2], order[len(y) // 2:]
    halves = list(random_halves(y, len(old), int(y[old].sum()), seed))
    for m, est in models.items():
        z = parallel(est, X, y, halves)
        add("time", m, "older half -> newer half", scores(est, X, y, old, new), n=len(new), repeaters=int(y[new].sum()))
        add("time", m, f"random halves, median of {N_RANDOM}", np.median(z, 0), n=len(new), repeaters=int(y[new].sum()))
        for q in (2.5, 97.5):
            add("time", m, f"random halves, percentile {q}", np.percentile(z, q, axis=0), n=len(new), repeaters=int(y[new].sum()))

    # 3. other one-feature rules, in the same CV folds
    ref = parallel(lgbm, X, y, folds)
    for feat, sign in (("bandwidth", -1), ("sp_run", -1), ("sp_idx", 1), ("dm_exc_ne2001", -1), ("width_fitb", 1)):
        z = parallel(SingleFeatureRule(feat, sign), X, y, folds)
        p = [corrected_ttest(ref[:, j] - z[:, j], len(y) * 0.8, len(y) * 0.2)[1] for j in (0, 2)]
        add("one-feature rule", feat, "cross-validation", z.mean(0), p_pr_auc_vs_lgbm=p[0], p_recall_vs_lgbm=p[1])
    out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "robustness.csv", index=False)

    # 4. subgroups
    def flagged(tr, va):
        return va, top_mask(clone(lgbm).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1])
    hit = np.zeros(len(y))
    for va, f in joblib.Parallel(n_jobs=-1)(joblib.delayed(flagged)(tr, va) for tr, va in folds):
        hit[va] += f / (len(folds) / cfg["split"]["cv_folds"])
    dt, Xt, yt = load_split(cfg, "test")
    found = dt["source"].map(pd.read_csv(ROOT / "results" / "test_predictions.csv").set_index("source")["flagged_lgbm"]).to_numpy()
    sub = []
    for (g, a), b in zip(subgroups(d, X).items(), subgroups(dt, Xt).values()):
        a, b = a.to_numpy(), b.to_numpy()
        sub.append({"subgroup": g, "cv_sources": a.sum(), "cv_repeaters": y[a].sum(), "cv_flagged_share": hit[a].mean(),
                    "cv_recall": hit[a & (y == 1)].mean(), "cv_precision": hit[a & (y == 1)].sum() / hit[a].sum(),
                    "test_sources": b.sum(), "test_repeaters": yt[b].sum(), "test_found": int(found[b & (yt == 1)].sum())})
    sub = pd.DataFrame(sub); sub.to_csv(ROOT / "results" / "subgroups.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(out.round(3).to_string(index=False)); print(); print(sub.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
