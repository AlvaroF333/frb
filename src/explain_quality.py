"""Are the SHAP explanations good enough to act on? Six checks on the evaluated LightGBM model.

Acceptance criteria are in configs/config.yaml (xai.criteria) and were written before the first run.

1. Faithfulness (deletion): replace the features of a source in the order given by |SHAP| and measure how much
   the score moves, against random orders. Replacement values come (a) from random train sources and (b) from
   the train sources most similar in the features that are kept, which avoids impossible combinations.
2. Stability: refit the model on bootstrap resamples of train and compare the explanations of the same sources.
3. Randomisation sanity check (Adebayo et al., 2018): refit on shuffled labels; explanations must change.
4. Confounders: is the score related to exposure, declination or detection date, and what happens if the model
   is allowed to use them?
5. Agreement with SHAP-free importance: permutation and drop-and-refit of each feature group, in CV on train.
6. Numerical noise: splits between values that differ only by floating-point rounding (found in `bc_width` while
   explaining the model). Reported and measured, not corrected: the evaluated model stays as it was tested.

Every check uses the features of the test sources, never their labels. Labels appear only to describe results:
the exposure check among repeaters in 4 and the `is_repeater` column of xai_flagged_stability.csv.
Outputs: results/xai_quality*.csv and results/figures/xai_quality.png
"""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from src.evaluate import load_split, oof_scores
from src.explain import BLUE, INK, MUTED, ORANGE, NAMES, bootstrap_models, group_shap, tree_shap
from src.models import apply_transforms
from src.train import corrected_ttest, cv_folds
from src.utils import ROOT, load_config, save_figure, set_seed

matplotlib.use("Agg")
N_DRAWS, N_RANDOM = 30, 20


def row_spearman(a, b):
    """Spearman correlation between matching rows of two matrices."""
    ra, rb = np.apply_along_axis(rankdata, 1, a), np.apply_along_axis(rankdata, 1, b)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))


def ci(x, seed=0, n=2000):
    rng = np.random.default_rng(seed)
    return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])


# ---------------------------------------------------------------- 1. faithfulness
def deletion_curves(model, X, X_ref, orders, similar, seed):
    """|score change| (log-odds) after replacing the first k features of `orders`, k = 1..p-1, per source."""
    rng = np.random.default_rng(seed)
    A, R = X.to_numpy(float), X_ref.to_numpy(float)
    f0 = model.predict(X, raw_score=True)
    n, p = A.shape
    if similar:     # squared distances per feature, on the same scale for every feature
        T = apply_transforms(pd.concat([X_ref, X]))
        T = ((T - T.iloc[:len(R)].mean()) / T.iloc[:len(R)].std()).to_numpy()
        D = (T[len(R):, None, :] - T[None, :len(R), :]) ** 2
    out = np.empty((n, p - 1))
    for k in range(1, p):
        gone = np.zeros((n, p), bool)
        np.put_along_axis(gone, orders[:, :k], True, axis=1)
        if similar:
            dist = np.einsum("nrp,np->nr", D, (~gone).astype(float), optimize=True)
            pick = np.argpartition(dist, N_DRAWS, axis=1)[:, :N_DRAWS]
        else:
            pick = rng.integers(0, len(R), (n, N_DRAWS))
        Z = np.where(gone[:, None, :], R[pick], A[:, None, :]).reshape(-1, p)
        f = model.booster_.predict(Z, raw_score=True, num_threads=1).reshape(n, N_DRAWS)
        out[:, k - 1] = np.abs(f.mean(1) - f0)
    return out


def faithfulness(model, X, X_ref, values, seed):
    top = np.argsort(-np.abs(values), axis=1)
    rng = np.random.default_rng(seed)
    rand = [np.argsort(rng.random(values.shape), axis=1) for _ in range(N_RANDOM)]
    jobs = [(sim, name, o, seed + i) for sim in (False, True)
            for i, (name, o) in enumerate([("shap", top), ("reverse", top[:, ::-1])] + [("random", r) for r in rand])]
    res = joblib.Parallel(n_jobs=-1, max_nbytes=None)(
        joblib.delayed(deletion_curves)(model, X, X_ref, o, sim, s) for sim, _, o, s in jobs)
    return {("similar" if sim else "random sources", name):
            np.mean([r for r, j in zip(res, jobs) if j[0] == sim and j[1] == name], axis=0)
            for sim in (False, True) for name in ("shap", "random", "reverse")}


# ---------------------------------------------------------------- 5. SHAP-free importance
def group_importance(model, X, y, folds, groups, seed, n_perm=10):
    def one(i, tr, va):
        rng = np.random.default_rng(seed + i)
        m = clone(model).fit(X.iloc[tr], y[tr]); V = X.iloc[va]
        ref = average_precision_score(y[va], m.predict_proba(V)[:, 1])
        rows = []
        for g, fs in groups.items():
            perm = []
            for _ in range(n_perm):
                P = V.copy(); P[fs] = V[fs].to_numpy()[rng.permutation(len(V))]
                perm.append(ref - average_precision_score(y[va], m.predict_proba(P)[:, 1]))
            keep = [f for f in X.columns if f not in fs]
            r = clone(model).fit(X[keep].iloc[tr], y[tr]).predict_proba(V[keep])[:, 1]
            rows.append({"fold": i, "group": g, "permute": np.mean(perm),
                         "drop_refit": ref - average_precision_score(y[va], r)})
        return rows
    res = joblib.Parallel(n_jobs=-1)(joblib.delayed(one)(i, tr, va) for i, (tr, va) in enumerate(folds))
    return pd.DataFrame([r for rows in res for r in rows])


# ---------------------------------------------------------------- 6. numerical noise
def noise_gain_share(model, X, tol=1e-5):
    """Per feature: share of the split gain spent on separating values closer than `tol` (relative)."""
    t = model.booster_.trees_to_dataframe()
    t = t[t.split_feature.notna()]

    def gap(row):
        v = X[row.split_feature].to_numpy()
        below, above = v[v <= row.threshold], v[v > row.threshold]
        return (above.min() - below.max()) / max(abs(below.max()), 1e-12) if len(below) and len(above) else np.inf
    noisy = t.apply(gap, axis=1) < tol
    return (t.split_gain.where(noisy, 0).groupby(t.split_feature).sum() / t.groupby("split_feature").split_gain.sum())


def main():
    cfg = load_config(); set_seed(cfg["seed"]); seed = cfg["seed"]
    out, fig_dir = ROOT / "results", ROOT / cfg["paths"]["figures"]
    xai, crit, feats = cfg["xai"], cfg["xai"]["criteria"], cfg["features"]
    groups, conf, n_re = xai["groups"], cfg["confounders"], xai["n_retrain"]
    model = joblib.load(out / "models" / "lgbm.joblib")
    d_tr, X_tr, y_tr = load_split(cfg, "train")
    d, X, y = load_split(cfg, "test")
    values, _ = tree_shap(model, X)
    score = model.predict_proba(X)[:, 1]
    thr = pd.read_csv(out / "test_metrics.csv").set_index("model").loc["lgbm", "threshold"]
    flagged = score >= thr
    rows = []

    def add(check, measure, value, lo=np.nan, hi=np.nan, criterion="", passed="", p=np.nan):
        rows.append({"check": check, "measure": measure, "value": value, "lo": lo, "hi": hi, "p": p,
                     "criterion": criterion, "passed": passed})

    # 1. faithfulness
    curves = faithfulness(model, X, X_tr, values, seed)
    for mode in ("random sources", "similar"):
        for who, mask in (("all test sources", np.ones(len(X), bool)), ("flagged sources", flagged)):
            gain = (curves[mode, "shap"] - curves[mode, "random"])[mask].mean(1)
            lo, hi = ci(gain)
            add("faithfulness", f"extra score change vs random order, {mode}, {who}", gain.mean(), lo, hi,
                f"CI above {crit['faithfulness_gain_ci_lo']}", lo > crit["faithfulness_gain_ci_lo"])
            add("faithfulness", f"ratio SHAP / random order, {mode}, {who}",
                curves[mode, "shap"][mask].mean() / curves[mode, "random"][mask].mean())
    pd.DataFrame([{"replacement": m, "order": o, "removed": k + 1, "abs_change": c[:, k].mean()}
                  for (m, o), c in curves.items() for k in range(c.shape[1])]
                 ).to_csv(out / "xai_quality_deletion.csv", index=False)

    # 2. stability and 3. randomisation
    boot = bootstrap_models(model, X_tr, y_tr, n_re, seed)
    rng = np.random.default_rng(seed)
    shuffled = joblib.Parallel(n_jobs=-1)(joblib.delayed(lambda yy: clone(model).fit(X_tr, yy))(rng.permutation(y_tr))
                                          for _ in range(n_re))
    g0 = group_shap(values, feats, groups).to_numpy()
    main0 = np.abs(g0).argmax(1); sign0 = np.sign(g0[np.arange(len(g0)), main0])
    top_feat0 = np.abs(values).argmax(1)
    second, first = np.sort(np.abs(g0), axis=1)[:, -2:].T
    ratio = first / second          # how far ahead the main reason is
    k_top = int(flagged.sum())

    def compare(models):
        rho, same_g, same_f, glob, keep = [], [], [], [], []
        for m in models:
            v, _ = tree_shap(m, X)
            g = group_shap(v, feats, groups).to_numpy()
            rho.append(row_spearman(values, v))
            mg = np.abs(g).argmax(1)
            same_g.append((mg == main0) & (np.sign(g[np.arange(len(g)), mg]) == sign0))
            same_f.append(np.abs(v).argmax(1) == top_feat0)
            glob.append(spearmanr(np.abs(values).mean(0), np.abs(v).mean(0)).statistic)
            s = m.predict(X, raw_score=True)
            keep.append(np.isin(np.arange(len(s)), np.argsort(-s)[:k_top]))
        return [np.array(a) for a in (rho, same_g, same_f, glob, keep)]
    rho_b, sg_b, sf_b, gl_b, keep_b = compare(boot)
    rho_r, sg_r, sf_r, gl_r, _ = compare(shuffled)
    for who, mask in (("all test sources", np.ones(len(X), bool)), ("flagged sources", flagged)):
        per_source = rho_b.mean(0)[mask]
        add("stability", f"median local rank correlation, {who}", np.median(per_source),
            *np.percentile(per_source, [2.5, 97.5]), f">= {crit['stability_median_rho']}",
            np.median(per_source) >= crit["stability_median_rho"])
        add("stability", f"same main group and sign, {who}", sg_b[:, mask].mean(),
            *ci(sg_b[:, mask].mean(0)), f">= {crit['stability_top_group']}",
            sg_b[:, mask].mean() >= crit["stability_top_group"])
        add("stability", f"same main single feature, {who}", sf_b[:, mask].mean(), *ci(sf_b[:, mask].mean(0)))
        add("randomisation", f"median local rank correlation, {who}", np.median(rho_r.mean(0)[mask]),
            *np.percentile(rho_r.mean(0)[mask], [2.5, 97.5]), f"<= {crit['randomised_median_rho']}",
            np.median(rho_r.mean(0)[mask]) <= crit["randomised_median_rho"])
        add("randomisation", f"same main group and sign, {who}", sg_r[:, mask].mean(), *ci(sg_r[:, mask].mean(0)))
    # post hoc: the 1.5 cut was chosen after seeing that close calls are what makes the main reason change
    for lab, mask in ((">= 1.5", flagged & (ratio >= 1.5)), ("< 1.5", flagged & (ratio < 1.5))):
        add("stability", f"post hoc: same main group and sign, {mask.sum()} flagged sources with main/second {lab}",
            sg_b[:, mask].mean(), *ci(sg_b[:, mask].mean(0)))
    add("stability", "global importance rank correlation", np.median(gl_b), *np.percentile(gl_b, [2.5, 97.5]))
    add("randomisation", "global importance rank correlation", np.median(gl_r), *np.percentile(gl_r, [2.5, 97.5]))
    add("stability", "flagged sources that stay in the top list after refitting", keep_b[:, flagged].mean(),
        *np.percentile(keep_b[:, flagged].mean(1), [2.5, 97.5]))
    st = d.loc[flagged, ["source", "is_repeater"]].assign(
        score=score[flagged], main_group=np.array(list(groups))[main0[flagged]], main_to_second=ratio[flagged],
        main_group_agreement=sg_b[:, flagged].mean(0), stays_in_top_list=keep_b[:, flagged].mean(0))
    st.sort_values("score", ascending=False).to_csv(out / "xai_flagged_stability.csv", index=False)

    # 4. confounders
    oof = oof_scores({"lgbm": model}, X_tr, y_tr, cfg)["lgbm"]
    allv = pd.concat([d_tr.assign(s=oof), d.assign(s=score)], ignore_index=True)
    neg = allv[allv.is_repeater == 0]; rep = allv[allv.is_repeater == 1]
    for c in conf:
        r = spearmanr(neg.s, neg[c], nan_policy="omit")
        add("confounders", f"score vs {NAMES[c].lower()}, non-repeaters (rho)", r.statistic,
            criterion=f"|rho| <= {crit['confounder_abs_rho']}", passed=abs(r.statistic) <= crit["confounder_abs_rho"])
        r = spearmanr(rep.s, rep[c], nan_policy="omit")
        add("confounders", f"score vs {NAMES[c].lower()}, 81 repeaters (rho)", r.statistic, p=r.pvalue)
    folds = cv_folds(X_tr, y_tr, cfg); n = len(y_tr); Xc = d_tr[feats + conf]

    def ap_folds(Z):
        return np.array(joblib.Parallel(n_jobs=-1)(joblib.delayed(
            lambda a, b: average_precision_score(y_tr[b], clone(model).fit(Z.iloc[a], y_tr[a])
                                                 .predict_proba(Z.iloc[b])[:, 1]))(a, b) for a, b in folds))
    base_ap, conf_ap = ap_folds(X_tr), ap_folds(Xc)
    _, p = corrected_ttest(conf_ap - base_ap, n * 0.8, n * 0.2)
    add("confounders", "CV PR-AUC without confounders", base_ap.mean())
    add("confounders", "CV PR-AUC if the model could use them", conf_ap.mean(), p=p)
    vc, _ = tree_shap(clone(model).fit(Xc, y_tr), d[feats + conf])
    share = np.abs(vc).mean(0) / np.abs(vc).mean(0).sum()
    for c in conf:
        add("confounders", f"SHAP share of {NAMES[c].lower()} if the model could use it", share[list(Xc.columns).index(c)])

    # 6. numerical noise
    noise = noise_gain_share(model, X_tr)
    for f in noise[noise > 0].index:
        add("numerical noise", f"share of the {NAMES[f].lower()} split gain that separates rounding noise", noise[f])
    round_ap = ap_folds(X_tr.assign(bc_width=X_tr["bc_width"].round(6)))
    _, p = corrected_ttest(round_ap - base_ap, n * 0.8, n * 0.2)
    add("numerical noise", "CV PR-AUC with boxcar width rounded to 1 microsecond", round_ap.mean(), p=p)

    # 5. SHAP-free importance
    gi = group_importance(model, X_tr, y_tr, folds, groups, seed)
    shap_tr = np.abs(group_shap(values, feats, groups)).mean()
    tab = gi.groupby("group")[["permute", "drop_refit"]].mean().assign(shap_share=shap_tr / shap_tr.sum())
    for k in ("permute", "drop_refit"):
        tab[f"p_{k}"] = [corrected_ttest(gi[gi.group == g].sort_values("fold")[k], n * 0.8, n * 0.2)[1] for g in tab.index]
    tab = tab.sort_values("shap_share", ascending=False)
    tab.reset_index().to_csv(out / "xai_quality_groups.csv", index=False)

    q = pd.DataFrame(rows); q.to_csv(out / "xai_quality.csv", index=False)

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35))
    ax = axes[0]
    for o, col, lab, at in (("shap", BLUE, "SHAP order", (2.2, 0.76)), ("random", MUTED, "random", (4.3, 0.345)),
                            ("reverse", ORANGE, "reverse", (5.3, 0.07))):
        c = curves["similar", o].mean(0)
        ax.plot(range(0, len(c) + 1), np.r_[0, c], color=col, lw=1.8)
        ax.text(*at, lab, fontsize=7, color=INK, ha="center" if o == "shap" else "left")
    ax.set(xlabel="Features replaced", ylabel="Score change (log-odds)", title="Faithfulness", ylim=(0, 1.05),
           xticks=[0, 3, 6, 9])
    ax = axes[1]; bins = np.linspace(-1, 1, 41)
    ax.hist(rho_b.mean(0), bins=bins, color=BLUE, label="refitted, real labels")
    ax.hist(rho_r.mean(0), bins=bins, color="#8c8c8c", label="refitted, shuffled labels")
    c = crit["stability_median_rho"]
    ax.axvline(c, color=MUTED, lw=1.2, ls=(0, (5, 3)), ymax=0.72)
    ax.text(c - 0.04, 165, f"criterion\n{c}", fontsize=6.5, color=MUTED, ha="right", va="center")
    ax.set(xlabel="Agreement with the original\nexplanation (Spearman)", ylabel="Test sources",
           title="Stability and randomization", xlim=(-0.4, 1), ylim=(0, 350), yticks=[0, 100, 200, 300])
    ax.legend(loc="upper left", borderaxespad=0.1)
    ax = axes[2]
    ax.hist(st["stays_in_top_list"] * 100, bins=np.linspace(0, 100, 11), color=BLUE, rwidth=0.92)
    ax.set(xlabel="Refitted models that keep the\nsource in the top list (%)", ylabel="Flagged sources",
           title="Stability of the priority list")
    for a in axes:
        a.grid(axis="x", visible=False)
    fig.tight_layout(); save_figure(fig, fig_dir / "xai_quality.png"); plt.close(fig)

    pd.set_option("display.width", 200, "display.max_colwidth", 90)
    print(q.round(3).to_string(index=False)); print(); print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
