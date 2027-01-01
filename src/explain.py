"""Explanations of the evaluated LightGBM model (the one reported in results/test_metrics.csv).

- SHAP: exact TreeSHAP (path-dependent) in log-odds, per feature and summed per feature group.
- ALE: accumulated local effects of the most important features, robust to correlated features.
  The bands come from models retrained on bootstrap resamples of the train split.
- Local explanations of four test sources chosen by rule, not by hand (see `pick_cases`).

Outputs: results/xai_*.csv and results/figures/xai_*.png
"""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.base import clone

from src.evaluate import load_split
from src.utils import ROOT, load_config, save_figure, set_seed

matplotlib.use("Agg")

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#c9c9c9", RED])
NAMES = {"bandwidth": "Bandwidth", "peak_freq": "Peak frequency", "width_fitb": "Intrinsic width",
         "scat_time": "Scattering time", "bc_width": "Boxcar width", "sp_idx": "Spectral index",
         "sp_run": "Spectral running", "dm_exc_ne2001": "DM excess", "bonsai_snr": "Detection S/N",
         "n_components": "Sub-bursts", "exp_up": "Exposure", "dec": "Declination", "mjd_400": "Detection date"}
UNITS = {"bandwidth": (1, "MHz"), "peak_freq": (1, "MHz"), "width_fitb": (1e3, "ms"), "scat_time": (1e3, "ms"),
         "bc_width": (1e3, "ms"), "dm_exc_ne2001": (1, "pc/cm³")}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42, "legend.fontsize": 7, "axes.titlesize": 8.5, "axes.titlelocation": "left"})


def tree_shap(model, X):
    """SHAP values (log-odds) and base value; they add up exactly to the model's raw score."""
    e = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    return np.asarray(e.shap_values(X)), float(np.ravel(e.expected_value)[-1])


def group_shap(values, features, groups):
    idx = {f: i for i, f in enumerate(features)}
    return pd.DataFrame({g: values[:, [idx[f] for f in fs]].sum(axis=1) for g, fs in groups.items()})


def bootstrap_models(model, X, y, n, seed):
    """The same configuration refitted on stratified bootstrap resamples of the train split."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def fit(i):
        rng = np.random.default_rng(seed + i)
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        return clone(model).fit(X.iloc[idx], y[idx])
    return joblib.Parallel(n_jobs=-1)(joblib.delayed(fit)(i) for i in range(n))


def ale_edges(x, bins=20):
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))


def ale_curve(predict, X, feature, edges):
    """First-order ALE on the bin edges, centred so that the average effect over X is zero."""
    b = np.clip(np.searchsorted(edges, X[feature].to_numpy(), side="left") - 1, 0, len(edges) - 2)
    lo, hi = X.copy(), X.copy()
    lo[feature], hi[feature] = edges[b], edges[b + 1]
    d = predict(hi) - predict(lo)
    n = np.bincount(b, minlength=len(edges) - 1)
    step = np.bincount(b, weights=d, minlength=len(edges) - 1) / np.maximum(n, 1)
    curve = np.r_[0, np.cumsum(step)]
    return curve - np.average((curve[1:] + curve[:-1]) / 2, weights=n)


def pick_cases(d, score, flagged):
    """Four sources selected by fixed rules, to avoid showing only convenient examples."""
    rep = d["is_repeater"] == 1
    s = pd.Series(score, index=d.index)
    missed = d.index[rep & ~flagged]
    return {"Detected repeater, highest score": s[rep].idxmax(),
            "Apparent non-repeater, highest score": s[~rep].idxmax(),
            "Missed repeater, lowest score": s[missed].idxmin(),
            "Missed repeater, narrowest bandwidth": d.loc[missed, "bandwidth"].idxmin()}


def fmt(f, v):
    k, u = UNITS.get(f, (1, ""))
    return f"{v * k:.3g} {u}".strip() if abs(v * k) < 1000 else f"{v * k:,.0f} {u}".strip()


# ---------------------------------------------------------------- figures
def plot_global(values, X, glob, grp, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 3.0), width_ratios=[1.75, 1])
    rng = np.random.default_rng(0)
    order = glob["feature"].tolist()[::-1]
    for i, f in enumerate(order):
        v = values[:, X.columns.get_loc(f)]
        dens = np.histogram(v, bins=40)[0][np.clip(np.digitize(v, np.histogram(v, bins=40)[1]) - 1, 0, 39)]
        jitter = rng.uniform(-1, 1, len(v)) * 0.36 * np.sqrt(dens / dens.max())
        p = a.scatter(v, i + jitter, c=X[f].rank(pct=True), cmap=DIVERGING, vmin=0, vmax=1, s=5, lw=0)
    a.axvline(0, color=AXIS, lw=1)
    a.set_yticks(range(len(order)), [NAMES[f] for f in order], color=INK)
    a.set(xlabel="SHAP value (log-odds; right = more repeater-like)", title="Effect of each feature, 546 test sources")
    a.grid(axis="y", visible=False)
    cb = fig.colorbar(p, ax=a, pad=0.02, aspect=30, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"]); cb.outline.set_visible(False); cb.set_label("Feature value", labelpad=-12)
    g = grp.iloc[::-1]
    b.barh(g["group"], 100 * g["share"], color=BLUE, height=0.5)
    for i, s in enumerate(g["share"]):
        b.text(100 * s + 1, i, f"{s:.0%}", va="center", color=INK, fontsize=8)
    b.set_yticks(range(len(g)), [x[0].upper() + x[1:] for x in g["group"]], color=INK)
    b.set(xlabel="Share of total attribution (%)", title="Importance by group", xlim=(0, 100 * g["share"].max() * 1.2))
    b.grid(axis="y", visible=False)
    fig.tight_layout(); save_figure(fig, path); plt.close(fig)


def plot_cases(cases, d, X, values, base, thr_raw, path):
    revised = set(pd.read_csv(ROOT / "data" / "external" / "repeater_status_cook2026.csv")["source"])
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.6), sharex=True)
    for ax, (title, i) in zip(axes.ravel(), cases.items()):
        v = values[i]
        o = np.argsort(np.abs(v))
        start = base + np.r_[0, np.cumsum(v[o])][:-1]
        for r, j in enumerate(o):
            ax.barh(r, v[j], left=start[r], color=RED if v[j] > 0 else BLUE, height=0.62)
        cum = base + v.sum()
        ax.axvline(thr_raw, color=MUTED, lw=1.2, ls=(0, (5, 3)))
        ax.plot([cum], [len(o) - 0.35], marker="v", color=INK, ms=5, clip_on=False)
        ax.set_yticks(range(len(o)), [f"{NAMES[X.columns[j]]} = {fmt(X.columns[j], X.iloc[i, j])}" for j in o],
                      color=INK, fontsize=6.5)
        src = d.loc[i, "source"]
        ax.set_title(f"{title}\n{src}{'†' * (src in revised)}, score {1 / (1 + np.exp(-cum)):.3f}", fontsize=7.5)
        ax.grid(axis="y", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("Model score (log-odds)")
    h = [plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=BLUE),
         plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (5, 3))), plt.Line2D([], [], color=INK, marker="v", lw=0, ms=5)]
    fig.legend(h, ["raises the score", "lowers the score", "follow-up threshold", "final score"], ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.012, "† Listed as a repeater in the catalog; downgraded to candidate by Cook et al. (2026).", fontsize=6.5,
             color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.065, 1, 1)); fig.savefig(path, dpi=300); plt.close(fig)


def plot_ale(curves, X, path):
    fig, axes = plt.subplots(1, len(curves), figsize=(6.75, 2.1), sharey=True)
    for ax, (f, (edges, main, boot)) in zip(axes, curves.items()):
        k, u = UNITS.get(f, (1, ""))
        ax.fill_between(edges * k, *np.percentile(boot, [2.5, 97.5], axis=0), color=BLUE, alpha=0.15, lw=0)
        ax.plot(edges * k, main, color=BLUE, lw=1.8)
        ax.axhline(0, color=AXIS, lw=1)
        q = np.quantile(X[f], np.linspace(0.1, 0.9, 9)) * k
        ax.plot(q, np.full(9, 0.02), "|", color=MUTED, ms=5, transform=ax.get_xaxis_transform())
        if f in ("width_fitb", "dm_exc_ne2001", "bonsai_snr"):
            ax.set_xscale("log")
        if f in ("sp_idx", "sp_run"):
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xticks([-1000, -100, -10, 10] if f == "sp_run" else [-10, 10, 100, 1000])
            ax.tick_params(axis="x", labelsize=6.5)
        if f == "scat_time":     # 0 = scattering not significant
            ax.set_xscale("symlog", linthresh=1, linscale=0.4)
            ax.set_xticks([0, 1, 10, 100, 1000])
        ax.minorticks_off()
        ax.set_xlabel(f"{NAMES[f]}{f' ({u})' if u else ''}")
    axes[0].set_ylabel("ALE (log-odds)")
    fig.tight_layout(); save_figure(fig, path); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    cfg = load_config(); set_seed(cfg["seed"])
    out, fig = ROOT / "results", ROOT / cfg["paths"]["figures"]
    groups, feats = cfg["xai"]["groups"], cfg["features"]
    assert sorted(f for g in groups.values() for f in g) == sorted(feats)
    model = joblib.load(out / "models" / "lgbm.joblib")
    _, X_tr, y_tr = load_split(cfg, "train")
    d, X, y = load_split(cfg, "test")
    thr = pd.read_csv(out / "test_metrics.csv").set_index("model").loc["lgbm", "threshold"]
    score = model.predict_proba(X)[:, 1]
    flagged = pd.Series(score >= thr)

    values, base = tree_shap(model, X)
    err = np.abs(values.sum(1) + base - model.predict(X, raw_score=True)).max()
    assert err < 1e-9, err
    # second SHAP variant, only as a check that the message does not depend on the variant
    bg = shap.maskers.Independent(X_tr.sample(500, random_state=cfg["seed"]), max_samples=500)
    inter = np.asarray(shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
                       .shap_values(X, check_additivity=False))

    imp, imp_i = np.abs(values).mean(0), np.abs(inter).mean(0)
    glob = pd.DataFrame({
        "feature": feats, "group": [next(g for g, fs in groups.items() if f in fs) for f in feats],
        "mean_abs_shap": imp, "share": imp / imp.sum(), "share_interventional": imp_i / imp_i.sum(),
        "direction_rho": [spearmanr(X[f], values[:, j]).statistic for j, f in enumerate(feats)],
    }).sort_values("mean_abs_shap", ascending=False)
    gs, gi = group_shap(values, feats, groups), group_shap(inter, feats, groups)
    grp = pd.DataFrame({"group": list(groups), "mean_abs_shap": gs.abs().mean().to_numpy(),
                        "share": (gs.abs().mean() / gs.abs().mean().sum()).to_numpy(),
                        "share_interventional": (gi.abs().mean() / gi.abs().mean().sum()).to_numpy(),
                        "share_flagged": (gs[flagged].abs().mean() / gs[flagged].abs().mean().sum()).to_numpy()}
                       ).sort_values("mean_abs_shap", ascending=False)
    glob.to_csv(out / "xai_global.csv", index=False); grp.to_csv(out / "xai_groups.csv", index=False)

    local = pd.concat([d[["source", "is_repeater"]], pd.DataFrame({"score": score, "flagged": flagged.astype(int)}),
                       pd.DataFrame(values, columns=[f"shap_{f}" for f in feats]),
                       gs.add_prefix("group_")], axis=1)
    local["main_group"] = gs.abs().idxmax(axis=1)
    local.sort_values("score", ascending=False).to_csv(out / "xai_local.csv", index=False)

    boot = bootstrap_models(model, X_tr, y_tr, cfg["xai"]["n_retrain"], cfg["seed"])
    top = glob["feature"].head(4).tolist()
    curves = {}
    for f in top:
        e = ale_edges(X_tr[f])
        curves[f] = (e, ale_curve(lambda Z: model.predict(Z, raw_score=True), X_tr, f, e),
                     np.array([ale_curve(lambda Z, m=m: m.predict(Z, raw_score=True), X_tr, f, e) for m in boot]))
    pd.concat([pd.DataFrame({"feature": f, "x": e, "ale": c, "lo": np.percentile(b, 2.5, axis=0),
                             "hi": np.percentile(b, 97.5, axis=0)}) for f, (e, c, b) in curves.items()]
              ).to_csv(out / "xai_ale.csv", index=False)

    cases = pick_cases(d, score, flagged)
    plot_global(values, X, glob, grp, fig / "xai_shap_global.png")
    plot_cases(cases, d, X, values, base, np.log(thr / (1 - thr)), fig / "xai_local_cases.png")
    plot_ale(curves, X_tr, fig / "xai_ale.png")

    print(f"additivity error {err:.1e}; interventional variant: global rank agreement "
          f"{spearmanr(imp, imp_i).statistic:.2f}, median local agreement "
          f"{np.median([spearmanr(a, b).statistic for a, b in zip(values, inter)]):.2f}")
    print(glob.round(3).to_string(index=False)); print(); print(grp.round(3).to_string(index=False)); print()
    print(pd.read_csv(out / "xai_ale.csv").groupby("feature", sort=False).ale.agg(["first", "min", "max", "last"]).round(2))
    for t, i in cases.items():
        o = np.argsort(-np.abs(values[i]))[:4]
        print(f"{t}: {d.source[i]} score {score[i]:.3f} |", "; ".join(
            f"{NAMES[feats[j]]}={fmt(feats[j], X.iloc[i, j])} ({values[i, j]:+.2f})" for j in o))


if __name__ == "__main__":
    main()
