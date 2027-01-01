"""Figures of the paper (vector PDF, in paper/figures/) and the numbers quoted in the text that no other script writes.

Everything is read from results/ or recomputed from the saved models; nothing is trained or selected here.
Run it last: python -m src.paper
"""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score, roc_auc_score

from src import data as D
from src.evaluate import BUDGET, load_split
from src.explain import AQUA, AXIS, BLUE, INK, MUTED, NAMES, ORANGE, RED, fmt, pick_cases, tree_shap
from src.stakeholder import match_known_repeaters
from src.utils import ROOT, load_config

matplotlib.use("Agg")
FIG = ROOT / "paper" / "figures"
STYLE = {"lgbm": (BLUE, "LightGBM"), "logistic": (ORANGE, "logistic"), "rule_bandwidth": (AQUA, "bandwidth rule")}


def fig_unit(path):
    """What a source, a burst and a sub-burst are, which burst feeds the model and where the label comes from."""
    fig, ax = plt.subplots(figsize=(3.25, 1.62))
    t = np.linspace(0, 10, 4000)

    def pulse(centre, heights, base, color):
        y = sum(h * np.exp(-0.5 * ((t - centre - 0.34 * i) / 0.075) ** 2) for i, h in enumerate(heights))
        m = y > 0.004
        ax.fill_between(t[m], base, base + y[m], color=color, lw=0)
    for base, name, label in ((1.55, "Repeater", "label 1"), (0, "One-off", "label 0")):
        ax.plot([1.75, 9.9], [base, base], color=AXIS, lw=1)
        ax.text(0, base + 0.34, name, fontsize=7, color=INK, va="center")
        ax.text(0, base + 0.08, label, fontsize=6.5, color=MUTED, va="center")
        ax.add_patch(plt.Rectangle((2.05, base - 0.1), 1.3, 0.98, fc=BLUE, alpha=0.12, lw=0))
    pulse(2.5, [0.72, 0.5], 1.55, BLUE); pulse(2.68, [0.62], 0, BLUE)
    pulse(5.2, [0.55], 1.55, "#a8a8a8"); pulse(7.9, [0.35, 0.68, 0.42], 1.55, "#a8a8a8")
    ax.text(2.7, 2.62, "first burst: model input", fontsize=6.5, color=INK, ha="center", va="center")
    ax.text(6.85, 2.62, "later bursts: only give the label", fontsize=6.5, color=MUTED, ha="center", va="center")
    ax.text(6.6, 0.3, "no other burst seen in\nat least one year", fontsize=6.5, color=MUTED, ha="center", va="center")
    ax.annotate("sub-bursts", (8.25, 1.5), (8.25, 1.16), fontsize=6.5, color=MUTED, ha="center", va="center",
                arrowprops={"arrowstyle": "-[, widthB=1.35, lengthB=0.25", "color": MUTED, "lw": 0.7})
    ax.annotate("", (9.9, -0.33), (1.75, -0.33), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.8})
    ax.text(5.8, -0.5, "time", fontsize=6.5, color=MUTED, ha="center", va="center")
    ax.set(xlim=(-0.05, 10), ylim=(-0.62, 2.78)); ax.axis("off")
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.99); fig.savefig(path, metadata={"CreationDate": None}); plt.close(fig)


def fig_data(path):
    """Repeaters and one-offs in the train split: four model inputs and one excluded confounder."""
    d, X, y = load_split(load_config(), "train")
    panels = (("sp_run", -X["sp_run"], "Spectral running (sign changed)", np.r_[-20, 0, 10, 25, 50, 75, 100, 150, 250]),
              ("bandwidth", X["bandwidth"], "Bandwidth (MHz)", np.arange(0, 401, 50)),
              ("width_fitb", X["width_fitb"] * 1e3, "Intrinsic width (ms)", np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8])),
              ("dm_exc_ne2001", X["dm_exc_ne2001"], "DM excess (pc/cm³)", np.arange(0, 1601, 200)),
              ("exp_up", d["exp_up"].fillna(0), "Exposure (h), not an input", np.array([0, 50, 100, 150, 200, 300, 500, 1000, 2000])))
    fig, axes = plt.subplots(1, 5, figsize=(6.75, 1.5), sharey=True)
    for ax, (f, v, name, edges) in zip(axes, panels):
        v = np.clip(v.to_numpy(float), edges[0], edges[-1])
        for lab, col, lw in ((0, "#8c8c8c", 0), (1, ORANGE, 1.4)):
            h = 100 * np.histogram(v[y == lab], bins=edges)[0] / (y == lab).sum()
            if lab == 0:
                ax.stairs(h, range(len(edges)), color=col, fill=True, alpha=0.45)
            else:
                ax.stairs(h, range(len(edges)), color=col, lw=lw)
        auc = roc_auc_score(y, v); auc = max(auc, 1 - auc)
        ax.text(0.98, 0.97, f"AUC {auc:.2f}", transform=ax.transAxes, fontsize=6.5, color=MUTED, ha="right", va="top")
        ticks = range(0, len(edges), 2)
        ax.set_xticks(ticks, [f"{edges[i]:g}" for i in ticks], fontsize=6); ax.set_xlabel(name, fontsize=6.5)
        ax.grid(axis="x", visible=False); ax.tick_params(axis="y", labelsize=6)
    axes[0].set_ylabel("Share of sources (%)", fontsize=6.5)
    h = [plt.Rectangle((0, 0), 1, 1, color="#8c8c8c", alpha=0.45), plt.Line2D([], [], color=ORANGE, lw=1.4)]
    axes[1].legend(h, ["one-offs", "repeaters"], fontsize=6, loc="upper left", borderaxespad=0.1, handlelength=1.2, labelspacing=0.25)
    fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(path, metadata={"CreationDate": None}); plt.close(fig)


def fig_results(path):
    """Left: repeaters recovered for any follow-up budget (test). Right: ROC-AUC over 200 random splits."""
    p = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    s, m = pd.read_csv(ROOT / "results" / "split_sensitivity.csv"), pd.read_csv(ROOT / "results" / "test_metrics.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.85), width_ratios=[1.15, 1])
    y, n = p["is_repeater"].to_numpy(), len(p)
    for k, (col, lab) in STYLE.items():
        rec = np.r_[0, np.cumsum(y[np.argsort(-p[f"score_{k}"].to_numpy(), kind="stable")])] / y.sum()
        a.plot(100 * np.arange(n + 1) / n, 100 * rec, color=col, lw=1.4)
    a.plot([0, 100], [0, 100], color=MUTED, lw=1, ls=(0, (4, 3)))
    a.axvline(100 * BUDGET, color=MUTED, lw=0.8)
    for yy, t, c in ((29, "LightGBM", BLUE), (19, "logistic", ORANGE), (9, "rule", AQUA)):
        a.plot([57, 65], [yy, yy], color=c, lw=1.4); a.text(68, yy, t, fontsize=5.5, va="center", color=INK)
    a.text(62, 50, "chance", fontsize=5.5, color=MUTED, rotation=38)
    a.set(xlim=(0, 100), ylim=(0, 101), xticks=[0, 10, 50, 100], yticks=[0, 50, 100])
    a.set_xlabel("Sources followed up (%)", fontsize=6.5); a.set_ylabel("Repeaters found (%)", fontsize=6.5)
    for j, (k, (col, lab)) in enumerate(STYLE.items()):
        v = s.loc[s.model == k, "roc_auc"]
        q = v.quantile([0.025, 0.5, 0.975]).to_numpy()
        b.plot(q[[0, 2]], [-j, -j], color=col, lw=1.6); b.plot(q[1], -j, "o", color=col, ms=4)
        b.plot(m.loc[k, "roc_auc"], -j - 0.28, "D", mfc="white", mec=INK, mew=0.9, ms=3.2)
    b.text(m.loc["lgbm", "roc_auc"] - 0.02, -0.28, "ours", fontsize=5.5, color=MUTED, ha="right", va="center")
    b.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    b.set_yticks([0, -1, -2], ["LightGBM", "logistic", "rule"], color=INK)
    b.set(xlim=(0.48, 0.95), ylim=(-2.6, 0.5), xticks=[0.5, 0.7, 0.9]); b.set_xlabel("ROC-AUC, 200 splits", fontsize=6.5)
    b.grid(axis="y", visible=False)
    for ax in (a, b):
        ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig(path, metadata={"CreationDate": None}); plt.close(fig)


def fig_cases(path, n_top=5):
    """The four local cases with the five largest contributions; the rest is summed in one row."""
    cfg = load_config()
    model = joblib.load(ROOT / "results" / "models" / "lgbm.joblib")
    d, X, _ = load_split(cfg, "test")
    values, base = tree_shap(model, X)
    score = model.predict_proba(X)[:, 1]
    thr = pd.read_csv(ROOT / "results" / "test_metrics.csv").set_index("model").loc["lgbm", "threshold"]
    cases = pick_cases(d, score, pd.Series(score >= thr))
    revised = set(pd.read_csv(ROOT / "data" / "external" / "repeater_status_cook2026.csv")["source"])
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 2.95), sharex=True)
    for ax, tag, (title, i) in zip(axes.ravel(), "abcd", cases.items()):
        v, o = values[i], np.argsort(-np.abs(values[i]))
        rows = [("other 5 features", v[o[n_top:]].sum())] + [(f"{NAMES[X.columns[j]]} = {fmt(X.columns[j], X.iloc[i, j])}", v[j])
                                                              for j in o[:n_top][::-1]]
        x = base
        for r, (_, c) in enumerate(rows):
            ax.barh(r, c, left=x, color=RED if c > 0 else BLUE, height=0.62); x += c
        ax.axvline(np.log(thr / (1 - thr)), color=MUTED, lw=1.1, ls=(0, (5, 3)))
        ax.plot([x], [len(rows) - 0.3], marker="v", color=INK, ms=4.5, clip_on=False)
        ax.set_yticks(range(len(rows)), [t for t, _ in rows], color=INK, fontsize=6.3)
        src = d.loc[i, "source"]
        ax.set_title(f"({tag}) {title}: {src.replace('FRB', 'FRB ')}{'†' * (src in revised)} ({score[i]:.3f})", fontsize=6.3, x=-0.52, ha="left")
        ax.grid(axis="y", visible=False); ax.tick_params(axis="x", labelsize=6.5)
    for ax in axes[1]:
        ax.set_xlabel("Model score (log-odds)", fontsize=7)
    fig.tight_layout(pad=0.4, h_pad=0.9, w_pad=1.2); fig.savefig(path, metadata={"CreationDate": None}); plt.close(fig)


def numbers(cfg):
    rows = []

    def add(name, value):
        rows.append({"name": name, "value": value})
    raw = D.add_source_id(D.load_raw(cfg), cfg)
    add("rows in the catalog", len(raw)); add("bursts", raw["event_id"].nunique()); add("sources", raw["source"].nunique())
    add("catalog columns", raw.shape[1] - 1)
    add("repeater bursts", raw.loc[raw.repeater_name.notna(), "event_id"].nunique())
    clean = D.clean(raw, cfg); ev = clean[clean["sub_num"] == 0].sort_values("mjd_400")
    dt = ev[ev.repeater_name.notna()].groupby("source")["mjd_400"].apply(lambda t: t.iloc[1] - t.iloc[0] if len(t) > 1 else np.nan).dropna()
    add("repeaters with a second clean burst", len(dt)); add("share of them that repeats within a year", (dt <= 365).mean())
    d_tr, X_tr, y_tr = load_split(cfg, "train"); d, X, y = load_split(cfg, "test")
    model = joblib.load(ROOT / "results" / "models" / "lgbm.joblib")
    add("LightGBM PR-AUC on its own training data", average_precision_score(y_tr, model.predict_proba(X_tr)[:, 1]))
    thr = pd.read_csv(ROOT / "results" / "test_metrics.csv").set_index("model").loc["lgbm", "threshold"]
    flag = model.predict_proba(X)[:, 1] >= thr
    for lab, m in (("< 200 MHz", X["bandwidth"] < 200), (">= 200 MHz", X["bandwidth"] >= 200)):
        m = m.to_numpy()
        add(f"test repeaters {lab}", int((m & (y == 1)).sum())); add(f"test repeaters {lab} flagged", int((m & (y == 1) & flag).sum()))
    w_tr, w_te = int((X_tr["bandwidth"][y_tr == 1] >= 200).sum()), int((X["bandwidth"][y == 1] >= 200).sum())
    add("train repeaters >= 200 MHz", w_tr)
    add("Fisher p, wide-band share test vs train", fisher_exact([[w_te, 16 - w_te], [w_tr, 65 - w_tr]])[1])
    s = pd.read_csv(ROOT / "results" / "split_sensitivity.csv")
    g, t = s[s.model == "lgbm"].reset_index(drop=True), pd.read_csv(ROOT / "results" / "test_metrics.csv").set_index("model")
    add("share of 200 splits with a ROC-AUC as low as ours", (g.roc_auc <= t.loc["lgbm", "roc_auc"]).mean())
    add("share of 200 splits with a PR-AUC as low as ours", (g.pr_auc <= t.loc["lgbm", "pr_auc"]).mean())
    add("share of 200 splits where LightGBM beats logistic (PR-AUC)",
        (g.pr_auc.to_numpy() > s[s.model == "logistic"].pr_auc.to_numpy()).mean())
    for lab, m in (("no significant scattering", X_tr["scat_time"] == 0), ("scattering > 14 ms", X_tr["scat_time"] > 0.014),
                   ("scattering 4-12 ms", X_tr["scat_time"].between(0.004, 0.012))):
        add(f"train sources, {lab}", int(m.sum())); add(f"train repeaters, {lab}", int(y_tr[m.to_numpy()].sum()))
    years = (raw["mjd_400"].max() - 58365.0) / 365.25
    flow = pd.read_csv(ROOT / "results" / "population_flow.csv")
    add("in-scope sources per year", flow["sources"].iloc[2] / years)
    add("median exposure per day (h)", float(np.median((ev["exp_up"].fillna(0) + ev["exp_low"].fillna(0)) / (raw["mjd_400"].max() - 58365.0))))
    first = D.apply_scope(D.one_row_per_source(clean, cfg), {**cfg, "population": {**cfg["population"], "min_followup_days": 0}},
                          raw["mjd_400"].max(), [])
    first = first[first["is_repeater"] == 0].reset_index(drop=True)
    match = first["source"][match_known_repeaters(first, raw, cfg) != ""]
    add("unnamed bursts that match a known repeater", len(match)); add("of them in the training split", int(match.isin(d_tr["source"]).sum()))
    lst = pd.read_csv(ROOT / "results" / "priority_list.csv"); fl = lst[lst["tier"] > 0]
    fresh = fl[fl["hours_since_first_burst"] < cfg["action"]["hours_per_source"]]
    add("sources in the priority list", len(lst)); add("flagged sources in the list", len(fl))
    add("flagged with less than 10 h of exposure since the first burst", len(fresh))
    for t in (1, 2, 3):
        add(f"of them in tier {t}", int((fresh["tier"] == t).sum()))
    out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "paper_numbers.csv", index=False)
    return out


def main():
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_unit(FIG / "unit.pdf"); fig_data(FIG / "data.pdf"); fig_results(FIG / "results.pdf"); fig_cases(FIG / "local_cases.pdf")
    print(numbers(cfg).to_string(index=False))


if __name__ == "__main__":
    main()
