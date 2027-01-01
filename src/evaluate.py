"""Single evaluation of the selected models on the held-out TEST split.

Protocol, fixed and committed before the first run on the test split:
- Main model: LightGBM (highest mean PR-AUC in cross-validation on train). Logistic regression, the
  narrow-bandwidth rule and the majority class are reported as baselines.
- Operating point: the stakeholder can follow up the top 10 % of sources. The score threshold of each model
  is the 90th percentile of its out-of-fold scores on TRAIN, so it is fixed without using the test split.
- Metrics: PR-AUC (primary), ROC-AUC, recall and precision at the operating threshold, and recall /
  precision among the top K % of sources.
- Uncertainty: 95 % percentile intervals from a stratified bootstrap of the test sources (repeaters and
  non-repeaters resampled separately); model differences use the same resamples (paired).

Usage:
  python -m src.evaluate --dry-run   # same code on TRAIN out-of-fold scores; prints only, writes nothing
  python -m src.evaluate             # the real evaluation; refuses to run again unless --overwrite
"""
import argparse
import json
import sys

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.train import recall_at_k
from src.utils import ROOT, load_config, set_seed

matplotlib.use("Agg")

MODELS = ["lgbm", "logistic", "rule_bandwidth", "majority"]          # main model first
LABELS = {"lgbm": "LightGBM", "logistic": "Logistic regression", "rule_bandwidth": "Narrow-bandwidth rule",
          "majority": "Majority class"}
COLORS = {"lgbm": "#DD8452", "logistic": "#4C72B0", "rule_bandwidth": "#55A868", "majority": "#8C8C8C"}
BUDGET = 0.10
TOP_K = (0.05, 0.10, 0.20, 0.30)
N_BOOT = 2000


# ---------------------------------------------------------------- data and scores
def load_split(cfg, name):
    df = pd.read_csv(ROOT / cfg["paths"]["processed"])
    d = df[df["split"] == name].reset_index(drop=True)
    return d, d[cfg["features"]], d["is_repeater"].to_numpy()


def load_models():
    path = ROOT / "results" / "models"
    missing = [m for m in MODELS if not (path / f"{m}.joblib").exists()]
    if missing:
        sys.exit(f"models not found ({', '.join(missing)}): run `python -m src.train` first")
    return {m: joblib.load(path / f"{m}.joblib") for m in MODELS}


def oof_scores(models, X, y, cfg):
    """Out-of-fold scores on train with the selected configuration of each model."""
    cv = StratifiedKFold(n_splits=cfg["split"]["cv_folds"], shuffle=True, random_state=cfg["seed"])
    return {m: cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
            for m, est in models.items()}


# ---------------------------------------------------------------- metrics
def precision_at_k(y, s, frac):
    k = max(1, int(round(frac * len(y))))
    top = np.lexsort((np.random.default_rng(0).random(len(s)), -s))[:k]
    return y[top].mean()


def point_metrics(y, s, thr):
    flag = s >= thr
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    out = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
           "recall_at_thr": tp / max(1, tp + fn), "precision_at_thr": tp / max(1, tp + fp),
           "flagged_share": flag.mean()}
    for k in TOP_K:
        out[f"recall_at_{int(k * 100)}pct"] = recall_at_k(y, s, k)
        out[f"precision_at_{int(k * 100)}pct"] = precision_at_k(y, s, k)
    out.update(tp=tp, fp=fp, fn=fn, tn=tn)
    return out


BOOT_METRICS = ["pr_auc", "roc_auc", "recall_at_thr", "precision_at_thr", "recall_at_10pct"]


def bootstrap(y, scores, thr, seed, n_boot=N_BOOT):
    """Stratified bootstrap; the same resample is used for every model (paired)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        yb = y[idx]
        for m, s in scores.items():
            sb = s[idx]
            flag = sb >= thr[m]
            tp = (flag & (yb == 1)).sum()
            rows.append((b, m, average_precision_score(yb, sb), roc_auc_score(yb, sb), tp / len(pos),
                         tp / max(1, flag.sum()), recall_at_k(yb, sb, 0.10)))
    return pd.DataFrame(rows, columns=["boot", "model", *BOOT_METRICS])


def summarise(y, scores, thr, boot):
    rows = []
    for m, s in scores.items():
        row = {"model": m, "n": len(y), "repeaters": int(y.sum()), "threshold": thr[m], **point_metrics(y, s, thr[m])}
        bm = boot[boot.model == m]
        for c in BOOT_METRICS:
            row[f"{c}_lo"], row[f"{c}_hi"] = np.percentile(bm[c], [2.5, 97.5])
        if m == "majority":      # the same score for every source: a threshold cannot select anything
            row.update({k: np.nan for k in row if "_thr" in k or k in ("flagged_share", "tp", "fp", "fn", "tn")})
            # ... and its top-K is a random draw, so report the expected value instead of one arbitrary draw
            row.update({k: np.nan for k in row if k.startswith("recall_at_10pct_")})
            row.update({f"recall_at_{int(k * 100)}pct": k for k in TOP_K})
            row.update({f"precision_at_{int(k * 100)}pct": float(y.mean()) for k in TOP_K})
        rows.append(row)
    return pd.DataFrame(rows)


def compare(boot, pairs):
    wide = boot.pivot(index="boot", columns="model")
    rows = []
    for a, b in pairs:
        for c in ("pr_auc", "recall_at_10pct"):
            d = (wide[c][a] - wide[c][b]).to_numpy()
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"comparison": f"{a} - {b}", "metric": c, "mean_diff": d.mean(),
                         "ci_lo": lo, "ci_hi": hi, "share_of_resamples_above_0": float((d > 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def plot_pr(y, scores, summary, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for m in ("lgbm", "logistic", "rule_bandwidth"):
        p, r, _ = precision_recall_curve(y, scores[m])
        row = summary.set_index("model").loc[m]
        ax.step(r, p, where="post", color=COLORS[m], lw=1.8,
                label=f"{LABELS[m]}: {row.pr_auc:.2f} [{row.pr_auc_lo:.2f}, {row.pr_auc_hi:.2f}]")
    ax.axhline(y.mean(), color=COLORS["majority"], ls="--", lw=1, label=f"Chance: {y.mean():.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02))
    ax.legend(title="PR-AUC [95 % CI]", fontsize=7, title_fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def plot_budget(y, scores, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    n, rng = len(y), np.random.default_rng(0)
    x = np.arange(0, n + 1) / n
    for m in ("lgbm", "logistic", "rule_bandwidth"):
        order = np.lexsort((rng.random(n), -scores[m]))
        ax.plot(100 * x, np.r_[0, np.cumsum(y[order])] / y.sum(), color=COLORS[m], lw=1.8, label=LABELS[m])
    ax.plot([0, 100], [0, 1], color=COLORS["majority"], ls="--", lw=1, label="Random choice")
    ax.axvline(100 * BUDGET, color="k", lw=0.8, ls=":")
    ax.set(xlabel="Sources followed up, best score first (%)", ylabel="Repeaters recovered (recall)",
           xlim=(0, 100), ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def plot_confusion(row, path):
    cm = np.array([[row.tn, row.fp], [row.fn, row.tp]]).astype(int)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.4, 3))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["not flagged", "flagged"]); ax.set_yticks([0, 1], ["non-repeater*", "repeater"])
    ax.set(xlabel="Model decision (top-10 % budget)", ylabel="Catalog label"); ax.grid(False)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="run on train out-of-fold scores, write nothing")
    ap.add_argument("--overwrite", action="store_true", help="allow re-running the test evaluation")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    out = ROOT / "results"
    if not args.dry_run and (out / "test_metrics.csv").exists() and not args.overwrite:
        sys.exit("results/test_metrics.csv already exists: the test split has been evaluated. "
                 "Use --overwrite only to reproduce the published numbers.")

    models = load_models()
    d_tr, X_tr, y_tr = load_split(cfg, "train")
    oof = oof_scores(models, X_tr, y_tr, cfg)
    thr = {m: float(np.quantile(s, 1 - BUDGET)) for m, s in oof.items()}     # operating point, train only
    if args.dry_run:
        print("DRY RUN on TRAIN out-of-fold scores (nothing is written)")
        d, y, scores = d_tr, y_tr, oof
    else:
        d, X, y = load_split(cfg, "test")
        scores = {m: est.predict_proba(X)[:, 1] for m, est in models.items()}

    boot = bootstrap(y, scores, thr, cfg["seed"])
    summary = summarise(y, scores, thr, boot)
    comp = compare(boot, [("lgbm", "logistic"), ("lgbm", "rule_bandwidth"), ("logistic", "rule_bandwidth")])
    cv = pd.read_csv(out / "cv_results.csv")
    best = json.loads((out / "best_params.json").read_text())
    for m in MODELS:
        r = cv[(cv.model == m) & (cv.params == json.dumps(best[m]))].iloc[0]
        summary.loc[summary.model == m, ["cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean"]] = \
            [r.pr_auc_mean, r.pr_auc_std, r.roc_auc_mean]

    preds = d[["source", "is_repeater", *cfg["features"], *cfg["confounders"]]].copy()
    for m in MODELS:
        preds[f"score_{m}"] = scores[m]
    preds["rank_lgbm"] = preds["score_lgbm"].rank(ascending=False, method="first").astype(int)
    preds["flagged_lgbm"] = (preds["score_lgbm"] >= thr["lgbm"]).astype(int)
    preds = preds.sort_values("rank_lgbm")

    show = ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "cv_pr_auc_mean", "roc_auc", "roc_auc_lo", "roc_auc_hi",
            "recall_at_10pct", "precision_at_10pct", "recall_at_thr", "precision_at_thr", "tp", "fp", "fn", "tn"]
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"{len(y)} sources, {int(y.sum())} repeaters ({y.mean():.1%})")
    print(summary[show].round(3).to_string(index=False))
    print("\npaired bootstrap differences:"); print(comp.round(3).to_string(index=False))

    if args.dry_run:
        return
    fig = ROOT / cfg["paths"]["figures"]
    summary.to_csv(out / "test_metrics.csv", index=False)
    comp.to_csv(out / "test_comparison.csv", index=False)
    preds.to_csv(out / "test_predictions.csv", index=False)
    (out / "operating_point.json").write_text(json.dumps({"budget": BUDGET, "thresholds": thr}, indent=2))
    plot_pr(y, scores, summary, fig / "test_pr_curve.png")
    plot_budget(y, scores, fig / "test_budget_curve.png")
    plot_confusion(summary.set_index("model").loc["lgbm"], fig / "test_confusion_matrix.png")
    print("\nsaved: results/test_metrics.csv, test_comparison.csv, test_predictions.csv, operating_point.json, figures")


if __name__ == "__main__":
    main()
