"""Model selection with repeated stratified CV on the TRAIN split only.

- Baselines: majority class, single-feature rule (narrow bandwidth), logistic regression.
- Main model: LightGBM, small hyperparameter grid.
The test split is never read here. Outputs:
  results/cv_results.csv      every configuration: mean and std of each metric over the folds
  results/cv_folds.csv        per-fold scores (same folds for every model -> paired comparisons)
  results/cv_comparison.csv   paired comparison of the selected models (corrected resampled t-test)
  results/best_params.json    chosen hyperparameters (by mean PR-AUC)
  results/models/*.joblib     final models refit on the whole train split
"""
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.models import SingleFeatureRule, make_lgbm, make_logistic, make_majority
from src.utils import ROOT, load_config, set_seed

N_REPEATS = 5


def load_train(cfg):
    df = pd.read_csv(ROOT / cfg["paths"]["processed"])
    tr = df[df["split"] == "train"].reset_index(drop=True)
    return tr[cfg["features"]], tr["is_repeater"].to_numpy()


def recall_at_k(y, s, frac=0.10):
    """Share of repeaters found among the top `frac` scored sources (ties broken at random)."""
    k = max(1, int(round(frac * len(y))))
    rng = np.random.default_rng(0)
    top = np.lexsort((rng.random(len(s)), -s))[:k]
    return y[top].sum() / max(1, y.sum())


def cv_folds(X, y, cfg):
    cv = RepeatedStratifiedKFold(n_splits=cfg["split"]["cv_folds"], n_repeats=N_REPEATS,
                                 random_state=cfg["seed"])
    return list(cv.split(X, y))


def cv_score(model, X, y, folds):
    rows = []
    for i, (tr, va) in enumerate(folds):
        m = clone(model).fit(X.iloc[tr], y[tr])
        s = m.predict_proba(X.iloc[va])[:, 1]
        rows.append({"fold": i, "pr_auc": average_precision_score(y[va], s),
                     "roc_auc": roc_auc_score(y[va], s),
                     "recall_at_10pct": recall_at_k(y[va], s, 0.10)})
    return pd.DataFrame(rows)


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV.

    Folds overlap, so the naive t-test is over-confident; the variance is inflated by n_test/n_train.
    """
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2 * t_dist.sf(abs(t), k - 1))


def candidates(cfg, y):
    pos_w = (y == 0).sum() / (y == 1).sum()
    out = [("majority", {}, make_majority()),
           ("rule_bandwidth", {}, SingleFeatureRule("bandwidth", -1.0))]
    for alpha in (1, 10, 100, 300, 1000, 3000, 10000, 100000):  # = C of 1 ... 0.00001
        out.append(("logistic", {"alpha": alpha}, make_logistic(alpha=alpha, seed=cfg["seed"])))
    grid = {"num_leaves": [2, 4, 7, 15], "min_child_samples": [10, 30],
            "n_estimators": [100, 200, 500], "scale_pos_weight": [1.0, round(float(np.sqrt(pos_w)), 3)]}
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals))
        out.append(("lgbm", p, make_lgbm(seed=cfg["seed"], **p)))
    return out


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    X, y = load_train(cfg)
    assert not X.isna().any().any(), "model features must be complete (see src/data.py)"
    print(f"train: {len(y)} sources, {y.sum()} repeaters ({y.mean():.2%})")
    folds = cv_folds(X, y, cfg)
    cands = candidates(cfg, y)

    summary, per_fold = [], []
    for name, params, model in cands:
        f = cv_score(model, X, y, folds)
        f["model"], f["params"] = name, json.dumps(params)
        per_fold.append(f)
        summary.append({"model": name, "params": json.dumps(params),
                        **{f"{m}_{s}": getattr(f[m], s)() for m in ("pr_auc", "roc_auc", "recall_at_10pct")
                           for s in ("mean", "std")}})
    out = ROOT / "results"
    cv = pd.DataFrame(summary)
    cv.to_csv(out / "cv_results.csv", index=False)
    folds_df = pd.concat(per_fold, ignore_index=True)
    folds_df.to_csv(out / "cv_folds.csv", index=False)

    best = cv.loc[cv.groupby("model")["pr_auc_mean"].idxmax()].set_index("model")
    (out / "models").mkdir(parents=True, exist_ok=True)
    best_params = {}
    for name, row in best.iterrows():
        best_params[name] = json.loads(row["params"])
        model = next(m for n, p, m in cands if n == name and json.dumps(p) == row["params"])
        joblib.dump(clone(model).fit(X, y), out / "models" / f"{name}.joblib")
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2))

    def scores_of(name):
        return folds_df[(folds_df.model == name) & (folds_df.params == best.loc[name, "params"])] \
            .sort_values("fold")["pr_auc"].to_numpy()

    n_test = len(y) / cfg["split"]["cv_folds"]
    comp = []
    for a, b in [("lgbm", "logistic"), ("lgbm", "rule_bandwidth"), ("logistic", "rule_bandwidth")]:
        d = scores_of(a) - scores_of(b)
        t, p = corrected_ttest(d, len(y) - n_test, n_test)
        comp.append({"comparison": f"{a} - {b}", "mean_diff_pr_auc": d.mean(), "t": t, "p_value": p,
                     "share_of_folds_won": float((d > 0).mean())})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "cv_comparison.csv", index=False)

    print("\nbest configuration per model (mean over 5x5 CV folds):")
    print(best.reset_index()[["model", "params", "pr_auc_mean", "pr_auc_std", "roc_auc_mean",
                              "recall_at_10pct_mean"]]
          .sort_values("pr_auc_mean", ascending=False).round(3).to_string(index=False))
    print("\npaired comparison of PR-AUC (corrected resampled t-test):")
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
