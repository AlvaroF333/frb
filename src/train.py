"""Model selection with repeated stratified CV on the TRAIN split only.

- Baselines: majority class, single-feature rule (narrow bandwidth), logistic regression.
- Main model: LightGBM, small hyperparameter grid.
The test split is never read here. Outputs:
  results/cv_results.csv      every configuration, mean and std of each metric
  results/best_params.json    chosen hyperparameters (by mean PR-AUC)
  results/models/*.joblib     final models refit on the whole train split
"""
import itertools
import json

import joblib
import numpy as np
import pandas as pd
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


def cv_score(model, X, y, cfg):
    cv = RepeatedStratifiedKFold(n_splits=cfg["split"]["cv_folds"], n_repeats=N_REPEATS,
                                 random_state=cfg["seed"])
    rows = []
    for tr, va in cv.split(X, y):
        m = clone(model).fit(X.iloc[tr], y[tr])
        s = m.predict_proba(X.iloc[va])[:, 1]
        rows.append({"pr_auc": average_precision_score(y[va], s),
                     "roc_auc": roc_auc_score(y[va], s),
                     "recall_at_10pct": recall_at_k(y[va], s, 0.10)})
    r = pd.DataFrame(rows)
    return {f"{k}_{stat}": getattr(r[k], stat)() for k in r.columns for stat in ("mean", "std")}


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    X, y = load_train(cfg)
    feats = cfg["features"]
    pos_w = (y == 0).sum() / (y == 1).sum()
    print(f"train: {len(y)} sources, {y.sum()} repeaters (scale_pos_weight ~ {pos_w:.0f})")

    candidates = [("majority", {}, make_majority()),
                  ("rule_bandwidth", {}, SingleFeatureRule("bandwidth", -1.0))]
    for C in (0.01, 0.1, 1.0):
        candidates.append(("logistic", {"C": C}, make_logistic(feats, C=C, seed=cfg["seed"])))
    grid = {"num_leaves": [4, 7, 15], "min_child_samples": [10, 30],
            "n_estimators": [200, 500], "scale_pos_weight": [1.0, float(np.sqrt(pos_w))]}
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals))
        candidates.append(("lgbm", p, make_lgbm(seed=cfg["seed"], **p)))

    rows = []
    for name, params, model in candidates:
        res = cv_score(model, X, y, cfg)
        rows.append({"model": name, "params": json.dumps(params), **res})
        print(f"{name:15s} {json.dumps(params):95s} PR-AUC {res['pr_auc_mean']:.3f}±{res['pr_auc_std']:.3f}"
              f"  ROC-AUC {res['roc_auc_mean']:.3f}")
    out = ROOT / "results"
    cv = pd.DataFrame(rows)
    cv.to_csv(out / "cv_results.csv", index=False)

    best = {}
    (out / "models").mkdir(parents=True, exist_ok=True)
    for name in cv["model"].unique():
        row = cv[cv["model"] == name].sort_values("pr_auc_mean", ascending=False).iloc[0]
        best[name] = json.loads(row["params"])
        model = next(m for n, p, m in candidates if n == name and p == best[name])
        joblib.dump(clone(model).fit(X, y), out / "models" / f"{name}.joblib")
    (out / "best_params.json").write_text(json.dumps(best, indent=2))
    print("\nbest per model (mean CV PR-AUC):")
    print(cv.loc[cv.groupby("model")["pr_auc_mean"].idxmax(),
                 ["model", "params", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "recall_at_10pct_mean"]]
          .sort_values("pr_auc_mean", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
