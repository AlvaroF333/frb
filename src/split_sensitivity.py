"""Post-hoc robustness check: how much do the results depend on which sources fall in the test split?

Repeats the whole 80/20 stratified split with other seeds, refitting the already selected configurations.
Nothing is selected here and it does not replace the held-out result of src/evaluate.py: it only shows how
far a test set with ~16 repeaters can move by chance. Output: results/split_sensitivity.csv
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.evaluate import load_models
from src.train import recall_at_k
from src.utils import ROOT, load_config

N_SPLITS = 200


def one_split(seed, models, X, y, test_size):
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    rows = []
    for m, est in models.items():
        s = clone(est).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        rows.append({"split_seed": seed, "model": m, "pr_auc": average_precision_score(y[te], s),
                     "roc_auc": roc_auc_score(y[te], s), "recall_at_10pct": recall_at_k(y[te], s, 0.10)})
    return rows


def main():
    cfg = load_config()
    df = pd.read_csv(ROOT / cfg["paths"]["processed"])
    X, y = df[cfg["features"]], df["is_repeater"].to_numpy()
    models = {m: e for m, e in load_models().items() if m != "majority"}
    seeds = range(1000, 1000 + N_SPLITS)
    res = joblib.Parallel(n_jobs=-1)(joblib.delayed(one_split)(s, models, X, y, cfg["split"]["test_size"])
                                     for s in seeds)
    r = pd.DataFrame([row for rows in res for row in rows])
    r.to_csv(ROOT / "results" / "split_sensitivity.csv", index=False)
    test = pd.read_csv(ROOT / "results" / "test_metrics.csv").set_index("model")
    for m in models:
        d = r[r.model == m]
        for c in ("pr_auc", "roc_auc", "recall_at_10pct"):
            lo, med, hi = np.percentile(d[c], [2.5, 50, 97.5])
            print(f"{m:15s} {c:16s} median {med:.3f} [95 % of splits {lo:.3f}, {hi:.3f}] | held-out {test.loc[m, c]:.3f}"
                  f" | splits at or below it {np.mean(d[c] <= test.loc[m, c]):.1%}")
    w = r.pivot(index="split_seed", columns="model", values="pr_auc")
    print(f"LightGBM beats logistic in PR-AUC in {np.mean(w.lgbm > w.logistic):.0%} of splits "
          f"(median difference {np.median(w.lgbm - w.logistic):+.3f})")


if __name__ == "__main__":
    main()
