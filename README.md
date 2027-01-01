# frb: Explainable classification of repeating Fast Radio Bursts

Final project for Machine Learning & Explainable AI (2026/2027).

**Task.** From the properties of the first detected burst of a Fast Radio Burst source, predict whether the
source is a repeater, using the Second CHIME/FRB Catalog. Explain the model with SHAP/ALE and evaluate the
quality of those explanations (faithfulness, stability, randomisation sanity check, confounder control).

**Stakeholder.** Committee that allocates follow-up telescope time to apparently non-repeating sources.

## Structure

```
configs/config.yaml   seed, paths, population rules, features, confounders
data/README.md        how to obtain the catalog (data are not redistributed here)
notebooks/01_eda.ipynb  exploratory analysis and justification of every data decision
src/data.py           quality cuts, one row per source, scope, train/test split
src/models.py         baselines (majority, bandwidth rule, logistic regression) and LightGBM
src/train.py          repeated stratified CV on the train split, paired model comparison
src/evaluate.py       single evaluation on the test split (protocol committed before running it)
src/split_sensitivity.py  post-hoc check: spread of the metrics over 200 random splits
src/explain.py        SHAP, ALE and explanation-quality evaluation (to do)
tests/                invariants of the pipeline (pytest)
results/              CV tables, population flow, figures (models/ is not versioned)
paper/                LaTeX source (ICML 2025 template) and bibliography
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # exact versions used (Python 3.13)
```

## Data

See [data/README.md](data/README.md). Save the catalog as `data/raw/chimefrbcat2.csv`.

## Reproduce

```bash
python -m src.data        # -> data/processed/sources.csv, results/population_flow.csv
pytest -q                 # pipeline invariants (one row per source, no leakage between splits, ...)
python -m src.train       # -> results/cv_results.csv, cv_folds.csv, cv_comparison.csv, best_params.json
python -m src.evaluate --dry-run     # debugging on train out-of-fold scores, writes nothing
python -m src.evaluate --overwrite   # reproduces results/test_*.csv and the test figures
python -m src.split_sensitivity      # -> results/split_sensitivity.csv
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb   # EDA figures in results/figures/
```

All randomness is controlled by `seed` in `configs/config.yaml`; re-running gives identical files.

## Modelling table

| Step | Sources | Repeaters |
| --- | --- | --- |
| Raw catalog | 3,641 | 83 |
| Quality cuts (excluded, citizen science, far sidelobe) | 3,296 | 81 |
| First burst has a fitburst morphology model | 3,228 | 81 |
| First detection at least 1 year before the catalog end | 2,727 | 81 |

Train/test: 2,181 / 546 sources (65 / 16 repeaters), stratified, at source level.

## Test results (546 sources, 16 repeaters)

| Model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Repeaters in the top 10 % |
| --- | --- | --- | --- |
| LightGBM (main) | 0.18 [0.06, 0.38] | 0.73 [0.58, 0.86] | 7 / 16 |
| Logistic regression | 0.19 [0.05, 0.40] | 0.71 [0.58, 0.84] | 7 / 16 |
| Narrow-bandwidth rule | 0.04 [0.03, 0.09] | 0.59 [0.46, 0.72] | 3 / 16 |
| Chance | 0.03 | 0.50 | 1.6 / 16 |

The protocol was committed in `5556580`, before the test split was used. Afterwards only the reporting of the
majority baseline and number formatting in a figure were changed; all other numbers are identical.

## Use of AI tools

Generative AI (Claude) was used to support code scaffolding, methodological review and drafting.
All analyses, results and conclusions were checked by the team, who are responsible for them.
