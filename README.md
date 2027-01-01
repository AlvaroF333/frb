# frb: Explainable classification of repeating Fast Radio Bursts

Final project for Machine Learning & Explainable AI (2026/2027).

**Task.** Predict, from the properties of the first detected burst of a source, whether a Fast Radio Burst
source is a repeater, using the Second CHIME/FRB Catalog. Explain the model with SHAP/ALE and evaluate the
quality of those explanations (faithfulness, stability, randomisation sanity check, confounder control).

**Stakeholder.** Committee that allocates follow-up telescope time to apparently non-repeating sources.

## Structure

```
configs/config.yaml   seeds, paths, hyperparameters
data/README.md        how to obtain the catalog (data are not redistributed here)
notebooks/            exploratory analysis
src/                  data preparation, training, evaluation, explanations
results/figures/      figures used in the paper
paper/                LaTeX source (ICML 2025 template) and bibliography
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

See [data/README.md](data/README.md).

## Reproduce

```bash
python -m src.data        # clean catalog, one row per source, fixed train/test split
python -m src.train       # baselines + main model (CV on train only)
python -m src.evaluate    # test metrics with bootstrap CIs
python -m src.explain     # SHAP, ALE, explanation-quality evaluation
```

## Use of AI tools

Generative AI (Claude) was used to support code scaffolding, methodological review and drafting.
All analyses, results and conclusions were checked by the team, who are responsible for them.
