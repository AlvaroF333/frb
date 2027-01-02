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
src/explain.py        SHAP (global, per group, local cases) and ALE of the evaluated model
src/explain_quality.py  faithfulness, stability, randomisation, confounders, SHAP-free importance
src/stakeholder.py    from explanations to a decision: reasons, cost, external checks, priority list
src/robustness.py     post-hoc checks: burst vs source split, older vs newer half, other simple rules, subgroups
src/paper.py          figures of the paper and the numbers that no other script writes
data/external/        repeater status revised after the catalog release (Cook et al. 2026)
tests/                invariants of the pipeline, and a check that the numbers in the paper match results/ (pytest)
results/              tables and figures written by the scripts (models/ is not versioned)
paper/                LaTeX source (ICML 2025 template), bibliography and figures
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
python -m src.explain                # -> results/xai_*.csv, figures xai_*.png
python -m src.explain_quality        # -> results/xai_quality*.csv, xai_flagged_stability.csv
python -m src.stakeholder            # -> results/action_*.csv, priority_list.csv
python -m src.robustness             # -> results/robustness.csv, subgroups.csv
python -m src.paper                  # -> paper/figures/*.pdf, results/paper_numbers.csv (run it last)
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb   # EDA figures in results/figures/
pytest -q tests/test_paper.py        # every number quoted in paper/main.tex against results/
```

All randomness is controlled by `seed` in `configs/config.yaml`; re-running gives identical files. The whole pipeline
takes a few minutes on a laptop.

### Paper

`paper/` has everything needed to build the PDF: the LaTeX source, the bibliography, the figures and the official ICML 2025
style files (`icml2025.sty`, `icml2025.bst`, `algorithm.sty`, `algorithmic.sty` and `fancyhdr.sty`, unmodified copies from
[icml2025.zip](https://media.icml.cc/Conferences/ICML2025/Styles/icml2025.zip)). The template is used only for its format:
this is a course project, not an ICML publication.

```bash
cd paper && latexmk -pdf main.tex
```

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

## Explanations of LightGBM (test sources)

SHAP (exact TreeSHAP, log-odds) gives 36 % of the attribution to the spectrum, 35 % to the DM excess (a distance
proxy), 23 % to the time profile and 6 % to brightness. ALE: the score falls with DM excess and with long
scattering, and rises for curved spectra and wider bursts. These describe the model, not causes: a low DM also
means a nearby source, whose repeats are easier to detect.

| Check | Result | Criterion | Met |
| --- | --- | --- | --- |
| Faithfulness: extra score change vs random deletion (log-odds) | 0.24 [0.22, 0.26] | CI above 0 | yes |
| Stability: median local rank correlation over 100 bootstrap refits | 0.83 | at least 0.7 | yes |
| Stability: same main reason (group and sign) | 0.68 (flagged sources 0.75) | at least 0.8 | **no** |
| Randomisation: same correlation with shuffled labels | -0.01 | at most 0.3 | yes |
| Confounders: score vs exposure, declination, date in non-repeaters | 0.03 at most | at most 0.2 | yes |

- The main reason is stable (0.93) when it weighs at least 1.5 times the second one, and not otherwise (0.60).
  This cut was found after seeing the results, so it is a hypothesis.
- On average 72 % of the flagged sources stay in the top list after a refit (`results/xai_flagged_stability.csv`).
- Permutation and drop-and-refit importance confirm the spectrum (p = 0.001 and 0.03), not the weight that SHAP
  gives to DM (p = 0.01 and 0.36).
- Explaining the model uncovered that 84 % of the split gain of `bc_width` separates floating-point rounding
  noise. Rounding the feature leaves CV performance unchanged (PR-AUC 0.279 vs 0.280, p = 0.86), so the evaluated
  model was kept as tested; a future version should round it.

The criteria in `configs/config.yaml` were written before the quality evaluation was run, but they were committed
together with its results.

## From explanations to a decision

Proposed policy for the committee, to be tested before it is adopted:

1. Rank every new one-off source in the weeks after its first burst and follow up the top 10 %.
2. Use the reason: sources flagged because the burst looks repeater-like go first; sources flagged mainly because
   they are near (low DM) are reviewed by a person.
3. Spend at most about 10 h per source, in short visits spread over months, and then move on.
4. Keep about 20 % of the time for randomly chosen sources, to measure what the model misses.
5. Do not tune the receiver to the peak frequency of the first burst.

| Evidence (hours of CHIME exposure) | Cross-validation | Test |
| --- | --- | --- |
| Hours per repeater found, model vs random choice | 76 vs 559 | 173 vs 910 (wide intervals) |
| Flagged sources that repeat: spectrum / time profile / distance as main reason | 19 / 13 / 3 % | 5 of 38 / 0 of 6 / 2 of 8 |
| Recall for repeaters seen again within 10 h / later | 0.74 / 0.29 | 0.50 / 0.40 |

- 17 % of the flagged sources are repeaters at the first burst; after 10 h without a repeat only 4 % are. For a source
  picked at random these shares are 3 % and 1 %.
- The peak frequency of the first burst does not predict that of the later ones (Spearman 0.12, p = 0.30).
- Label-free check: 4 pairs of one-off sources that share position and DM include a flagged source; 0.6 are expected
  by chance (p = 0.001). They can be checked with archival data, at no telescope cost.
- Against: none of the 4 sources confirmed as repeaters after the catalog was released is flagged, and replacing the
  distance-driven sources does not improve recall significantly (0.56 vs 0.58, p = 0.56).

**Labels.** Cook et al. (2026) revised the catalog: 5 of our 81 repeaters are now only candidates (3 in test) and 4
apparent non-repeaters are confirmed repeaters (all in train). The main results keep the catalog labels. Without the
sources under revision, LightGBM finds 6 of 13 test repeaters in the top 10 % and its PR-AUC falls from 0.18 to 0.11
(logistic regression: 0.19 to 0.14); in cross-validation it does not change (0.28). In addition, 8 bursts without a
repeater name match a known repeater in position and DM; one of them is in the training split.

## Later checks (`src/robustness.py`, after the test, on the train split; nothing was changed because of them)

- **Unit of analysis.** With one row per burst, splitting bursts at random gives a CV PR-AUC of 0.92; keeping all bursts
  of a source together gives 0.80. 99 % of the validation bursts from repeaters came from a source already seen in
  training. This is why the table has one row per source.
- **Time.** Trained on the older half of the sources and scored on the newer half: ROC-AUC 0.85 and 12 of 22 repeaters in
  the top 10 %, close to random halves (0.84 and 13). PR-AUC is lower (0.13 vs 0.19) but inside their 95 % range.
- **A stronger simple rule.** Spectral running alone (PR-AUC 0.14, recall 0.45) is better than the bandwidth rule that we
  had fixed from the literature. LightGBM beats it in PR-AUC (p = 0.02), not significantly in recall (p = 0.18).
- **Subgroups.** Recall with the 10 % budget is lower for broadband, distant and long-exposure repeaters
  (`results/subgroups.csv`).

## Use of AI tools

Claude (Anthropic), a generative AI assistant, was used in every stage of this project. Under the direction of the
authors it proposed the analysis plan, searched the literature, wrote most of the code, ran the experiments and drafted
the paper and its figures. The authors reviewed the decisions, the results and the text, and are responsible for them.
