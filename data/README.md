# Data

Source: Second CHIME/FRB Catalog (CHIME/FRB Collaboration, 2026), https://www.chime-frb.ca/catalog2
(paper: The Astrophysical Journal Supplement Series 283, 34, https://doi.org/10.3847/1538-4365/ae3828).

1. Download the machine-readable catalog from the page above.
2. Save it unchanged as `data/raw/chimefrbcat2.csv`.
3. Run `python -m src.data`.

Cleaning rules (from the catalog paper): drop rows with `excluded_flag == 1`, drop citizen-science events,
treat far-sidelobe localisations as unreliable.

## External table

`external/repeater_status_cook2026.csv`: sources whose status was revised after the catalog release, transcribed from
Cook et al. (2026), "Discovery of 30 Repeating Fast Radio Burst Sources and Uniform Population Statistics of 80 Repeating
Sources from CHIME/FRB" (https://arxiv.org/abs/2605.08410). Only the sources whose status differs from `repeater_name`
in the catalog are listed. Used as a sensitivity analysis and external check, never for training the main model.
