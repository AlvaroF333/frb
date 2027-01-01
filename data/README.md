# Data

Source: Second CHIME/FRB Catalog (CHIME/FRB Collaboration, 2026), https://www.chime-frb.ca/catalog2
(paper: https://arxiv.org/abs/2601.09399).

1. Download the machine-readable catalog from the page above.
2. Save it unchanged as `data/raw/chimefrb_cat2.csv`.
3. Run `python -m src.data`.

Cleaning rules (from the catalog paper): drop rows with `excluded_flag == 1`, drop citizen-science events,
treat far-sidelobe localisations as unreliable.
