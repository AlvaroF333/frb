"""Clean the CHIME/FRB Catalog 2 and build one row per source.

Steps (each one is logged in results/population_flow.csv):
1. Event-level quality cuts: excluded_flag, citizen_science_flag (catalog recommendation)
   and far-sidelobe events.
2. One row per source: the first sub-burst (sub_num == 0) of the source's first detected event.
   This is also what the catalog paper uses for population analyses of repeaters.
3. Scope: the first burst must have a fitburst morphology model, and it must have been detected
   at least `min_followup_days` before the end of the catalog, so that apparent non-repeaters
   had time to be seen repeating (84 % of known repeaters repeat within a year).
4. Stratified train/test split at source level (one row = one source, so no source can leak).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT, load_config, set_seed

# Columns produced by the fitburst morphology fit (all missing together when the fit failed)
FITBURST_COLS = ["width_fitb", "scat_time", "sp_idx", "sp_run", "high_freq", "low_freq", "peak_freq"]


def load_raw(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / cfg["paths"]["raw"], low_memory=False)


def add_source_id(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["columns"]
    df = df.copy()
    df["source"] = df[c["repeater_name"]].fillna(df[c["burst_name"]])
    return df


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Event-level quality cuts (all flags are constant within an event)."""
    keep = (df["excluded_flag"] == 0) & (df["citizen_science_flag"] == 0)
    if cfg["population"]["drop_sidelobe"]:
        keep &= df["sidelobe_flag"] == 0
    return df[keep].copy()


def one_row_per_source(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep the first detected event of each source and its first sub-burst (sub_num == 0)."""
    c = cfg["columns"]
    df = df.copy()
    df["n_components"] = df.groupby(c["event_id"])[c["sub_num"]].transform("count")
    first_event = df.sort_values(c["arrival_time"]).groupby("source")[c["event_id"]].first()
    out = df[df[c["event_id"]].isin(first_event.values) & (df[c["sub_num"]] == 0)].copy()
    out["is_repeater"] = out[c["repeater_name"]].notna().astype(int)
    out["bandwidth"] = out["high_freq"] - out["low_freq"]
    return out.reset_index(drop=True)


def apply_scope(df: pd.DataFrame, cfg: dict, catalog_end: float, log: list) -> pd.DataFrame:
    pop, t = cfg["population"], cfg["columns"]["arrival_time"]
    if pop["require_fitburst"]:
        df = df.dropna(subset=FITBURST_COLS)
        log.append(_count("first burst has a fitburst model", df))
    if pop["min_followup_days"]:
        df = df[df[t] <= catalog_end - pop["min_followup_days"]]
        log.append(_count(f">= {pop['min_followup_days']} d of follow-up before catalog end", df))
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Stratified train/test split at source level."""
    df = df.copy()
    train_idx, _ = train_test_split(
        df.index, test_size=cfg["split"]["test_size"],
        stratify=df["is_repeater"], random_state=cfg["seed"])
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    return df


def _count(step: str, df: pd.DataFrame) -> dict:
    if "is_repeater" in df:
        rep = int(df["is_repeater"].sum())
        n = len(df)
    else:  # burst-level table: count sources
        rep = df.loc[df["repeater_name"].notna(), "source"].nunique()
        n = df["source"].nunique()
    return {"step": step, "sources": n, "repeaters": rep, "non_repeaters": n - rep}


def build(cfg: dict, log: list | None = None) -> pd.DataFrame:
    log = [] if log is None else log
    raw = add_source_id(load_raw(cfg), cfg)
    catalog_end = raw[cfg["columns"]["arrival_time"]].max()
    log.append(_count("raw catalog", raw))
    cl = clean(raw, cfg)
    log.append(_count("quality cuts (excluded, citizen science, sidelobe)", cl))
    src = one_row_per_source(cl, cfg)
    src = apply_scope(src, cfg, catalog_end, log)
    keep = (["source", "tns_name", "repeater_name", "is_repeater"]
            + cfg["features"] + cfg["confounders"])
    return split(src[keep], cfg)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    log: list = []
    df = build(cfg, log)
    out = ROOT / cfg["paths"]["processed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    flow = pd.DataFrame(log)
    flow.to_csv(ROOT / "results" / "population_flow.csv", index=False)
    print(flow.to_string(index=False))
    print(df.groupby(["split", "is_repeater"]).size())


if __name__ == "__main__":
    main()
