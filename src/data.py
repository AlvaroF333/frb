"""Clean the CHIME/FRB Catalog 2 and build one row per source.

Output: data/processed/sources.csv with one row per source (its first detected burst),
the target `is_repeater`, model features, confounders and a fixed `split` column.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT, load_config, set_seed


def load_raw(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / cfg["paths"]["raw"], low_memory=False)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the catalog paper's exclusion rules."""
    df = df[(df["excluded_flag"] == 0) & (df["citizen_science_flag"] == 0)]
    return df.copy()


def one_row_per_source(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep the first detected event of each source and its first sub-burst (sub_num == 0)."""
    c = cfg["columns"]
    df = df.copy()
    df["source"] = df[c["repeater_name"]].fillna(df[c["burst_name"]])
    df["n_components"] = df.groupby(c["event_id"])[c["sub_num"]].transform("count")
    first_event = df.sort_values(c["arrival_time"]).groupby("source")[c["event_id"]].first()
    out = df[df[c["event_id"]].isin(first_event.values) & (df[c["sub_num"]] == 0)].copy()
    out["is_repeater"] = out[c["repeater_name"]].notna().astype(int)
    out["bandwidth"] = out["high_freq"] - out["low_freq"]
    return out.reset_index(drop=True)


def split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Stratified train/test split at source level (one row = one source, so no leakage)."""
    train_idx, _ = train_test_split(
        df.index, test_size=cfg["split"]["test_size"],
        stratify=df["is_repeater"], random_state=cfg["seed"])
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    return df


def build(cfg: dict) -> pd.DataFrame:
    df = one_row_per_source(clean(load_raw(cfg)), cfg)
    keep = (["source", "tns_name", "repeater_name", "is_repeater"]
            + cfg["features"] + cfg["confounders"])
    return split(df[keep], cfg)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    df = build(cfg)
    out = ROOT / cfg["paths"]["processed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["split", "is_repeater"]).size())


if __name__ == "__main__":
    main()
