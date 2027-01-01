"""Clean the CHIME/FRB Catalog 2 and build one row per source.

TODO after the EDA: set the real column names in configs/config.yaml.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT, load_config, set_seed


def load_raw(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / cfg["paths"]["raw"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Catalog paper: excluded_flag == 1 rows must not be used for statistics.
    if "excluded_flag" in df.columns:
        df = df[df["excluded_flag"] != 1]
    # TODO: drop citizen-science events once the flag column name is confirmed.
    return df


def one_row_per_source(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep the first detected burst (and its first sub-burst) of each source."""
    c = cfg["columns"]
    df = df.sort_values(c["arrival_time"])
    first = df.groupby(c["source_id"], as_index=False).first()
    first["is_repeater"] = first[c["repeater_name"]].notna().astype(int)
    return first


def split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    train_idx, _ = train_test_split(
        df.index, test_size=cfg["split"]["test_size"],
        stratify=df["is_repeater"], random_state=cfg["seed"])
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    return df


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    df = one_row_per_source(clean(load_raw(cfg)), cfg)
    df = split(df, cfg)
    out = ROOT / cfg["paths"]["processed"]
    df.to_csv(out, index=False)
    print(df.groupby(["split", "is_repeater"]).size())


if __name__ == "__main__":
    main()
