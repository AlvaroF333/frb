"""Shared helpers: config loading, seeding and saving the figures of the paper."""
import random
from pathlib import Path

import matplotlib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
# DejaVu Sans ships with matplotlib, so the figures look the same on every machine. It is a TrueType font:
# matplotlib embeds OpenType ones (e.g. Inter) with the wrong type and some PDF viewers cannot show their text.
matplotlib.rcParams.update({"font.family": ["sans-serif"], "font.sans-serif": ["DejaVu Sans"], "pdf.fonttype": 42})


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_figure(fig, path) -> None:
    """Save a figure as PNG and, as vector graphics for the paper, as paper/figures/<same name>.pdf."""
    fig.savefig(path, dpi=300)
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{Path(path).stem}.pdf", metadata={"CreationDate": None})
