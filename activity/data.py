"""Data loading and cleaning utilities for activity recordings."""

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["sitting", "standing", "walking", "stairs"]

_SHORT_ACTIVITY_MAP = {
    "walk": "walking",
    "sit": "sitting",
    "stand": "standing",
    "stair": "stairs",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of a sensor DataFrame without mutating input."""
    out = df.copy()
    out = out.drop_duplicates()
    out = out.sort_values(["recording_id", "t_ms"])
    out["activity"] = (
        out["activity"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(_SHORT_ACTIVITY_MAP)
    )
    out = out[out["ax"].notna() & out["ay"].notna() & out["az"].notna()].copy()
    out["acc_mag"] = np.sqrt(out["ax"] ** 2 + out["ay"] ** 2 + out["az"] ** 2)
    out = out[out["acc_mag"] <= 50].reset_index(drop=True)
    return out


def load(path: str | Path) -> pd.DataFrame:
    """Read a CSV sensor log and return the prepared DataFrame."""
    return prepare(pd.read_csv(path))
