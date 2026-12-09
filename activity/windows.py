"""Sliding-window segmentation and feature extraction for sensor streams."""

import numpy as np
import pandas as pd

FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]
_WINDOW_COLUMNS = ["recording_id", "subject_id", "activity", "start", *FEATURES]


def window_features(part: pd.DataFrame) -> dict[str, float]:
    """Compute summary acceleration features for one sample window."""
    mag = np.sqrt(part["ax"] ** 2 + part["ay"] ** 2 + part["az"] ** 2)
    return {
        "mag_mean": float(mag.mean()),
        "mag_std": float(mag.std(ddof=1)),
        "mag_range": float(mag.max() - mag.min()),
        "ax_mean": float(part["ax"].mean()),
        "ay_mean": float(part["ay"].mean()),
        "az_mean": float(part["az"].mean()),
    }


def make_windows(df: pd.DataFrame, size: int = 100, step: int = 100) -> pd.DataFrame:
    """Slice each recording into fixed-size windows without crossing boundaries."""
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive integers")

    rows: list[dict] = []
    for rid in sorted(df["recording_id"].unique()):
        recording = df[df["recording_id"] == rid]
        n_rows = len(recording)
        for start in range(0, n_rows - size + 1, step):
            part = recording.iloc[start : start + size]
            row = {
                "recording_id": rid,
                "subject_id": part["subject_id"].iloc[0],
                "activity": part["activity"].iloc[0],
                "start": int(start),
            }
            row.update(window_features(part))
            rows.append(row)

    return pd.DataFrame(rows, columns=_WINDOW_COLUMNS)
