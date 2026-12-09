# Your own tests (at least 2, besides the example). They must test real code.
import json
import numpy as np
import pandas as pd

from activity.data import LABELS, prepare
from activity.evaluate import make_model, out_of_fold
from activity.export import export_model
from activity.windows import FEATURES, make_windows, window_features
from tests.test_pipeline import rec


def test_example_one_short_recording_gives_no_window():
    assert len(make_windows(rec("R1", "S01", "walking", 99))) == 0


def test_prepare_maps_short_labels_and_boundary_magnitude():
    raw = pd.concat(
        [
            rec("R1", "S01", " walk ", 1, ax=0.0),
            rec("R2", "S01", "SIT", 1, ax=0.0),
            rec("R3", "S01", "Stand ", 1, ax=0.0),
            rec("R4", "S01", " stair", 1, ax=0.0),
        ],
        ignore_index=True,
    )
    # Exactly acc_mag == 50.0 must be kept, > 50.0 must be dropped
    raw.loc[0, ["ax", "ay", "az"]] = [30.0, 40.0, 0.0]
    raw.loc[len(raw)] = ["R5", "S01", "walk", "pocket", 0, 30.1, 40.0, 0.0, 0.0, 0.0, 0.0]
    raw.loc[len(raw)] = ["R6", "S01", "sit", "pocket", 0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0]

    out = prepare(raw)
    assert len(out) == 4
    assert set(out["activity"]) == set(LABELS)


def test_window_features_without_acc_mag_column():
    df = rec("R1", "S01", "walking", 5, ax=3.0)
    df["ay"] = 4.0
    df["az"] = [0.0, 0.0, 0.0, 0.0, 12.0]
    assert "acc_mag" not in df.columns

    feats = window_features(df)
    assert list(feats.keys()) == FEATURES
    expected_mags = np.array([5.0, 5.0, 5.0, 5.0, 13.0])
    assert np.isclose(feats["mag_std"], expected_mags.std(ddof=1))
    assert np.isclose(feats["mag_range"], 8.0)


def test_export_model_writes_valid_json(tmp_path):
    df = pd.concat(
        [
            rec(f"R{i}", f"S{i:02d}", "walking" if i % 2 == 0 else "sitting", 100, ax=float(i))
            for i in range(6)
        ],
        ignore_index=True,
    )
    windows = make_windows(df, size=100, step=100)
    preds = out_of_fold(make_model(), windows, n_splits=3)
    assert len(preds) == len(windows)

    fitted = make_model().fit(windows[FEATURES], windows["activity"])
    out_file = tmp_path / "model.json"
    export_model(fitted, out_file)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["features"] == FEATURES
    assert set(loaded.keys()) == {"features", "mean", "scale", "classes", "coef", "intercept"}

