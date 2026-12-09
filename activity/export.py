"""JSON serialization for fitted activity classification pipelines."""

import json
from pathlib import Path

from sklearn.pipeline import Pipeline

from activity.windows import FEATURES


def model_to_dict(pipeline: Pipeline) -> dict:
    """Convert a fitted StandardScaler + LogisticRegression pipeline to a Lab 7 dict."""
    scaler = pipeline[0]
    clf = pipeline[-1]
    return {
        "features": list(FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": clf.classes_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def export_model(pipeline: Pipeline, path: str | Path) -> None:
    """Write the serialized model dictionary as formatted JSON to path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(model_to_dict(pipeline), f, indent=2)
