"""Model pipeline, subject-grouped cross-validation, and bootstrap intervals."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from activity.windows import FEATURES


def make_model() -> Pipeline:
    """Create a pipeline that scales features inside CV folds before classification."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def group_cv_scores(
    model: Pipeline,
    windows: pd.DataFrame,
    n_splits: int = 5,
) -> np.ndarray:
    """Return per-fold macro-F1 using GroupKFold grouped by subject_id."""
    cv = GroupKFold(n_splits=n_splits)
    return cross_val_score(
        model,
        windows[FEATURES],
        windows["activity"],
        groups=windows["subject_id"],
        cv=cv,
        scoring="f1_macro",
    )


def out_of_fold(
    model: Pipeline,
    windows: pd.DataFrame,
    n_splits: int = 5,
) -> np.ndarray:
    """Generate out-of-fold predictions using the same GroupKFold subject splits."""
    cv = GroupKFold(n_splits=n_splits)
    return cross_val_predict(
        model,
        windows[FEATURES],
        windows["activity"],
        groups=windows["subject_id"],
        cv=cv,
    )


def bootstrap_ci(
    y_true,
    y_pred,
    groups,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Compute point macro-F1 and percentile bootstrap CI by resampling subjects."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(groups)

    point = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    unique_groups = np.unique(groups_arr)
    group_indices = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    rng = np.random.default_rng(seed)

    boot_scores = np.empty(n_boot, dtype=float)
    n_groups = len(unique_groups)
    for b in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[c] for c in chosen])
        boot_scores[b] = f1_score(
            y_true_arr[idx],
            y_pred_arr[idx],
            average="macro",
            zero_division=0,
        )

    alpha = 1.0 - level
    low, high = np.percentile(boot_scores, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (float(point), float(low), float(high))
