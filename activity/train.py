"""CLI entrypoint for evaluating, fitting, and exporting the activity model."""

import argparse

from activity.data import load
from activity.evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from activity.export import export_model
from activity.windows import FEATURES, make_windows


def main(argv: list[str] | None = None) -> dict:
    """Run group 5-fold CV, subject bootstrap CI, full fit, and JSON export."""
    parser = argparse.ArgumentParser(description="Train and export activity classifier")
    parser.add_argument("csv", help="Path to sensor CSV file")
    parser.add_argument("--out", default="model.json", help="Output JSON path")
    parser.add_argument("--step", type=int, default=100, help="Sliding window step")
    args = parser.parse_args(argv)

    df = load(args.csv)
    windows = make_windows(df, size=100, step=args.step)

    model = make_model()
    scores = group_cv_scores(model, windows, n_splits=5)
    preds = out_of_fold(model, windows, n_splits=5)
    point, low, high = bootstrap_ci(windows["activity"], preds, windows["subject_id"])

    cv_mean = float(scores.mean())
    cv_std = float(scores.std())
    print(f"Group 5-fold macro-F1: {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"95% subject bootstrap CI: {point:.4f} [{low:.4f}, {high:.4f}]")

    fitted = make_model().fit(windows[FEATURES], windows["activity"])
    export_model(fitted, args.out)

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "ci": (float(low), float(high)),
    }


if __name__ == "__main__":
    main()
