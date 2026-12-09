# AGENTS.md

## Project
This repository turns `messy_pipeline.py` into the `activity` Python package for COMP 205 Lab 8. It cleans accelerometer recordings, extracts fixed-size sliding-window features, evaluates a `StandardScaler` plus `LogisticRegression` pipeline with subject-grouped 5-fold cross-validation (`GroupKFold`) and a 95% subject-level bootstrap confidence interval, and exports the fitted model to JSON.

## Commands
- Activate environment: `.venv\Scripts\Activate.ps1`
- Install editable with dev tools: `pip install -e ".[dev]"`
- Run all tests: `python -m pytest -q`
- Run training CLI: `python -m activity.train <csv_path> --out model.json --step 100`

## Structure
- `activity/data.py`: label normalization, deduplication, sorting, spike filtering (`prepare`, `load`).
- `activity/windows.py`: sliding windows per recording and feature extraction (`window_features`, `make_windows`).
- `activity/evaluate.py`: pipeline construction, `GroupKFold` CV, out-of-fold predictions, subject bootstrap CI.
- `activity/export.py`: JSON model serialization (`model_to_dict`, `export_model`).
- `activity/train.py`: CLI entrypoint (`main`).
- `tests/`: provided tests (`test_pipeline.py`, `test_repo.py`) and student tests (`test_own.py`).

## Rules
- Never modify `tests/test_pipeline.py`, `tests/test_repo.py`, or `tests/fixtures/`.
- Never commit `data/`, `*.csv` outside fixtures, or `model.json`, and never include dataset rows in prompts.
- Keep `prepare(df)` pure without mutating the input DataFrame.
- Always scale inside the scikit-learn `Pipeline` and group cross-validation by `subject_id` using `GroupKFold`.
- Work on the `refactor` branch in small commits, inspect every `git diff`, and run `python -m pytest -q` after each change.
