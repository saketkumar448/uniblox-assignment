# Predicting Insurance Enrollment

Machine learning pipeline that predicts whether an employee will opt in to a
voluntary insurance product from census-style demographic and employment data.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — Python package/environment manager
  (`brew install uv`). Python 3.12 is pinned in `.python-version` and installed
  automatically by uv.
- **macOS only: `brew install libomp`** — native OpenMP runtime required by
  `xgboost`. macOS xgboost wheels do not bundle it; without it, `import xgboost`
  fails with `Library not loaded: @rpath/libomp.dylib`. Not needed on Linux or
  Windows (their wheels bundle OpenMP), so this is not a Python dependency and
  is not captured in `pyproject.toml` / `uv.lock`.

## Setup

```bash
# Install the exact locked environment (creates .venv, installs Python 3.12 + deps)
uv sync
```

## Running

```bash
# Launch Jupyter in the project environment
uv run jupyter lab
```

Then run the notebooks in order:

1. `notebooks/1. exploratory_data_analysis.ipynb` — data checks, train/test
   split, and EDA (all on the training split to avoid leakage).
2. `notebooks/2. model_development_evaluation.ipynb` — model training,
   evaluation, and comparison.

## Project layout

```
data/        raw employee_data.csv + train/test splits
docs/        assignment brief and EDA graph analysis
notebooks/   ordered analysis + modeling notebooks
src/         reusable pipeline code
```

## Dependencies

Managed with uv (`pyproject.toml` + `uv.lock`). A pinned `requirements.txt` is
also exported for tools that expect it:

```bash
uv export --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```
