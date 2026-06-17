# Project Structure

This repository is organized as a lightweight research pipeline: one main executable Python script, a companion notebook, local data folders, and generated output folders.

```text
.
|-- data/
|   |-- README.md
|   |-- raw/                 # Local source dataset; ignored by git
|   `-- processed/           # Optional generated data; ignored by git
|-- docs/
|   `-- PROJECT_STRUCTURE.md
|-- notebooks/
|   `-- 01_run_piml_pipeline.ipynb
|-- outputs/                 # Generated artifacts; ignored by git
|-- src/
|   |-- __init__.py
|   `-- piml_pm25_xgboost_v26_ispu_pruned_predictors.py
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Main Entry Point

Run the pipeline from the project root:

```powershell
python src/piml_pm25_xgboost_v26_ispu_pruned_predictors.py
```

The script handles:

- data loading
- PM2.5 cleaning
- physics-informed feature engineering
- ISPU class mapping and weighting
- predictor pruning
- XGBoost training
- physics response checks
- multicollinearity audit
- metrics and plot export

## Notebook

The notebook is kept as an interactive runner and experiment companion:

```text
notebooks/01_run_piml_pipeline.ipynb
```

## Git Tracking Policy

Tracked:

- `README.md`
- `requirements.txt`
- `data/README.md`
- `docs/`
- `notebooks/`
- `src/`
- `.gitkeep` placeholders

Ignored:

- `.venv/`
- Python and Jupyter caches
- raw and processed data files
- model artifacts such as `.pkl`
- generated figures, metrics, and tables under `outputs/`
- local editor and environment files
