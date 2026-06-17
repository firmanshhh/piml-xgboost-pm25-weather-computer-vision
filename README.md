# PIML XGBoost PM2.5 Weather Computer Vision

Physics-informed XGBoost pipeline for PM2.5 prediction that combines meteorological variables, computer-vision texture features, ISPU class evaluation, and multicollinearity audit outputs.

This project is designed for reproducible air-quality modeling: it trains a PM2.5 regression model, applies physics-informed constraints and feature engineering, evaluates results by Indonesian ISPU categories, and exports publication-ready diagnostics.

## Repository Name

Recommended GitHub repository name:

```text
piml-xgboost-pm25-weather-computer-vision
```

This name is descriptive and searchable: it captures PM2.5 prediction, XGBoost, weather predictors, physics-informed modeling, and computer-vision texture features.

## Highlights

- Physics-informed XGBoost workflow for PM2.5 concentration prediction.
- Weather predictors combined with GLCM texture features from computer-vision analysis.
- ISPU-aware sample weighting, classification reports, confusion matrices, and per-class performance tables.
- Multicollinearity audit using correlation matrices, high-correlation pairs, and VIF reports.
- Predictor pruning for cleaner and more stable model inputs.
- Publication-ready figures for performance, residuals, physics response, Taylor diagram, feature importance, and VIF diagnostics.

## Project Layout

```text
.
|-- data/
|   |-- raw/                 # Local input dataset; ignored by git
|   |-- processed/           # Optional generated data; ignored by git
|   `-- README.md
|-- docs/
|   `-- PROJECT_STRUCTURE.md
|-- notebooks/
|   `-- 01_run_piml_pipeline.ipynb
|-- outputs/                 # Generated model, figures, and tables
|-- src/
|   |-- __init__.py
|   `-- piml_pm25_xgboost_v26_ispu_pruned_predictors.py
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Setup

Use Python 3.10 or newer.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Place the local modeling dataset here:

```text
data/raw/Xgboost_INPUT_WMO.csv
```

Data files are ignored by git so the repository can be published safely without exposing private or source datasets.

Minimum expected columns include:

- `Time`
- `Tave`, `Tmax`, `Tmin`
- `RH`
- `Delta_T`
- `Precip`
- `glcm_contrast`
- `Conc (ug/m3)`

## Run

Run the pipeline from the repository root:

```powershell
python src/piml_pm25_xgboost_v26_ispu_pruned_predictors.py
```

Or use the notebook:

```text
notebooks/01_run_piml_pipeline.ipynb
```

## Outputs

Generated files are written to:

```text
outputs/figures_piml_final/
```

Typical outputs include:

- trained model artifact (`.pkl`)
- feature importance table
- active and excluded predictor tables
- constraint audit
- correlation matrix and VIF report
- ISPU classification report and confusion matrix
- performance by ISPU class
- publication-ready figures

These outputs are ignored by git because they can be regenerated.

## Recent Local Result Snapshot

The current local run reports weighted ISPU classification accuracy of approximately:

```text
89.26%
```

Per-class performance from the local output snapshot:

```text
Baik   : 87.14% class accuracy
Sedang : 91.14% class accuracy
```

This snapshot is included for context only; rerun the pipeline after changing data, features, or model settings.

## Notes for GitHub

- Commit source code, notebooks, dependency files, and documentation.
- Do not commit raw datasets, generated outputs, or model artifacts unless they are explicitly approved for public release.
- If datasets need to be shared, use a release asset, institutional storage, data repository, or Git LFS with clear licensing.
