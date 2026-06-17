# Data Layout

The pipeline expects the main modeling dataset in this directory. Data files are ignored by git by default to keep the repository lightweight and safe for public sharing.

## Expected Structure

```text
data/
|-- raw/
|   `-- Xgboost_INPUT_WMO.csv
`-- processed/
```

## Required Dataset

Place the input file here:

```text
data/raw/Xgboost_INPUT_WMO.csv
```

Minimum columns expected by the pipeline:

| Column | Description |
|---|---|
| `Time` | Observation timestamp. Recommended for time-series split and plotting. |
| `Tave` | Average temperature. |
| `Tmax` | Maximum temperature. |
| `Tmin` | Minimum temperature. |
| `RH` | Relative humidity. |
| `Delta_T` | Temperature-gradient or inversion indicator. |
| `Precip` | Precipitation. |
| `glcm_contrast` | GLCM texture feature from computer-vision analysis. |
| `Conc (ug/m3)` | PM2.5 concentration target. |

## Privacy Note

Raw and processed data files are intentionally excluded from git. Keep them local unless there is explicit permission to publish the dataset.
