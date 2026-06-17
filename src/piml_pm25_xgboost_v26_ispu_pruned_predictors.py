"""
=================================================================
PIML PM2.5 — Physics-Informed XGBoost (v2.6 MULTICOLLINEARITY AUDIT)
Enhanced with: Log-based Nonlinear Features, Higher Capacity Trees,
               Adaptive Zoom Plotting, Time-Series CV
=================================================================
✅ Single file, ready to run in Google Colab (Python 3.12+ Safe)
✅ Log-based sample weighting and feature transformations
✅ Tree Capacity Expanded (max_depth=5) for Smooth Monotonic Curves
✅ 10+ Publication-quality plots with Adaptive Axis Scaling
✅ Time-derived cyclic features removed from model inputs
✅ Multicollinearity audit: correlation_matrix.csv + vif_report.csv + plots
✅ Predictor pruning: selected flag/threshold/interaction features removed from model inputs
=================================================================
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import warnings
import os
import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from scipy import stats as scipy_stats

# Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")
print(f"✅ XGBoost version: {xgb.__version__}")


# ═══════════════════════════════════════════════════════
# PM2.5 ISPU CLASS DEFINITIONS
# Rentang mengikuti tabel ISPU:
# 0-15.5 Baik, 15.6-55.4 Sedang, 55.5-150.4 Tidak Sehat,
# 150.5-250.4 Sangat Tidak Sehat, >250.5 Berbahaya
# ═══════════════════════════════════════════════════════
PM25_ISPU_BINS = np.array([0.0, 15.5, 55.4, 150.4, 250.4, np.inf], dtype=float)
PM25_ISPU_LABELS = [
    "Baik",
    "Sedang",
    "Tidak Sehat",
    "Sangat Tidak Sehat",
    "Berbahaya"
]
PM25_ISPU_RANGE_LABELS = [
    "0-15.5",
    "15.6-55.4",
    "55.5-150.4",
    "150.5-250.4",
    ">250.5"
]
PM25_ISPU_COLORS = {
    "Baik": "#2ECC71",                 # Hijau
    "Sedang": "#3498DB",              # Biru
    "Tidak Sehat": "#F1C40F",         # Kuning
    "Sangat Tidak Sehat": "#E74C3C",  # Merah
    "Berbahaya": "#111111"            # Hitam
}
PM25_ISPU_WEIGHT_MAP = {
    "Baik": 1.00,
    "Sedang": 1.20,
    "Tidak Sehat": 1.60,
    "Sangat Tidak Sehat": 2.30,
    "Berbahaya": 3.00
}


def classify_pm25_ispu(values) -> pd.Series:
    """
    Classify PM2.5 concentration into ISPU classes.

    Boundary logic:
    - 0.0 <= x <= 15.5      : Baik
    - 15.5 < x <= 55.4      : Sedang
    - 55.4 < x <= 150.4     : Tidak Sehat
    - 150.4 < x <= 250.4    : Sangat Tidak Sehat
    - x > 250.4             : Berbahaya

    This matches the provided ISPU table while remaining safe for continuous
    model predictions such as 15.55 or 250.45.
    """
    series = pd.Series(np.asarray(values, dtype=float))
    return pd.cut(
        series,
        bins=PM25_ISPU_BINS,
        labels=PM25_ISPU_LABELS,
        include_lowest=True,
        right=True
    )


def get_pm25_ispu_table() -> pd.DataFrame:
    return pd.DataFrame({
        "Range_PM25_ug_m3": PM25_ISPU_RANGE_LABELS,
        "ISPU_Class": PM25_ISPU_LABELS,
        "Color": [PM25_ISPU_COLORS[label] for label in PM25_ISPU_LABELS],
        "Sample_Weight_Multiplier": [PM25_ISPU_WEIGHT_MAP[label] for label in PM25_ISPU_LABELS]
    })



# ═══════════════════════════════════════════════════════
# CONFIGURATION CLASS (UPDATED HYPERPARAMETERS)
# ═══════════════════════════════════════════════════════
@dataclass
class PIMLConfig:
    filepath: str = "data/raw/Xgboost_INPUT_WMO.csv"
    output_dir: str = "outputs/figures_piml_final"
    target_col: str = "Conc (ug/m3)"
    base_features: List[str] = field(default_factory=lambda:
        ["Tave", "Tmax", "Tmin", "RH", "Delta_T", "Precip", "glcm_contrast"])
    excluded_predictor_cols: List[str] = field(default_factory=lambda: [
        "glcm_rain",
        "glcm_flag",
        "high_rh_flag",
        "inv_flag",
        "precip_flag",
        "precip_threshold",
        "precip_lag_6h",
    ])
    test_size: float = 0.20
    val_size: float = 0.10
    random_state: int = 42
    time_series_split: bool = True

    # ALGORITHM IMPROVEMENTS v2.0
    n_estimators: int = 300       # Ditambah untuk konvergensi yang lebih stabil
    max_depth: int = 8            # DINAIKKAN dari 3 ke 5 agar kurva monotonicity lebih fleksibel & presisi
    learning_rate: float = 0.04   # Disesuaikan secara proporsional dengan jumlah estimator
    subsample: float = 0.80       # Dioptimalkan untuk stabilitas varians model
    colsample_bytree: float = 0.70
    min_child_weight: int = 5     # Diturunkan dari 7 ke 5 agar lebih sensitif menangkap data puncak (peak)
    gamma: float = 0.3
    reg_alpha: float = 0.5        # Ditingkatkan untuk memangkas noise fitur interaksi (L1)
    reg_lambda: float = 3.0       # Ditingkatkan agar transisi antar-undakan monoton tetap smooth (L2)

    constraint_strength: float = 1.0
    n_verification_points: int = 50
    tolerance_factor: float = 0.05
    confidence_level: float = 0.95
    plot_dpi: int = 600
    pm25_max_valid: float = 300.0   # Cut nilai PM2.5 tidak realistis, misalnya input 500

    def create_output_dir(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"📁 Output directory: {self.output_dir}")
        return self.output_dir


# ═══════════════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════
def load_data(filepath: str) -> pd.DataFrame:
    ext = filepath.rsplit(".", 1)[-1].lower()
    if ext == "csv": df = pd.read_csv(filepath)
    elif ext in ["xlsx", "xls"]: df = pd.read_excel(filepath)
    else: raise ValueError(f"Unsupported format: {ext}")
    logger.info(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    return df

def cut_unrealistic_pm25_values(
    df: pd.DataFrame,
    target_col: str,
    max_valid_value: Optional[float] = None
) -> pd.DataFrame:
    if max_valid_value is None:
        return df

    unrealistic = df[target_col] > max_valid_value
    if unrealistic.sum():
        logger.warning(
            f"⚠️  Removed {unrealistic.sum()} rows with {target_col} > {max_valid_value} "
            "(unrealistic PM2.5 input)"
        )
        df = df.loc[~unrealistic].copy()
    return df

def advanced_clean_data(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    max_target_value: Optional[float] = None
) -> pd.DataFrame:
    cols_to_keep = (['Time'] + feature_cols + [target_col]) if 'Time' in df.columns else (feature_cols + [target_col])
    missing = [c for c in cols_to_keep if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}\nAvailable: {list(df.columns)}")

    df = df[cols_to_keep].copy()
    mv = df.isnull().sum()
    if mv.any():
        logger.warning(f"⚠️  Missing values:\n{mv[mv>0]}")
        if "Precip" in df.columns: df["Precip"] = df["Precip"].fillna(0)
        df = df.interpolate(method='linear', limit_direction='both')

    bad = df[target_col] <= 0
    if bad.sum():
        logger.warning(f"⚠️  Removed {bad.sum()} rows with {target_col} ≤ 0")
        df = df[~bad]

    df = cut_unrealistic_pm25_values(df, target_col, max_target_value)

    for col in [target_col]:
        Q1, Q3 = df[col].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        df[col] = df[col].clip(upper=Q3 + 2.5 * IQR)

    logger.info(f"✅ Cleaned: {len(df)} rows")
    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════
# 2. ADVANCED FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════
def advanced_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Thermodynamics & Inversion
    df["inv_strength"] = df["Delta_T"].clip(lower=0)
    df["DTR"] = df["Tmax"] - df["Tmin"]
    df["vent_idx"] = df["DTR"] / (df["inv_strength"] + 1.0)
    df["T_deficit"] = df["Tave"] - df["Tave"].median()

    # Humidity representation
    # Binary threshold features are intentionally excluded.
    # RH remains as a continuous physical predictor.

    # Precipitation transformations
    # Only the continuous/log precipitation signal is retained.
    df["log_precip"] = np.log1p(df["Precip"])

    # GLCM/Aerosol optical
    # Only the continuous/log GLCM signal is retained.
    df["log_glcm"] = np.log1p(df["glcm_contrast"])

    # NOTE:
    # Flag/threshold/interactions and polynomial/power-based features are excluded
    # to reduce redundant representation and multicollinearity.

    # Time-series lags & rolling stats
    # PM2.5 and RH keep 6-hour memory; precipitation lag is limited to 1-3 h.
    # precip_lag_6h is intentionally excluded from the predictor set.
    for lag in [1, 2, 3, 6]:
        df[f"pm25_lag_{lag}h"] = df["Conc (ug/m3)"].shift(lag)
        df[f"rh_lag_{lag}h"] = df["RH"].shift(lag)

    for lag in [1, 2, 3]:
        df[f"precip_lag_{lag}h"] = df["Precip"].shift(lag)

    for window in [3, 6, 12]:
        df[f"pm25_roll_mean_{window}h"] = df["Conc (ug/m3)"].rolling(window, min_periods=1).mean()
        df[f"pm25_roll_std_{window}h"] = df["Conc (ug/m3)"].rolling(window, min_periods=1).std().fillna(0)
        df[f"rh_roll_mean_{window}h"] = df["RH"].rolling(window, min_periods=1).mean()
        df[f"vent_roll_mean_{window}h"] = df["vent_idx"].rolling(window, min_periods=1).mean()

    # Time-derived features are intentionally removed.
    # The raw Time column is kept only for chronological train/validation/test split
    # and time-series visualization, not as a model input feature.
    if 'Time' in df.columns:
        df['Time'] = pd.to_datetime(df['Time'])

    df = df.ffill().bfill()
    new_feats = [f for f in df.columns if f not in ["Tave","Tmax","Tmin","RH","Delta_T","Precip","glcm_contrast","Time","Conc (ug/m3)"]]
    logger.info(f"🔬 Total engineered features: {len(new_feats)}")
    return df


def build_active_feature_cols(
    df: pd.DataFrame,
    target_col: str,
    excluded_cols: Optional[List[str]] = None,
    out_dir: Optional[str] = None
) -> Tuple[List[str], List[str]]:
    """
    Build final predictor list after feature engineering.

    Features in excluded_cols are removed from model inputs, constraint audit,
    multicollinearity audit, feature importance, training, and prediction.
    """
    excluded_set = set(excluded_cols or [])
    candidate_cols = [c for c in df.columns if c not in ["Time", target_col]]
    excluded_present = [c for c in candidate_cols if c in excluded_set]
    active_cols = [c for c in candidate_cols if c not in excluded_set]

    missing_requested = [c for c in sorted(excluded_set) if c not in candidate_cols]

    logger.info(f"🔬 Candidate predictors before pruning: {len(candidate_cols)}")
    logger.info(f"✂️  Removed predictors: {excluded_present if excluded_present else 'none present'}")
    if missing_requested:
        logger.info(f"ℹ️  Requested exclusions not generated in this pipeline: {missing_requested}")
    logger.info(f"✅ Active predictors after pruning: {len(active_cols)}")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame({
            "Excluded_Predictor": sorted(excluded_set),
            "Status": [
                "removed_from_active_predictors" if c in excluded_present else "not_generated_or_already_absent"
                for c in sorted(excluded_set)
            ]
        }).to_csv(os.path.join(out_dir, "excluded_predictors.csv"), index=False)

        pd.DataFrame({"Active_Predictor": active_cols}).to_csv(
            os.path.join(out_dir, "active_predictors.csv"), index=False
        )

    return active_cols, excluded_present


# ═══════════════════════════════════════════════════════
# 3. ADVANCED SAMPLE WEIGHTING (v2.0 CONTINUOUS EXPONENTIAL)
# ═══════════════════════════════════════════════════════
# def advanced_sample_weights(df: pd.DataFrame, target_col="Conc (ug/m3)"):
#     target_vals = df[target_col].values

#     # Inisialisasi basis bobot awal
#     weights = np.ones(len(df))

#     # Penguatan kondisi fisik aditif (Bukan perkalian ekstrem bertingkat)
#     weights[df["Delta_T"] > 2.0] += 0.7
#     weights[df["RH"] > 85.0] += 0.5
#     weights[df["Precip"] > 5.0] += 0.5

#     # IMPROVEMENT v2.0: Penskalaan kontinu eksponensial untuk menembus batas pengekangan (peak capping)
#     pm25_scale = np.exp(target_vals / (target_vals.max() + 1e-5))
#     weights = weights * pm25_scale

#     # Normalisasi akhir agar mean bobot stabil di angka 1.0
#     return weights / weights.mean()

def advanced_sample_weights(df: pd.DataFrame, target_col="Conc (ug/m3)"):
    target_vals = df[target_col].values.astype(float)

    # Inisialisasi basis bobot awal
    weights = np.ones(len(df), dtype=float)

    # Penguatan kondisi fisik aditif yang moderat
    weights[df["Delta_T"] > 2.0] += 0.5
    weights[df["RH"] > 85.0] += 0.3
    weights[df["Precip"] > 5.0] += 0.3

    # Bobot kelas mengikuti rentang ISPU PM2.5, bukan kuantil internal dataset.
    pm25_class = classify_pm25_ispu(target_vals).astype(str)
    class_weights = pm25_class.map(PM25_ISPU_WEIGHT_MAP).fillna(1.0).astype(float).to_numpy()
    weights *= class_weights

    # Log-based target weighting tetap dipertahankan, tetapi hanya sebagai penghalus kontinu.
    pm25_log_scale = 1.0 + np.log1p(target_vals / (target_vals.mean() + 1e-5))
    weights *= pm25_log_scale

    # Hindari bobot ekstrem pada kelas sangat tinggi atau data langka.
    weights = np.clip(weights, 0.25, 5.0)

    # Normalisasi akhir agar rata-rata bobot kembali ke 1.0
    return weights / weights.mean()

# ═══════════════════════════════════════════════════════
# 4. PHYSICS CONSTRAINT MANAGER (ENHANCED)
# ═══════════════════════════════════════════════════════
class PhysicsConstraintManager:
    PRIMARY_RULES = {
        "Delta_T": {"constraint": 1, "priority": "high", "mechanism": "inversion_trapping"},
        "inv_strength": {"constraint": 1, "priority": "high", "mechanism": "inversion_intensity"},
        "DTR": {"constraint": -1, "priority": "high", "mechanism": "vertical_mixing"},
        "vent_idx": {"constraint": -1, "priority": "high", "mechanism": "ventilation_efficiency"},
        "RH": {"constraint": 1, "priority": "high", "mechanism": "hygroscopic_growth"},
        "Precip": {"constraint": -1, "priority": "high", "mechanism": "wet_deposition"},
        "log_precip": {"constraint": -1, "priority": "high", "mechanism": "wet_deposition_log"},
        "glcm_contrast": {"constraint": -1, "priority": "medium", "mechanism": "aerosol_scattering"},
        "log_glcm": {"constraint": -1, "priority": "medium", "mechanism": "aerosol_scattering_log"},
    }

    DERIVATION_RULES = {
        # Power-derived, threshold-derived, and manual interaction features are removed by design.
        r"_inv$": "invert_parent",
        r"_lag_\d+h$": "inherit_base",
        r"_roll_mean_\d+h$": "inherit_base",
        r"_roll_std_\d+h$": 0,
    }

    DERIVED_METADATA = {}

    EXCEPTIONS = {
        "Tave": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "Tmax": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "Tmin": {"constraint": 0, "reason": "non_monotonic_chemical_kinetics"},
        "T_deficit": {"constraint": 0, "reason": "derived_from_non_monotonic"},
    }

    @classmethod
    def get_constraint(cls, feature_name: str, base_features: list = None) -> int:
        if feature_name in cls.EXCEPTIONS:
            return cls.EXCEPTIONS[feature_name]["constraint"]
        if feature_name in cls.PRIMARY_RULES:
            return cls.PRIMARY_RULES[feature_name]["constraint"]
        for pattern, rule in cls.DERIVATION_RULES.items():
            if re.search(pattern, feature_name):
                if rule == "invert_parent":
                    parent = feature_name.replace("_inv", "").replace("inv_", "")
                    if parent in cls.PRIMARY_RULES:
                        return -cls.PRIMARY_RULES[parent]["constraint"]
                elif rule == "inherit_base":
                    base = re.sub(r'_lag_\d+h$|_roll_mean_\d+h$|_roll_std_\d+h$', '', feature_name)
                    for pf in cls.PRIMARY_RULES:
                        if pf.lower() == base.lower() or pf == base.capitalize():
                            return cls.PRIMARY_RULES[pf]["constraint"]
                elif isinstance(rule, int):
                    return rule
        if "pm25" in feature_name.lower() and ("lag" in feature_name or "roll" in feature_name):
            return 0
        return 0

    @classmethod
    def get_all_constraints(cls, feature_cols: list) -> tuple:
        return tuple(cls.get_constraint(f, feature_cols) for f in feature_cols)

    @classmethod
    def explain_constraints(cls, feature_cols: list) -> pd.DataFrame:
        explanations = []
        for f in feature_cols:
            constraint = cls.get_constraint(f)
            if f in cls.EXCEPTIONS: source = "EXCEPTION"
            elif f in cls.PRIMARY_RULES: source = "PRIMARY"
            elif any(re.search(p, f) for p in cls.DERIVATION_RULES): source = "DERIVED"
            else: source = "DEFAULT"
            rule_info = cls.EXCEPTIONS.get(f) or cls.PRIMARY_RULES.get(f) or cls.DERIVED_METADATA.get(f) or {}
            mechanism = rule_info.get("mechanism", rule_info.get("reason", "N/A"))
            priority = rule_info.get("priority", "N/A")
            explanations.append({
                "Feature_Order": len(explanations) + 1,
                "Feature": f,
                "Constraint": constraint,
                "Direction": {1: "Positive ↑", -1: "Negative ↓", 0: "Unconstrained •"}[constraint],
                "Source": source,
                "Priority": priority,
                "Mechanism": mechanism,
                "Used_In_Model": True,
            })
        return pd.DataFrame(explanations)


def save_constraint_audit_csv(feature_cols: list, out_dir: str, filename: str = "constraint_audit.csv") -> pd.DataFrame:
    """Save constraint audit that is strictly synchronized with the active FEATURE_COLS."""
    os.makedirs(out_dir, exist_ok=True)
    audit_df = PhysicsConstraintManager.explain_constraints(feature_cols)

    # Safety checks to prevent stale feature audit after feature-engineering edits.
    audit_features = audit_df["Feature"].tolist()
    missing_from_audit = [f for f in feature_cols if f not in audit_features]
    stale_in_audit = [f for f in audit_features if f not in feature_cols]
    if missing_from_audit or stale_in_audit:
        raise RuntimeError(
            "constraint_audit.csv is not synchronized with FEATURE_COLS. "
            f"Missing: {missing_from_audit}; stale: {stale_in_audit}"
        )

    output_path = os.path.join(out_dir, filename)
    audit_df.to_csv(output_path, index=False)
    logger.info(f"✅ Constraint audit saved: {output_path}")
    logger.info("\n" + audit_df.to_string(index=False))
    return audit_df


# ═══════════════════════════════════════════════════════
# 5. TRAINING FUNCTIONS (UPDATED PARAMS MATRIX)
# ═══════════════════════════════════════════════════════
def train_improved_xgb_piml(X_train, y_train, X_val, y_val, sample_weights, feature_cols):
    constraints = PhysicsConstraintManager.get_all_constraints(feature_cols)
    config = PIMLConfig()

    base_params = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "colsample_bylevel": 0.5,                  # v2.0: Diturunkan untuk menyaring collinear noise fitur interaksi
        "min_child_weight": config.min_child_weight,
        "gamma": config.gamma,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "monotone_constraints": constraints,
        "objective": "reg:squarederror",
        "eval_metric": ["rmse", "mae"],
        "random_state": config.random_state,
        "n_jobs": -1,
        "tree_method": "hist"
    }
    model = xgb.XGBRegressor(**base_params)
    logger.info("\n🚀 Training Optimized PIML-XGBoost...")

    base_fit = {"X": X_train, "y": y_train, "sample_weight": sample_weights,
                "eval_set": [(X_train, y_train), (X_val, y_val)], "verbose": 20}
    try:
        model.fit(**base_fit, callbacks=[xgb.callback.EarlyStopping(rounds=20, save_best=True)])
    except TypeError:
        try: model.fit(**base_fit, early_stopping_rounds=20)
        except TypeError: model.fit(**base_fit)

    bi = getattr(model, "best_iteration", model.n_estimators - 1)
    logger.info(f"✅ Training Complete. Best iteration: {bi}/{model.n_estimators}")
    return model

def train_original_xgb(X_train, y_train, X_val, y_val, sample_weights, feature_cols):
    config = PIMLConfig()
    base_params = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "colsample_bylevel": 0.5,
        "min_child_weight": config.min_child_weight,
        "gamma": config.gamma,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "objective": "reg:squarederror",
        "eval_metric": ["rmse", "mae"],
        "random_state": config.random_state,
        "n_jobs": -1,
        "tree_method": "hist"
    }
    model = xgb.XGBRegressor(**base_params)
    logger.info("🚀 Training Original XGBoost (Baseline Comparison)...")
    base_fit = {"X": X_train, "y": y_train, "sample_weight": sample_weights,
                "eval_set": [(X_train, y_train), (X_val, y_val)], "verbose": 20}
    try:
        model.fit(**base_fit, callbacks=[xgb.callback.EarlyStopping(rounds=20, save_best=True)])
    except TypeError:
        try: model.fit(**base_fit, early_stopping_rounds=20)
        except TypeError: model.fit(**base_fit)
    return model


# ═══════════════════════════════════════════════════════
# 6. EVALUATION & VERIFICATION
# ═══════════════════════════════════════════════════════
def physics_correction(y_pred, min_val=0.0):
    n = (y_pred < min_val).sum()
    if n > 0: logger.info(f"🔧 Clipped {n} negative predictions")
    return np.clip(y_pred, a_min=min_val, a_max=None)

def comprehensive_evaluate(y_true, y_pred, label="XGBoost PIML"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    residuals = y_true - y_pred
    bias = np.mean(residuals)
    nmb = (np.sum(y_pred - y_true) / np.sum(y_true)) * 100
    ioa = 1 - (np.sum((y_true - y_pred)**2) /
               np.sum((np.abs(y_pred - np.mean(y_true)) + np.abs(y_true - np.mean(y_true)))**2))
    logger.info(f"\n📊 {label}")
    logger.info(f"   R²: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}%")
    logger.info(f"   Bias: {bias:.4f} | NMB: {nmb:.2f}% | IOA: {ioa:.4f}")
    return {"Model": label, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape, "Bias": bias, "NMB": nmb, "IOA": ioa}


def evaluate_ispu_classification(y_true, y_pred, out_dir, time_test=None, model_label="PIML-XGBoost_v2.6"):
    """
    Evaluate whether predicted PM2.5 falls into the same ISPU class as observed PM2.5.
    Outputs:
    - *_prediction_ispu_class.csv
    - *_classification_report.csv
    - *_confusion_matrix.csv
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    os.makedirs(out_dir, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_]+", "_", model_label).strip("_")

    true_class = classify_pm25_ispu(y_true).astype("object").fillna("Out of range").astype(str)
    pred_class = classify_pm25_ispu(y_pred).astype("object").fillna("Out of range").astype(str)

    valid_labels = PM25_ISPU_LABELS
    class_accuracy = accuracy_score(true_class, pred_class)

    report_dict = classification_report(
        true_class,
        pred_class,
        labels=valid_labels,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report_dict).T

    cm = confusion_matrix(true_class, pred_class, labels=valid_labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {label}" for label in valid_labels],
        columns=[f"Predicted {label}" for label in valid_labels]
    )

    result_df = pd.DataFrame({
        "Observed_PM25": np.asarray(y_true, dtype=float),
        "Predicted_PM25": np.asarray(y_pred, dtype=float),
        "Observed_ISPU_Class": true_class,
        "Predicted_ISPU_Class": pred_class,
        "ISPU_Class_Match": true_class.to_numpy() == pred_class.to_numpy()
    })
    if time_test is not None:
        result_df.insert(0, "Time", pd.to_datetime(time_test))

    result_df.to_csv(f"{out_dir}/{safe_label}_prediction_ispu_class.csv", index=False)
    report_df.to_csv(f"{out_dir}/{safe_label}_classification_report.csv")
    cm_df.to_csv(f"{out_dir}/{safe_label}_confusion_matrix.csv")
    get_pm25_ispu_table().to_csv(f"{out_dir}/pm25_ispu_reference_table.csv", index=False)

    logger.info(f"\n🏷️ PM2.5 ISPU Class Evaluation - {model_label}")
    logger.info(f"   Class Accuracy: {class_accuracy:.4f}")
    logger.info("\n" + cm_df.to_string())
    logger.info(f"✅ ISPU outputs saved to: {out_dir}/")

    return {
        "model_label": model_label,
        "accuracy": class_accuracy,
        "report": report_df,
        "confusion_matrix": cm_df,
        "prediction_table": result_df,
        "reference_table": get_pm25_ispu_table()
    }


def verify_physics_statistical(model, scaler, feature_cols, n_points=50, tolerance_factor=0.05, confidence_level=0.95):
    from scipy import stats
    base = {
        "Tave":28, "Tmax":33, "Tmin":24, "RH":70, "Delta_T":0, "Precip":0, "glcm_contrast":1.5,
        "inv_strength":0, "DTR":9,
        "vent_idx":9, "T_deficit":0, "log_precip":0,
        "log_glcm":np.log1p(1.5)
    }
    for lag in [1,2,3,6]:
        base[f"pm25_lag_{lag}h"]=15; base[f"rh_lag_{lag}h"]=70; base[f"precip_lag_{lag}h"]=0
    for w in [3,6,12]:
        base[f"pm25_roll_mean_{w}h"]=15; base[f"pm25_roll_std_{w}h"]=5
        base[f"rh_roll_mean_{w}h"]=70; base[f"vent_roll_mean_{w}h"]=9
    tests = {
        "ΔT ↑ → PM₂.₅ ↑": {"col": "Delta_T", "range": np.linspace(-3, 10, n_points), "expected": "positive", "mechanism": "inversion_trapping",
            "update_fn": lambda r, base: {"inv_strength": max(r,0), "vent_idx": base["DTR"]/(max(r,0)+1)}},
        "RH ↑ → PM₂.₅ ↑": {"col": "RH", "range": np.linspace(30, 98, n_points), "expected": "positive", "mechanism": "hygroscopic_growth",
            "update_fn": lambda r, base: {}},
        "DTR ↑ → PM₂.₅ ↓": {"col": "DTR", "range": np.linspace(1, 25, n_points), "expected": "negative", "mechanism": "vertical_mixing",
            "update_fn": lambda r, base: {"vent_idx": r/(base["inv_strength"]+1)}},
        "Precip ↑ → PM₂.₅ ↓": {"col": "Precip", "range": np.linspace(0, 60, n_points), "expected": "negative", "mechanism": "wet_deposition",
            "update_fn": lambda r, base: {"log_precip": np.log1p(r)}},
        "GLCM ↑ → PM₂.₅ ↓": {"col": "glcm_contrast", "range": np.linspace(0.1, 6, n_points), "expected": "negative", "mechanism": "aerosol_scattering",
            "update_fn": lambda r, base: {"log_glcm": np.log1p(r)}}
    }

    logger.info("\n🔬 Physics Compliance Verification:")
    results = {}
    summary_stats = []

    for test_name, config in tests.items():
        col, x_vals, expected = config["col"], config["range"], config["expected"]
        predictions = []
        for x in x_vals:
            row = base.copy()
            row[col] = x
            if config["update_fn"]: row.update(config["update_fn"](x, base))
            X_input = scaler.transform(np.array([[row[f] for f in feature_cols]]))
            pred = physics_correction(model.predict(X_input))[0]
            predictions.append(pred)
        predictions = np.array(predictions)

        spearman_r, spearman_p = stats.spearmanr(x_vals, predictions)
        kendall_tau, kendall_p = stats.kendalltau(x_vals, predictions)

        n_violations = 0
        for i in range(len(predictions)-1):
            if expected == "positive" and predictions[i] > predictions[i+1] + 1e-6: n_violations += 1
            elif expected == "negative" and predictions[i] < predictions[i+1] - 1e-6: n_violations += 1
        consistency = 1 - (n_violations / (len(predictions)-1))

        sensitivity = np.max(predictions) - np.min(predictions)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, predictions)

        direction_ok = (expected == "positive" and spearman_r > 0) or (expected == "negative" and spearman_r < 0)
        strength_ok = abs(spearman_r) > 0.7
        consistency_ok = consistency > 0.90

        if direction_ok and strength_ok and consistency_ok: status, status_icon = "PASS", "✅"
        elif consistency > 0.75 and abs(spearman_r) > 0.4: status, status_icon = "WEAK", "⚠️"
        else: status, status_icon = "FAIL", "❌"

        results[test_name] = {"x_vals": x_vals, "predictions": predictions, "spearman_r": spearman_r, "spearman_p": spearman_p,
            "kendall_tau": kendall_tau, "consistency": consistency, "sensitivity": sensitivity, "status": status, "expected": expected}

        summary_stats.append({"Test": test_name, "Status": f"{status_icon} {status}", "Spearman ρ": f"{spearman_r:+.3f} (p={spearman_p:.3f})",
            "Consistency": f"{consistency*100:.1f}%", "Sensitivity": f"{sensitivity:.2f} µg/m³", "Direction": "↑" if expected=="positive" else "↓"})

    summary_df = pd.DataFrame(summary_stats)
    logger.info("\n" + summary_df.to_string(index=False))
    return results




# ═══════════════════════════════════════════════════════
# FEATURE IMPORTANCE EXPORTER (GAIN + PERCENT)
# ═══════════════════════════════════════════════════════
def _map_xgb_feature_name(raw_name: str, feature_cols: list) -> str:
    """
    XGBoost returns feature names as f0, f1, ... when the model is trained
    with NumPy arrays. This helper maps them back to the original column names.
    """
    if isinstance(raw_name, str) and raw_name.startswith("f") and raw_name[1:].isdigit():
        idx = int(raw_name[1:])
        if 0 <= idx < len(feature_cols):
            return feature_cols[idx]
    return raw_name


def get_feature_importance_df(
    model,
    feature_cols: list,
    importance_type: str = "gain",
    include_zero_importance: bool = True
) -> pd.DataFrame:
    """
    Build a clean feature-importance table with absolute gain and relative percent.

    Columns:
    - Rank: feature rank based on Gain
    - Feature: original feature name
    - Gain: raw XGBoost importance score
    - Importance_%: relative contribution to total Gain
    """
    raw_scores = model.get_booster().get_score(importance_type=importance_type)

    mapped_scores = {
        _map_xgb_feature_name(k, feature_cols): float(v)
        for k, v in raw_scores.items()
    }

    if include_zero_importance:
        rows = [{"Feature": f, "Gain": mapped_scores.get(f, 0.0)} for f in feature_cols]
    else:
        rows = [{"Feature": f, "Gain": v} for f, v in mapped_scores.items()]

    importance_df = pd.DataFrame(rows)
    importance_df = importance_df.sort_values("Gain", ascending=False).reset_index(drop=True)

    total_gain = importance_df["Gain"].sum()
    if total_gain > 0:
        importance_df["Importance_%"] = (importance_df["Gain"] / total_gain * 100).round(4)
    else:
        importance_df["Importance_%"] = 0.0

    importance_df.insert(0, "Rank", np.arange(1, len(importance_df) + 1))
    return importance_df


def save_feature_importance_csv(
    model,
    feature_cols: list,
    out_dir: str,
    filename: str = "feature_importance.csv",
    importance_type: str = "gain"
) -> pd.DataFrame:
    """Save feature importance to CSV and return the DataFrame."""
    os.makedirs(out_dir, exist_ok=True)
    importance_df = get_feature_importance_df(
        model=model,
        feature_cols=feature_cols,
        importance_type=importance_type,
        include_zero_importance=True
    )
    output_path = os.path.join(out_dir, filename)
    importance_df.to_csv(output_path, index=False)
    logger.info(f"✅ Feature importance saved: {output_path}")
    logger.info("\n" + importance_df.head(15).to_string(index=False))
    return importance_df


# ═══════════════════════════════════════════════════════
# MULTICOLLINEARITY AUDIT EXPORTER
# ═══════════════════════════════════════════════════════
def _prepare_numeric_feature_matrix(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Return numeric feature matrix aligned with active FEATURE_COLS."""
    X_df = df[feature_cols].copy()
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X_df = X_df.ffill().bfill()
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    return X_df


def calculate_vif_report(X_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factor (VIF) for each active predictor.

    VIF interpretation used here:
    - < 5       : Low / acceptable collinearity
    - 5 - < 10  : Moderate collinearity
    - >= 10     : High collinearity
    - inf       : Near-perfect linear dependency
    """
    rows = []
    X_values = X_df.values.astype(float)
    n_features = X_values.shape[1]

    for i, feature in enumerate(X_df.columns):
        y = X_values[:, i]
        if np.nanstd(y) < 1e-12:
            rows.append({
                "Feature": feature,
                "VIF": np.nan,
                "Tolerance": np.nan,
                "R2_with_other_features": np.nan,
                "Collinearity_Level": "Constant / near-constant"
            })
            continue

        X_other = np.delete(X_values, i, axis=1)
        try:
            reg = LinearRegression()
            reg.fit(X_other, y)
            y_hat = reg.predict(X_other)
            r2 = r2_score(y, y_hat)
            r2 = min(max(float(r2), 0.0), 1.0)
            tolerance = max(1.0 - r2, 0.0)
            vif = np.inf if tolerance < 1e-10 else 1.0 / tolerance
        except Exception:
            r2, tolerance, vif = np.nan, np.nan, np.nan

        if np.isinf(vif):
            level = "Very high / near-perfect"
        elif np.isnan(vif):
            level = "Not available"
        elif vif >= 10:
            level = "High"
        elif vif >= 5:
            level = "Moderate"
        else:
            level = "Low"

        rows.append({
            "Feature": feature,
            "VIF": vif,
            "Tolerance": tolerance,
            "R2_with_other_features": r2,
            "Collinearity_Level": level
        })

    vif_df = pd.DataFrame(rows)
    vif_df["VIF_Sort"] = vif_df["VIF"].replace(np.inf, np.finfo(float).max)
    vif_df = vif_df.sort_values("VIF_Sort", ascending=False).drop(columns="VIF_Sort").reset_index(drop=True)
    vif_df.insert(0, "Rank", np.arange(1, len(vif_df) + 1))
    return vif_df


def save_high_correlation_pairs(corr_df: pd.DataFrame, out_dir: str, threshold: float = 0.80) -> pd.DataFrame:
    """Save upper-triangle feature pairs with absolute correlation above threshold."""
    rows = []
    cols = corr_df.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = corr_df.iloc[i, j]
            if pd.notna(corr_val) and abs(corr_val) >= threshold:
                rows.append({
                    "Feature_1": cols[i],
                    "Feature_2": cols[j],
                    "Correlation": corr_val,
                    "Abs_Correlation": abs(corr_val)
                })
    pairs_df = pd.DataFrame(rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values("Abs_Correlation", ascending=False).reset_index(drop=True)
        pairs_df.insert(0, "Rank", np.arange(1, len(pairs_df) + 1))
    output_path = os.path.join(out_dir, "high_correlation_pairs.csv")
    pairs_df.to_csv(output_path, index=False)
    logger.info(f"✅ High-correlation pairs saved: {output_path}")
    return pairs_df


def plot_correlation_heatmap(corr_df: pd.DataFrame, out_dir: str, filename: str = "fig11_correlation_heatmap.png"):
    """Plot and save the Pearson correlation heatmap for active predictors."""
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    n = len(corr_df.columns)
    fig_size = max(8, min(18, 0.38 * n + 4))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    im = ax.imshow(corr_df.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation coefficient")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr_df.columns, rotation=90, ha="center", fontsize=7)
    ax.set_yticklabels(corr_df.index, fontsize=7)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=12)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.25, alpha=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    output_path = os.path.join(out_dir, filename)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"✅ Correlation heatmap saved: {output_path}")


def plot_vif_bar(vif_df: pd.DataFrame, out_dir: str, filename: str = "fig12_vif_report.png", top_n: int = 25):
    """Plot top VIF values as a horizontal bar chart."""
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    plot_df = vif_df.copy()
    finite_vif = plot_df.loc[np.isfinite(plot_df["VIF"]), "VIF"]
    finite_cap = finite_vif.max() if not finite_vif.empty else 10.0
    plot_df["VIF_for_plot"] = plot_df["VIF"].replace(np.inf, finite_cap * 1.15)
    plot_df = plot_df.head(top_n).iloc[::-1]

    fig_height = max(5, 0.35 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    ax.barh(plot_df["Feature"], plot_df["VIF_for_plot"], color=COLORS["primary"], alpha=0.85)

    ax.axvline(5, color=COLORS["secondary"], linestyle="--", linewidth=1.2, label="VIF = 5")
    ax.axvline(10, color=COLORS["purple"], linestyle=":", linewidth=1.4, label="VIF = 10")

    for _, row in plot_df.iterrows():
        raw_vif = row["VIF"]
        label = "inf" if np.isinf(raw_vif) else ("NA" if pd.isna(raw_vif) else f"{raw_vif:.2f}")
        ax.text(row["VIF_for_plot"], row["Feature"], f" {label}", va="center", fontsize=8)

    ax.set_xlabel("Variance Inflation Factor (VIF)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Top {min(top_n, len(vif_df))} Multicollinearity Audit by VIF", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_path = os.path.join(out_dir, filename)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"✅ VIF plot saved: {output_path}")


def save_multicollinearity_audit(
    df: pd.DataFrame,
    feature_cols: list,
    out_dir: str,
    corr_method: str = "pearson",
    high_corr_threshold: float = 0.80
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Save correlation matrix, VIF report, high-correlation pairs, and their plots."""
    os.makedirs(out_dir, exist_ok=True)
    X_df = _prepare_numeric_feature_matrix(df, feature_cols)

    corr_df = X_df.corr(method=corr_method)
    corr_path = os.path.join(out_dir, "correlation_matrix.csv")
    corr_df.to_csv(corr_path)
    logger.info(f"✅ Correlation matrix saved: {corr_path}")

    vif_df = calculate_vif_report(X_df)
    vif_path = os.path.join(out_dir, "vif_report.csv")
    vif_df.to_csv(vif_path, index=False)
    logger.info(f"✅ VIF report saved: {vif_path}")
    logger.info("\n" + vif_df.head(15).to_string(index=False))

    high_corr_pairs_df = save_high_correlation_pairs(
        corr_df=corr_df,
        out_dir=out_dir,
        threshold=high_corr_threshold
    )

    plot_correlation_heatmap(corr_df, out_dir=out_dir)
    plot_vif_bar(vif_df, out_dir=out_dir)

    return corr_df, vif_df, high_corr_pairs_df


# ═══════════════════════════════════════════════════════
# 7. PLOTTING FUNCTIONS (PRO-GRADE WITH ADAPTIVE PLOTS)
# ═══════════════════════════════════════════════════════
def apply_publication_style():
    viridis_cycle = [
        '#440154', '#414487', '#2A788E', '#22A884', '#7AD151', '#FDE725'
    ]
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.titlesize': 13,
        'legend.fontsize': 9,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'axes.edgecolor': '#cccccc',
        'axes.linewidth': 0.8,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'image.cmap': 'viridis',
        'axes.prop_cycle': plt.cycler(color=viridis_cycle),
        'figure.dpi': 300,
        'savefig.dpi': 600
    })

COLORS = {
    'primary': '#2A788E',
    'secondary': '#FDE725',
    'success': '#22A884',
    'accent': '#7AD151',
    'purple': '#440154',
    'muted': '#414487'
}

def plot_improved_publication(model, y_pred, y_true, time_test, physics_res, metrics, feature_cols, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    if time_test is not None:
        t_dt = pd.to_datetime(time_test)
        sort_idx = np.argsort(t_dt)
        t_sorted, y_true_sorted, y_pred_sorted = t_dt[sort_idx], y_true[sort_idx], y_pred[sort_idx]

        # Slicing dinamis rentang target visualisasi (17-25 Maret)
        mask_target = (t_sorted.month == 3) & (t_sorted.day >= 17) & (t_sorted.day <= 25)
        if mask_target.sum() == 0:
            t_plot, y_true_plot, y_pred_plot = t_sorted, y_true_sorted, y_pred_sorted
        else:
            t_plot, y_true_plot, y_pred_plot = t_sorted[mask_target], y_true_sorted[mask_target], y_pred_sorted[mask_target]
    else:
        t_plot, y_true_plot, y_pred_plot = np.arange(len(y_true)), y_true, y_pred

    fig1 = plt.figure(figsize=(10, 8))
    gs1 = gridspec.GridSpec(2, 2, figure=fig1, hspace=0.3, wspace=0.25)

    # (a) Convergence
    ax = fig1.add_subplot(gs1[0,0])
    ev = getattr(model, 'evals_result_', {})
    if "validation_0" in ev:
        ax.plot(ev["validation_0"]["rmse"], label="Train RMSE", color=COLORS['primary'], lw=1.5)
        ax.plot(ev["validation_1"]["rmse"], label="Val RMSE", color=COLORS['secondary'], lw=1.5)
        bi = getattr(model, "best_iteration", None)
        if bi: ax.axvline(bi, color=COLORS['muted'], ls=':', lw=1.2, label=f'Best Iter: {bi}')
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"RMSE ($\mu$g/m$^3$)")
    ax.set_title("(a) Convergence History", loc='left', fontweight='bold')
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (b) Accuracy Scatter
    ax = fig1.add_subplot(gs1[0,1])
    ax.scatter(y_true, y_pred, alpha=0.4, s=12, c=COLORS['primary'], edgecolors='none')
    lim = [min(y_true.min(), y_pred.min())-2, max(y_true.max(), y_pred.max())+2]
    ax.plot(lim, lim, color=COLORS['muted'], ls='--', lw=1, label='Ideal 1:1')
    z = np.polyfit(y_true, y_pred, 1)
    ax.plot(lim, np.poly1d(z)(lim), color=COLORS['accent'], lw=1.5, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
    ax.text(0.05, 0.92, fr'$R^2$ = {metrics["R2"]:.3f}' + '\n' + fr'RMSE = {metrics["RMSE"]:.2f}', transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#e5e7eb', alpha=0.9))
    ax.set_xlabel(r"Observed PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_ylabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_title("(b) Predicted vs. Observed Accuracy", loc='left', fontweight='bold')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (c) Error Dist
    ax = fig1.add_subplot(gs1[1,0])
    res = y_true - y_pred
    ax.hist(res, bins=30, color=COLORS['primary'], alpha=0.6, density=True, edgecolor='white', linewidth=0.5)
    ax.axvline(0, color=COLORS['secondary'], ls='-', lw=1.2); mu, sig = np.mean(res), np.std(res)
    xn = np.linspace(min(res), max(res), 100)
    ax.plot(xn, scipy_stats.norm.pdf(xn, mu, sig), color=COLORS['secondary'], lw=1.5, label='Normal Distribution')
    ax.set_xlabel(r"Residual Error ($\mu$g/m$^3$)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(c) Residual Error Distribution", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (d) Feature Importance Matrix in Percentage
    ax = fig1.add_subplot(gs1[1,1])
    imp_df_full = get_feature_importance_df(
        model,
        feature_cols,
        importance_type="gain",
        include_zero_importance=False
    )

    if not imp_df_full.empty and imp_df_full["Gain"].sum() > 0:
        # Use relative Gain contribution so the plot is directly interpretable as percent.
        imp_df = imp_df_full.sort_values("Importance_%", ascending=True).tail(12)

        colors_map = [
            COLORS['success'] if any(k in f for k in ["inv", "Delta_T", "DTR"])
            else COLORS['primary'] if "RH" in f or "rh" in f
            else COLORS['secondary'] if "precip" in f or "rain" in f
            else COLORS['purple'] if "glcm" in f
            else COLORS['muted']
            for f in imp_df["Feature"]
        ]

        bars = ax.barh(
            imp_df["Feature"],
            imp_df["Importance_%"],
            color=colors_map,
            edgecolor='none',
            height=0.6
        )

        max_pct = imp_df["Importance_%"].max()
        ax.set_xlim(0, max_pct * 1.18 if max_pct > 0 else 1)
        ax.set_xlabel("Feature Importance (%)")
        ax.set_title("(d) Top Feature Importance (%)", loc='left', fontweight='bold')

        for bar, pct in zip(bars, imp_df["Importance_%"]):
            ax.text(
                bar.get_width() + max_pct * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.2f}%",
                va='center',
                ha='left',
                fontsize=8
            )

        legend_patches = [
            Patch(facecolor=COLORS['success'], label='Thermodynamic'),
            Patch(facecolor=COLORS['primary'], label='Humidity'),
            Patch(facecolor=COLORS['secondary'], label='Precipitation / Rain'),
            Patch(facecolor=COLORS['purple'], label='GLCM Texture'),
            Patch(facecolor=COLORS['muted'], label='Others')
        ]
        ax.legend(
            handles=legend_patches,
            loc='lower right',
            fontsize=8,
            frameon=True,
            facecolor='white',
            edgecolor='none'
        )
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    for fmt in ["pdf","png"]: fig1.savefig(f"{out_dir}/fig1_performance.{fmt}", bbox_inches='tight')
    plt.close(fig1)

    # FIG 2: Physics Monotonicity (With Adaptive Zoom Windowing)
    fig2 = plt.figure(figsize=(11, 7.5))
    gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.35, wspace=0.35)
    for i, (t, (xv, yv, sens)) in enumerate(physics_res.items()):
        if i >= 6: break
        ax = fig2.add_subplot(gs2[i//3, i%3])
        ax.plot(xv, yv, color=COLORS['primary'], lw=2, marker='o', ms=4, mfc='white', mew=1.2)
        ax.set_xlabel(t.split("→")[0].strip())
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)")
        ax.set_title(f"({chr(97+i)}) {t.split('→')[0].strip()} Response", loc='left', fontweight='bold', fontsize=10)

        # Zoom sumbu-Y dinamis mengikuti deviasi aktual agar kelengkungan terlihat informatif
        y_min, y_max = yv.min(), yv.max()
        y_pad = max(0.05, (y_max - y_min) * 0.20)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)

        ax.text(0.05, 0.05, f"Sensitivity: {sens:.3f}\nTrend: Monotonic",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#f9fafb', edgecolor='#e5e7eb', alpha=0.9))
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    if len(physics_res) < 6: fig2.add_subplot(gs2[1,2]).set_visible(False)
    fig2.suptitle("Physics-Informed Monotonicity Verification", fontsize=13, fontweight='bold', y=0.98)
    for fmt in ["pdf","png"]: fig2.savefig(f"{out_dir}/fig2_physics.{fmt}", bbox_inches='tight')
    plt.close(fig2)

    # FIG 3: Time Series Curve (March 17-25 Focus Window)
    fig3, ax3 = plt.subplots(figsize=(12, 4.5))
    if time_test is not None:
        ax3.plot(t_plot, y_true_plot, label='Observed (Actual)', color=COLORS['primary'], linewidth=1.8, alpha=0.8)
        ax3.plot(t_plot, y_pred_plot, label='Predicted (PIML-XGBoost)', color=COLORS['secondary'], linewidth=1.4, linestyle='--')
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%b-%d'))
        ax3.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        fig3.autofmt_xdate()
        ax3.set_xlabel("Timeline (March 17 - March 25)")
    else:
        x_idx = np.arange(len(y_true_plot))
        ax3.plot(x_idx, y_true_plot, label='Observed (Actual)', color=COLORS['primary'], linewidth=1.8, alpha=0.8)
        ax3.plot(x_idx, y_pred_plot, label='Predicted (PIML-XGBoost)', color=COLORS['secondary'], linewidth=1.4, linestyle='--')
        ax3.set_xlabel("Sample Sequence Index")

    ax3.set_title(fr"PM$_{{2.5}}$ Time Series Validation Performance (March 17-25) | RMSE = {metrics['RMSE']:.2f}", fontweight='bold', pad=12)
    ax3.set_ylabel(r"PM$_{2.5}$ Concentration ($\mu$g/m$^3$)")
    ax3.set_ylim(0, max(100, max(y_true_plot.max(), y_pred_plot.max()) + 10))
    ax3.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none')
    ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)
    fig3.tight_layout()
    fig3.savefig(f"{out_dir}/fig3_timeseries.png", dpi=600, bbox_inches='tight')
    plt.close(fig3)

    tbl = pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"])
    tbl["Value"] = tbl["Value"].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else str(x))
    with open(f"{out_dir}/table_final.tex", "w") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n\\caption{PIML-XGBoost Performance}\n\\label{tab:piml}\n\\begin{tabular}{lc}\n\\toprule\n")
        for _, row in tbl.iterrows(): f.write(f"{row['Metric']} & {row['Value']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}")


def plot_residual_diagnostics(y_true, y_pred, X_test, feature_cols, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    residuals = y_true - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.4, s=12, color=COLORS['primary'], edgecolors='none')
    ax.axhline(0, color=COLORS['secondary'], linestyle='--', lw=1.2)
    ax.set_xlabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_ylabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_title("(a) Residuals vs. Fitted Values", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[0, 1]
    scipy_stats.probplot(residuals, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor(COLORS['primary'])
    ax.get_lines()[0].set_markeredgecolor('none')
    ax.get_lines()[0].set_alpha(0.4)
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[1].set_color(COLORS['secondary'])
    ax.get_lines()[1].set_linewidth(1.2)
    ax.set_title("(b) Normal Q-Q Plot", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1, 0]
    key_feats = ["Delta_T", "RH", "Precip", "DTR"]
    feat_colors = [COLORS['success'], COLORS['primary'], COLORS['secondary'], COLORS['accent']]
    for i, feat in enumerate(key_feats):
        if feat in feature_cols:
            idx = feature_cols.index(feat)
            ax.scatter(X_test[:, idx], residuals, alpha=0.3, s=8, c=[feat_colors[i]], label=feat, edgecolors='none')
    ax.axhline(0, color=COLORS['muted'], linestyle=':', lw=1.2)
    ax.set_xlabel("Normalized Feature Values")
    ax.set_ylabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_title("(c) Residuals vs. Physics Features", loc='left', fontweight='bold')
    ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1, 1]
    ax.hist(residuals, bins=30, color=COLORS['primary'], alpha=0.6, edgecolor='white', density=True, linewidth=0.5)
    ax.axvline(0, color=COLORS['secondary'], linestyle='--', linewidth=1.2)
    mu, sig = np.mean(residuals), np.std(residuals)
    xn = np.linspace(min(residuals), max(residuals), 100)
    ax.plot(xn, scipy_stats.norm.pdf(xn, mu, sig), color=COLORS['secondary'], lw=1.5, label=fr'Normal ($\mu$={mu:.1f}, $\sigma$={sig:.1f})')
    ax.set_xlabel(r"Residuals ($\mu$g/m$^3$)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(d) Error Distribution Over Grid", loc='left', fontweight='bold')
    ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Comprehensive Residual Diagnostics & Model Validation", fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig7_residual_diagnostics.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


def plot_performance_by_concentration(y_true, y_pred, out_dir, thresholds=None):
    """
    Stratified model performance using PM2.5 ISPU classes.

    The previous version used arbitrary bins [0, 15, 25, 35, 50, 75, 100].
    This version uses the ISPU table:
    Baik, Sedang, Tidak Sehat, Sangat Tidak Sehat, Berbahaya.
    """
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    if thresholds is not None:
        logger.warning("Custom thresholds are ignored. PM2.5 classes now follow the ISPU table.")

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    true_class = classify_pm25_ispu(y_true).astype("object").fillna("Out of range").astype(str)
    pred_class = classify_pm25_ispu(y_pred).astype("object").fillna("Out of range").astype(str)

    results = []
    for class_label, range_label in zip(PM25_ISPU_LABELS, PM25_ISPU_RANGE_LABELS):
        mask = (true_class.to_numpy() == class_label)
        n = int(mask.sum())

        if n == 0:
            results.append({
                "ISPU_Class": class_label,
                "Range_ug_m3": range_label,
                "N": 0,
                "RMSE": np.nan,
                "MAE": np.nan,
                "R2": np.nan,
                "Bias": np.nan,
                "Class_Accuracy_%": np.nan
            })
            continue

        y_t, y_p = y_true[mask], y_pred[mask]
        r2_val = r2_score(y_t, y_p) if n >= 2 else np.nan
        class_acc = np.mean(pred_class.to_numpy()[mask] == class_label) * 100

        results.append({
            "ISPU_Class": class_label,
            "Range_ug_m3": range_label,
            "N": n,
            "RMSE": np.sqrt(mean_squared_error(y_t, y_p)),
            "MAE": mean_absolute_error(y_t, y_p),
            "R2": r2_val,
            "Bias": np.mean(y_p - y_t),
            "Class_Accuracy_%": class_acc
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{out_dir}/performance_by_ispu_class.csv", index=False)

    plot_df = results_df[results_df["N"] > 0].copy()
    if plot_df.empty:
        logger.warning("⚠️ No ISPU class contains enough data for plotting.")
        return results_df

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x_pos = np.arange(len(plot_df))
    width = 0.35
    bar_colors = [PM25_ISPU_COLORS.get(label, COLORS['primary']) for label in plot_df["ISPU_Class"]]
    x_labels = [f"{row.ISPU_Class}\n({row.Range_ug_m3})" for row in plot_df.itertuples()]

    ax = axes[0]
    ax.bar(x_pos - width/2, plot_df['RMSE'], width, label='RMSE', color=COLORS['secondary'], alpha=0.85)
    ax.bar(x_pos + width/2, plot_df['MAE'], width, label='MAE', color=COLORS['primary'], alpha=0.85)
    ax.set_xlabel(r"ISPU PM$_{2.5}$ Class")
    ax.set_ylabel(r"Error Magnitude ($\mu$g/m$^3$)")
    ax.set_title("(a) Error Metrics by ISPU Class", loc='left', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=25, ha='right')
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    ax = axes[1]
    ax2 = ax.twinx()
    r2_values = plot_df['R2'].fillna(0)
    ax.bar(x_pos, r2_values, width=0.42, color=bar_colors, alpha=0.75, label='$R^2$')
    ax2.plot(x_pos, plot_df['Bias'], color=COLORS['purple'], marker='o', linewidth=1.5, ms=5, label='Bias')
    ax.set_ylabel("$R^2$ Score")
    ax2.set_ylabel(r"Prediction Bias ($\mu$g/m$^3$)", color=COLORS['purple'])
    ax2.tick_params(axis='y', labelcolor=COLORS['purple'])
    ax.set_xlabel(r"ISPU PM$_{2.5}$ Class")
    ax.set_title("(b) Fit and Bias by ISPU Class", loc='left', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=25, ha='right')
    ax.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False)

    ax = axes[2]
    finite_bins = PM25_ISPU_BINS.copy()
    if not np.isfinite(finite_bins[-1]):
        upper_cap = max(float(np.nanmax(y_true)), finite_bins[-2] + 25.0)
        finite_bins[-1] = upper_cap + 1e-6

    ax.hist(y_true, bins=finite_bins, color=COLORS['primary'], alpha=0.35, edgecolor='white', linewidth=0.6)
    for threshold in PM25_ISPU_BINS[1:-1]:
        ax.axvline(threshold, color=COLORS['purple'], linestyle=':', linewidth=1.1, alpha=0.8)
        ax.text(threshold, ax.get_ylim()[1] * 0.95, f"{threshold:g}", rotation=90,
                va='top', ha='right', fontsize=8, color=COLORS['purple'])

    class_counts = true_class.value_counts().reindex(PM25_ISPU_LABELS).fillna(0)
    count_x = np.arange(len(class_counts))
    ax_bar = ax.inset_axes([0.50, 0.45, 0.47, 0.50])
    ax_bar.bar(count_x, class_counts.values, color=[PM25_ISPU_COLORS[c] for c in PM25_ISPU_LABELS], alpha=0.85)
    ax_bar.set_xticks(count_x)
    ax_bar.set_xticklabels(PM25_ISPU_LABELS, rotation=65, ha='right', fontsize=7)
    ax_bar.set_ylabel("N", fontsize=8)
    ax_bar.set_title("Class Count", fontsize=8, fontweight='bold')
    ax_bar.spines['top'].set_visible(False); ax_bar.spines['right'].set_visible(False)

    ax.set_xlabel(r"Observed PM$_{2.5}$ ($\mu$g/m$^3$)")
    ax.set_ylabel("Frequency")
    ax.set_title("(c) Observed PM$_{2.5}$ Distribution with ISPU Boundaries", loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Stratified Model Performance by PM$_{2.5}$ ISPU Class", fontsize=13, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig8_performance_by_ispu_class.png", dpi=600, bbox_inches='tight')
    plt.close(fig)

    return results_df


def plot_model_comparison(metrics_piml, metrics_orig, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    metrics_to_plot = ["R2", "RMSE", "MAE", "MAPE", "IOA"]
    x = np.arange(len(metrics_to_plot)); width = 0.35
    values_piml = [metrics_piml[m] for m in metrics_to_plot]
    values_orig = [metrics_orig[m] for m in metrics_to_plot]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bar1 = ax.bar(x - width/2, values_orig, width, label='Original Data-Driven XGB', color=COLORS['secondary'], alpha=0.75)
    bar2 = ax.bar(x + width/2, values_piml, width, label='Physics-Informed XGB (PIML)', color=COLORS['primary'], alpha=0.9)

    for rect in bar1 + bar2:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, fontweight='bold', color=COLORS['purple'])

    ax.set_xlabel("Evaluation Metrics (Standard Benchmark)")
    ax.set_ylabel("Metric Scores")
    ax.set_title("Model Benchmarking Matrix: PIML Framework vs. Standard XGBoost", fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none')
    ax.set_ylim(0, max(max(values_orig), max(values_piml)) * 1.15)
    ax.text(0.5, -0.16, "Direction Checklist: ↓ Lower is better for RMSE/MAE/MAPE | ↑ Higher is better for R²/IOA", transform=ax.transAxes, fontsize=8.5, ha='center', style='italic', bbox=dict(boxstyle='round', facecolor=COLORS['accent'], edgecolor='none', alpha=0.22))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig6_model_comparison.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════
# HIGHER ACCURACY REALISM CHECK (WITH DYNAMIC INTERACTION CALCULATORS)
# ═══════════════════════════════════════════════════════
def plot_constraint_effect(model_constrained, model_unconstrained, scaler, feature_cols, out_dir, test_features=None):
    if test_features is None: test_features = ["Delta_T", "RH", "Precip", "DTR", "glcm_contrast"]
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()

    base = {
        "Tave":28, "Tmax":33, "Tmin":24, "RH":70, "Delta_T":0, "Precip":0, "glcm_contrast":1.5,
        "inv_strength":0, "DTR":9,
        "vent_idx":9, "T_deficit":0, "log_precip":0,
        "log_glcm":np.log1p(1.5)
    }
    for lag in [1,2,3,6]:
        base[f"pm25_lag_{lag}h"]=15; base[f"rh_lag_{lag}h"]=70; base[f"precip_lag_{lag}h"]=0
    for w in [3,6,12]:
        base[f"pm25_roll_mean_{w}h"]=15; base[f"pm25_roll_std_{w}h"]=5
        base[f"rh_roll_mean_{w}h"]=70; base[f"vent_roll_mean_{w}h"]=9
    update_rules = {
        "Delta_T": lambda r: {"inv_strength": max(r,0), "vent_idx": base["DTR"]/(max(r,0)+1)},
        "RH": lambda r: {},
        "DTR": lambda r: {"vent_idx": r/(base["inv_strength"]+1)},
        "Precip": lambda r: {"log_precip": np.log1p(r)},
        "glcm_contrast": lambda r: {"log_glcm": np.log1p(r)}
    }

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5)); axes = axes.flatten()

    feature_ranges = {
        "Delta_T": (-3.0, 10.0), "RH": (30.0, 98.0), "Precip": (0.0, 60.0), "DTR": (1.0, 25.0), "glcm_contrast": (0.1, 6.0)
    }

    for idx, feat in enumerate(test_features):
        if idx >= len(axes) or feat not in feature_cols: continue
        ax = axes[idx]

        feat_min, feat_max = feature_ranges.get(feat, (-2, 2))
        x_vals = np.linspace(feat_min, feat_max, 40)
        pred_c, pred_u = [], []

        for x in x_vals:
            current_profile = base.copy()
            current_profile[feat] = x
            if feat in update_rules:
                current_profile.update(update_rules[feat](x))

            X_input = np.array([[current_profile.get(f, 0.0) for f in feature_cols]])
            X_scaled = scaler.transform(X_input)
            pred_c.append(model_constrained.predict(X_scaled)[0])
            pred_u.append(model_unconstrained.predict(X_scaled)[0])

        ax.plot(x_vals, pred_u, color=COLORS['secondary'], lw=1.5, label='Standard XGB', linestyle='--')
        ax.plot(x_vals, pred_c, color=COLORS['primary'], lw=2.2, label='PIML-XGBoost')
        ax.set_xlabel(feat)
        ax.set_ylabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)")
        ax.set_title(f"({chr(97+idx)}) Constraint Effect: {feat}", loc='left', fontweight='bold')

        all_preds = pred_c + pred_u
        y_min, y_max = min(all_preds), max(all_preds)
        y_pad = max(2.0, (y_max - y_min) * 0.15)
        ax.set_ylim(max(0, y_min - y_pad), y_max + y_pad)

        ax.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    for idx in range(len(test_features), len(axes)): axes[idx].set_visible(False)
    fig.suptitle("Physical Realism Check: Constrained (PIML) vs Unconstrained Model Output", fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig5_constraint_effect.png", dpi=600, bbox_inches='tight')
    plt.close(fig)


def plot_taylor_diagram(y_true, y_pred_dict, out_dir, target_name="PM$_{2.5}$"):
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    try:
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': 'polar'})
        std_ref = np.std(y_true, ddof=1)
        ax.plot(0, std_ref, marker='*', color=COLORS['accent'], markersize=12, label='Ground Truth Obs.', zorder=10)

        for r in [0.7, 0.8, 0.9, 0.95, 0.99]:
            theta = np.arccos(r)
            ax.plot([theta, theta], [0, std_ref * 1.5], COLORS['muted'], linestyle=':', linewidth=0.8, alpha=0.45)
            ax.text(theta, std_ref * 1.53, f'{r:.2f}', ha='center', fontsize=8, color=COLORS['muted'])

        for s in [0.5, 1.0, 1.5]:
            circle = plt.Circle((0, 0), std_ref * s, fill=False, color=COLORS['primary'], linestyle='--', linewidth=0.6, alpha=0.28)
            ax.add_patch(circle)
            ax.text(np.pi/4, std_ref * s * 1.02, fr'{s:.1f}$\sigma$', fontsize=8, color=COLORS['primary'])

        model_colors = [COLORS['primary'], COLORS['secondary']]
        for (name, y_pred), color in zip(y_pred_dict.items(), model_colors):
            std_model = np.std(y_pred, ddof=1)
            corr, _ = scipy_stats.pearsonr(y_true, y_pred)
            theta = np.arccos(np.clip(corr, -1, 1))
            ax.plot(theta, std_model, 'o', color=color, markersize=8, label=name, markeredgecolor='white', markeredgewidth=0.8)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            ax.text(theta + 0.04, std_model + 0.4, f'RMSE={rmse:.1f}', fontsize=8, color=color, fontweight='bold')

        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(135)
        ax.set_rmax(std_ref * 1.6)
        ax.set_title(f"Polar Taylor Diagram Statistics Profile: {target_name}", fontsize=11, fontweight='bold', pad=15)
        ax.legend(loc='lower left', bbox_to_anchor=(0.0, -0.05), fontsize=8, frameon=True, facecolor='white', edgecolor='none')
        ax.grid(True, color=COLORS['primary'], alpha=0.14)

        plt.tight_layout()
        plt.savefig(f"{out_dir}/fig10_taylor_diagram.png", dpi=600, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        logger.warning(f"⚠️  Taylor diagram plotting exception caught: {e}")


# ═══════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    config = PIMLConfig()
    out_dir = config.create_output_dir()

    print("="*70 + "\n🚀 RUNNING PIML-XGBOOST PIPELINE v2.6 (ISPU + SELECTED FEATURES REMOVED)\n" + "="*70)

    # Load & preprocess
    df_raw = load_data(config.filepath)
    df = advanced_clean_data(
        df_raw,
        config.base_features,
        config.target_col,
        max_target_value=config.pm25_max_valid
    )
    df = advanced_physics_features(df)
    FEATURE_COLS, removed_predictors = build_active_feature_cols(
        df=df,
        target_col=config.target_col,
        excluded_cols=config.excluded_predictor_cols,
        out_dir=out_dir
    )
    logger.info(f"🔬 Total active feature dimension matrix: {len(FEATURE_COLS)}")

    # Save constraint audit after final FEATURE_COLS is built.
    # This guarantees constraint_audit.csv follows the latest feature-engineering changes.
    constraint_audit_df = save_constraint_audit_csv(
        feature_cols=FEATURE_COLS,
        out_dir=out_dir,
        filename="constraint_audit.csv"
    )

    # Multicollinearity audit after final FEATURE_COLS is built.
    # log_precip and log_glcm are kept and audited together with all active predictors.
    correlation_matrix_df, vif_report_df, high_correlation_pairs_df = save_multicollinearity_audit(
        df=df,
        feature_cols=FEATURE_COLS,
        out_dir=out_dir,
        corr_method="pearson",
        high_corr_threshold=0.80
    )

    # Time-series split
    if config.time_series_split and 'Time' in df.columns:
        df_sorted = df.sort_values('Time').reset_index(drop=True)
        n = len(df_sorted)
        test_start = int(n * (1 - config.test_size))
        val_start = int(n * (1 - config.test_size - config.val_size))
        df_train, df_val, df_test = df_sorted.iloc[:val_start].copy(), df_sorted.iloc[val_start:test_start].copy(), df_sorted.iloc[test_start:].copy()
    else:
        df_train_val, df_test = train_test_split(df, test_size=config.test_size, random_state=config.random_state)
        val_frac = config.val_size / (1 - config.test_size)
        df_train, df_val = train_test_split(df_train_val, test_size=val_frac, random_state=config.random_state)

    # Prepare data arrays
    X_tr, y_train = df_train[FEATURE_COLS].values, df_train[config.target_col].values
    X_va, y_val = df_val[FEATURE_COLS].values, df_val[config.target_col].values
    X_te, y_test = df_test[FEATURE_COLS].values, df_test[config.target_col].values
    time_test = df_test['Time'].values if 'Time' in df_test.columns else None

    scaler = StandardScaler()
    X_tr_s, X_va_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    # Calculate Continuous Sample Weights
    df_train_temp = pd.DataFrame(X_tr, columns=FEATURE_COLS)
    df_train_temp[config.target_col] = y_train
    weights = advanced_sample_weights(df_train_temp)

    # Train PIML v2.6 Model
    model = train_improved_xgb_piml(X_tr_s, y_train, X_va_s, y_val, weights, FEATURE_COLS)

    # Predict & Correct
    y_pred = physics_correction(model.predict(X_te_s))
    metrics = comprehensive_evaluate(y_test, y_pred, label="PIML-XGBoost v2.6")
    ispu_eval = evaluate_ispu_classification(y_test, y_pred, out_dir=out_dir, time_test=time_test, model_label="PIML-XGBoost_v2.6")

    # Save feature importance CSV with Gain and percentage contribution
    feature_importance_df = save_feature_importance_csv(
        model=model,
        feature_cols=FEATURE_COLS,
        out_dir=out_dir,
        filename="feature_importance.csv",
        importance_type="gain"
    )

    # Physics validation extraction
    physics_res = verify_physics_statistical(model, scaler, FEATURE_COLS, n_points=config.n_verification_points)
    physics_res_plot = {k: (v["x_vals"], v["predictions"], v["sensitivity"]) for k, v in physics_res.items()}

    # Execute plotting suite
    logger.info("\n🎨 Exporting publication-grade graphics outputs...")
    plot_improved_publication(model, y_pred, y_test, time_test, physics_res_plot, metrics, FEATURE_COLS, out_dir=out_dir)
    plot_residual_diagnostics(y_test, y_pred, X_te, FEATURE_COLS, out_dir)
    plot_performance_by_concentration(y_test, y_pred, out_dir)

    # Baseline validation against standard XGBoost
    model_orig = train_original_xgb(X_tr_s, y_train, X_va_s, y_val, weights, FEATURE_COLS)
    y_pred_orig = physics_correction(model_orig.predict(X_te_s))
    ispu_eval_orig = evaluate_ispu_classification(y_test, y_pred_orig, out_dir=out_dir, time_test=time_test, model_label="Original_XGB")

    metrics_piml, metrics_orig = comprehensive_evaluate(y_test, y_pred, "PIML-XGBoost v2.6"), comprehensive_evaluate(y_test, y_pred_orig, "Original XGB")
    plot_model_comparison(metrics_piml, metrics_orig, out_dir)
    plot_constraint_effect(model, model_orig, scaler, FEATURE_COLS, out_dir)
    plot_taylor_diagram(y_test, {"PIML-XGBoost v2.6": y_pred, "Original XGB": y_pred_orig}, out_dir)

    # Save artifact
    with open(f"{out_dir}/xgb_piml_final.pkl", "wb") as f:
        pickle.dump({
            "model": model,
            "scaler": scaler,
            "feature_cols": FEATURE_COLS,
            "metrics": metrics,
            "ispu_bins": PM25_ISPU_BINS,
            "ispu_labels": PM25_ISPU_LABELS,
            "ispu_colors": PM25_ISPU_COLORS,
            "ispu_evaluation": ispu_eval,
            "ispu_evaluation_original_xgb": ispu_eval_orig,
            "feature_importance": feature_importance_df,
            "constraint_audit": constraint_audit_df,
            "correlation_matrix": correlation_matrix_df,
            "vif_report": vif_report_df,
            "high_correlation_pairs": high_correlation_pairs_df,
            "excluded_predictor_cols": config.excluded_predictor_cols,
            "removed_predictors": removed_predictors,
            "config": config.__dict__
        }, f)

    logger.info("\n" + "="*70 + f"\n✅ PIPELINE v2.6 SELECTED-FEATURE VERSION COMPLETE! Targets saved to: {out_dir}/\n" + "="*70)
