import os
import json
import joblib
import numpy as np
import pandas as pd
import optuna
from xgboost import XGBRegressor

from darts import TimeSeries
from darts.models import SKLearnModel
from darts.metrics import mae

import config as cfg

# ==============================================================================
# --- 1. Helper Functions ---
# ==============================================================================

def enforce_float32(ts_list):
    """Ensures Darts TimeSeries are float32 (Good for consistency)."""
    new_list = []
    if ts_list is None: return None
    for ts in ts_list:
        if ts is None:
            new_list.append(None)
            continue
        ts_values = ts.values(copy=False).astype(np.float32)
        ts_new = TimeSeries.from_times_and_values(
            times=ts.time_index, values=ts_values, columns=ts.columns
        )
        if ts.static_covariates is not None:
            static_cov_pd = ts.static_covariates
            if not isinstance(static_cov_pd, pd.DataFrame):
                 static_cov_pd = static_cov_pd.pd_dataframe()
            static_cov_pd = static_cov_pd.astype(np.float32)
            ts_new = ts_new.with_static_covariates(static_cov_pd)
        new_list.append(ts_new)
    return new_list

def save_artifacts(output_dir, fold, target_scaler, feat_scaler, static_transformer, feature_lists):
    """Saves scalers and feature definitions."""
    artifact_path = os.path.join(output_dir, "forecasting_artifacts")
    os.makedirs(artifact_path, exist_ok=True)
    prefix = f"{fold}"

    joblib.dump(target_scaler, os.path.join(artifact_path, f"{prefix}_target_scaler.pkl"))
    joblib.dump(feat_scaler, os.path.join(artifact_path, f"{prefix}_feature_scaler.pkl"))
    joblib.dump(static_transformer, os.path.join(artifact_path, f"{prefix}_static_transformer.pkl"))
    
    with open(os.path.join(artifact_path, f"{prefix}_feature_lists.json"), "w") as f:
        json.dump(feature_lists, f, indent=4)
    print(f"  Artifacts saved to {artifact_path}")

# ==============================================================================
# --- 2. XGBoost Optimization ---
# ==============================================================================

def objective_xgboost(trial, train_target, train_cov, val_target, val_cov, lookback_period):
    """
    Optuna objective for XGBoost via Darts SKLearnModel.
    """
    
    # 1. Suggest Hyperparameters
    xgb_params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'random_state': cfg.RANDOM_STATE,
        'device': cfg.ACCELERATOR, # Uses GPU if available
        'n_jobs': -1 if cfg.ACCELERATOR == 'cpu' else 1
    }

    # 2. Instantiate Darts Wrapper
    # IMPORTANT: We map 'lookback_period' to 'lags' and 'lags_past_covariates'
    model = SKLearnModel(
        model=XGBRegressor(**xgb_params),
        lags=lookback_period,
        lags_past_covariates=lookback_period,
        output_chunk_length=cfg.FORECAST_HORIZON
    )

    try:
        # 3. Train
        # Note: XGBoost doesn't support early stopping inside Darts easily without custom callbacks,
        # so we fit on train and eval on val directly.
        model.fit(
            series=train_target,
            past_covariates=train_cov
        )
        
        # 4. Evaluate
        preds = model.predict(
            n=cfg.FORECAST_HORIZON,
            series=train_target,
            past_covariates=train_cov
        )
        
        # Calculate MAE on validation set
        error = mae(val_target, preds)
        return error

    except Exception as e:
        print(f"  [Trial {trial.number} Failed] {e}")
        return float('inf')
