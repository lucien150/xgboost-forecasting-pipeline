import os
import optuna
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from darts import TimeSeries
from darts.models import SKLearnModel
from xgboost import XGBRegressor
from darts.dataprocessing.transformers import Scaler, StaticCovariatesTransformer

import config as cfg
import data_processing as dp
import modeling as mdl

def main():
    print(f"Starting XGBoost Pipeline. Target: {cfg.TARGET_COL}")
    
    # 1. Load Data
    master_df_path = os.path.join(cfg.OUTPUT_DIR_BASE, "master_features.csv")
    os.makedirs(cfg.OUTPUT_DIR_BASE, exist_ok=True)
    
    df = dp.run_feature_creation_pipeline(master_df_path)
    if df.empty: return

    # 2. Filter & Split
    unique_campaigns = df[cfg.CAMPAIGN_ID_COL].unique()
    train_cams, test_cams = train_test_split(unique_campaigns, test_size=0.2, random_state=cfg.RANDOM_STATE)
    
    train_df = df[df[cfg.CAMPAIGN_ID_COL].isin(train_cams)]
    print(f"Train Campaigns: {len(train_cams)} | Test Campaigns: {len(test_cams)}")

    # 3. Create TimeSeries
    print("Converting to Darts TimeSeries...")
    past_covariates_cols = [c for c in df.columns if "roll_mean" in c] 
    static_cols = [c for c in df.columns if "creative_" in c] 

    def create_ts_list(dataframe, value_cols, static_cols=None):
        return TimeSeries.from_group_dataframe(
            dataframe,
            group_cols=cfg.AD_ID_COL,
            time_col=cfg.DATE_COL,
            value_cols=value_cols,
            static_cols=static_cols,
            freq="D",
            fill_missing_dates=True,
            fillna_value=0
        )

    train_target_raw = create_ts_list(train_df, [cfg.TARGET_COL], static_cols)
    train_cov_raw = create_ts_list(train_df, past_covariates_cols)
    
    # 4. Preprocessing
    print("Encoding Static Covariates...")
    static_transformer = StaticCovariatesTransformer(transformer_cat=OneHotEncoder(handle_unknown="ignore"))
    train_target_encoded = static_transformer.fit_transform(train_target_raw)
    
    # 5. Run Experiment
    for lookback in cfg.LOOKBACK_WINDOWS:
        print(f"\n" + "-"*60)
        print(f"Processing XGBoost Lookback Window: {lookback} Days")
        print("-"*60)
        
        # A. Filter
        # XGBoost needs history == lags
        min_len = lookback + cfg.FORECAST_HORIZON
        valid_indices = [i for i, ts in enumerate(train_target_encoded) if len(ts) >= min_len]
        
        if not valid_indices:
            print("No series long enough.")
            continue

        train_target_filtered = [train_target_encoded[i] for i in valid_indices]
        train_cov_filtered = [train_cov_raw[i] for i in valid_indices]

        # B. Split for Optuna
        split_idx = int(len(train_target_filtered) * 0.8)
        opt_train_target = train_target_filtered[:split_idx]
        opt_val_target = train_target_filtered[split_idx:]
        opt_train_cov = train_cov_filtered[:split_idx]
        opt_val_cov = train_cov_filtered[split_idx:]

        # C. Scale
        scaler_target = Scaler()
        scaler_cov = Scaler()
        
        train_target_scaled = scaler_target.fit_transform(opt_train_target)
        val_target_scaled = scaler_target.transform(opt_val_target)
        train_cov_scaled = scaler_cov.fit_transform(opt_train_cov)
        val_cov_scaled = scaler_cov.transform(opt_val_cov)

        # D. Optuna
        print("Starting Hyperparameter Tuning...")
        study = optuna.create_study(direction="minimize")
        study.optimize(
            lambda trial: mdl.objective_xgboost(
                trial, 
                train_target_scaled, 
                train_cov_scaled, 
                val_target_scaled, 
                val_cov_scaled, 
                lookback
            ),
            n_trials=cfg.N_TRIALS_OPTUNA
        )
        
        print(f"Best Params: {study.best_params}")
        
        # E. Retrain Final Model
        print("Retraining final XGBoost model...")
        
        full_train_target = train_target_scaled + val_target_scaled
        full_train_cov = train_cov_scaled + val_cov_scaled
        
        # Add device params to best_params
        final_params = study.best_params.copy()
        final_params['device'] = cfg.ACCELERATOR
        final_params['n_jobs'] = -1 if cfg.ACCELERATOR == 'cpu' else 1
        
        final_model = SKLearnModel(
            model=XGBRegressor(**final_params),
            lags=lookback,
            lags_past_covariates=lookback,
            output_chunk_length=cfg.FORECAST_HORIZON
        )

        final_model.fit(
            series=mdl.enforce_float32(full_train_target),
            past_covariates=mdl.enforce_float32(full_train_cov)
        )

        # Save
        feature_lists = {
            "past_features": past_covariates_cols,
            "static_features_raw": static_cols,
            "best_params": study.best_params
        }

        lookback_dir = os.path.join(cfg.OUTPUT_DIR_BASE, f"lookback_{lookback}")
        os.makedirs(os.path.join(lookback_dir, "checkpoints"), exist_ok=True)
        
        # Darts SKLearnModel saves via pickle/joblib internally
        final_model.save(os.path.join(lookback_dir, "checkpoints", "xgboost_model_prod.pkl"))
        
        mdl.save_artifacts(
            lookback_dir, "prod",
            scaler_target, scaler_cov, static_transformer, feature_lists
        )
        print(f"Model saved to: {lookback_dir}")

if __name__ == "__main__":
    main()
