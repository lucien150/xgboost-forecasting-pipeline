import os
import joblib
import json
import pandas as pd
from tqdm import tqdm
from darts.models import SKLearnModel
from darts import TimeSeries

import config as cfg
import data_processing as dp

def load_artifacts(lookback_window, fold="prod"):
    artifact_dir = os.path.join(cfg.OUTPUT_DIR_BASE, f"lookback_{lookback_window}", "forecasting_artifacts")
    checkpoint_dir = os.path.join(cfg.OUTPUT_DIR_BASE, f"lookback_{lookback_window}", "checkpoints")
    
    with open(os.path.join(artifact_dir, f"{fold}_feature_lists.json"), "r") as f:
        features = json.load(f)
        
    target_scaler = joblib.load(os.path.join(artifact_dir, f"{fold}_target_scaler.pkl"))
    feat_scaler = joblib.load(os.path.join(artifact_dir, f"{fold}_feature_scaler.pkl"))
    static_transformer = joblib.load(os.path.join(artifact_dir, f"{fold}_static_transformer.pkl"))

    # Load XGBoost Model (Note the .pkl extension)
    model_path = os.path.join(checkpoint_dir, f"xgboost_model_{fold}.pkl")
    model = SKLearnModel.load(model_path)
    
    return model, target_scaler, feat_scaler, static_transformer, features

def run_inference(lookback_window=15):
    print(f"\n--- Starting XGBoost Inference (Lookback: {lookback_window}) ---")
    
    df = dp.run_feature_creation_pipeline(os.path.join(cfg.OUTPUT_DIR_BASE, "master_features.csv"))
    
    try:
        model, scaler_y, scaler_x, static_trans, feats = load_artifacts(lookback_window)
    except FileNotFoundError as e:
        print(f"Artifacts not found: {e}. Train the model first!")
        return

    min_len = lookback_window
    valid_ads = df.groupby(cfg.AD_ID_COL).filter(lambda x: len(x) >= min_len)
    
    if valid_ads.empty:
        print("No ads have enough history for inference.")
        return

    ts_raw = TimeSeries.from_group_dataframe(
        valid_ads,
        group_cols=cfg.AD_ID_COL,
        time_col=cfg.DATE_COL,
        value_cols=[cfg.TARGET_COL] + feats['past_features'],
        static_cols=feats['static_features_raw'],
        freq='D', fill_missing_dates=True, fillna_value=0
    )
    
    ts_encoded = static_trans.transform(ts_raw)
    
    forecasts = []
    print(f"Generating forecasts for {len(ts_encoded)} ads...")
    
    for ts in tqdm(ts_encoded):
        try:
            ts_scaled = scaler_y.transform(ts[cfg.TARGET_COL])
            past_cov_scaled = scaler_x.transform(ts[feats['past_features']])
            
            pred_scaled = model.predict(
                n=cfg.FORECAST_HORIZON,
                series=ts_scaled,
                past_covariates=past_cov_scaled,
                verbose=False
            )
            
            pred = scaler_y.inverse_transform(pred_scaled)
            df_pred = pred.pd_dataframe()
            df_pred[cfg.AD_ID_COL] = ts.static_covariates.index[0]
            forecasts.append(df_pred)
            
        except Exception:
            continue

    if forecasts:
        final_df = pd.concat(forecasts)
        output_path = os.path.join(cfg.OUTPUT_DIR_BASE, f"xgboost_forecasts_lb{lookback_window}.csv")
        final_df.to_csv(output_path)
        print(f"Saved forecasts to {output_path}")

if __name__ == "__main__":
    run_inference()
