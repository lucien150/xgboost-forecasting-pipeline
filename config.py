import os
import torch

# ==============================================================================
# --- 1. PATHS ---
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERFORMANCE_CSV_PATH = os.path.join(BASE_DIR, "database_full.csv")
CREATIVE_JSON_DIR = os.path.join(BASE_DIR, "extraction_results")

OUTPUT_DIR_BASE = os.path.join(BASE_DIR, "forecasting_results_xgboost")
MASTER_FEATURE_PATH = os.path.join(OUTPUT_DIR_BASE, "master_features.csv")

# ==============================================================================
# --- 2. DATA SCHEMA ---
# ==============================================================================
TARGET_COL = "leads"
SPEND_COL = "amount_spent"
DATE_COL = "date"
AD_ID_COL = "ad_platform_id"
ORIGINAL_AD_ID_COL = "ad_id"
CAMPAIGN_ID_COL = "campaign_id"
LEADS_FILTER_COL = "extra_veld3_Leads"

# ==============================================================================
# --- 3. MODEL HYPERPARAMETERS ---
# ==============================================================================
LOOKBACK_WINDOWS = [15]
FORECAST_HORIZON = 14
N_TRIALS_OPTUNA = 15
RANDOM_STATE = 42

# XGBoost Search Space
# Note: Darts SKLearnModel needs 'lags' to know how far back to look
xgboost_params = {
    "n_estimators_range": (100, 1000),
    "max_depth_range": (3, 10),
    "learning_rate_range": (0.01, 0.3),
    "subsample_range": (0.5, 1.0),
    "colsample_bytree_range": (0.5, 1.0),
    "min_child_weight_range": (1, 10),
}

# ==============================================================================
# --- 4. HARDWARE ACCELERATION ---
# ==============================================================================
# XGBoost uses 'cuda' for GPU, not 'gpu' in newer versions
ACCELERATOR = "cuda" if torch.cuda.is_available() else "cpu"

print(f"--- CONFIG LOADED ---")
print(f"Target: {TARGET_COL} | Device: {ACCELERATOR.upper()}")
