import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, f1_score, mean_squared_error, precision_score, recall_score
from darts.metrics import mae

def get_all_performance_measures(y_true, y_pred, y_train_list, model_name, fold):
    """Calculates comprehensive forecasting metrics."""
    # Find common indices
    common_index = y_true.index.intersection(y_pred.index)
    if len(common_index) == 0:
        return {"Model": model_name, "Fold": fold, "MAE": np.nan}

    y_true, y_pred = y_true.loc[common_index], y_pred.loc[common_index]
    
    # Calculate Metrics
    mae_val = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    me = np.mean(y_true - y_pred)

    # Classification proxies (Lead > 0)
    y_true_binary = (y_true > 0).astype(int)
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    return {
        "Model": model_name,
        "Fold": fold,
        "MAE": mae_val,
        "RMSE": rmse,
        "Bias (ME)": me,
        "F1-Score": f1_score(y_true_binary, y_pred_binary, zero_division=0),
        "Precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
        "Recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
    }
