import os
import json
import glob
import re
import pandas as pd
import numpy as np
from tqdm import tqdm
import config as cfg

# ==============================================================================
# --- 1. Helper Functions ---
# ==============================================================================

def _process_single_json(file_path):
    """Processes one JSON file, extracts the original ad_id, and flattens it."""
    try:
        # Use cfg.ORIGINAL_AD_ID_COL to store the ID from the filename
        ad_id = os.path.basename(file_path).split(".", 1)[0]
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df_flat = pd.json_normalize(data, sep="_")
        df_flat[cfg.ORIGINAL_AD_ID_COL] = ad_id
        return df_flat
    except Exception as e:
        print(f"Warning: Failed to process {file_path}. Error: {e}")
        return None

def _process_list_feature(df, col_name, inner_key, prefix):
    """Helper function to one-hot encode features from a list of dictionaries/strings."""
    if col_name not in df.columns:
        return df
    
    # Create count and binary presence features
    df[f"num_{prefix}"] = df[col_name].apply(lambda x: len(x) if isinstance(x, list) else 0)
    df[f"has_any_{prefix}"] = (df[f"num_{prefix}"] > 0).astype(int)
    
    # Explode the list to handle one-hot encoding
    df_exploded = df[[col_name]].dropna().explode(col_name)
    if not df_exploded.empty:
        if inner_key:
            df_exploded["value"] = df_exploded[col_name].apply(
                lambda x: x.get(inner_key) if isinstance(x, dict) else None
            )
        else:
            df_exploded["value"] = df_exploded[col_name]
            
        df_exploded["value"] = df_exploded["value"].astype(str)
        
        # Create dummies and aggregate back to the original index
        dummies = pd.get_dummies(df_exploded["value"], prefix=prefix, dummy_na=False)
        dummies_grouped = dummies.groupby(df_exploded.index).sum().clip(0, 1)
        dummies_grouped = dummies_grouped.astype(int)
        
        # Join back to original dataframe
        df = df.join(dummies_grouped)
        
    return df

# ==============================================================================
# --- 2. Creative Feature Engineering ---
# ==============================================================================

def create_creative_features(json_dir):
    """
    Loads all JSONs and engineers creative features, focusing on counts,
    presence, abstract text features, and removing problematic ones.
    """
    print("--- Starting Creative Feature Engineering (JSONs) ---")
    json_files = glob.glob(os.path.join(json_dir, "*.json"))
    if not json_files:
        return pd.DataFrame()

    df_list = [_process_single_json(f) for f in tqdm(json_files, desc="Processing JSONs")]
    # Filter out None values in case of read errors
    df_list = [d for d in df_list if d is not None]
    
    if not df_list:
        return pd.DataFrame()

    df = pd.concat(df_list, ignore_index=True)
    if df.empty:
        return pd.DataFrame()

    # --- Feature Engineering ---

    # Process list features (Counts and Presence)
    df = _process_list_feature(df, "creative_format_buttons", "style", "button_style")
    df = _process_list_feature(df, "composition_and_style_main_colors", None, "main_color")
    df = _process_list_feature(df, "content_and_offer_education_level_mentioned", "level", "edu_level")
    df = _process_list_feature(df, "content_and_offer_advantages_extraction", "category", "advantage_cat")
    df = _process_list_feature(df, "content_and_offer_hard_requirements_extraction", "type", "hard_req_type")
    df = _process_list_feature(df, "content_and_offer_soft_skills_extraction", "type", "soft_skill_type")
    df = _process_list_feature(df, "content_and_offer_cta_extraction", "type", "cta_type")

    # --- Specific Handling for Questions ---
    question_col = "content_and_offer_questions_extraction"
    if question_col in df.columns:
        df["num_question"] = df[question_col].apply(lambda x: len(x) if isinstance(x, list) else 0)
        
        if "content_and_offer_question_present" not in df.columns:
            df["has_any_question"] = (df["num_question"] > 0).astype(int)
        else:
            if df["content_and_offer_question_present"].dtype == "bool":
                df["content_and_offer_question_present"] = df["content_and_offer_question_present"].astype(int)

        def avg_len(q_list):
            if not isinstance(q_list, list) or not q_list: return 0
            str_q_list = [str(q) for q in q_list if q is not None]
            if not str_q_list: return 0
            total_len = sum(len(q) for q in str_q_list)
            return total_len / len(str_q_list)

        df["avg_question_length"] = df[question_col].apply(avg_len)

        # Dutch NLP Keywords in Questions
        for kw in ["jij", "waarom", "hoe", "klaar"]:
            df[f"question_has_{kw}"] = df[question_col].apply(
                lambda x: 1 if isinstance(x, list) and any(kw in str(q).lower() for q in x if q is not None) else 0
            )

    # Convert boolean to int
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)

    # Set Index
    if cfg.ORIGINAL_AD_ID_COL in df.columns:
        if df[cfg.ORIGINAL_AD_ID_COL].duplicated().any():
            # Keep first instance of duplicate IDs
            df = df.drop_duplicates(subset=[cfg.ORIGINAL_AD_ID_COL], keep="first")
        df = df.set_index(cfg.ORIGINAL_AD_ID_COL)

    # --- Cleanup: Drop Processed/Messy Columns ---
    
    # 1. Original processed lists
    list_cols_processed = [
        "creative_format_buttons", "composition_and_style_main_colors",
        "content_and_offer_education_level_mentioned", "content_and_offer_advantages_extraction",
        "content_and_offer_hard_requirements_extraction", "content_and_offer_soft_skills_extraction",
        "content_and_offer_cta_extraction", question_col
    ]
    
    # 2. Remaining columns with lists/dicts
    cols_with_lists_or_dicts = []
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                sample_has_list_dict = df[col].dropna().apply(lambda x: isinstance(x, (list, dict))).any()
            except Exception:
                sample_has_list_dict = False
            if sample_has_list_dict:
                cols_with_lists_or_dicts.append(col)

    # 3. Specific One-Hot prefixes to drop (noise reduction)
    one_hot_prefixes_to_drop = [
        "button_style_", "main_color_", "edu_level_", "advantage_cat_",
        "hard_req_type_", "soft_skill_type_", "cta_type_",
        "account_name_", "brand_and_emotion_agency_brand_name_",
        "brand_and_emotion_employer_brand_name_",
        "content_and_offer_location_extraction_"
    ]
    one_hot_cols_to_drop = []
    for col in df.columns:
        if any(col.startswith(prefix) for prefix in one_hot_prefixes_to_drop):
            if not col.startswith(("num_", "has_any_")):
                one_hot_cols_to_drop.append(col)

    cols_to_drop = list(set(list_cols_processed + cols_with_lists_or_dicts + one_hot_cols_to_drop))
    cols_to_drop_existing = [c for c in cols_to_drop if c in df.columns and c != df.index.name]
    
    if cols_to_drop_existing:
        df = df.drop(columns=cols_to_drop_existing, errors="ignore")

    return df

# ==============================================================================
# --- 3. Performance Feature Engineering ---
# ==============================================================================

def create_performance_features(csv_path):
    """Loads and engineers a rich set of features from the performance CSV."""
    print("--- Starting Performance Feature Engineering (CSV) ---")
    try:
        df = pd.read_csv(csv_path, parse_dates=["Date"], decimal=",", low_memory=False)
    except Exception as e:
        print(f"Fatal Error: Could not load performance CSV. {e}")
        return pd.DataFrame()

    # Standardization
    df.columns = df.columns.str.lower().str.replace(" ", "_", regex=False).str.replace(r"[()]", "", regex=True)
    
    # Cast metrics to numeric
    metrics_to_process = ["clicks_all", "amount_spent", "leads", "reach", "post_engagement", "frequency", "cpc_all", "ctr_all"]
    for col in metrics_to_process:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Calculate CPL
    if "amount_spent" in df.columns and "leads" in df.columns:
        df["cpl"] = df["amount_spent"] / df["leads"]
        df["cpl"] = df["cpl"].replace([np.inf, -np.inf], 0).fillna(0)

    # Generate Unique ID
    if "platform" not in df.columns:
        print("ERROR: 'platform' column not found.")
        return pd.DataFrame()
        
    df["platform"] = df["platform"].fillna("Unknown").astype(str)
    # Create the composite ID used for training
    df[cfg.AD_ID_COL] = df[cfg.ORIGINAL_AD_ID_COL].astype(str) + "_" + df["platform"]

    # Aggregation (Group by ID + Date)
    agg_dict = {col: "sum" for col in ["clicks_all", "amount_spent", "leads", "reach", "post_engagement"] if col in df.columns}
    agg_dict.update({col: "mean" for col in ["frequency", "cpc_all", "ctr_all", "cpl"] if col in df.columns})
    
    id_and_text_cols = ["campaign_id", "campaign_name", "ad_set_name", "ad_name", "account_name", "platform", "extra_veld3", cfg.ORIGINAL_AD_ID_COL]
    for col in id_and_text_cols:
        if col in df.columns: agg_dict[col] = "first"
    
    if cfg.DATE_COL in df.columns:
        agg_dict[cfg.DATE_COL] = "first"

    df = df.groupby([cfg.AD_ID_COL, cfg.DATE_COL], as_index=False).agg(agg_dict)

    # Rolling Windows
    df = df.sort_values(by=[cfg.AD_ID_COL, cfg.DATE_COL])
    for col in ["clicks_all", "amount_spent", "leads", "reach"]:
        if col in df.columns:
            for window in [7, 14]:
                shifted = df.groupby(cfg.AD_ID_COL)[col].shift(1)
                df[f"{col}_roll_mean_{window}"] = shifted.rolling(window, min_periods=1).mean()
                df[f"{col}_roll_std_{window}"] = shifted.rolling(window, min_periods=1).std()

    # Date Features
    if not pd.api.types.is_datetime64_any_dtype(df[cfg.DATE_COL]):
        df[cfg.DATE_COL] = pd.to_datetime(df[cfg.DATE_COL])
    
    df["day_of_week"] = df[cfg.DATE_COL].dt.dayofweek
    df["month"] = df[cfg.DATE_COL].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # NLP from Campaign Names
    text_columns = ["campaign_name", "ad_set_name", "ad_name"]
    keywords = ["Junior", "Senior", "Medior", "IT", "Sales", "Finance", "Fulltime", "Parttime", "Vacature"]
    
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
            for keyword in keywords:
                df[f"{col}_has_{keyword.lower()}"] = df[col].str.contains(keyword, case=False, na=False).astype(int)
            df[f"{col}_word_count"] = df[col].str.split().str.len().fillna(0).astype(int)

    return df.fillna(0)

# ==============================================================================
# --- 4. Main Pipeline Execution ---
# ==============================================================================

def run_feature_creation_pipeline(master_path):
    """Orchestrates the merge of Creative and Performance data."""
    if os.path.exists(master_path):
        print(f"Loading cached master feature set from {master_path}...")
        return pd.read_csv(master_path, parse_dates=[cfg.DATE_COL])

    # 1. Create separate dataframes
    df_perf = create_performance_features(cfg.PERFORMANCE_CSV_PATH)
    df_creative = create_creative_features(cfg.CREATIVE_JSON_DIR)

    if df_perf.empty:
        print("Performance data is empty.")
        return pd.DataFrame()

    # 2. Merge
    print("Merging performance and creative datasets...")
    
    # Ensure join keys exist and match
    if cfg.ORIGINAL_AD_ID_COL not in df_perf.columns:
        print(f"Error: {cfg.ORIGINAL_AD_ID_COL} missing from performance data.")
        return pd.DataFrame()
        
    if df_creative.empty:
        print("Creative data empty. Proceeding with performance data only.")
        df_final = df_perf
    else:
        # Reset index if needed to ensure we have the column to merge on
        if df_creative.index.name == cfg.ORIGINAL_AD_ID_COL:
            df_creative = df_creative.reset_index()
            
        if cfg.ORIGINAL_AD_ID_COL not in df_creative.columns:
             print(f"Error: {cfg.ORIGINAL_AD_ID_COL} missing from creative data.")
             return pd.DataFrame()
             
        df_final = pd.merge(df_perf, df_creative, on=cfg.ORIGINAL_AD_ID_COL, how="left")

    # 3. Categorical Cleanup (Fill NaNs before Encoding)
    categorical_cols = df_final.select_dtypes(include=["object", "category"]).columns.tolist()
    exclude_cols = [
        cfg.AD_ID_COL, cfg.DATE_COL, cfg.CAMPAIGN_ID_COL, cfg.ORIGINAL_AD_ID_COL,
        "ad_name", "campaign_name", "ad_set_name", "account_name"
    ]
    cols_to_encode = [c for c in categorical_cols if c not in exclude_cols]

    for col in cols_to_encode:
        df_final[col] = df_final[col].astype(str).fillna("Unknown").str.strip()

    # 4. One-Hot Encoding
    if cols_to_encode:
        print(f"One-hot encoding {len(cols_to_encode)} categorical columns...")
        df_final = pd.get_dummies(df_final, columns=cols_to_encode, dummy_na=False)

    # 5. Final Salary Column Cleanup (Regex)
    salary_pattern = re.compile(r"content_and_offer_salary_extraction_(maximum_bonus_|ote_maximum_).*")
    cols_to_drop = [c for c in df_final.columns if salary_pattern.search(c)]
    if cols_to_drop:
        df_final = df_final.drop(columns=cols_to_drop)

    # 6. Select Final Columns
    df_final = df_final.fillna(0)
    
    # Keep IDs, Target, Spend, and all numeric/bool features
    cols_to_keep_explicit = [cfg.DATE_COL, cfg.AD_ID_COL, cfg.CAMPAIGN_ID_COL, "clicks_all", "leads", cfg.SPEND_COL]
    numeric_cols = df_final.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    final_cols = list(set(cols_to_keep_explicit + numeric_cols))
    
    # Ensure explicit columns are kept even if not numeric
    final_cols = [c for c in final_cols if c in df_final.columns]
    
    df_final = df_final[final_cols]
    
    print(f"Saving master feature set to {master_path}...")
    df_final.to_csv(master_path, index=False)
    return df_final
