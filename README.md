# XGBoost Forecasting Pipeline for Ad Creative Performance

## 📖 Overview
This repository implements a high-performance **Gradient Boosting (XGBoost)** pipeline to forecast digital advertising lead generation. It serves as a robust, interpretable, and computationally efficient baseline to compare against deep learning architectures (TCN/GRU).

Unlike sequence-to-sequence models, this system treats time-series forecasting as a **supervised regression problem**. It transforms historical windows into flattened feature vectors (using lags and rolling statistics), allowing for rapid training and inference on tabular data.

## 🚀 Key Features
* **Hybrid Data Ingestion:** Merges time-series performance metrics (CSV) with static creative attributes parsed from complex, nested JSON files.
* **Automated Feature Engineering:**
    * **Lag Features:** Engineers specific lag sets (e.g., $t-1$, $t-7$, $t-14$) to capture weekly seasonality.
    * **Rolling Statistics:** Calculates rolling means and standard deviations to capture trend stability.
    * **NLP Features:** Extracts keyword presence and text complexity from ad copy.
* **Bayesian Hyperparameter Tuning:** Utilizes **Optuna** to optimize tree-specific parameters (Depth, Learning Rate, Subsample) via cross-validation.
* **Hardware Acceleration:** Optimized for GPU training using the `tree_method='hist'` and `device='cuda'` configurations.
* **Production Ready:** Includes artifact serialization (`.pkl` checkpoints) and a modular inference script.

## 🛠️ Technical Architecture

### 1. Data Extraction (`sql/`)
The raw performance data is extracted from the company's data warehouse using the scripts located in the `sql/` directory:
* `data_extraction_train.sql`: Extracting historical data for model training (applying business logic filters).
* `data_extraction_inf.sql`: Extracting recent data for daily inference batches.

### 2. Data Processing (`data_processing.py`)
* **JSON Parsing:** Flattens nested JSON hierarchies to extract creative metadata (e.g., `button_style`, `mood`, `colors`).
* **Cleaning:** Handles messy real-world data, including outlier removal and NaN imputation.

### 3. Modeling Strategy (`modeling.py`)
* **Model:** `xgboost.XGBRegressor` wrapped in the **Darts** `SKLearnModel` interface.
* **Objective:** Minimize Mean Absolute Error (MAE) on the validation set.
* **Search Space:**
    * `n_estimators`: 100 - 1000
    * `max_depth`: 3 - 10
    * `learning_rate`: 0.01 - 0.3
    * `colsample_bytree`: 0.5 - 1.0

### 4. Evaluation (`utils.py`)
The pipeline evaluates models using a suite of regression and business metrics:
* **MAE / RMSE:** For raw error magnitude.
* **sMAPE:** For relative error handling zero-values.
* **Bias (ME):** To detect systematic over/under-forecasting.

## 📦 Installation

1.  Clone the repository:
    ```bash
    git clone [https://github.com/yourusername/xgboost-forecasting-pipeline.git](https://github.com/yourusername/xgboost-forecasting-pipeline.git)
    cd xgboost-forecasting-pipeline
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Usage

1.  **Configuration:**
    Update `config.py` with your local data paths:
    ```python
    PERFORMANCE_CSV_PATH = "./data/database_full.csv"
    CREATIVE_JSON_DIR = "./data/jsons/"
    ```

2.  **Run the Pipeline:**
    Execute the main orchestration script:
    ```bash
    python main.py
    ```
    *This will ingest data, run feature engineering, optimize the XGBoost model using Optuna, and output performance metrics.*

3.  **Run Inference:**
    Generate forecasts for your ads:
    ```bash
    python inference.py
    ```

## 📊 Visualizations
The pipeline automatically generates diagnostic plots in the `results/` directory:
* **Feature Importance:** Ranking the top predictive drivers (Lags vs. Creative Attributes).
* **Forecast vs. Actuals:** Time-series overlay of predictions.
* **Residual Analysis:** Analysis of error distribution over time.

---

### Author
Luciën Tuijp
