# California Automated Valuation Model (AVM)

An end-to-end machine learning pipeline and interactive Streamlit web application that estimates residential property sale prices across California using California Regional Multiple Listing Service (CRMLS) transaction records, spatial feature engineering, and gradient-boosted decision trees.

---

## 1. Repository Structure

```text
Deliverables/
├── .streamlit/
│   └── config.toml                 # Custom UI theme configuration for the web app
├── artifacts/                      # Serialized models, engineered datasets & evaluation outputs
│   ├── champion_lightgbm_avm.joblib
│   ├── champion_xgboost_avm.joblib
│   ├── baseline_linear_regression.joblib
│   ├── random_forest_regressor.joblib
│   ├── engineered_feature_names.joblib
│   ├── metrics_summary.csv
│   └── price_band_evaluation_summary.csv
├── 01_data_ingestion_eda.ipynb     # Raw CRMLS data exploration and schema audit
├── 02_preprocessing.ipynb          # Cleaning, filtering, and chronological train/test split
├── 03_baseline_models.ipynb        # Physical-only Linear Regression & Random Forest baselines
├── 04_feature_engineering.ipynb    # Spatial features, target encoding, and structural ratios
├── 05_advanced_models.ipynb        # Hyperparameter-tuned LightGBM & XGBoost training
├── 06_evaluation.ipynb             # Multi-metric evaluation (MdAPE, MAPE, R²) & price-band diagnostics
├── app.py                          # Interactive Streamlit valuation dashboard
└── README.md                       # Project documentation and setup instructions
```

---

## 2. Dataset Source

* **Primary Source:** California Regional Multiple Listing Service (CRMLS) closed residential sales records.
* **Target Variable:** `ClosePrice` — actual recorded final transaction sale price in USD.
* **Temporal Structure:** Transactions are ordered chronologically by `CloseDate` to prevent future data leakage during training and evaluation.

---

## 3. Data Preprocessing & Feature Engineering

### Cleaning & Partitioning
* **Scope Filtering:** Restricted records to closed residential single-family transactions with valid positive closing prices, living area, bedrooms, bathrooms, and geographic coordinates (`Latitude`, `Longitude`).
* **Outlier & Missing-Value Handling:** Removed physically implausible entries and imputed missing structural attributes using training-set medians to avoid leakage.
* **Chronological Split:** Reserved the most recent holdout window strictly as the out-of-sample test set (`X_test`, `y_test`) while using the preceding 85% / 15% chronological split (`X_tr`, `X_val`) for training and early stopping.

### Spatial & Structural Feature Engineering (19 Features)
* **Core Physical Attributes:** `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt`, `GarageSpaces`, `Stories`, `HasPool`, `HasFireplace`.
* **Structural Appraisal Ratios:** `PropertyAge`, `BedBathRatio`, and `LivingToLotRatio`.
* **Location & Spatial Enrichment:**
  * **Leakage-Safe Target Encoding:** Training-only smoothed mean encoding for `District_TargetEnc` (school district) and `PostalCode_TargetEnc` (ZIP code).
  * **Economic Hub Proximity (Haversine Distance in Miles):** Great-circle distances from each property to Downtown Los Angeles (`Dist_DTLA`), Silicon Valley (`Dist_SiliconValley`), and San Diego (`Dist_SanDiego`).

---

## 4. Models Tested & Best Results

Models were evaluated across two progression stages—physical features alone versus spatially enriched engineered features—using **Median Absolute Percentage Error (MdAPE)** as the primary industry benchmark alongside **MAPE**, **$R^2$**, **MAE**, and **RMSE**.

| Model | R2 | MdAPE (%) | MAPE (%) | MAE ($) | RMSE ($) | Within 10% (%) | Within 20% (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLS Linear Baseline (Physical) | 0.4621141671983539 | 31.085710746459917 | 46.118365458731375 | 464862.7785744535 | 719104.4836107768 | 17.752918287937742 | 34.07101167315175 |
| Random Forest (Physical) | 0.539917424812218 | 27.10971931926965 | 39.27016526672235 | 415255.02275969175 | 665066.1384114033 | 19.94974059662776 | 38.894293125810634 |
| LightGBM (Engineered + Spatial) | 0.9031823058523724 | 8.454369836096717 | 12.426534831880124 | 158053.07769710972 | 305087.42772874585 | 56.655317769130995 | 83.33333333333334 |

### Key Analytical Takeaways
* **Location Drives Valuation Accuracy:** Incorporating Haversine hub distances and target-encoded school district/ZIP benchmarks cut median percentage valuation error by more than half compared to physical-only baselines.
* **Best-Performing Price Tiers:** The champion gradient-boosted model achieves its tightest percentage accuracy in the **Mid-Market ($500K–$800K)** and **Upper-Mid ($800K–$1.2M)** brackets, where transaction density provides strong comparable sales signals.
* **High-End Tail Behavior:** Luxury properties above **$2.0M** show wider absolute dollar variance due to custom architectural and view premiums, while median percentage bias remains centered near $0\%$ across all bands.

---

## 5. How to Re-Run the Code & Launch the App

### Step 1: Set Up Environment
```bash
cd "/Users/danielmuhire/Desktop/IDX Exchange Files/Deliverables"
conda activate data-science
pip install pandas numpy scikit-learn lightgbm xgboost joblib matplotlib pyarrow streamlit
```

### Step 2: Re-Run the Modeling & Evaluation Notebooks (Optional)
All serialized models and evaluation tables are pre-built inside `artifacts/`. To reproduce them from scratch, execute the notebooks sequentially in Jupyter:
1. `01_data_ingestion_eda.ipynb`
2. `02_preprocessing.ipynb`
3. `03_baseline_models.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_advanced_models.ipynb`
6. `06_evaluation.ipynb`

### Step 3: Launch the Interactive Streamlit Application
From inside the `Deliverables` directory:
```bash
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to adjust property specifications (`Living Area`, `Lot Size`, `Bedrooms`, `Bathrooms`, `Year Built`, and `California Market Region`) and view real-time valuations, confidence bands, and cross-metro price comparisons.
