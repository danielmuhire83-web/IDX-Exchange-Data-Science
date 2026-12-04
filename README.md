# California Automated Valuation Model (AVM)

An end-to-end machine learning pipeline and interactive Streamlit web application that estimates residential property sale prices across California using California Regional Multiple Listing Service (CRMLS) transaction records, spatial feature engineering, and gradient-boosted decision trees.

---

## 1. Repository Structure

```text
california-avm/                 <-- GitHub repository root
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── champion_lightgbm_avm.joblib
│   ├── engineered_feature_names.joblib
│   ├── metrics_summary.csv
│   └── price_band_evaluation_summary.csv
├── assets/
│   └── streamlit_dashboard_preview.png
├── notebooks/                  <-- Your 01 through 06 .ipynb files live here
│   ├── 01_data_ingestion_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_advanced_models.ipynb
│   └── 06_evaluation.ipynb
├── app.py
└── README.md
```

---

## 2. Dataset Source

* **Primary Source:** California Regional Multiple Listing Service (CRMLS) closed residential sales records.
* **Target Variable:** `ClosePrice` — recorded final transaction sale price in USD.
* **Temporal Structure:** Transactions are ordered chronologically by `CloseDate` to prevent future data leakage during training and evaluation.

---

## 3. Data Preprocessing & Feature Engineering

### Cleaning & Partitioning
* **Scope Filtering:** Restricted records to closed residential single-family transactions with valid positive closing prices, living area, bedrooms, bathrooms, and geographic coordinates (`Latitude`, `Longitude`).
* **Outlier & Missing-Value Handling:** Removed physically implausible entries and imputed missing structural attributes using training-set medians.
* **Chronological Split:** Reserved the most recent holdout window strictly as the out-of-sample test set (`X_test`, `y_test`) while using the preceding 85% / 15% chronological split (`X_tr`, `X_val`) for training and early stopping.

### Spatial & Structural Feature Engineering (19 Features)
* **Core Physical Attributes:** `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt`, `GarageSpaces`, `Stories`, `HasPool`, `HasFireplace`.
* **Structural Appraisal Ratios:** `PropertyAge`, `BedBathRatio`, and `LivingToLotRatio`.
* **Location & Spatial Enrichment:**
  * **Leakage-Safe Target Encoding:** Training-only smoothed mean encoding for `District_TargetEnc` (school district) and `PostalCode_TargetEnc` (ZIP code).
  * **Economic Hub Proximity (Haversine Distance in Miles):** Great-circle distances from each property to Downtown Los Angeles (`Dist_DTLA`), Silicon Valley (`Dist_SiliconValley`), and San Diego (`Dist_SanDiego`).

---

## 4. Models Tested & Best Results

Models were evaluated across physical-only baselines and spatially enriched engineered features using **Median Absolute Percentage Error (MdAPE)** alongside **MAPE**, **$R^2$**, **MAE**, and **RMSE**.

| Model | R2 | MdAPE (%) | MAPE (%) | MAE ($) | RMSE ($) | Within 10% (%) | Within 20% (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLS Linear Baseline (Physical) | 0.4621141671983539 | 31.085710746459917 | 46.118365458731375 | 464862.7785744535 | 719104.4836107768 | 17.752918287937742 | 34.07101167315175 |
| Random Forest (Physical) | 0.539917424812218 | 27.10971931926965 | 39.27016526672235 | 415255.02275969175 | 665066.1384114033 | 19.94974059662776 | 38.894293125810634 |
| LightGBM (Engineered + Spatial) | 0.9031823058523724 | 8.454369836096717 | 12.426534831880124 | 158053.07769710972 | 305087.42772874585 | 56.655317769130995 | 83.33333333333334 |

### Key Analytical Takeaways
* **Location Drives Valuation Accuracy:** Incorporating Haversine hub distances and target-encoded school district and ZIP benchmarks substantially reduced median percentage valuation error compared to physical-only baselines.
* **Best-Performing Price Tiers:** The champion gradient-boosted model achieves its tightest percentage accuracy in the **Mid-Market ($500K–$800K)** and **Upper-Mid ($800K–$1.2M)** brackets, where transaction density provides strong comparable sales signals.
* **High-End Tail Behavior:** Luxury properties above **$2.0M** exhibit wider absolute dollar variance due to custom architectural and view premiums, while median percentage bias remains centered near $0\%$ across bands.

---

## 5. How to Re-Run the Code & Launch the App

### Step 1: Install Dependencies
From the repository root directory, install the required Python packages:
```bash
pip install pandas numpy scikit-learn lightgbm xgboost joblib matplotlib pyarrow streamlit
```

### Step 2: Re-Run the Modeling & Evaluation Notebooks (Optional)
If raw CRMLS data is available locally, execute the notebooks sequentially in Jupyter to regenerate all serialized models and evaluation tables inside `artifacts/`:
1. `01_data_ingestion_eda.ipynb`
2. `02_preprocessing.ipynb`
3. `03_baseline_models.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_advanced_models.ipynb`
6. `06_evaluation.ipynb`

### Step 3: Launch the Interactive Streamlit Application
Ensure the following serialized inference files are present locally inside `artifacts/` (included in this repository; or generated via Step 2):
* `artifacts/champion_lightgbm_avm.joblib` *(or `champion_xgboost_avm.joblib`)*
* `artifacts/engineered_feature_names.joblib`

From the repository root directory, start the web server:
```bash
streamlit run app.py
```

Open `http://localhost:8501` in a browser to use the interactive valuation engine:
* **Configure Property Specs:** Adjust living area, lot size, bedrooms, bathrooms, year built, garage spaces, stories, and amenities in the left sidebar.
* **Select Market Region:** Switch between California metro areas to dynamically recalculate Haversine hub distances and regional target-encoded benchmarks.
* **Inspect Valuation & Cross-Metro Sensitivity:** View the predicted fair market value, ±8% MdAPE confidence interval, price per square foot, anchor map, and a live comparison chart showing how identical physical specs re-price across California regions.

![California AVM Streamlit Dashboard](Notebooks/assets/streamlit_dashboard_preview.png)

