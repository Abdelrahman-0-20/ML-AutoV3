# ML Automation Platform

A complete automated data science and machine learning pipeline built with Streamlit.
Upload data, profile and clean it, engineer features, train and compare models,
explain predictions, and export reports. No external services required.

## Features

- Data upload: CSV, Excel, JSON, Parquet
- Data profiling and quality analysis with actionable recommendations
- One-click data cleaning: missing values, duplicates, outliers, skewness
- Interactive EDA with Plotly: histograms, boxplots, correlation heatmaps, target analysis
- Automatic feature engineering: datetime, text, log transforms, categorical encoding, feature selection
- ML pipeline: 12+ regression and classification models with cross-validation
- Fast mode: sample up to 10,000 rows for quick training
- Model explainability: feature importance, permutation importance, SHAP
- Single and batch predictions with risk categorization
- Business intelligence insights and recommendations
- Reports: HTML, Excel, JSON, PDF (via browser print)

## Installation

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional packages for the strongest models and SHAP plots:

```bash
pip install xgboost lightgbm catboost shap
```

## Run

```bash
streamlit run app.py
```

Open the URL shown in the terminal (default http://localhost:8501).

## Project Structure

```
app.py             # Entire application (single file)
requirements.txt   # Dependencies
```

## Workflow

1. Upload a file or load an example dataset.
2. Select the target variable (problem type is auto-detected).
3. Review Data Quality, apply Data Cleaning operations.
4. Explore EDA and run Feature Engineering.
5. Train models in the ML Pipeline.
6. Generate Explanations, run Predictions.
7. Export Reports.
