import io
import json
import re
import time
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ML Automation Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES: List[str] = [
    "Data Upload",
    "Data Quality",
    "Data Cleaning",
    "EDA & Visualization",
    "Feature Engineering",
    "ML Pipeline",
    "Hyperparameter Tuning",
    "Explainability",
    "Predictions",
    "Business Intelligence",
    "Reports",
]

EXAMPLE_DATASETS: List[str] = [
    "Customer Churn Prediction",
    "Iris Classification",
    "Breast Cancer",
    "Housing Prices",
    "Wine Quality",
]

TARGET_KEYWORDS: List[str] = [
    "target", "target_variable", "label", "y", "output",
    "class", "churn", "purchase", "sales", "revenue", "price",
]

AGE_KEYWORDS: List[str] = ["age", "years", "old"]


def _name_contains_keyword(name: str, keywords: List[str]) -> bool:
    lowered = name.lower()
    for kw in keywords:
        if lowered == kw:
            return True
        if re.search(rf"(^|[_\-\.\s/]){re.escape(kw)}($|[_\-\.\s/])", lowered):
            return True
    return False

RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.2
DEFAULT_CV_FOLDS: int = 5
RISK_HIGH_THRESHOLD: float = 0.7
RISK_MEDIUM_THRESHOLD: float = 0.4
SHAP_MAX_SAMPLES: int = 100
CORR_HEATMAP_MAX_COLS: int = 20
FEATURE_SELECTION_TOP_K: int = 20

SESSION_KEYS: List[str] = [
    "data", "profile", "issues", "target_column", "problem_type",
    "model_results", "cleaned_data", "engineered_data",
    "explanations", "bi_results",
]


def init_session_state() -> None:
    for key in SESSION_KEYS:
        if key not in st.session_state:
            st.session_state[key] = None


def reset_session_state() -> None:
    for key in SESSION_KEYS:
        st.session_state[key] = None


def load_csv(file) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None


def load_excel(file) -> Optional[pd.DataFrame]:
    try:
        return pd.read_excel(file)
    except Exception as e:
        st.error(f"Error loading Excel: {e}")
        return None


def load_json(file) -> Optional[pd.DataFrame]:
    try:
        content = file.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        data = json.loads(content)
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list):
                    return pd.DataFrame(value)
            return pd.DataFrame([data])
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading JSON: {e}")
        return None


def load_parquet(file) -> Optional[pd.DataFrame]:
    try:
        return pd.read_parquet(file)
    except Exception as e:
        st.error(f"Error loading Parquet: {e}")
        return None


def load_file(uploaded_file) -> Optional[pd.DataFrame]:
    ext = uploaded_file.name.split(".")[-1].lower()
    loaders: Dict[str, Any] = {
        "csv": load_csv,
        "xlsx": load_excel,
        "xls": load_excel,
        "json": load_json,
        "parquet": load_parquet,
    }
    loader = loaders.get(ext)
    if loader is None:
        st.error(f"Unsupported file type: {ext}")
        return None
    return loader(uploaded_file)


@st.cache_data(show_spinner=False)
def get_example_dataset(name: str) -> pd.DataFrame:
    if name == "Customer Churn Prediction":
        return _customer_churn()
    if name == "Iris Classification":
        return _iris()
    if name == "Breast Cancer":
        return _breast_cancer()
    if name == "Housing Prices":
        return _housing()
    if name == "Wine Quality":
        return _wine()
    return pd.DataFrame()


def _customer_churn() -> pd.DataFrame:
    np.random.seed(RANDOM_STATE)
    n = 1000
    df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "age": np.random.randint(18, 70, n),
        "tenure_months": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(20, 120, n),
        "total_charges": np.random.uniform(100, 8000, n),
        "contract_type": np.random.choice(["Month-to-month", "One-year", "Two-year"], n),
        "payment_method": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
        ),
        "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "online_security": np.random.choice(["Yes", "No", "No internet service"], n),
        "tech_support": np.random.choice(["Yes", "No", "No internet service"], n),
        "streaming_tv": np.random.choice(["Yes", "No", "No internet service"], n),
        "streaming_movies": np.random.choice(["Yes", "No", "No internet service"], n),
        "num_support_tickets": np.random.poisson(2, n),
        "avg_monthly_usage_gb": np.random.exponential(50, n),
        "churn": np.zeros(n, dtype=int),
    })
    churn_prob = (
        0.1
        + 0.2 * (df["contract_type"] == "Month-to-month").astype(float)
        + 0.15 * (df["num_support_tickets"] > 3).astype(float)
        + 0.1 * (df["age"] < 25).astype(float)
        - 0.15 * (df["tenure_months"] > 24).astype(float)
        + 0.1 * (df["monthly_charges"] > 80).astype(float)
    )
    df["churn"] = (np.random.random(n) < churn_prob).astype(int)
    return df


def _iris() -> pd.DataFrame:
    from sklearn.datasets import load_iris

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df


def _breast_cancer() -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    return df


def _housing() -> pd.DataFrame:
    try:
        from sklearn.datasets import fetch_openml

        housing = fetch_openml("house_prices", version=1, as_frame=True, parser="auto")
        df = housing.frame
        if len(df) > 5000:
            df = df.sample(5000, random_state=RANDOM_STATE)
        if "SalePrice" in df.columns:
            df["SalePrice"] = df["SalePrice"].astype(float)
        return df
    except Exception:
        return _synthetic_housing()


def _synthetic_housing() -> pd.DataFrame:
    np.random.seed(RANDOM_STATE)
    n = 1000
    return pd.DataFrame({
        "CRIM": np.random.exponential(1, n),
        "ZN": np.random.uniform(0, 100, n),
        "INDUS": np.random.uniform(0, 20, n),
        "CHAS": np.random.choice([0, 1], n),
        "NOX": np.random.uniform(0.3, 0.8, n),
        "RM": np.random.normal(6, 1, n),
        "AGE": np.random.uniform(0, 100, n),
        "DIS": np.random.uniform(1, 10, n),
        "RAD": np.random.randint(1, 25, n),
        "TAX": np.random.uniform(100, 800, n),
        "PTRATIO": np.random.uniform(10, 22, n),
        "B": np.random.uniform(-100, 400, n),
        "LSTAT": np.random.uniform(1, 30, n),
        "MEDV": np.random.normal(25, 8, n),
    })


def _wine() -> pd.DataFrame:
    try:
        from sklearn.datasets import fetch_openml

        wine = fetch_openml("wine_quality", version=1, as_frame=True, parser="auto")
        df = wine.frame
        if "quality" in df.columns:
            df["quality"] = df["quality"].astype(int)
        return df
    except Exception:
        return _synthetic_wine()


def _synthetic_wine() -> pd.DataFrame:
    np.random.seed(RANDOM_STATE)
    n = 1000
    return pd.DataFrame({
        "fixed_acidity": np.random.uniform(3, 15, n),
        "volatile_acidity": np.random.uniform(0.1, 1.5, n),
        "citric_acid": np.random.uniform(0, 1, n),
        "residual_sugar": np.random.uniform(0.5, 15, n),
        "chlorides": np.random.uniform(0.01, 0.5, n),
        "free_sulfur_dioxide": np.random.uniform(1, 70, n),
        "total_sulfur_dioxide": np.random.uniform(5, 200, n),
        "density": np.random.uniform(0.99, 1.01, n),
        "pH": np.random.uniform(2.8, 4, n),
        "sulphates": np.random.uniform(0.2, 2, n),
        "alcohol": np.random.uniform(8, 15, n),
        "quality": np.random.randint(3, 9, n),
    })


def profile_data(df: pd.DataFrame) -> Dict[str, Any]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    dt_cols = df.select_dtypes(include=["datetime"]).columns.tolist()

    missing = df.isnull().sum()
    total_cells = df.shape[0] * df.shape[1]

    col_profiles: Dict[str, Any] = {}
    for col in df.columns:
        col_missing = int(missing[col])
        n_unique = int(df[col].nunique())
        info: Dict[str, Any] = {
            "dtype": str(df[col].dtype),
            "missing": col_missing,
            "missing_pct": round(col_missing / len(df) * 100, 2),
            "unique": n_unique,
            "unique_pct": round(n_unique / len(df) * 100, 2),
        }
        if col in num_cols:
            series = df[col].dropna()
            if len(series) > 0:
                info.update({
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                })
        else:
            top_vals = df[col].value_counts().head(5)
            info["top_values"] = [
                {"value": str(v), "count": int(c)} for v, c in top_vals.items()
            ]
        col_profiles[col] = info

    id_cols: List[str] = []
    constant_cols: List[str] = []
    near_constant_cols: List[str] = []
    for col in df.columns:
        col_lower = col.lower()
        n_unique = int(df[col].nunique())
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key"]):
            if n_unique > len(df) * 0.95:
                id_cols.append(col)
        if n_unique <= 1:
            constant_cols.append(col)
        elif n_unique == 2:
            mode_pct = (df[col].value_counts().iloc[0] / len(df)) * 100
            if mode_pct > 95:
                near_constant_cols.append(col)

    high_cardinality = [
        {"column": col, "unique_count": int(df[col].nunique())}
        for col in cat_cols if df[col].nunique() > 50
    ]

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "datetime_columns": dt_cols,
        "missing_summary": {k: int(v) for k, v in missing[missing > 0].items()},
        "missing_percentage": round(float(missing.sum()) / total_cells * 100, 2),
        "duplicates": int(df.duplicated().sum()),
        "column_profiles": col_profiles,
        "potential_id_columns": id_cols,
        "constant_columns": constant_cols,
        "near_constant_columns": near_constant_cols,
        "high_cardinality_columns": high_cardinality,
    }


def analyze_data_quality(df: pd.DataFrame, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []

    if profile["missing_percentage"] > 10:
        issues.append({
            "severity": "warning", "category": "missing_values", "column": None,
            "description": f"High overall missing rate: {profile['missing_percentage']}%",
            "recommendation": "Consider data collection improvements or robust imputation strategies.",
            "suggested_action": "review",
        })

    for col, info in profile["column_profiles"].items():
        issues.extend(_column_issues(df, col, info, profile))

    if profile["duplicates"] > 0:
        dup_pct = (profile["duplicates"] / len(df)) * 100
        issues.append({
            "severity": "warning" if dup_pct < 5 else "critical",
            "category": "duplicates", "column": None,
            "description": f"Found {profile['duplicates']} duplicate rows ({dup_pct:.2f}%)",
            "recommendation": "Remove duplicates to avoid biasing the model.",
            "suggested_action": "apply",
        })

    return issues


def _column_issues(df: pd.DataFrame, col: str, info: Dict[str, Any],
                   profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    missing_pct = info["missing_pct"]
    n_unique = info["unique"]

    if missing_pct > 50:
        issues.append({
            "severity": "critical", "category": "missing_values", "column": col,
            "description": f"Column '{col}' has {missing_pct}% missing values",
            "recommendation": "Consider dropping this column or using advanced imputation.",
            "suggested_action": "exclude",
        })
    elif missing_pct > 20:
        method = "median" if info["dtype"] in ["int64", "float64"] else "mode"
        issues.append({
            "severity": "warning", "category": "missing_values", "column": col,
            "description": f"Column '{col}' has {missing_pct}% missing values",
            "recommendation": "Consider imputation. Median for numeric, mode for categorical.",
            "suggested_action": "apply",
            "action_params": {"method": method},
        })
    elif missing_pct > 5:
        issues.append({
            "severity": "info", "category": "missing_values", "column": col,
            "description": f"Column '{col}' has {missing_pct}% missing values",
            "recommendation": "Minor missing values can be handled with simple imputation.",
            "suggested_action": "ignore",
        })

    if n_unique <= 1:
        issues.append({
            "severity": "warning", "category": "constant_column", "column": col,
            "description": f"Column '{col}' is constant",
            "recommendation": "Constant columns provide no predictive value. Consider excluding.",
            "suggested_action": "exclude",
        })

    if n_unique == 2 and info["unique_pct"] < 5 and col in profile["categorical_columns"]:
        mode_count = df[col].value_counts().iloc[0] if len(df[col].value_counts()) > 0 else 0
        mode_pct = (mode_count / len(df)) * 100
        if mode_pct > 95:
            issues.append({
                "severity": "warning", "category": "near_constant", "column": col,
                "description": f"Column '{col}' is nearly constant ({mode_pct:.1f}%)",
                "recommendation": "Near-constant columns provide minimal predictive value.",
                "suggested_action": "exclude",
            })

    if col in profile["categorical_columns"] and n_unique > 50:
        issues.append({
            "severity": "warning", "category": "cardinality", "column": col,
            "description": f"Column '{col}' has {n_unique} unique values",
            "recommendation": "High cardinality may lead to overfitting. Consider target encoding.",
            "suggested_action": "review",
        })

    if col in profile["potential_id_columns"]:
        issues.append({
            "severity": "warning", "category": "identifier", "column": col,
            "description": f"Column '{col}' appears to be an identifier",
            "recommendation": "Identifier columns should be excluded from ML features.",
            "suggested_action": "exclude",
        })

    if _name_contains_keyword(col, AGE_KEYWORDS) and info["dtype"] in ["int64", "float64"]:
        min_val = info.get("min")
        if min_val is not None and min_val < 0:
            issues.append({
                "severity": "critical", "category": "impossible_values", "column": col,
                "description": f"Column '{col}' contains negative values",
                "recommendation": "Age cannot be negative. Replace with NaN and impute.",
                "suggested_action": "apply",
                "action_params": {"fix": "replace_negative"},
            })
        max_val = info.get("max")
        if max_val is not None and max_val > 120:
            issues.append({
                "severity": "warning", "category": "impossible_values", "column": col,
                "description": f"Column '{col}' has values > 120",
                "recommendation": "Values above 120 are likely errors.",
                "suggested_action": "apply",
                "action_params": {"fix": "replace_outliers"},
            })

    if info["dtype"] in ["int64", "float64"] and info.get("std") and info["std"] > 0:
        series = df[col].dropna()
        if len(series) > 0:
            skewness = float(series.skew())
            if abs(skewness) > 3:
                issues.append({
                    "severity": "info", "category": "skewness", "column": col,
                    "description": f"Column '{col}' is highly skewed (skewness={skewness:.2f})",
                    "recommendation": "Consider log transformation.",
                    "suggested_action": "apply",
                    "action_params": {"transform": "log"},
                })

    return issues


def _iterative_imputer_class():
    try:
        from sklearn.experimental import enable_iterative_imputer
        from sklearn.impute import IterativeImputer
        return IterativeImputer
    except Exception:
        return None


def impute_column(df: pd.DataFrame, col: str, method: str) -> pd.DataFrame:
    df = df.copy()
    if method == "mean" and pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mean())
    elif method == "median" and pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    elif method == "mode":
        mode_val = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "Unknown"
        df[col] = df[col].fillna(mode_val)
    elif method == "constant":
        df[col] = df[col].fillna("Unknown")
    elif method == "knn":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            from sklearn.impute import KNNImputer

            df[numeric_cols] = KNNImputer(n_neighbors=5).fit_transform(df[numeric_cols])
    elif method == "iterative":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            imputer_cls = _iterative_imputer_class()
            if imputer_cls is not None:
                df[numeric_cols] = imputer_cls(max_iter=10, random_state=RANDOM_STATE).fit_transform(df[numeric_cols])
    return df


def _prepare_cleaned(df: pd.DataFrame, col: str, fix: str) -> pd.DataFrame:
    df = df.copy()
    if fix == "replace_negative":
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].fillna(df[col].median())
    elif fix == "replace_outliers":
        df.loc[df[col] > 120, col] = np.nan
        df[col] = df[col].fillna(df[col].median())
    return df


def create_histogram(df: pd.DataFrame, column: str) -> go.Figure:
    return px.histogram(df, x=column, nbins=30, title=f"Distribution of {column}")


def create_boxplot(df: pd.DataFrame, column: str) -> go.Figure:
    return px.box(df, y=column, title=f"Boxplot of {column}")


def create_bar_chart(df: pd.DataFrame, column: str) -> go.Figure:
    counts = df[column].value_counts().head(20)
    return px.bar(
        x=counts.index.astype(str),
        y=counts.values,
        labels={"x": column, "y": "Count"},
        title=f"Distribution of {column}",
    )


def create_correlation_heatmap(df: pd.DataFrame) -> Optional[go.Figure]:
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        return None
    corr = numeric_df.corr()
    if len(corr.columns) > CORR_HEATMAP_MAX_COLS:
        corr = corr.iloc[:CORR_HEATMAP_MAX_COLS, :CORR_HEATMAP_MAX_COLS]
    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu")
    fig.update_layout(title="Correlation Heatmap", height=800)
    return fig


def create_target_analysis(df: pd.DataFrame, target_column: str,
                           problem_type: str) -> Tuple[go.Figure, go.Figure, bool, Any]:
    if problem_type == "classification":
        counts = df[target_column].value_counts()
        fig1 = px.bar(
            x=counts.index.astype(str),
            y=counts.values,
            labels={"x": "Class", "y": "Count"},
            title="Class Distribution",
            color=counts.index.astype(str),
        )
        imbalance_ratio = counts.max() / counts.min() if counts.min() > 0 else float("inf")
        is_imbalanced = imbalance_ratio > 3
        fig2 = px.pie(
            values=counts.values,
            names=counts.index.astype(str),
            title=f"Class Proportions ({'Imbalanced' if is_imbalanced else 'Balanced'})",
        )
        return fig1, fig2, is_imbalanced, counts.to_dict()

    series = df[target_column].dropna()
    fig1 = px.histogram(
        series, nbins=30, title="Target Distribution",
        labels={"value": target_column, "count": "Frequency"},
    )
    fig2 = px.box(series, title="Target Boxplot")
    stats = {
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "skewness": float(series.skew()),
    }
    return fig1, fig2, False, stats


def engineer_features(df: pd.DataFrame, problem_type: str,
                      target_column: Optional[str] = None) -> Dict[str, Any]:
    from sklearn.feature_selection import SelectKBest, f_classif, f_regression
    from sklearn.preprocessing import LabelEncoder

    df_eng = df.copy()
    created: List[str] = []
    removed: List[str] = []

    for col in df_eng.select_dtypes(include=["datetime"]).columns:
        series = df_eng[col]
        for suffix in ["_year", "_month", "_day_of_week", "_quarter", "_day_of_year"]:
            attr = {"_year": "year", "_month": "month", "_day_of_week": "dayofweek",
                    "_quarter": "quarter", "_day_of_year": "dayofyear"}[suffix]
            df_eng[f"{col}{suffix}"] = getattr(series.dt, attr)
            created.append(f"{col}{suffix}")
        if series.dt.hour.nunique() > 1:
            df_eng[f"{col}_hour"] = series.dt.hour
            created.append(f"{col}_hour")
        df_eng[f"{col}_is_weekend"] = (series.dt.dayofweek >= 5).astype(int)
        created.append(f"{col}_is_weekend")
        df_eng[f"{col}_week_of_year"] = series.dt.isocalendar().week.astype(int)
        created.append(f"{col}_week_of_year")

    for col in df_eng.select_dtypes(include=["object"]).columns:
        col_lower = col.lower()
        if any(term in col_lower for term in ["id", "identifier", "uuid", "guid", "key", "code"]):
            continue
        series = df_eng[col].fillna("")
        avg_length = float(series.str.len().mean())
        if avg_length > 5 and float(series.str.match(r"^[A-Za-z\s]+$", na=False).mean()) < 0.8:
            continue
        df_eng[f"{col}_char_count"] = series.str.len()
        df_eng[f"{col}_word_count"] = series.str.split().str.len()
        df_eng[f"{col}_avg_word_length"] = series.str.split().apply(
            lambda x: np.mean([len(w) for w in x]) if len(x) > 0 else 0
        )
        created.extend([f"{col}_char_count", f"{col}_word_count", f"{col}_avg_word_length"])
        df_eng = df_eng.drop(columns=[col])
        removed.append(col)

    numeric_cols = df_eng.select_dtypes(include=[np.number]).columns.tolist()
    if target_column and target_column in numeric_cols:
        numeric_cols.remove(target_column)

    for col in numeric_cols:
        series = df_eng[col].dropna()
        if len(series) > 0 and bool((series > 0).all()):
            if abs(float(series.skew())) > 2:
                df_eng[f"{col}_log"] = np.log(df_eng[col])
                created.append(f"{col}_log")

    for col in df_eng.select_dtypes(include=["object", "category"]).columns.tolist():
        n_unique = df_eng[col].nunique()
        if n_unique > 50 and target_column is None:
            continue
        if n_unique <= 10:
            le = LabelEncoder()
            df_eng[f"{col}_encoded"] = le.fit_transform(df_eng[col].fillna("Missing").astype(str))
            created.append(f"{col}_encoded")
            df_eng = df_eng.drop(columns=[col])
            removed.append(col)
        else:
            df_eng = pd.get_dummies(df_eng, columns=[col], prefix=col, drop_first=True)
            removed.append(col)

    if target_column and target_column in df_eng.columns:
        y = df_eng[target_column]
        feature_cols = [c for c in df_eng.columns if c != target_column]
        numeric_features = df_eng[feature_cols].select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 0:
            x_num = numeric_features.fillna(numeric_features.median())
            k = min(FEATURE_SELECTION_TOP_K, len(x_num.columns))
            selector = SelectKBest(
                f_classif if problem_type != "regression" else f_regression, k=k
            )
            try:
                selector.fit(x_num, y)
                mask = selector.get_support()
                selected = x_num.columns[mask].tolist()
                keep = selected + [c for c in feature_cols if c not in selected]
                if target_column in df_eng.columns:
                    keep.append(target_column)
                df_eng = df_eng[keep]
            except Exception:
                pass

    return {
        "df": df_eng,
        "features_created": created,
        "features_removed": removed,
        "original_columns": list(df.columns),
        "engineered_columns": list(df_eng.columns),
        "feature_count_original": len(df.columns),
        "feature_count_engineered": len(df_eng.columns),
    }


def _build_models(problem_type: str) -> List[Tuple[str, Any]]:
    from sklearn.ensemble import (
        ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
        GradientBoostingRegressor, HistGradientBoostingClassifier,
        HistGradientBoostingRegressor, RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import (
        ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if problem_type == "regression":
        models: List[Tuple[str, Any]] = [
            ("Linear Regression", LinearRegression()),
            ("Ridge", Ridge(alpha=1.0)),
            ("Lasso", Lasso(alpha=1.0, max_iter=5000)),
            ("ElasticNet", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000)),
            ("Decision Tree", DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE)),
            ("Random Forest", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
            ("Extra Trees", ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)),
            ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=100, random_state=RANDOM_STATE)),
        ]
    else:
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ("KNN", KNeighborsClassifier(n_neighbors=5)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
            ("Extra Trees", ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
            ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)),
            ("SVM", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, random_state=RANDOM_STATE)),
        ]

    try:
        import xgboost as xgb
        if problem_type == "regression":
            models.append(("XGBoost", xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=RANDOM_STATE, verbosity=0)))
        else:
            models.append(("XGBoost", xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE, verbosity=0)))
    except ImportError:
        pass

    try:
        import lightgbm as lgb
        if problem_type == "regression":
            models.append(("LightGBM", lgb.LGBMRegressor(n_estimators=100, max_depth=5, random_state=RANDOM_STATE, verbose=-1)))
        else:
            models.append(("LightGBM", lgb.LGBMClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE, verbose=-1)))
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor, CatBoostClassifier
        if problem_type == "regression":
            models.append(("CatBoost", CatBoostRegressor(iterations=100, depth=5, random_seed=RANDOM_STATE, verbose=0)))
        else:
            models.append(("CatBoost", CatBoostClassifier(iterations=100, depth=5, random_seed=RANDOM_STATE, verbose=0)))
    except ImportError:
        pass

    return models


def _prepare_for_training(df: pd.DataFrame, target_column: str, problem_type: str,
                          max_rows: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    data = df.copy()
    if max_rows > 0 and len(data) > max_rows:
        if problem_type == "classification" and target_column in data.columns:
            from sklearn.model_selection import train_test_split

            _, data = train_test_split(
                data, test_size=max_rows / len(data),
                random_state=RANDOM_STATE, stratify=data[target_column],
            )
        else:
            data = data.sample(n=max_rows, random_state=RANDOM_STATE)
    x = data.drop(columns=[target_column])
    y = data[target_column]
    return x, y


def train_models(df: pd.DataFrame, target_column: str, problem_type: str,
                 test_size: float = DEFAULT_TEST_SIZE, cv_folds: int = DEFAULT_CV_FOLDS,
                 max_rows: int = 0) -> Dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
        mean_squared_error, precision_score, r2_score, recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    x, y = _prepare_for_training(df, target_column, problem_type, max_rows)

    encoders: Dict[str, Any] = {}
    for col in x.columns:
        if not pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].fillna(x[col].mode().iloc[0] if len(x[col].mode()) > 0 else "Unknown")
            le = LabelEncoder()
            x[col] = le.fit_transform(x[col].astype(str))
            encoders[col] = le
        else:
            x[col] = x[col].fillna(x[col].median())

    target_encoder = None
    if problem_type == "classification" and not pd.api.types.is_numeric_dtype(y):
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y.astype(str))

    stratify = y if problem_type == "classification" else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    results: List[Dict[str, Any]] = []
    for name, model in _build_models(problem_type):
        start = time.time()
        try:
            model.fit(x_train_scaled, y_train)
            y_pred = model.predict(x_test_scaled)
            result: Dict[str, Any] = {
                "name": name,
                "is_trained": True,
                "model": model,
                "training_time": round(time.time() - start, 2),
            }
            if problem_type == "regression":
                result.update({
                    "MAE": round(mean_absolute_error(y_test, y_pred), 4),
                    "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
                    "R2": round(r2_score(y_test, y_pred), 4),
                })
                cv_scores = cross_val_score(model, x_train_scaled, y_train, cv=cv_folds, scoring="r2")
                result["CV_R2_Mean"] = round(cv_scores.mean(), 4)
                result["CV_R2_Std"] = round(cv_scores.std(), 4)
            else:
                y_proba = model.predict_proba(x_test_scaled) if hasattr(model, "predict_proba") else None
                result.update({
                    "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                    "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                    "Recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                    "F1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                })
                if y_proba is not None and len(np.unique(y_test)) == 2:
                    result["ROC_AUC"] = round(roc_auc_score(y_test, y_proba[:, 1]), 4)
                cv_scores = cross_val_score(model, x_train_scaled, y_train, cv=cv_folds, scoring="f1_weighted")
                result["CV_F1_Mean"] = round(cv_scores.mean(), 4)
                result["CV_F1_Std"] = round(cv_scores.std(), 4)
                result["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
            results.append(result)
        except Exception as e:
            results.append({"name": name, "is_trained": False, "error": str(e)})

    return {
        "results": results,
        "problem_type": problem_type,
        "target_column": target_column,
        "feature_columns": list(x.columns),
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "encoders": encoders,
        "target_encoder": target_encoder,
    }


def get_best_model(model_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    trained = [r for r in model_data["results"] if r.get("is_trained")]
    if not trained:
        return None
    if model_data["problem_type"] == "regression":
        return max(trained, key=lambda x: x.get("R2", 0))
    return max(trained, key=lambda x: x.get("F1", 0))


def _encode_new(encoder: Any, values: pd.Series) -> np.ndarray:
    classes = list(encoder.classes_)
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup.get(str(v), 0) for v in values])


def generate_explanations(model_data: Dict[str, Any], model_index: int) -> Dict[str, Any]:
    results = model_data["results"]
    if model_index >= len(results) or not results[model_index].get("is_trained"):
        return {"error": "Model not trained"}

    model_info = results[model_index]
    model = model_info["model"]
    scaler = model_data["scaler"]
    x_train = model_data["x_train"]
    x_test = model_data["x_test"]
    y_test = model_data["y_test"]
    feature_names = model_data["feature_columns"]

    x_test_scaled = scaler.transform(x_test)
    explanations: Dict[str, Any] = {}

    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        explanations["feature_importance"] = importance_df
        explanations["top_features"] = importance_df.head(10).to_dict("records")

    try:
        import shap
        explainer = shap.TreeExplainer(model) if hasattr(model, "feature_importances_") else shap.KernelExplainer(
            model.predict, x_train[:SHAP_MAX_SAMPLES]
        )
        shap_values = explainer.shap_values(x_test_scaled[:SHAP_MAX_SAMPLES], check_additivity=False)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        shap_importance = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature": feature_names,
            "shap_importance": shap_importance,
        }).sort_values("shap_importance", ascending=False)
        explanations["shap_ranking"] = shap_df.to_dict("records")
        explanations["shap_summary"] = {
            "mean_abs_shap": np.abs(shap_values).mean(axis=0).tolist(),
            "features": feature_names,
        }
    except ImportError:
        explanations["shap_available"] = False
    except Exception as e:
        explanations["shap_error"] = str(e)

    try:
        from sklearn.inspection import permutation_importance

        perm = permutation_importance(model, x_test_scaled, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        perm_df = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }).sort_values("importance_mean", ascending=False)
        explanations["permutation_importance"] = perm_df.to_dict("records")
    except Exception as e:
        explanations["permutation_error"] = str(e)

    return explanations


def _model_prediction(model_data: Dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    feature_names = model_data["feature_columns"]
    scaler = model_data["scaler"]
    encoders: Dict[str, Any] = model_data.get("encoders", {})

    for col in feature_names:
        if col not in frame.columns:
            frame[col] = 0
    frame = frame[feature_names].copy()

    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series):
            frame[col] = series.fillna(series.median() if len(series) > 1 else 0)
        elif col in encoders:
            frame[col] = _encode_new(encoders[col], series.fillna("Unknown"))

    return frame


def predict_single(model_data: Dict[str, Any], input_data: Dict[str, Any]) -> Dict[str, Any]:
    best = get_best_model(model_data)
    if best is None:
        return {"error": "No trained model available"}

    model = best["model"]
    scaler = model_data["scaler"]
    frame = _model_prediction(model_data, pd.DataFrame([input_data]))
    scaled = scaler.transform(frame)
    raw_pred = model.predict(scaled)[0]

    result: Dict[str, Any] = {
        "prediction": float(raw_pred) if isinstance(raw_pred, (np.integer, np.floating)) else raw_pred,
    }

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(scaled)[0]
        if len(proba) == 2:
            result["probability"] = float(max(proba))
            result["class_probabilities"] = {"class_0": float(proba[0]), "class_1": float(proba[1])}
            risk = max(proba)
            if risk >= RISK_HIGH_THRESHOLD:
                result["risk_category"] = "HIGH"
            elif risk >= RISK_MEDIUM_THRESHOLD:
                result["risk_category"] = "MEDIUM"
            else:
                result["risk_category"] = "LOW"
        else:
            result["probabilities"] = {f"class_{i}": float(p) for i, p in enumerate(proba)}
            result["predicted_class"] = int(np.argmax(proba))

    target_encoder = model_data.get("target_encoder")
    if target_encoder is not None and isinstance(raw_pred, (np.integer, int, np.floating)):
        try:
            result["prediction"] = target_encoder.inverse_transform([int(raw_pred)])[0]
        except Exception:
            pass

    return result


def predict_batch(model_data: Dict[str, Any], batch_df: pd.DataFrame) -> pd.DataFrame:
    best = get_best_model(model_data)
    if best is None:
        batch_df["prediction"] = None
        return batch_df

    model = best["model"]
    scaler = model_data["scaler"]
    frame = _model_prediction(model_data, batch_df.copy())
    scaled = scaler.transform(frame)
    predictions = model.predict(scaled)

    result_df = batch_df.copy()
    result_df["prediction"] = predictions

    target_encoder = model_data.get("target_encoder")
    if target_encoder is not None:
        try:
            result_df["prediction"] = target_encoder.inverse_transform(predictions.astype(int))
        except Exception:
            pass

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(scaled)
        if len(probas[0]) == 2:
            result_df["probability"] = probas[:, 1]
            result_df["risk_category"] = result_df["probability"].apply(
                lambda x: "HIGH" if x >= RISK_HIGH_THRESHOLD else ("MEDIUM" if x >= RISK_MEDIUM_THRESHOLD else "LOW")
            )

    return result_df


def generate_business_insights(df: pd.DataFrame, target_column: str,
                               problem_type: str,
                               model_results: List[Dict]) -> Dict[str, Any]:
    insights: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []
    target = df[target_column]

    if problem_type == "classification":
        counts = target.value_counts()
        total = len(target)
        if len(counts) > 0:
            min_count = counts.min()
            max_count = counts.max()
            for cls, count in counts.items():
                pct = (count / total) * 100
                insights.append({
                    "title": f"Class '{cls}' Distribution",
                    "description": f"Class '{cls}' represents {pct:.1f}% of the data ({count} samples)",
                    "evidence": [f"Count: {count}", f"Percentage: {pct:.1f}%"],
                    "priority": "high" if pct < 10 else "medium",
                    "category": "distribution",
                })
            if min_count > 0 and max_count / min_count > 3:
                recommendations.append({
                    "title": "Address Class Imbalance",
                    "description": f"Significant class imbalance detected (ratio: {max_count / min_count:.1f}:1). Consider SMOTE, class weights, or stratified sampling.",
                    "evidence": [f"Majority class: {counts.index[0]} ({max_count})",
                                 f"Minority class: {counts.index[-1]} ({min_count})",
                                 f"Ratio: {max_count / min_count:.1f}:1"],
                    "impact": "high", "effort": "medium", "category": "data_quality",
                })
    else:
        stats = {
            "mean": float(target.mean()), "median": float(target.median()),
            "std": float(target.std()), "min": float(target.min()), "max": float(target.max()),
        }
        insights.append({
            "title": "Target Variable Statistics",
            "description": f"Target variable statistics: Mean={stats['mean']:.2f}, Median={stats['median']:.2f}, Std={stats['std']:.2f}",
            "evidence": [f"Mean: {stats['mean']:.2f}", f"Median: {stats['median']:.2f}",
                         f"Std Dev: {stats['std']:.2f}", f"Range: {stats['min']:.2f} - {stats['max']:.2f}"],
            "priority": "medium", "category": "statistics",
        })
        if len(target) > 1 and abs(float(target.skew())) > 2:
            insights.append({
                "title": "Target Variable Skewness",
                "description": f"Target variable is highly skewed ({target.skew():.2f}). Consider log transformation for better model performance.",
                "evidence": [f"Skewness: {target.skew():.2f}"],
                "priority": "medium", "category": "distribution",
            })

    trained = [r for r in model_results if r.get("is_trained")]
    if trained:
        if problem_type == "regression":
            best_model = max(trained, key=lambda x: x.get("R2", 0))
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with R2={best_model['R2']:.4f}",
                "evidence": [f"R2: {best_model['R2']:.4f}", f"MAE: {best_model['MAE']:.4f}",
                             f"RMSE: {best_model['RMSE']:.4f}"],
                "priority": "high", "category": "performance",
            })
            if best_model["R2"] < 0.5:
                recommendations.append({
                    "title": "Improve Model Performance",
                    "description": f"Current best R2 is {best_model['R2']:.4f}, explaining only {best_model['R2']*100:.1f}% of variance. Consider feature engineering, more data, or different algorithms.",
                    "evidence": [f"Best R2: {best_model['R2']:.4f}"],
                    "impact": "high", "effort": "high", "category": "modeling",
                })
        else:
            best_model = max(trained, key=lambda x: x.get("F1", 0))
            insights.append({
                "title": f"Best Model Performance: {best_model['name']}",
                "description": f"The best performing model is {best_model['name']} with F1={best_model['F1']:.4f}",
                "evidence": [f"F1 Score: {best_model['F1']:.4f}",
                             f"Accuracy: {best_model['Accuracy']:.4f}",
                             f"ROC-AUC: {best_model.get('ROC_AUC', 'N/A')}"],
                "priority": "high", "category": "performance",
            })

    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (df.isnull().sum().sum() / total_cells) * 100
    if missing_pct > 5:
        insights.append({
            "title": "Data Quality Concern",
            "description": f"Dataset has {missing_pct:.1f}% missing values overall.",
            "evidence": [f"Total missing cells: {df.isnull().sum().sum()}",
                         f"Missing percentage: {missing_pct:.1f}%"],
            "priority": "medium", "category": "data_quality",
        })

    duplicates = int(df.duplicated().sum())
    if duplicates > 0:
        insights.append({
            "title": "Duplicate Records",
            "description": f"Found {duplicates} duplicate rows ({(duplicates/len(df))*100:.2f}% of data).",
            "evidence": [f"Duplicate count: {duplicates}",
                         f"Percentage: {(duplicates/len(df))*100:.2f}%"],
            "priority": "medium", "category": "data_quality",
        })

    recommendations.append({
        "title": "Validate with Domain Experts",
        "description": "Review the findings with domain experts to ensure the insights align with business knowledge and constraints.",
        "evidence": [], "impact": "high", "effort": "low", "category": "validation",
    })

    return {
        "insights": insights,
        "recommendations": recommendations,
        "kpis": [],
        "questions": [
            "What factors most influence the target variable?",
            "Are there segments of the data with different patterns?",
            "How does the target variable change over time?",
            "What interventions might improve the target outcome?",
            "Are there any data quality issues affecting the analysis?",
        ],
    }


def generate_html_report(report_data: Dict[str, Any]) -> str:
    title = report_data.get("title", "ML Analysis Report")
    generated_at = report_data.get("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    dataset_name = report_data.get("dataset_name", "Unknown")

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>{title}</title><style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;line-height:1.6;color:#333;background:#f5f5f5}}
.container{{max-width:1200px;margin:0 auto;padding:20px}}
header{{background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:white;padding:40px;text-align:center;border-radius:8px;margin-bottom:30px}}
header h1{{font-size:2.5em;margin-bottom:10px}}
.card{{background:white;border-radius:8px;padding:25px;margin-bottom:20px;box-shadow:0 2px 4px rgba(0,0,0,0.1)}}
.card h2{{color:#667eea;border-bottom:2px solid #667eea;padding-bottom:10px;margin-bottom:20px}}
.metric-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:15px;margin-bottom:20px}}
.metric-card{{background:#f8f9fa;padding:20px;border-radius:8px;text-align:center}}
.metric-value{{font-size:2em;font-weight:bold;color:#667eea}}
.metric-label{{color:#666;margin-top:5px}}
table{{width:100%;border-collapse:collapse;margin-top:15px}}
th,td{{padding:12px;text-align:left;border-bottom:1px solid #eee}}
th{{background:#667eea;color:white}}
tr:hover{{background:#f5f5f5}}
.badge{{display:inline-block;padding:4px 8px;border-radius:4px;font-size:0.8em;margin-right:5px}}
.badge-critical{{background:#dc3545;color:white}}
.badge-warning{{background:#ffc107;color:#333}}
.badge-info{{background:#17a2b8;color:white}}
.insight-card{{background:#f8f9fa;padding:20px;border-radius:8px;margin-bottom:15px;border-left:4px solid #667eea}}
.footer{{text-align:center;padding:20px;color:#666}}
</style></head><body><div class="container">
<header><h1>{title}</h1><p>Generated: {generated_at}</p><p>Dataset: {dataset_name}</p></header>"""

    html += f"""<div class="card"><h2>Data Overview</h2><div class="metric-grid">
<div class="metric-card"><div class="metric-value">{report_data.get('rows', 0):,}</div><div class="metric-label">Rows</div></div>
<div class="metric-card"><div class="metric-value">{report_data.get('columns', 0)}</div><div class="metric-label">Columns</div></div>
<div class="metric-card"><div class="metric-value">{report_data.get('missing_percentage', 0):.2f}%</div><div class="metric-label">Missing Values</div></div>
<div class="metric-card"><div class="metric-value">{report_data.get('duplicates', 0):,}</div><div class="metric-label">Duplicates</div></div>
</div></div>"""

    issues = report_data.get("issues", [])
    if issues:
        rows = "".join(
            f"<tr><td><span class=\"badge badge-{i['severity']}\">{i['severity']}</span></td>"
            f"<td>{i['category']}</td><td>{i.get('column', 'Dataset')}</td>"
            f"<td>{i['description']}</td><td>{i['recommendation']}</td></tr>"
            for i in issues
        )
        html += f'<div class="card"><h2>Data Quality Issues</h2><table><thead><tr><th>Severity</th><th>Category</th><th>Column</th><th>Description</th><th>Recommendation</th></tr></thead><tbody>{rows}</tbody></table></div>'
    else:
        html += '<div class="card"><h2>Data Quality Issues</h2><p style="color:#28a745;">No data quality issues detected.</p></div>'

    col_profiles = report_data.get("column_profiles", {})
    if col_profiles:
        rows = "".join(
            f"<tr><td>{col}</td><td>{s.get('dtype', 'Unknown')}</td>"
            f"<td>{s.get('missing_pct', 0):.2f}%</td><td>{s.get('unique', 0)}</td>"
            f"<td>{s.get('mean', 'N/A')}</td><td>{s.get('std', 'N/A')}</td></tr>"
            for col, s in col_profiles.items()
        )
        html += f'<div class="card"><h2>Column Statistics</h2><table><thead><tr><th>Column</th><th>Type</th><th>Missing %</th><th>Unique</th><th>Mean</th><th>Std</th></tr></thead><tbody>{rows}</tbody></table></div>'

    model_results = report_data.get("model_results", [])
    if model_results:
        problem_type = report_data.get("problem_type", "regression")
        rows = ""
        for r in model_results:
            if not r.get("is_trained"):
                continue
            if problem_type == "regression":
                rows += f"<tr><td><strong>{r['name']}</strong></td><td>{r.get('R2', 'N/A')}</td><td>{r.get('MAE', 'N/A')}</td><td>{r.get('RMSE', 'N/A')}</td><td>{r.get('training_time', 0)}s</td></tr>"
            else:
                rows += f"<tr><td><strong>{r['name']}</strong></td><td>{r.get('F1', 'N/A')}</td><td>{r.get('Accuracy', 'N/A')}</td><td>{r.get('Precision', 'N/A')}</td><td>{r.get('training_time', 0)}s</td></tr>"
        html += f'<div class="card"><h2>Model Performance</h2><table><thead><tr><th>Model</th><th>R2 / F1</th><th>MAE / Accuracy</th><th>RMSE / Precision</th><th>Training Time</th></tr></thead><tbody>{rows}</tbody></table></div>'

    insights = report_data.get("insights", [])
    if insights:
        cards = ""
        for insight in insights:
            color = {"high": "#dc3545", "medium": "#ffc107", "low": "#28a745"}.get(insight.get("priority", "medium"), "#667eea")
            evidence = "<br>".join(insight.get("evidence", []))
            cards += (f'<div class="insight-card" style="border-left-color:{color}">'
                      f"<h3>{insight['title']}</h3><p>{insight['description']}</p>"
                      f'<div class="evidence"><strong>Evidence:</strong><br>{evidence}</div></div>')
        html += f'<div class="card"><h2>Business Insights</h2>{cards}</div>'

    recommendations = report_data.get("recommendations", [])
    if recommendations:
        rows = "".join(
            f"<tr><td><strong>{r['title']}</strong><br><small>{r['description'][:100]}...</small></td>"
            f"<td>{r['impact']}</td><td>{r['effort']}</td><td>{r['category']}</td></tr>"
            for r in recommendations
        )
        html += f'<div class="card"><h2>Recommendations</h2><table><thead><tr><th>Recommendation</th><th>Impact</th><th>Effort</th><th>Category</th></tr></thead><tbody>{rows}</tbody></table></div>'

    html += f'<div class="footer"><p>Report generated by ML Automation Platform</p><p>{generated_at}</p></div></div></body></html>'
    return html


def generate_excel_report(report_data: Dict[str, Any]) -> io.BytesIO:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        overview_df = pd.DataFrame([
            {"Metric": "Rows", "Value": report_data.get("rows", 0)},
            {"Metric": "Columns", "Value": report_data.get("columns", 0)},
            {"Metric": "Missing Percentage", "Value": report_data.get("missing_percentage", 0)},
            {"Metric": "Duplicates", "Value": report_data.get("duplicates", 0)},
            {"Metric": "Generated At", "Value": report_data.get("generated_at", "")},
        ])
        overview_df.to_excel(writer, sheet_name="Data Overview", index=False)

        col_profiles = report_data.get("column_profiles", {})
        if col_profiles:
            pd.DataFrame(col_profiles).T.to_excel(writer, sheet_name="Column Statistics")

        model_results = report_data.get("model_results", [])
        if model_results:
            pd.DataFrame([
                {k: v for k, v in r.items() if k not in ["model", "scaler"]}
                for r in model_results if r.get("is_trained")
            ]).to_excel(writer, sheet_name="Model Results", index=False)

        issues = report_data.get("issues", [])
        if issues:
            pd.DataFrame(issues).to_excel(writer, sheet_name="Data Quality Issues", index=False)

        insights = report_data.get("insights", [])
        if insights:
            pd.DataFrame(insights).to_excel(writer, sheet_name="Insights", index=False)

        recommendations = report_data.get("recommendations", [])
        if recommendations:
            pd.DataFrame(recommendations).to_excel(writer, sheet_name="Recommendations", index=False)

    output.seek(0)
    return output


def generate_json_report(report_data: Dict[str, Any]) -> str:
    return json.dumps(report_data, indent=2, default=str)


def render_sidebar() -> str:
    with st.sidebar:
        st.title("ML Automation")
        st.markdown("---")
        page = st.selectbox("Navigation", PAGES)
        st.markdown("---")

        if st.session_state.data is not None:
            st.subheader("Dataset Info")
            st.metric("Rows", f"{len(st.session_state.data):,}")
            st.metric("Columns", st.session_state.data.shape[1])
            missing_pct = st.session_state.profile.get("missing_percentage", 0) if st.session_state.profile else 0
            st.metric("Missing %", f"{missing_pct:.2f}%")
            if st.session_state.target_column:
                st.success(f"Target: {st.session_state.target_column}")

        if st.button("Reset All Data"):
            reset_session_state()
            st.rerun()

        st.markdown("---")
        st.caption("ML Automation Platform v2.0")

    return page


def show_upload_page() -> None:
    st.title("Data Upload")
    st.markdown(
        "Upload your data, select the target variable, and the platform will guide you "
        "through profiling, cleaning, EDA, feature engineering, model training, "
        "explainability, predictions, and reporting."
    )

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls", "json", "parquet"],
        help="Supported formats: CSV, Excel, JSON, Parquet",
    )

    if uploaded_file is not None:
        with st.spinner("Loading data..."):
            df = load_file(uploaded_file)

        if df is not None and len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)

            st.success(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
            st.subheader("Data Preview")
            st.dataframe(df.head(10), width="stretch")

            st.subheader("Quick Statistics")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Rows", f"{len(df):,}")
            c2.metric("Total Columns", len(df.columns))
            c3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
            c4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

            with st.expander("View All Columns"):
                col_list = pd.DataFrame([{
                    "Column": col,
                    "Type": str(df[col].dtype),
                    "Non-Null": df[col].notna().sum(),
                    "Unique": df[col].nunique(),
                    "Missing %": f"{df[col].isnull().sum() / len(df) * 100:.2f}%",
                } for col in df.columns])
                st.dataframe(col_list, width="stretch")

            st.info("Data loaded. Navigate to Data Quality to analyze the dataset.")

    st.markdown("---")
    st.subheader("Try with Example Dataset")
    example_option = st.selectbox("Select an example dataset", EXAMPLE_DATASETS)

    if st.button("Load Example Dataset"):
        df = get_example_dataset(example_option)
        if len(df) > 0:
            st.session_state.data = df
            st.session_state.profile = profile_data(df)
            st.session_state.issues = analyze_data_quality(df, st.session_state.profile)
            st.success(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
            st.dataframe(df.head(10), width="stretch")

    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader("Select Target Variable")
        df = st.session_state.data

        potential_targets = [
            col for col in df.columns if _name_contains_keyword(col, TARGET_KEYWORDS)
        ]
        if potential_targets:
            st.info(f"Potential targets detected: {', '.join(potential_targets)}")

        target_col = st.selectbox(
            "Target Column",
            df.columns.tolist(),
            index=df.columns.tolist().index(potential_targets[0]) if potential_targets else 0,
        )

        if st.button("Set Target & Detect Problem Type"):
            st.session_state.target_column = target_col
            target_series = df[target_col]

            if pd.api.types.is_numeric_dtype(target_series):
                problem_type = "regression" if target_series.nunique() > 20 else "classification"
            else:
                problem_type = "classification"
            st.session_state.problem_type = problem_type

            if problem_type == "regression":
                st.success("Problem type: Regression")
            else:
                st.success(f"Problem type: Classification ({target_series.nunique()} classes)")
            st.rerun()


def show_quality_page() -> None:
    st.title("Data Quality Analysis")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return

    profile = st.session_state.profile
    issues = st.session_state.issues

    st.subheader("Data Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{profile['rows']:,}")
    c2.metric("Total Columns", profile["columns"])
    c3.metric("Missing Values", f"{profile['missing_percentage']:.2f}%")
    c4.metric("Duplicates", f"{profile['duplicates']:,}")

    st.markdown("---")
    st.subheader("Column Types")
    st.dataframe(pd.DataFrame({
        "Type": ["Numerical", "Categorical", "Datetime"],
        "Count": [len(profile["numerical_columns"]),
                  len(profile["categorical_columns"]),
                  len(profile["datetime_columns"])],
    }), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Data Quality Issues")
    critical = [i for i in issues if i["severity"] == "critical"]
    warning = [i for i in issues if i["severity"] == "warning"]
    info = [i for i in issues if i["severity"] == "info"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Critical", len(critical))
    c2.metric("Warning", len(warning))
    c3.metric("Info", len(info))

    for label, items in [("Critical Issues", critical), ("Warning Issues", warning), ("Informational", info)]:
        if not items:
            continue
        st.markdown(f"#### {label}")
        for issue in items[:15]:
            header = f"{issue['column'] or 'Dataset'} - {issue['description'][:60]}"
            with st.expander(header):
                st.error(issue["description"])
                st.info(f"Recommendation: {issue['recommendation']}")
                st.caption(f"Action: {issue['suggested_action']}")

    st.markdown("---")
    st.subheader("Column Details")
    details = pd.DataFrame([{
        "Column": col,
        "Type": info["dtype"],
        "Missing %": f"{info['missing_pct']:.2f}%",
        "Unique": info["unique"],
        "Unique %": f"{info['unique_pct']:.2f}%",
    } for col, info in profile["column_profiles"].items()])
    st.dataframe(details, width="stretch", hide_index=True)


def _apply_issue_operation(df: pd.DataFrame, issue: Dict[str, Any]) -> Tuple[pd.DataFrame, Optional[str]]:
    col = issue.get("column")
    if issue["suggested_action"] == "exclude" and col and col in df.columns:
        return df.drop(columns=[col]), f"Excluded column: {col}"

    if issue["suggested_action"] != "apply" or not col:
        return df, None

    params = issue.get("action_params", {})
    if issue["category"] == "missing_values":
        method = params.get("method", "median")
        return impute_column(df, col, method), f"Imputed {col} using {method}"

    if issue["category"] == "duplicates":
        initial_len = len(df)
        df = df.drop_duplicates()
        return df, f"Removed {initial_len - len(df)} duplicates"

    if issue["category"] == "impossible_values":
        fix = params.get("fix")
        return _prepare_cleaned(df, col, fix), f"Fixed {col} ({fix})"

    if issue["category"] == "skewness" and params.get("transform") == "log":
        if (df[col] > 0).all():
            df[f"{col}_log"] = np.log(df[col])
            return df, f"Created log transform for {col}"

    return df, None


def show_cleaning_page() -> None:
    st.title("Data Cleaning")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return

    df = st.session_state.data
    issues = st.session_state.issues

    cleaning_options = {}
    for issue in issues:
        if issue["suggested_action"] in ("apply", "exclude"):
            col = issue.get("column")
            key = f"{issue['category']} - {col or 'Dataset'}"
            cleaning_options[key] = {"issue": issue, "selected": False}

    if not cleaning_options:
        st.success("No cleaning operations needed.")
        return

    st.subheader("Cleaning Recommendations")
    for name, option in cleaning_options.items():
        with st.expander(name):
            st.write(f"**Issue:** {option['issue']['description']}")
            st.write(f"**Recommendation:** {option['issue']['recommendation']}")
            option["selected"] = st.checkbox("Apply this recommendation", key=name)

    st.markdown("---")
    if st.button("Apply Selected Cleaning Operations", type="primary"):
        cleaned_df = df.copy()
        applied: List[str] = []
        for option in cleaning_options.values():
            if not option["selected"]:
                continue
            cleaned_df, action = _apply_issue_operation(cleaned_df, option["issue"])
            if action:
                applied.append(action)

        st.session_state.cleaned_data = cleaned_df
        st.success(f"Applied {len(applied)} cleaning operations")
        for action in applied:
            st.markdown(f"- {action}")

        c1, c2 = st.columns(2)
        c1.metric("Before Shape", f"{df.shape[0]} rows, {df.shape[1]} cols")
        c2.metric("After Shape", f"{cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} cols")

        st.markdown("---")
        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(10), width="stretch")


def show_eda_page() -> None:
    st.title("Exploratory Data Analysis")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return

    df = st.session_state.data
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    st.subheader("Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing %", f"{df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.2f}%")
    c4.metric("Duplicates %", f"{df.duplicated().sum() / len(df) * 100:.2f}%")
    c5.metric("Memory (MB)", f"{df.memory_usage(deep=True).sum() / (1024 * 1024):.2f}")

    st.markdown("---")
    st.subheader("Univariate Analysis")
    analysis_type = st.selectbox("Analysis Type", ["Numerical Columns", "Categorical Columns"])

    if analysis_type == "Numerical Columns":
        if not numerical_cols:
            st.info("No numerical columns found.")
        else:
            selected_col = st.selectbox("Select Column", numerical_cols)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(create_histogram(df, selected_col), width="stretch")
            with c2:
                st.plotly_chart(create_boxplot(df, selected_col), width="stretch")

            series = df[selected_col].dropna()
            stats = pd.DataFrame({
                "Statistic": ["Count", "Mean", "Std", "Min", "Q25", "Median", "Q75", "Max", "Skewness", "Kurtosis"],
                "Value": [len(series), round(series.mean(), 4), round(series.std(), 4),
                          round(series.min(), 4), round(series.quantile(0.25), 4),
                          round(series.median(), 4), round(series.quantile(0.75), 4),
                          round(series.max(), 4), round(series.skew(), 4), round(series.kurtosis(), 4)],
            })
            st.dataframe(stats, width="stretch", hide_index=True)
    else:
        if not categorical_cols:
            st.info("No categorical columns found.")
        else:
            selected_col = st.selectbox("Select Column", categorical_cols)
            st.plotly_chart(create_bar_chart(df, selected_col), width="stretch")

            counts = df[selected_col].value_counts()
            st.dataframe(pd.DataFrame({
                "Value": counts.index.astype(str),
                "Count": counts.values,
                "Percentage": (counts.values / len(df) * 100).round(2),
            }), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Correlation Analysis")
    if len(numerical_cols) < 2:
        st.info("Need at least 2 numerical columns for correlation analysis.")
    else:
        fig = create_correlation_heatmap(df)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")

    if st.session_state.target_column:
        st.markdown("---")
        st.subheader("Target Analysis")
        fig1, fig2, is_imbalanced, extra = create_target_analysis(
            df, st.session_state.target_column, st.session_state.problem_type
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig1, width="stretch")
        with c2:
            st.plotly_chart(fig2, width="stretch")

        if st.session_state.problem_type == "classification":
            st.subheader("Class Distribution")
            st.json(extra)
            if is_imbalanced:
                st.warning("Class imbalance detected. Consider stratified sampling, class weights, or SMOTE.")
        else:
            st.subheader("Target Statistics")
            st.json(extra)


def show_feature_engineering_page() -> None:
    st.title("Feature Engineering")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return
    if st.session_state.target_column is None:
        st.warning("Please select a target column first.")
        return

    if st.button("Run Feature Engineering", type="primary"):
        with st.spinner("Engineering features..."):
            result = engineer_features(
                st.session_state.data,
                st.session_state.problem_type,
                st.session_state.target_column,
            )
            st.session_state.engineered_data = result["df"]

            st.success("Feature engineering complete.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Original Features", result["feature_count_original"])
            c2.metric("Engineered Features", result["feature_count_engineered"])
            c3.metric("Features Added", len(result["features_created"]))

            if result["features_created"]:
                st.subheader("Features Created")
                st.dataframe(pd.DataFrame({"Feature": result["features_created"]}),
                             width="stretch", hide_index=True)
            if result["features_removed"]:
                st.subheader("Features Removed")
                st.info(", ".join(result["features_removed"]))

            st.subheader("Engineered Data Preview")
            st.dataframe(result["df"].head(10), width="stretch")


def show_ml_pipeline_page() -> None:
    st.title("ML Pipeline")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return
    if st.session_state.target_column is None:
        st.warning("Please select a target column first.")
        return

    use_cleaned = st.checkbox("Use cleaned data (if available)", value=False)
    use_engineered = st.checkbox("Use engineered features (if available)", value=True)

    if use_engineered and st.session_state.engineered_data is not None:
        data = st.session_state.engineered_data
        data_source = "Engineered Features"
    elif use_cleaned and st.session_state.cleaned_data is not None:
        data = st.session_state.cleaned_data
        data_source = "Cleaned Data"
    else:
        data = st.session_state.data
        data_source = "Original Data"

    st.info(f"Using: {data_source}")

    c1, c2 = st.columns(2)
    with c1:
        test_size = st.slider("Test Size", 0.1, 0.4, DEFAULT_TEST_SIZE, 0.05)
    with c2:
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, DEFAULT_CV_FOLDS)

    fast_mode = st.checkbox("Fast mode (sample up to 10,000 rows for training)", value=True)
    max_rows = 10000 if fast_mode else 0

    if st.button("Train & Compare Models", type="primary"):
        with st.spinner("Training models..."):
            try:
                results = train_models(
                    data, st.session_state.target_column,
                    st.session_state.problem_type, test_size, cv_folds, max_rows,
                )
                st.session_state.model_results = results
                st.success("Model training complete.")
            except Exception as e:
                st.error(f"Error training models: {e}")
                return

    if st.session_state.model_results is None:
        return

    results = st.session_state.model_results
    trained = [r for r in results["results"] if r.get("is_trained")]

    st.markdown("---")
    st.subheader("Model Comparison")
    if trained:
        if results["problem_type"] == "regression":
            best = max(trained, key=lambda x: x.get("R2", 0))
            metric_name, metric_value = "R2", best.get("R2", 0)
        else:
            best = max(trained, key=lambda x: x.get("F1", 0))
            metric_name, metric_value = "F1", best.get("F1", 0)

        st.success(f"Best Model: {best['name']} (Metric: {metric_name} = {metric_value:.4f})")

        c1, c2, c3 = st.columns(3)
        if results["problem_type"] == "regression":
            c1.metric("R2", f"{best.get('R2', 0):.4f}")
            c2.metric("MAE", f"{best.get('MAE', 0):.4f}")
            c3.metric("RMSE", f"{best.get('RMSE', 0):.4f}")
        else:
            c1.metric("F1 Score", f"{best.get('F1', 0):.4f}")
            c2.metric("Accuracy", f"{best.get('Accuracy', 0):.4f}")
            c3.metric("ROC-AUC", f"{best.get('ROC_AUC', 0):.4f}" if best.get("ROC_AUC") else "N/A")

        cv_key = f"CV_{metric_name}_Mean"
        cv_std_key = f"CV_{metric_name}_Std"
        st.caption(f"Training time: {best.get('training_time', 0):.2f}s | "
                   f"CV {metric_name}: {best.get(cv_key, 0):.4f} +/- {best.get(cv_std_key, 0):.4f}")

    st.markdown("---")
    st.subheader("All Models")
    table_rows = []
    for r in results["results"]:
        row = {"Model": r["name"], "Status": "Trained" if r.get("is_trained") else "Failed"}
        for k, v in r.items():
            if k not in ("name", "is_trained", "model", "scaler", "error"):
                row[k] = v
        table_rows.append(row)
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Model Details")
    if trained:
        selected_model = st.selectbox("Select Model", [r["name"] for r in trained])
        selected = next(r for r in trained if r["name"] == selected_model)

        if results["problem_type"] == "regression":
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MAE", selected.get("MAE", 0))
            c2.metric("RMSE", selected.get("RMSE", 0))
            c3.metric("R2", selected.get("R2", 0))
            c4.metric("CV R2", f"{selected.get('CV_R2_Mean', 0):.4f} +/- {selected.get('CV_R2_Std', 0):.4f}")
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", selected.get("Accuracy", 0))
            c2.metric("Precision", selected.get("Precision", 0))
            c3.metric("Recall", selected.get("Recall", 0))
            c4.metric("F1", selected.get("F1", 0))
            if selected.get("ROC_AUC"):
                c5.metric("ROC-AUC", selected["ROC_AUC"])

            if selected.get("confusion_matrix"):
                st.subheader("Confusion Matrix")
                cm = np.array(selected["confusion_matrix"])
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=[f"Pred {i}" for i in range(cm.shape[1])],
                    y=[f"True {i}" for i in range(cm.shape[0])],
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 16},
                ))
                fig_cm.update_layout(height=420, title="Confusion Matrix")
                st.plotly_chart(fig_cm, width="stretch")


def show_tuning_page() -> None:
    st.title("Hyperparameter Tuning")
    if st.session_state.model_results is None:
        st.warning("Please train models first.")
        return

    st.markdown(
        "Optimize model hyperparameters with GridSearchCV, RandomizedSearchCV, or "
        "Optuna. This page provides the reference implementation pattern."
    )

    if st.button("Show Implementation Guide"):
        st.code(
            """
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_:.4f}")
            """,
            language="python",
        )

    st.info(
        "To run tuning on your trained pipeline, pass the parameter grid to "
        "the chosen search class and refit on the stored training data."
    )


def show_explainability_page() -> None:
    st.title("Model Explainability")
    if st.session_state.model_results is None:
        st.warning("Please train models first.")
        return

    trained = [r for r in st.session_state.model_results["results"] if r.get("is_trained")]
    if not trained:
        st.warning("No trained models available.")
        return

    selected_model_name = st.selectbox("Select Model for Explainability", [r["name"] for r in trained])

    if st.button("Generate Explanations", type="primary"):
        with st.spinner("Computing explanations..."):
            try:
                model_index = next(
                    i for i, r in enumerate(st.session_state.model_results["results"])
                    if r["name"] == selected_model_name
                )
                st.session_state.explanations = generate_explanations(
                    st.session_state.model_results, model_index
                )
                st.success("Explanations generated.")
            except Exception as e:
                st.error(f"Error generating explanations: {e}")

    if st.session_state.explanations:
        explanations = st.session_state.explanations

        if "feature_importance" in explanations:
            fi_df = explanations["feature_importance"]
            st.subheader("Feature Importance")
            fig = go.Figure(data=go.Bar(
                x=fi_df["importance"], y=fi_df["feature"],
                orientation="h", marker_color="steelblue",
            ))
            fig.update_layout(
                title="Feature Importance",
                height=400 + len(fi_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(fi_df, width="stretch", hide_index=True)

        if "shap_ranking" in explanations:
            shap_df = pd.DataFrame(explanations["shap_ranking"])
            st.subheader("SHAP Feature Importance")
            fig = go.Figure(data=go.Bar(
                x=shap_df["shap_importance"], y=shap_df["feature"],
                orientation="h", marker_color="coral",
            ))
            fig.update_layout(
                title="SHAP Importance",
                height=400 + len(shap_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig, width="stretch")

        if "permutation_importance" in explanations:
            perm_df = pd.DataFrame(explanations["permutation_importance"])
            st.subheader("Permutation Importance")
            fig = go.Figure(data=go.Bar(
                x=perm_df["importance_mean"], y=perm_df["feature"],
                orientation="h", marker_color="seagreen",
            ))
            fig.update_layout(
                title="Permutation Importance",
                height=400 + len(perm_df) * 20,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig, width="stretch")

        if "top_features" in explanations:
            st.subheader("Top 10 Most Important Features")
            st.dataframe(pd.DataFrame(explanations["top_features"]),
                         width="stretch", hide_index=True)

        if "shap_error" in explanations:
            st.caption(f"SHAP note: {explanations['shap_error']}")


def show_predictions_page() -> None:
    st.title("Predictions")
    if st.session_state.model_results is None:
        st.warning("Please train models first.")
        return

    best = get_best_model(st.session_state.model_results)
    if best is None:
        st.warning("No trained model available.")
        return

    st.success(f"Using model: {best['name']}")

    st.subheader("Single Prediction")
    feature_names = st.session_state.model_results["feature_columns"]
    data = st.session_state.data if st.session_state.data is not None else pd.DataFrame()

    input_data: Dict[str, Any] = {}
    cols = st.columns(3)
    for i, col in enumerate(feature_names[:18]):
        with cols[i % 3]:
            if col in data.columns and len(data[col].dropna()) > 0:
                sample_val = data[col].dropna().sample(1).iloc[0]
                if pd.api.types.is_numeric_dtype(data[col]):
                    input_data[col] = st.number_input(
                        col, value=float(sample_val) if pd.notna(sample_val) else 0.0
                    )
                else:
                    input_data[col] = st.text_input(col, value=str(sample_val))
            else:
                input_data[col] = st.number_input(col, value=0.0)

    if st.button("Make Prediction", type="primary", width="stretch"):
        try:
            result = predict_single(st.session_state.model_results, input_data)
            st.subheader("Prediction Result")

            if st.session_state.problem_type == "regression":
                st.metric("Predicted Value", f"{result['prediction']:,.2f}")
            else:
                st.metric("Prediction", result["prediction"])
                if "probability" in result:
                    st.metric("Probability", f"{result['probability']:.2%}")
                if "risk_category" in result:
                    st.markdown(f"Risk Level: {result['risk_category']}")
                    risk_map = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
                    st.progress(risk_map.get(result["risk_category"], 0.5))

            if "class_probabilities" in result:
                st.subheader("Class Probabilities")
                st.dataframe(pd.DataFrame([
                    {"Class": "Class 0", "Probability": result["class_probabilities"]["class_0"]},
                    {"Class": "Class 1", "Probability": result["class_probabilities"]["class_1"]},
                ]), width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Prediction error: {e}")

    st.markdown("---")
    st.subheader("Batch Prediction")
    st.markdown("Upload a CSV file with new data to make batch predictions.")

    batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
    if batch_file is not None:
        batch_df = load_csv(batch_file)
        if batch_df is not None:
            st.info(f"Uploaded {len(batch_df)} records for prediction")
            if st.button("Run Batch Prediction", type="primary"):
                try:
                    result_df = predict_batch(st.session_state.model_results, batch_df)
                    st.success(f"Batch prediction complete. {len(result_df)} predictions made.")
                    st.dataframe(result_df.head(10), width="stretch")
                    st.download_button(
                        "Download Predictions CSV",
                        result_df.to_csv(index=False),
                        "predictions.csv",
                        "text/csv",
                    )
                except Exception as e:
                    st.error(f"Batch prediction error: {e}")


def show_business_intelligence_page() -> None:
    st.title("Business Intelligence")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return
    if st.session_state.target_column is None:
        st.warning("Please select a target column first.")
        return

    if st.button("Generate Business Insights", type="primary"):
        with st.spinner("Analyzing data for business insights..."):
            try:
                df = (st.session_state.engineered_data
                      or st.session_state.cleaned_data
                      or st.session_state.data)
                bi_results = generate_business_insights(
                    df,
                    st.session_state.target_column,
                    st.session_state.problem_type,
                    st.session_state.model_results["results"]
                    if st.session_state.model_results else [],
                )
                st.session_state.bi_results = bi_results
                st.success("Insights generated.")
            except Exception as e:
                st.error(f"Error generating insights: {e}")

    if st.session_state.bi_results:
        bi = st.session_state.bi_results

        st.subheader("Key Insights")
        for i, insight in enumerate(bi["insights"], 1):
            with st.expander(f"Insight {i}: {insight['title']}"):
                st.markdown(f"**{insight['description']}**")
                if insight.get("evidence"):
                    st.markdown("**Evidence:**")
                    for ev in insight["evidence"]:
                        st.markdown(f"- {ev}")
                st.caption(f"Priority: {insight.get('priority', 'medium')} | "
                           f"Category: {insight.get('category', 'N/A')}")

        st.markdown("---")
        st.subheader("Recommendations")
        for i, rec in enumerate(bi["recommendations"], 1):
            st.markdown(f"### {rec['title']}")
            st.markdown(rec["description"])
            st.caption(f"Impact: {rec['impact']} | Effort: {rec['effort']} | Category: {rec['category']}")
            if rec.get("evidence"):
                for ev in rec["evidence"]:
                    st.markdown(f"- {ev}")

        st.markdown("---")
        st.subheader("Questions Worth Investigating")
        for i, question in enumerate(bi.get("questions", []), 1):
            st.markdown(f"{i}. {question}")

        st.markdown("---")
        st.subheader("Export Insights")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Export as JSON"):
                json_str = json.dumps(bi, indent=2, default=str)
                st.download_button("Download JSON", json_str, "insights.json", "application/json")
        with c2:
            if st.button("Export as HTML"):
                html = generate_html_report({
                    "title": "Business Insights Report",
                    "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "Analysis",
                    "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                })
                st.download_button("Download HTML", html, "insights.html", "text/html")
        with c3:
            if st.button("Export as Excel"):
                excel_buf = generate_excel_report({
                    "title": "Business Insights",
                    "insights": bi["insights"],
                    "recommendations": bi["recommendations"],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                st.download_button(
                    "Download Excel", excel_buf.getvalue(), "insights.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )


def show_reports_page() -> None:
    st.title("Generate Reports")
    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return

    c1, c2 = st.columns(2)
    with c1:
        include_insights = st.checkbox("Business Insights", value=True)
        include_recommendations = st.checkbox("Recommendations", value=True)
        include_model_results = st.checkbox("Model Performance",
                                            value=st.session_state.model_results is not None)
    with c2:
        include_data_quality = st.checkbox("Data Quality Report", value=True)
        include_column_stats = st.checkbox("Column Statistics", value=True)

    report_title = st.text_input("Report Title", value="ML Analysis Report")

    if st.button("Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                report_data: Dict[str, Any] = {
                    "title": report_title,
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_name": "ML Analysis",
                    "rows": len(st.session_state.data),
                    "columns": len(st.session_state.data.columns),
                    "missing_percentage": st.session_state.profile.get("missing_percentage", 0)
                    if st.session_state.profile else 0,
                    "duplicates": st.session_state.profile.get("duplicates", 0)
                    if st.session_state.profile else 0,
                }

                if include_data_quality and st.session_state.issues:
                    report_data["issues"] = st.session_state.issues
                if include_column_stats and st.session_state.profile:
                    report_data["column_profiles"] = st.session_state.profile.get("column_profiles", {})
                if include_model_results and st.session_state.model_results:
                    report_data["model_results"] = [
                        {k: v for k, v in r.items() if k not in ("model", "scaler", "x_train", "x_test", "y_train", "y_test")}
                        for r in st.session_state.model_results["results"]
                    ]
                    report_data["problem_type"] = st.session_state.problem_type
                if include_insights and st.session_state.bi_results:
                    report_data["insights"] = st.session_state.bi_results["insights"]
                if include_recommendations and st.session_state.bi_results:
                    report_data["recommendations"] = st.session_state.bi_results["recommendations"]

                report_format = st.selectbox("Report Format", ["HTML", "Excel", "JSON", "PDF (via HTML)"])
                st.markdown("---")

                if report_format == "HTML":
                    html_report = generate_html_report(report_data)
                    st.download_button(
                        "Download HTML Report", html_report,
                        f"{report_title.replace(' ', '_')}.html", "text/html", type="primary",
                    )
                    st.subheader("Report Preview")
                    try:
                        st.html(html_report[:12000])
                    except (AttributeError, TypeError):
                        st.components.v1.html(html_report[:12000], height=600)

                elif report_format == "Excel":
                    excel_buf = generate_excel_report(report_data)
                    st.download_button(
                        "Download Excel Report", excel_buf.getvalue(),
                        f"{report_title.replace(' ', '_')}.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                    )

                elif report_format == "JSON":
                    json_str = generate_json_report(report_data)
                    st.download_button(
                        "Download JSON Report", json_str,
                        f"{report_title.replace(' ', '_')}.json", "application/json", type="primary",
                    )
                    st.subheader("JSON Preview")
                    st.code(json_str[:2000], language="json")

                else:
                    html_report = generate_html_report(report_data)
                    st.info("Download the HTML file and open it in a browser, then use Ctrl+P (or Cmd+P) to save as PDF.")
                    st.download_button(
                        "Download HTML (convert to PDF)", html_report,
                        f"{report_title.replace(' ', '_')}.html", "text/html", type="primary",
                    )

                st.success("Report generated.")
            except Exception as e:
                st.error(f"Error generating report: {e}")


def main() -> None:
    init_session_state()
    page = render_sidebar()

    page_map: Dict[str, Any] = {
        "Data Upload": show_upload_page,
        "Data Quality": show_quality_page,
        "Data Cleaning": show_cleaning_page,
        "EDA & Visualization": show_eda_page,
        "Feature Engineering": show_feature_engineering_page,
        "ML Pipeline": show_ml_pipeline_page,
        "Hyperparameter Tuning": show_tuning_page,
        "Explainability": show_explainability_page,
        "Predictions": show_predictions_page,
        "Business Intelligence": show_business_intelligence_page,
        "Reports": show_reports_page,
    }

    render_fn = page_map.get(page)
    if render_fn:
        render_fn()


if __name__ == "__main__":
    main()