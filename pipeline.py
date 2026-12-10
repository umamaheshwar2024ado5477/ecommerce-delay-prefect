from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, f_oneway, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from prefect import flow, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from prefect.logging import get_run_logger

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CHARTS_DIR = Path("outputs/charts")


# =========================================================
# SECTION 1.2: DATA INGESTION
# =========================================================
@task(name="1.2-data-ingestion", retries=2, retry_delay_seconds=5)
def ingest_kaggle_data(local_csv: str = "data/raw/Train.csv") -> str:
    logger = get_run_logger()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = Path(local_csv)
    if not csv_path.exists():
        logger.info("Local CSV not found at %s. Downloading from Kaggle via kagglehub...", csv_path)
        import kagglehub
        dataset_dir = Path(kagglehub.dataset_download("prachi13/customer-analytics"))
        downloaded_csv = dataset_dir / "Train.csv"
        if not downloaded_csv.exists():
            raise FileNotFoundError(f"Expected Train.csv inside {dataset_dir}")
        shutil.copy2(downloaded_csv, csv_path)

    df = pd.read_csv(csv_path)
    logger.info("Ingested Kaggle E-Commerce Shipping Data: %d rows x %d columns", df.shape[0], df.shape[1])
    logger.info("Columns: %s", list(df.columns))

    staged_path = PROCESSED_DIR / "01_raw_staged.parquet"
    df.to_parquet(staged_path, index=False)

    create_markdown_artifact(
        key="data-ingestion-summary",
        markdown=(
            "### Section 1.2: Data Ingestion Summary\n"
            f"- **Source:** Kaggle (`prachi13/customer-analytics` - `Train.csv`)\n"
            f"- **Rows Ingested:** `{df.shape[0]}`\n"
            f"- **Columns:** `{df.shape[1]}` ({', '.join(df.columns)})\n"
            f"- **Staged Artifact:** `{staged_path}`\n"
        ),
        description="Kaggle dataset ingestion confirmation.",
    )
    return str(staged_path)


# =========================================================
# SECTION 1.3: DATA PRE-PROCESSING
# =========================================================
@task(name="1.3-data-preprocessing")
def preprocess_data(staged_parquet_path: str) -> str:
    logger = get_run_logger()
    df = pd.read_parquet(staged_parquet_path)

    # Standardize target column name (1 = delayed, 0 = on time)
    if "Reached.on.Time_Y.N" in df.columns:
        df = df.rename(columns={"Reached.on.Time_Y.N": "is_delayed"})

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # 1. Display Data Types & Check Missing Values
    dtypes_before = df.dtypes.astype(str)
    missing_before = df.isna().sum()
    logger.info("Missing values BEFORE imputation:\n%s", missing_before.to_string())
    logger.info("Data types:\n%s", dtypes_before.to_string())

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != "is_delayed"
    ]
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # 2. Impute Missing Data for Numeric Columns (Median Imputation)
    num_imputer = SimpleImputer(strategy="median")
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    for col in categorical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    missing_after = df.isna().sum()
    logger.info("Total missing values AFTER imputation: %d", int(missing_after.sum()))

    # 3. Normalize Numeric Features (StandardScaler)
    scaler = StandardScaler()
    scaled_vals = scaler.fit_transform(df[numeric_cols])
    for idx, col in enumerate(numeric_cols):
        df[f"{col}_scaled"] = np.round(scaled_vals[:, idx], 4)

    # 4. Build Summary Statistics + Dtypes + Missing Audit Table
    desc = df[numeric_cols + ["is_delayed"]].describe().T.reset_index()
    desc = desc.rename(columns={"index": "column_name"})

    audit_df = pd.DataFrame({
        "column_name": df.columns,
        "data_type": [str(df[c].dtype) for c in df.columns],
        "missing_before": [int(missing_before.get(c, 0)) for c in df.columns],
        "missing_after": [int(missing_after.get(c, 0)) for c in df.columns],
    })

    summary_df = audit_df.merge(desc, on="column_name", how="left").round(4)
    # Replace NaN with None for clean JSON serialization in Prefect Table Artifact
    summary_records = summary_df.where(pd.notna(summary_df), None).to_dict(orient="records")

    create_table_artifact(
        key="preprocessing-summary",
        table=summary_records,
        description="Section 1.3: Data types, missing value audit (before/after median imputation), and summary statistics.",
    )

    out_path = PROCESSED_DIR / "02_preprocessed.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Saved preprocessed dataset to %s (%d rows x %d cols)", out_path, df.shape[0], df.shape[1])
    return str(out_path)


# =========================================================
# SECTION 1.4: EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================
def _cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    ct = pd.crosstab(x, y)
    chi2, p_val, _, _ = chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0
    return float(v), float(p_val)


@task(name="1.4-exploratory-data-analysis")
def run_eda_and_feature_engineering(preprocessed_parquet_path: str) -> dict:
    logger = get_run_logger()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(preprocessed_parquet_path)

    target_col = "is_delayed"
    raw_numeric_cols = [
        "Customer_care_calls",
        "Customer_rating",
        "Cost_of_the_Product",
        "Prior_purchases",
        "Discount_offered",
        "Weight_in_gms",
    ]
    categorical_cols = [
        "Warehouse_block",
        "Mode_of_Shipment",
        "Product_importance",
        "Gender",
    ]

    # 1. Correlation Coefficients (Numeric & Categorical)
    corr_rows = []
    for col in raw_numeric_cols:
        pearson_r = df[col].corr(df[target_col], method="pearson")
        spearman_r, _ = spearmanr(df[col], df[target_col])
        groups = [df.loc[df[target_col] == val, col] for val in sorted(df[target_col].unique())]
        f_stat, anova_p = f_oneway(*groups)
        corr_rows.append({
            "feature": col,
            "feature_type": "numeric",
            "pearson_r": round(float(pearson_r), 4),
            "spearman_r": round(float(spearman_r), 4),
            "anova_f_or_cramers_v": round(float(f_stat), 4),
            "p_value": round(float(anova_p), 6),
        })

    for col in categorical_cols:
        v_val, p_val = _cramers_v(df[col], df[target_col])
        corr_rows.append({
            "feature": col,
            "feature_type": "categorical",
            "pearson_r": None,
            "spearman_r": None,
            "anova_f_or_cramers_v": round(v_val, 4),
            "p_value": round(p_val, 6),
        })

    corr_df = pd.DataFrame(corr_rows)
    create_table_artifact(
        key="eda-correlations",
        table=corr_df.where(pd.notna(corr_df), None).to_dict(orient="records"),
        description="Section 1.4: Numeric (Pearson, Spearman, ANOVA F) and Categorical (Cramer's V) associations with delivery delay.",
    )

    # 2. Binning Continuous Features
    df_eda = df.copy()
    df_eda["weight_bin"] = pd.qcut(
        df_eda["Weight_in_gms"], q=4, labels=["Light", "Medium", "Heavy", "Very_Heavy"]
    )
    df_eda["cost_bin"] = pd.qcut(
        df_eda["Cost_of_the_Product"], q=3, labels=["Budget", "Standard", "Premium"]
    )
    df_eda["discount_bin"] = pd.cut(
        df_eda["Discount_offered"],
        bins=[-1, 10, 25, 100],
        labels=["Low_0_10", "Moderate_11_25", "High_26_plus"],
    )

    # 3. Encoding (Ordinal + One-Hot)
    importance_map = {"low": 0, "medium": 1, "high": 2}
    df_eda["Product_importance_ord"] = (
        df_eda["Product_importance"].str.lower().map(importance_map).fillna(1).astype(int)
    )
    ohe_cols = ["Warehouse_block", "Mode_of_Shipment", "Gender"]
    df_encoded = pd.get_dummies(df_eda, columns=ohe_cols, drop_first=False, dtype=int)

    for bin_col in ["weight_bin", "cost_bin", "discount_bin"]:
        df_encoded[bin_col] = df_encoded[bin_col].astype(str)

    # 4. Feature Importance (Random Forest + Mutual Information)
    scaled_cols = [f"{c}_scaled" for c in raw_numeric_cols]
    ohe_feature_cols = [
        c for c in df_encoded.columns
        if any(c.startswith(prefix + "_") for prefix in ohe_cols)
    ]
    model_features = scaled_cols + ["Product_importance_ord"] + ohe_feature_cols

    X = df_encoded[model_features]
    y = df_encoded[target_col].astype(int)

    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    mi_scores = mutual_info_classif(X, y, random_state=42)

    feat_imp_df = pd.DataFrame({
        "feature": model_features,
        "rf_importance": np.round(rf.feature_importances_, 4),
        "mutual_info": np.round(mi_scores, 4),
    }).sort_values("rf_importance", ascending=False).reset_index(drop=True)

    create_table_artifact(
        key="eda-feature-importance",
        table=feat_imp_df.to_dict(orient="records"),
        description="Section 1.4: Feature importance ranked by Random Forest and Mutual Information.",
    )

    # 5. Univariate & Bivariate Visualizations
    sns.set_theme(style="whitegrid")
    chart_files = []

    def _save_chart(fig, name: str):
        out_file = CHARTS_DIR / name
        fig.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
        chart_files.append(str(out_file))

    # Chart 1: Univariate numeric & target distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.countplot(x=target_col, data=df_eda, ax=axes[0], palette="Set2")
    axes[0].set_title("Univariate: Target (0=On Time, 1=Delayed)")
    sns.histplot(df_eda["Weight_in_gms"], bins=30, kde=True, ax=axes[1], color="steelblue")
    axes[1].set_title("Univariate: Weight in Grams")
    sns.histplot(df_eda["Discount_offered"], bins=30, kde=True, ax=axes[2], color="coral")
    axes[2].set_title("Univariate: Discount Offered (%)")
    _save_chart(fig, "01_univariate_distributions.png")

    # Chart 2: Univariate categorical counts
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.countplot(x="Mode_of_Shipment", data=df_eda, ax=axes[0], palette="viridis")
    axes[0].set_title("Univariate: Mode of Shipment")
    sns.countplot(x="Warehouse_block", data=df_eda, ax=axes[1], palette="magma")
    axes[1].set_title("Univariate: Warehouse Block")
    _save_chart(fig, "02_univariate_categoricals.png")

    # Chart 3: Bivariate correlation heatmap
    num_corr = df[raw_numeric_cols + [target_col]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(num_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Bivariate: Numeric Correlation Heatmap")
    _save_chart(fig, "03_bivariate_correlation_heatmap.png")

    # Chart 4: Bivariate boxplots vs target
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(x=target_col, y="Discount_offered", data=df_eda, ax=axes[0], palette="Set1")
    axes[0].set_title("Bivariate: Discount Offered vs Delay")
    sns.boxplot(x=target_col, y="Weight_in_gms", data=df_eda, ax=axes[1], palette="Set2")
    axes[1].set_title("Bivariate: Weight vs Delay")
    _save_chart(fig, "04_bivariate_boxplots_vs_delay.png")

    # Chart 5: Bivariate delay rate by binned discount & shipment mode
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(x="discount_bin", y=target_col, data=df_eda, ax=axes[0], palette="Reds")
    axes[0].set_title("Bivariate: Delay Rate by Discount Bin")
    axes[0].set_ylabel("Delay Rate")
    sns.barplot(x="Mode_of_Shipment", y=target_col, data=df_eda, ax=axes[1], palette="Blues")
    axes[1].set_title("Bivariate: Delay Rate by Shipment Mode")
    axes[1].set_ylabel("Delay Rate")
    _save_chart(fig, "05_bivariate_delay_rates.png")

    # Chart 6: Feature importance bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x="rf_importance", y="feature", data=feat_imp_df.head(12), ax=ax, palette="crest")
    ax.set_title("Top 12 Feature Importances (Random Forest)")
    _save_chart(fig, "06_feature_importance.png")

    encoded_path = PROCESSED_DIR / "03_eda_encoded.parquet"
    df_encoded.to_parquet(encoded_path, index=False)

    top_feature = feat_imp_df.iloc[0]["feature"]
    top_imp = feat_imp_df.iloc[0]["rf_importance"]
    delay_rate = round(float(df_eda[target_col].mean() * 100), 2)

    create_markdown_artifact(
        key="eda-summary-report",
        markdown=(
            "### Section 1.4: EDA Summary Report\n"
            f"- **Overall Delay Rate:** `{delay_rate}%`\n"
            f"- **Top Predictor (Random Forest):** `{top_feature}` (`importance={top_imp}`)\n"
            f"- **Encoded Dataset Shape:** `{df_encoded.shape[0]} rows x {df_encoded.shape[1]} cols`\n"
            f"- **Charts Generated ({len(chart_files)}):** `{', '.join(chart_files)}`\n"
        ),
        description="Key findings from EDA, binning, encoding, and feature importance.",
    )

    logger.info("EDA complete. Saved encoded dataset to %s and %d charts to %s", encoded_path, len(chart_files), CHARTS_DIR)
    return {
        "encoded_dataset": str(encoded_path),
        "charts_generated": chart_files,
        "top_feature": top_feature,
    }


# =========================================================
# PREFECT FLOW (SECTIONS 1.2 -> 1.4)
# =========================================================
@flow(name="ecommerce-delivery-delay-pipeline", log_prints=True)
def ecommerce_delivery_delay_pipeline():
    staged_path = ingest_kaggle_data()
    preprocessed_path = preprocess_data(staged_path)
    eda_results = run_eda_and_feature_engineering(preprocessed_path)
    print("Pipeline finished successfully:", eda_results)
    return eda_results


if __name__ == "__main__":
    ecommerce_delivery_delay_pipeline()
