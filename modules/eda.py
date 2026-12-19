from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================================================
# 1. DESCRIPTIVE STATISTICAL ANALYSIS
# =========================================================

def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute comprehensive descriptive statistics for numerical columns:
    Count, Missing, Mean, Median, Mode, Std, Min, Q1 (25%), Q3 (75%), Max, IQR, Skewness.
    """
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    target_cols = [c for c in columns if c in num_cols] if columns else num_cols

    records = []
    for col in target_cols:
        series = df[col].dropna().astype(float)
        missing = int(df[col].isnull().sum())
        if series.empty:
            records.append({
                "Column": col,
                "Count": 0,
                "Missing": missing,
                "Mean": np.nan,
                "Median": np.nan,
                "Mode": np.nan,
                "Std": np.nan,
                "Min": np.nan,
                "Q1 (25%)": np.nan,
                "Q3 (75%)": np.nan,
                "Max": np.nan,
                "IQR": np.nan,
                "Skewness": np.nan,
            })
            continue

        mode_vals = series.mode(dropna=True)
        mode_val = round(float(mode_vals.iloc[0]), 3) if not mode_vals.empty else np.nan
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))

        records.append({
            "Column": col,
            "Count": int(series.count()),
            "Missing": missing,
            "Mean": round(float(series.mean()), 3),
            "Median": round(float(series.median()), 3),
            "Mode": mode_val,
            "Std": round(float(series.std()), 3) if len(series) > 1 else 0.0,
            "Min": round(float(series.min()), 3),
            "Q1 (25%)": round(q1, 3),
            "Q3 (75%)": round(q3, 3),
            "Max": round(float(series.max()), 3),
            "IQR": round(q3 - q1, 3),
            "Skewness": round(float(series.skew()), 3) if len(series) > 2 else 0.0,
        })

    if not records:
        return pd.DataFrame(
            columns=[
                "Column", "Count", "Missing", "Mean", "Median", "Mode",
                "Std", "Min", "Q1 (25%)", "Q3 (75%)", "Max", "IQR", "Skewness"
            ]
        )
    return pd.DataFrame(records)


def compute_categorical_summary(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute Mode and cardinality summary for categorical/text columns."""
    cat_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
    ]
    target_cols = [c for c in columns if c in cat_cols] if columns else cat_cols

    records = []
    for col in target_cols:
        series = df[col].dropna()
        missing = int(df[col].isnull().sum())
        if series.empty:
            records.append({
                "Column": col,
                "Count": 0,
                "Missing": missing,
                "Unique Values": 0,
                "Mode (Most Frequent)": None,
                "Mode Count": 0,
                "Mode (%)": 0.0,
            })
            continue

        vc = series.value_counts()
        top_val = vc.index[0]
        top_cnt = int(vc.iloc[0])
        top_pct = round((top_cnt / len(series)) * 100, 2)

        records.append({
            "Column": col,
            "Count": int(len(series)),
            "Missing": missing,
            "Unique Values": int(series.nunique()),
            "Mode (Most Frequent)": str(top_val),
            "Mode Count": top_cnt,
            "Mode (%)": top_pct,
        })

    if not records:
        return pd.DataFrame(
            columns=["Column", "Count", "Missing", "Unique Values", "Mode (Most Frequent)", "Mode Count", "Mode (%)"]
        )
    return pd.DataFrame(records)


# =========================================================
# 2. FREQUENCY DISTRIBUTIONS (WITH OPTIONAL DELIMITER SPLIT)
# =========================================================

def compute_frequency_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    dropna: bool = True,
    split_delimiter: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute frequency distribution (Count, Percentage %, Cumulative %) for any column.
    Supports optional delimiter splitting (e.g., ';') for multi-select columns
    without hardcoding any dataset-specific column names.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")

    series = df[column]
    if split_delimiter:
        non_null = series.dropna().astype(str)
        exploded = non_null.str.split(split_delimiter).explode().str.strip()
        exploded = exploded[exploded != ""]
        if exploded.empty:
            return pd.DataFrame(columns=["Value", "Count", "Percentage (%)", "Cumulative (%)"])
        counts = exploded.value_counts()
        total = int(len(exploded))
    else:
        counts = series.value_counts(dropna=dropna)
        total = int(counts.sum())

    if total == 0 or counts.empty:
        return pd.DataFrame(columns=["Value", "Count", "Percentage (%)", "Cumulative (%)"])

    freq_df = counts.head(top_n).reset_index()
    freq_df.columns = ["Value", "Count"]
    freq_df["Value"] = freq_df["Value"].astype(str)
    freq_df["Percentage (%)"] = (freq_df["Count"] / total * 100).round(2)
    freq_df["Cumulative (%)"] = freq_df["Percentage (%)"].cumsum().round(2)
    return freq_df


# =========================================================
# 3. GROUP-BY & AGGREGATION OPERATIONS
# =========================================================

ALLOWED_AGG_FUNCS = ["count", "mean", "median", "sum", "min", "max", "std"]


def perform_groupby_aggregation(
    df: pd.DataFrame,
    group_cols: List[str],
    value_cols: List[str],
    agg_funcs: List[str],
    sort_by_first_metric: bool = True,
    max_groups: int = 200,
) -> pd.DataFrame:
    """
    Perform dynamic GroupBy and Aggregation operations.
    Handles single or multiple grouping columns and aggregation functions safely.
    """
    valid_groups = [c for c in group_cols if c in df.columns]
    if not valid_groups:
        raise ValueError("Please select at least one valid grouping column.")

    valid_funcs = [f for f in agg_funcs if f in ALLOWED_AGG_FUNCS]
    if not valid_funcs:
        raise ValueError(f"Please select valid aggregation functions from {ALLOWED_AGG_FUNCS}.")

    valid_values = [c for c in value_cols if c in df.columns and c not in valid_groups]
    if not valid_values:
        res = df.groupby(valid_groups, dropna=False, observed=True).size().reset_index(name="Row Count")
        if sort_by_first_metric:
            res = res.sort_values(by="Row Count", ascending=False)
        return res.head(max_groups).reset_index(drop=True)

    agg_dict: Dict[str, List[str]] = {}
    for col in valid_values:
        is_num = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        col_funcs = valid_funcs if is_num else [f for f in valid_funcs if f == "count"]
        if col_funcs:
            agg_dict[col] = col_funcs

    if not agg_dict:
        raise ValueError(
            "Selected aggregation functions require numerical target columns. "
            "Choose numerical columns or use 'count'."
        )

    grouped = df.groupby(valid_groups, dropna=True, observed=True).agg(agg_dict)

    if isinstance(grouped.columns, pd.MultiIndex):
        grouped.columns = [f"{col}_{func}" for col, func in grouped.columns]

    result = grouped.reset_index()

    metric_cols = [c for c in result.columns if c not in valid_groups]
    for mc in metric_cols:
        if pd.api.types.is_numeric_dtype(result[mc]):
            result[mc] = result[mc].round(3)

    if sort_by_first_metric and metric_cols:
        result = result.sort_values(by=metric_cols[0], ascending=False, na_position="last")

    return result.head(max_groups).reset_index(drop=True)


# =========================================================
# 4. CORRELATION ANALYSIS
# =========================================================

def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix ('pearson', 'spearman', 'kendall') and
    a ranked table of top correlated feature pairs.
    Gracefully handles insufficient numerical columns or constant columns.
    """
    valid_methods = {"pearson", "spearman", "kendall"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported correlation method '{method}'. Choose from {sorted(valid_methods)}.")

    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    target_cols = [c for c in columns if c in num_cols] if columns else num_cols

    usable_cols = [c for c in target_cols if df[c].nunique(dropna=True) > 1]

    if len(usable_cols) < 2:
        return pd.DataFrame(), pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation", "Abs Correlation", "Strength"])

    corr_matrix = df[usable_cols].corr(method=method).round(4)

    pairs = []
    cols = corr_matrix.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.isna(val):
                continue
            abs_val = abs(float(val))
            if abs_val >= 0.7:
                strength = "Strong"
            elif abs_val >= 0.4:
                strength = "Moderate"
            elif abs_val >= 0.2:
                strength = "Weak"
            else:
                strength = "Very Weak"
            pairs.append({
                "Feature 1": cols[i],
                "Feature 2": cols[j],
                "Correlation": round(float(val), 4),
                "Abs Correlation": round(abs_val, 4),
                "Strength": strength,
            })

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(by="Abs Correlation", ascending=False).reset_index(drop=True)
    else:
        pairs_df = pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation", "Abs Correlation", "Strength"])

    return corr_matrix, pairs_df


# =========================================================
# 5. RELATIONSHIP ANALYSIS BETWEEN TWO SELECTED COLUMNS
# =========================================================

def analyze_column_relationship(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    top_n_categories: int = 15,
) -> Dict[str, object]:
    """
    Dynamically analyze the relationship between any two selected columns:
      - Numerical vs Numerical: Pearson r, Spearman rho, Covariance, Linear fit slope
      - Categorical vs Numerical: Group summary statistics (Count, Mean, Median, Std, Min, Max)
      - Categorical vs Categorical: Cross-tabulation counts & row percentages
    """
    if col_x not in df.columns or col_y not in df.columns:
        raise ValueError("Selected columns must exist in the dataset.")
    if col_x == col_y:
        raise ValueError("Please select two different columns to analyze their relationship.")

    pair_df = df[[col_x, col_y]].dropna()
    if pair_df.empty:
        return {
            "relationship_type": "empty",
            "summary": {"valid_pairs": 0},
            "table": pd.DataFrame(),
            "interpretation": "No non-null pairs available between the two selected columns.",
        }

    x_is_num = pd.api.types.is_numeric_dtype(df[col_x]) and not pd.api.types.is_bool_dtype(df[col_x])
    y_is_num = pd.api.types.is_numeric_dtype(df[col_y]) and not pd.api.types.is_bool_dtype(df[col_y])

    # Case 1: Numerical vs Numerical
    if x_is_num and y_is_num:
        x = pair_df[col_x].astype(float)
        y = pair_df[col_y].astype(float)

        if x.nunique() <= 1 or y.nunique() <= 1:
            return {
                "relationship_type": "numeric_numeric",
                "summary": {"valid_pairs": len(pair_df), "pearson_r": np.nan, "spearman_rho": np.nan},
                "table": pd.DataFrame(),
                "interpretation": "At least one selected column is constant; correlation cannot be computed.",
            }

        pearson_r = float(x.corr(y, method="pearson"))
        spearman_rho = float(x.corr(y, method="spearman"))
        cov = float(x.cov(y))
        slope, intercept = np.polyfit(x, y, 1)

        abs_r = abs(pearson_r)
        direction = "positive" if pearson_r >= 0 else "negative"
        if abs_r >= 0.7:
            level = "strong"
        elif abs_r >= 0.4:
            level = "moderate"
        elif abs_r >= 0.2:
            level = "weak"
        else:
            level = "very weak / negligible"

        summary_table = pd.DataFrame([
            {"Metric": "Valid Paired Records", "Value": len(pair_df)},
            {"Metric": "Pearson Correlation (r)", "Value": round(pearson_r, 4)},
            {"Metric": "Spearman Rank Correlation (rho)", "Value": round(spearman_rho, 4)},
            {"Metric": "Covariance", "Value": round(cov, 4)},
            {"Metric": "Linear Trend Slope", "Value": round(float(slope), 4)},
            {"Metric": "Linear Trend Intercept", "Value": round(float(intercept), 4)},
        ])

        return {
            "relationship_type": "numeric_numeric",
            "summary": {
                "valid_pairs": len(pair_df),
                "pearson_r": round(pearson_r, 4),
                "spearman_rho": round(spearman_rho, 4),
                "covariance": round(cov, 4),
                "slope": round(float(slope), 4),
            },
            "table": summary_table,
            "interpretation": (
                f"There is a {level} {direction} linear correlation "
                f"(r = {pearson_r:.3f}, Spearman = {spearman_rho:.3f}) between '{col_x}' and '{col_y}'."
            ),
        }

    # Case 2: Categorical vs Numerical
    if x_is_num != y_is_num:
        cat_col = col_y if x_is_num else col_x
        num_col = col_x if x_is_num else col_y

        top_cats = pair_df[cat_col].value_counts().head(top_n_categories).index
        sub = pair_df[pair_df[cat_col].isin(top_cats)]

        grp = (
            sub.groupby(cat_col, observed=True)[num_col]
            .agg(Count="count", Mean="mean", Median="median", Std="std", Min="min", Max="max")
            .round(3)
            .sort_values(by="Mean", ascending=False)
            .reset_index()
        )

        highest_cat = grp.iloc[0][cat_col]
        highest_mean = grp.iloc[0]["Mean"]
        lowest_cat = grp.iloc[-1][cat_col]
        lowest_mean = grp.iloc[-1]["Mean"]

        return {
            "relationship_type": "categorical_numeric",
            "categorical_column": cat_col,
            "numerical_column": num_col,
            "summary": {
                "valid_pairs": len(pair_df),
                "categories_shown": len(grp),
                "highest_mean_category": str(highest_cat),
                "highest_mean": float(highest_mean),
                "lowest_mean_category": str(lowest_cat),
                "lowest_mean": float(lowest_mean),
            },
            "table": grp,
            "interpretation": (
                f"Across the top {len(grp)} categories of '{cat_col}', '{highest_cat}' has the highest "
                f"mean '{num_col}' ({highest_mean:.2f}), while '{lowest_cat}' has the lowest ({lowest_mean:.2f})."
            ),
        }

    # Case 3: Categorical vs Categorical (Cross-tabulation)
    top_x = pair_df[col_x].value_counts().head(top_n_categories).index
    top_y = pair_df[col_y].value_counts().head(top_n_categories).index
    sub = pair_df[pair_df[col_x].isin(top_x) & pair_df[col_y].isin(top_y)]

    crosstab_counts = pd.crosstab(sub[col_x], sub[col_y], margins=True, margins_name="Total")
    crosstab_pct = (pd.crosstab(sub[col_x], sub[col_y], normalize="index") * 100).round(2)

    return {
        "relationship_type": "categorical_categorical",
        "summary": {
            "valid_pairs": len(pair_df),
            "rows_shown": len(top_x),
            "cols_shown": len(top_y),
        },
        "table": crosstab_counts,
        "percentage_table": crosstab_pct,
        "interpretation": (
            f"Cross-tabulation between '{col_x}' (top {len(top_x)} values) and "
            f"'{col_y}' (top {len(top_y)} values) across {len(sub):,} matching records."
        ),
    }