from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from modules.loader import COMMON_MISSING_TOKENS


# =========================================================
# 1. MISSING VALUES DETECTION & HANDLING
# =========================================================

def detect_missing_values(
    df: pd.DataFrame,
    include_hidden_tokens: bool = True,
    custom_tokens: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Detect standard NaN missing values and optional hidden text missing tokens
    (e.g., 'unknown', 'N/A', 'missing', 'Not Specified') across all columns.
    """
    tokens = set(COMMON_MISSING_TOKENS)
    if custom_tokens:
        tokens.update(str(t).strip().lower() for t in custom_tokens)

    total_rows = max(len(df), 1)
    records = []

    for col in df.columns:
        nan_count = int(df[col].isnull().sum())
        hidden_count = 0

        if include_hidden_tokens and not pd.api.types.is_numeric_dtype(df[col]):
            non_null = df[col].dropna().astype(str).str.strip().str.lower()
            hidden_count = int(non_null.isin(tokens).sum())

        total_missing = nan_count + hidden_count
        records.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Missing (NaN)": nan_count,
            "Missing (%)": round((nan_count / total_rows) * 100, 2),
            "Hidden Tokens": hidden_count,
            "Total Missing": total_missing,
            "Total Missing (%)": round((total_missing / total_rows) * 100, 2),
        })

    report = pd.DataFrame(records)
    if not report.empty:
        report = report.sort_values(by="Total Missing", ascending=False).reset_index(drop=True)
    return report


def standardize_missing_tokens(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    custom_tokens: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Convert hidden text missing tokens (like 'unknown', 'N/A', 'missing', '?')
    into proper NaN values without mutating the original DataFrame.
    """
    cleaned = df.copy()
    tokens = set(COMMON_MISSING_TOKENS)
    if custom_tokens:
        tokens.update(str(t).strip().lower() for t in custom_tokens)

    target_cols = columns if columns else cleaned.select_dtypes(include=["object", "string"]).columns.tolist()
    converted_per_col: Dict[str, int] = {}
    total_converted = 0

    for col in target_cols:
        if col not in cleaned.columns or pd.api.types.is_numeric_dtype(cleaned[col]):
            continue
        not_null_mask = cleaned[col].notna()
        normalized = cleaned.loc[not_null_mask, col].astype(str).str.strip().str.lower()
        match_idx = normalized[normalized.isin(tokens)].index
        count = len(match_idx)
        if count > 0:
            cleaned.loc[match_idx, col] = np.nan
            converted_per_col[col] = count
            total_converted += count

    summary = {
        "operation": "standardize_missing_tokens",
        "total_converted": total_converted,
        "columns_affected": converted_per_col,
        "rows_before": len(df),
        "rows_after": len(cleaned),
    }
    return cleaned, summary


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
    fill_value: Optional[Union[str, int, float]] = None,
    col_threshold_pct: float = 50.0,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Handle missing values using user-selected strategies:
      - 'drop_rows': drop rows with missing values in selected columns
      - 'drop_columns': drop columns with missing % >= col_threshold_pct
      - 'mean': impute numerical columns with mean
      - 'median': impute numerical columns with median
      - 'mode': impute selected columns with most frequent value
      - 'constant': fill missing values with a user-defined constant
      - 'ffill': forward fill missing values
      - 'bfill': backward fill missing values
    """
    valid_strategies = {
        "drop_rows", "drop_columns", "mean", "median", "mode", "constant", "ffill", "bfill"
    }
    if strategy not in valid_strategies:
        raise ValueError(f"Unsupported strategy '{strategy}'. Choose from {sorted(valid_strategies)}.")

    if strategy == "drop_columns":
        if not 0 <= col_threshold_pct <= 100:
            raise ValueError(
                "Missing value threshold must be between 0 and 100."
            )

    cleaned = df.copy()
    target_cols = [c for c in (columns if columns else cleaned.columns.tolist()) if c in cleaned.columns]
    if not target_cols:
        raise ValueError("No valid columns selected for missing value handling.")

    missing_before = int(cleaned.isnull().sum().sum())
    rows_before, cols_before = cleaned.shape
    affected_cols: List[str] = []
    skipped_cols: List[str] = []

    if strategy == "drop_rows":
        cleaned = cleaned.dropna(subset=target_cols).reset_index(drop=True)
        affected_cols = target_cols

    elif strategy == "drop_columns":
        missing_pct = cleaned[target_cols].isnull().mean() * 100
        cols_to_drop = missing_pct[missing_pct >= col_threshold_pct].index.tolist()
        if cols_to_drop:
            cleaned = cleaned.drop(columns=cols_to_drop)
        affected_cols = cols_to_drop

    elif strategy in ("mean", "median"):
        for col in target_cols:
            if not pd.api.types.is_numeric_dtype(cleaned[col]) or pd.api.types.is_bool_dtype(cleaned[col]):
                skipped_cols.append(col)
                continue
            if cleaned[col].isnull().all():
                skipped_cols.append(col)
                continue
            if cleaned[col].isnull().any():
                val = cleaned[col].mean() if strategy == "mean" else cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(val)
                affected_cols.append(col)

    elif strategy == "mode":
        for col in target_cols:
            if cleaned[col].isnull().all():
                skipped_cols.append(col)
                continue
            if cleaned[col].isnull().any():
                mode_series = cleaned[col].mode(dropna=True)
                if not mode_series.empty:
                    cleaned[col] = cleaned[col].fillna(mode_series.iloc[0])
                    affected_cols.append(col)
                else:
                    skipped_cols.append(col)

    elif strategy == "constant":
        if fill_value is None or (isinstance(fill_value, str) and fill_value == ""):
            raise ValueError("Please provide a non-empty constant fill value.")
        for col in target_cols:
            if cleaned[col].isnull().any():
                if pd.api.types.is_numeric_dtype(cleaned[col]) and not pd.api.types.is_bool_dtype(cleaned[col]):
                    try:
                        val = float(fill_value)
                        cleaned[col] = cleaned[col].fillna(val)
                        affected_cols.append(col)
                    except (ValueError, TypeError):
                        skipped_cols.append(col)
                else:
                    cleaned[col] = cleaned[col].fillna(str(fill_value))
                    affected_cols.append(col)

    elif strategy == "ffill":
        for col in target_cols:
            if cleaned[col].isnull().any():
                cleaned[col] = cleaned[col].ffill()
                affected_cols.append(col)

    elif strategy == "bfill":
        for col in target_cols:
            if cleaned[col].isnull().any():
                cleaned[col] = cleaned[col].bfill()
                affected_cols.append(col)

    missing_after = int(cleaned.isnull().sum().sum())
    summary = {
        "operation": f"handle_missing_{strategy}",
        "strategy": strategy,
        "rows_before": rows_before,
        "rows_after": cleaned.shape[0],
        "rows_removed": rows_before - cleaned.shape[0],
        "cols_before": cols_before,
        "cols_after": cleaned.shape[1],
        "cols_removed": cols_before - cleaned.shape[1],
        "missing_before": missing_before,
        "missing_after": missing_after,
        "missing_resolved": missing_before - missing_after,
        "affected_columns": affected_cols,
        "skipped_columns": skipped_cols,
    }
    return cleaned, summary

# RESET DATA
def reset_dataset(original_df):
    """
    Restore the dataset to its original state.
    """
    return original_df.copy(deep=True)

# =========================================================
# 2. DUPLICATE DETECTION & REMOVAL
# =========================================================

def detect_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Detect exact duplicate rows (subset=None) or subset/near-duplicate rows
    based on user-selected columns.
    """
    valid_subset = [c for c in subset if c in df.columns] if subset else None
    dup_mask = df.duplicated(subset=valid_subset, keep="first")
    dup_count = int(dup_mask.sum())
    total_rows = max(len(df), 1)

    return {
        "duplicate_count": dup_count,
        "duplicate_pct": round((dup_count / total_rows) * 100, 2),
        "subset": valid_subset if valid_subset else "All Columns",
        "sample_duplicates": df.loc[dup_mask].head(20),
    }


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Remove duplicate rows and return (cleaned_df, summary)."""
    valid_subset = [c for c in subset if c in df.columns] if subset else None
    keep_opt = False if keep == "none" else keep
    rows_before = len(df)
    cleaned = df.drop_duplicates(subset=valid_subset, keep=keep_opt).reset_index(drop=True)
    removed = rows_before - len(cleaned)

    summary = {
        "operation": "remove_duplicates",
        "subset": valid_subset if valid_subset else "All Columns",
        "keep": keep,
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "rows_removed": removed,
    }
    return cleaned, summary


# =========================================================
# 3. DATA TYPE CONVERSION & TEXT STANDARDIZATION
# =========================================================

def convert_column_types(
    df: pd.DataFrame,
    type_map: Dict[str, str],
    strip_numeric_noise: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Convert selected columns to target data types:
      - 'numeric' (float)
      - 'integer' (nullable Int64)
      - 'string'
      - 'datetime'
      - 'category'
      - 'boolean'
    Invalid values during numeric/datetime conversion safely become NaN/NaT.
    """
    cleaned = df.copy()
    details: Dict[str, Dict[str, object]] = {}

    for col, target_type in type_map.items():
        if col not in cleaned.columns:
            continue

        old_dtype = str(cleaned[col].dtype)
        nulls_before = int(cleaned[col].isnull().sum())

        if target_type in ("numeric", "integer"):
            series = cleaned[col]
            if not pd.api.types.is_numeric_dtype(series):
                s = series.astype(str).str.strip()
                s = s.replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan, "": np.nan})
                if strip_numeric_noise:
                    # Generic cleanup of currency symbols, commas, and percent signs
                    s = s.str.replace(r"[,$%]", "", regex=True).str.strip()
                converted = pd.to_numeric(s, errors="coerce")
            else:
                converted = pd.to_numeric(series, errors="coerce")

            if target_type == "integer":
                cleaned[col] = converted.round().astype("Int64")
            else:
                cleaned[col] = converted.astype("float64")

        elif target_type == "string":
            mask = cleaned[col].notna()
            cleaned[col] = cleaned[col].astype("object")
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str)

        elif target_type == "datetime":
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")

        elif target_type == "category":
            cleaned[col] = cleaned[col].astype("category")

        elif target_type == "boolean":
            bool_map = {
                "true": True, "yes": True, "y": True, "1": True, "1.0": True,
                "false": False, "no": False, "n": False, "0": False, "0.0": False,
            }
            norm = cleaned[col].astype(str).str.strip().str.lower()
            cleaned[col] = norm.map(bool_map).astype("boolean")

        else:
            raise ValueError(f"Unsupported target type '{target_type}' for column '{col}'.")

        nulls_after = int(cleaned[col].isnull().sum())
        details[col] = {
            "old_type": old_dtype,
            "new_type": str(cleaned[col].dtype),
            "new_nulls_created": max(0, nulls_after - nulls_before),
        }

    summary = {
        "operation": "convert_column_types",
        "columns_converted": details,
    }
    return cleaned, summary


def standardize_text_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    strip_whitespace: bool = True,
    case: str = "none",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Generic text normalization for categorical/string columns:
    trim whitespace and optionally standardize letter casing ('none', 'lower', 'upper', 'title').
    """
    valid_cases = {"none", "lower", "upper", "title"}
    if case not in valid_cases:
        raise ValueError(f"Invalid case option '{case}'. Choose from {sorted(valid_cases)}.")

    cleaned = df.copy()
    target_cols = columns if columns else cleaned.select_dtypes(include=["object", "string"]).columns.tolist()
    affected: List[str] = []

    for col in target_cols:
        if col not in cleaned.columns or pd.api.types.is_numeric_dtype(cleaned[col]):
            continue
        mask = cleaned[col].notna()
        if not mask.any():
            continue
        s = cleaned.loc[mask, col].astype(str)
        if strip_whitespace:
            s = s.str.strip().str.replace(r"\s+", " ", regex=True)
        if case == "lower":
            s = s.str.lower()
        elif case == "upper":
            s = s.str.upper()
        elif case == "title":
            s = s.str.title()
        cleaned.loc[mask, col] = s
        affected.append(col)

    summary = {
        "operation": "standardize_text",
        "strip_whitespace": strip_whitespace,
        "case": case,
        "affected_columns": affected,
    }
    return cleaned, summary


# =========================================================
# 4. OUTLIER DETECTION & HANDLING (IQR METHOD)
# =========================================================

def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    factor: float = 1.5,
) -> pd.DataFrame:
    """
    Detect outliers in numerical columns using the Interquartile Range (IQR) method:
      Lower Bound = Q1 - factor * IQR
      Upper Bound = Q3 + factor * IQR
    """
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    target_cols = [c for c in columns if c in num_cols] if columns else num_cols

    records = []
    for col in target_cols:
        series = df[col].dropna().astype(float)
        if len(series) < 4:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        outlier_mask = (series < lower) | (series > upper)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round((outlier_count / len(series)) * 100, 2)

        records.append({
            "Column": col,
            "Q1": round(q1, 3),
            "Q3": round(q3, 3),
            "IQR": round(iqr, 3),
            "Lower Bound": round(lower, 3),
            "Upper Bound": round(upper, 3),
            "Outlier Count": outlier_count,
            "Outlier (%)": outlier_pct,
        })

    if not records:
        return pd.DataFrame(
            columns=["Column", "Q1", "Q3", "IQR", "Lower Bound", "Upper Bound", "Outlier Count", "Outlier (%)"]
        )
    return pd.DataFrame(records).sort_values(by="Outlier Count", ascending=False).reset_index(drop=True)


def handle_outliers_iqr(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    action: str = "cap",
    factor: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Handle IQR outliers using user-selectable actions:
      - 'cap': clip values to [Lower Bound, Upper Bound] (Winsorization)
      - 'remove': remove rows that contain an outlier in any selected column
      - 'replace_nan': replace outlier values with NaN for later imputation
    """
    valid_actions = {"cap", "remove", "replace_nan"}
    if action not in valid_actions:
        raise ValueError(f"Unsupported outlier action '{action}'. Choose from {sorted(valid_actions)}.")

    cleaned = df.copy()
    num_cols = [
        c for c in cleaned.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(cleaned[c])
    ]
    target_cols = [c for c in columns if c in num_cols] if columns else num_cols

    if not target_cols:
        raise ValueError("No valid numerical columns available for IQR outlier handling.")

    rows_before = len(cleaned)
    affected_per_col: Dict[str, int] = {}
    combined_remove_mask = pd.Series(False, index=cleaned.index)

    for col in target_cols:
        series = cleaned[col].dropna().astype(float)
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        col_mask = cleaned[col].notna() & ((cleaned[col].astype(float) < lower) | (cleaned[col].astype(float) > upper))
        count = int(col_mask.sum())
        if count == 0:
            continue

        affected_per_col[col] = count
        if action == "cap":
            cleaned[col] = cleaned[col].astype(float).clip(lower=lower, upper=upper)
        elif action == "replace_nan":
            cleaned[col] = cleaned[col].astype(float)
            cleaned.loc[col_mask, col] = np.nan
        elif action == "remove":
            combined_remove_mask = combined_remove_mask | col_mask

    if action == "remove":
        cleaned = cleaned.loc[~combined_remove_mask].reset_index(drop=True)

    summary = {
        "operation": f"handle_outliers_iqr_{action}",
        "action": action,
        "factor": factor,
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "rows_removed": rows_before - len(cleaned),
        "outliers_affected_per_column": affected_per_col,
        "total_outliers_affected": sum(affected_per_col.values()),
    }
    return cleaned, summary
