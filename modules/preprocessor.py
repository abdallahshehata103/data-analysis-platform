from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


# =========================================================
# 1. PREPROCESSING READINESS CHECK
# =========================================================

def get_preprocessing_readiness(df: pd.DataFrame, max_ohe_cardinality: int = 50) -> Dict[str, object]:
    """
    Inspect the current dataset and summarize what is available for preprocessing:
    missing counts, numerical columns for scaling, and categorical columns for encoding.
    """
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    cat_cols = [
        c for c in df.columns
        if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]

    low_card_cats = [c for c in cat_cols if df[c].nunique(dropna=True) <= max_ohe_cardinality]
    high_card_cats = [c for c in cat_cols if df[c].nunique(dropna=True) > max_ohe_cardinality]
    total_missing = int(df.isnull().sum().sum())

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_missing": total_missing,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "low_cardinality_categoricals": low_card_cats,
        "high_cardinality_categoricals": high_card_cats,
        "is_ml_ready": (total_missing == 0 and len(cat_cols) == 0 and len(num_cols) > 0),
    }


# =========================================================
# 2. MISSING DATA HANDLING (SCIKIT-LEARN SIMPLEIMPUTER)
# =========================================================

def impute_missing_data(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    numeric_fill_value: float = 0.0,
    categorical_fill_value: str = "Missing",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Configurable missing data imputation using scikit-learn SimpleImputer.
      - numeric_strategy: 'mean', 'median', 'most_frequent', 'constant', 'none'
      - categorical_strategy: 'most_frequent', 'constant', 'none'
    Does not mutate the input DataFrame.
    """
    valid_num = {"mean", "median", "most_frequent", "constant", "none"}
    valid_cat = {"most_frequent", "constant", "none"}

    if numeric_strategy not in valid_num:
        raise ValueError(f"Invalid numeric_strategy '{numeric_strategy}'. Choose from {sorted(valid_num)}.")
    if categorical_strategy not in valid_cat:
        raise ValueError(f"Invalid categorical_strategy '{categorical_strategy}'. Choose from {sorted(valid_cat)}.")

    processed = df.copy()
    target_cols = [c for c in (columns if columns else processed.columns.tolist()) if c in processed.columns]
    if not target_cols:
        raise ValueError("No valid columns selected for missing data imputation.")

    missing_before = int(processed.isnull().sum().sum())
    imputed_num: List[str] = []
    imputed_cat: List[str] = []
    skipped_cols: List[str] = []

    for col in target_cols:
        if not processed[col].isnull().any():
            continue
        if processed[col].isnull().all():
            skipped_cols.append(col)
            continue

        is_num = pd.api.types.is_numeric_dtype(processed[col]) and not pd.api.types.is_bool_dtype(processed[col])

        if is_num:
            if numeric_strategy == "none":
                continue
            if numeric_strategy == "constant":
                imputer = SimpleImputer(strategy="constant", fill_value=numeric_fill_value)
            else:
                imputer = SimpleImputer(strategy=numeric_strategy)
            values = processed[[col]].astype(float)
            processed[col] = imputer.fit_transform(values).ravel()
            imputed_num.append(col)
        else:
            if categorical_strategy == "none":
                continue
            if pd.api.types.is_datetime64_any_dtype(processed[col]):
                skipped_cols.append(col)
                continue
            if categorical_strategy == "constant":
                imputer = SimpleImputer(strategy="constant", fill_value=str(categorical_fill_value))
            else:
                imputer = SimpleImputer(strategy=categorical_strategy)
            col_obj = processed[[col]].astype("object")
            processed[col] = imputer.fit_transform(col_obj).ravel()
            imputed_cat.append(col)

    missing_after = int(processed.isnull().sum().sum())
    summary = {
        "operation": "impute_missing_data",
        "numeric_strategy": numeric_strategy,
        "categorical_strategy": categorical_strategy,
        "imputed_numerical_columns": imputed_num,
        "imputed_categorical_columns": imputed_cat,
        "skipped_columns": skipped_cols,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "missing_resolved": missing_before - missing_after,
    }
    return processed, summary


# =========================================================
# 3. LABEL ENCODING
# =========================================================

def apply_label_encoding(
    df: pd.DataFrame,
    columns: List[str],
    missing_policy: str = "preserve",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Apply scikit-learn LabelEncoder to user-selected categorical columns.
      - missing_policy='preserve': keep NaN as <NA> (nullable Int64) so missingness is not fabricated.
      - missing_policy='encode_as_missing': treat NaN as a 'Missing' label before encoding.
    Returns (processed_df, summary) including exact label-to-integer mappings.
    """
    if missing_policy not in {"preserve", "encode_as_missing"}:
        raise ValueError("missing_policy must be 'preserve' or 'encode_as_missing'.")

    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        raise ValueError("Please select at least one valid column for Label Encoding.")

    processed = df.copy()
    mappings: Dict[str, Dict[str, int]] = {}
    encoded_cols: List[str] = []
    skipped_cols: List[str] = []

    for col in valid_cols:
        if processed[col].isnull().all():
            skipped_cols.append(col)
            continue

        le = LabelEncoder()

        if missing_policy == "encode_as_missing" or not processed[col].isnull().any():
            series_str = processed[col].fillna("Missing").astype(str)
            encoded_vals = le.fit_transform(series_str)
            processed[col] = pd.Series(encoded_vals, index=processed.index, dtype="int64")
        else:
            not_null_mask = processed[col].notna()
            non_null_str = processed.loc[not_null_mask, col].astype(str)
            encoded_vals = le.fit_transform(non_null_str)
            new_series = pd.Series(pd.NA, index=processed.index, dtype="Int64")
            new_series.loc[not_null_mask] = encoded_vals
            processed[col] = new_series

        classes = le.classes_.tolist()
        mappings[col] = {str(label): int(idx) for idx, label in enumerate(classes[:200])}
        encoded_cols.append(col)

    summary = {
        "operation": "label_encoding",
        "missing_policy": missing_policy,
        "encoded_columns": encoded_cols,
        "skipped_columns": skipped_cols,
        "mappings": mappings,
    }
    return processed, summary


# =========================================================
# 4. ONE-HOT ENCODING
# =========================================================

def apply_one_hot_encoding(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = False,
    dummy_na: bool = False,
    max_cardinality: int = 50,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Apply One-Hot Encoding (pd.get_dummies) to user-selected categorical columns.
    Includes a high-cardinality safeguard so selecting ID or multi-select columns
    does not accidentally explode column count and exhaust memory.
    """
    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        raise ValueError("Please select at least one valid column for One-Hot Encoding.")

    processed = df.copy()
    cols_before = processed.shape[1]

    cols_to_encode: List[str] = []
    skipped_high_card: Dict[str, int] = {}

    for col in valid_cols:
        n_unique = int(processed[col].nunique(dropna=True))
        if n_unique > max_cardinality:
            skipped_high_card[col] = n_unique
        else:
            cols_to_encode.append(col)

    if not cols_to_encode:
        raise ValueError(
            f"All selected columns exceed the max cardinality limit ({max_cardinality} unique values): "
            f"{skipped_high_card}. Use Label Encoding or increase the limit if intended."
        )

    existing_cols = set(processed.columns)
    processed = pd.get_dummies(
        processed,
        columns=cols_to_encode,
        drop_first=drop_first,
        dummy_na=dummy_na,
        dtype=int,
    )
    new_cols = [c for c in processed.columns if c not in existing_cols]

    summary = {
        "operation": "one_hot_encoding",
        "encoded_columns": cols_to_encode,
        "drop_first": drop_first,
        "dummy_na": dummy_na,
        "cols_before": cols_before,
        "cols_after": processed.shape[1],
        "new_columns_count": len(new_cols),
        "new_columns": new_cols,
        "skipped_high_cardinality": skipped_high_card,
    }
    return processed, summary


# =========================================================
# 5. FEATURE SCALING (STANDARDSCALER & MINMAXSCALER)
# =========================================================

def apply_scaling(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "standard",
    feature_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Scale user-selected numerical columns using:
      - 'standard': StandardScaler (mean = 0, std = 1)
      - 'minmax': MinMaxScaler (rescaled to feature_range, default [0, 1])
    Preserves NaN values safely and returns a before/after comparison table.
    """
    valid_methods = {"standard", "minmax"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported scaling method '{method}'. Choose from {sorted(valid_methods)}.")

    if method == "minmax" and feature_range[0] >= feature_range[1]:
        raise ValueError("MinMaxScaler feature_range minimum must be strictly less than maximum.")

    processed = df.copy()
    num_cols = [
        c for c in processed.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(processed[c])
    ]
    target_cols = [c for c in columns if c in num_cols]
    skipped_non_num = [c for c in columns if c not in num_cols]

    if not target_cols:
        raise ValueError("Please select at least one valid numerical column for scaling.")

    usable_cols: List[str] = []
    skipped_all_null: List[str] = []
    constant_cols: List[str] = []

    for col in target_cols:
        if processed[col].isnull().all():
            skipped_all_null.append(col)
            continue
        if processed[col].nunique(dropna=True) <= 1:
            constant_cols.append(col)
        usable_cols.append(col)

    if not usable_cols:
        raise ValueError("Selected numerical columns contain only missing values and cannot be scaled.")

    before_stats = {}
    for col in usable_cols:
        s = processed[col].dropna().astype(float)
        before_stats[col] = {
            "Mean Before": round(float(s.mean()), 3),
            "Std Before": round(float(s.std()), 3) if len(s) > 1 else 0.0,
            "Min Before": round(float(s.min()), 3),
            "Max Before": round(float(s.max()), 3),
        }

    scaler = StandardScaler() if method == "standard" else MinMaxScaler(feature_range=feature_range)

    data_float = processed[usable_cols].astype(float)
    scaled_values = scaler.fit_transform(data_float)
    for idx, col in enumerate(usable_cols):
        processed[col] = scaled_values[:, idx]

    comparison_rows = []
    for col in usable_cols:
        s_after = processed[col].dropna().astype(float)
        row = {"Column": col, **before_stats[col]}
        row.update({
            "Mean After": round(float(s_after.mean()), 3),
            "Std After": round(float(s_after.std()), 3) if len(s_after) > 1 else 0.0,
            "Min After": round(float(s_after.min()), 3),
            "Max After": round(float(s_after.max()), 3),
        })
        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)

    summary = {
        "operation": f"scaling_{method}",
        "method": "StandardScaler" if method == "standard" else "MinMaxScaler",
        "feature_range": feature_range if method == "minmax" else None,
        "scaled_columns": usable_cols,
        "skipped_non_numeric": skipped_non_num,
        "skipped_all_null": skipped_all_null,
        "constant_columns": constant_cols,
        "comparison": comparison_df,
    }
    return processed, summary


def apply_standard_scaler(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Convenience wrapper for StandardScaler."""
    return apply_scaling(df, columns=columns, method="standard")


def apply_minmax_scaler(
    df: pd.DataFrame,
    columns: List[str],
    feature_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Convenience wrapper for MinMaxScaler."""
    return apply_scaling(df, columns=columns, method="minmax", feature_range=feature_range)