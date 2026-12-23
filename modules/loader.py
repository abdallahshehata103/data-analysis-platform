import io
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")

COMMON_MISSING_TOKENS = {
    "", "na", "n/a", "nan", "null", "none", "?", "-", "--",
    "missing", "unknown", "unknown_category", "not specified", "xx"
}


def get_file_extension(filename: str) -> str:
    return os.path.splitext(filename.lower())[1]


def get_excel_sheet_names(source: Union[str, bytes, io.BytesIO]) -> List[str]:
    """Return all sheet names from an Excel file path or bytes."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    excel_file = pd.ExcelFile(source)
    return list(excel_file.sheet_names)


def detect_default_data_sheet(source: Union[str, bytes, io.BytesIO]) -> Tuple[List[str], str]:
    """
    Inspect all sheets in an Excel file and return (sheet_names, best_default_sheet).
    Picks the sheet with the most data cells (main dataset sheet instead of dictionary/notes).
    """
    raw_bytes = source if isinstance(source, bytes) else None
    sheet_names = get_excel_sheet_names(raw_bytes if raw_bytes is not None else source)
    if len(sheet_names) <= 1:
        return sheet_names, sheet_names[0]

    best_sheet = sheet_names[0]
    best_score = -1
    excel_file = pd.ExcelFile(io.BytesIO(raw_bytes) if raw_bytes is not None else source)
    for name in sheet_names:
        try:
            preview = pd.read_excel(excel_file, sheet_name=name)
            score = preview.shape[0] * max(preview.shape[1], 1)
            if score > best_score:
                best_score = score
                best_sheet = name
        except Exception:
            continue
    return sheet_names, best_sheet


def load_dataset(
    source: Union[str, bytes, io.BytesIO],
    filename: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Dynamically load a CSV or Excel dataset with encoding fallback and clear error handling.
    Does not hardcode any dataset-specific column logic.
    """
    ext = get_file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Please upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )

    try:
        if ext == ".csv":
            df = _read_csv_with_fallback(source)
        else:
            buf = io.BytesIO(source) if isinstance(source, bytes) else source
            target_sheet = sheet_name if sheet_name is not None else 0
            df = pd.read_excel(buf, sheet_name=target_sheet)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file is empty.")
    except Exception as exc:
        raise ValueError(f"Failed to read '{filename}': {exc}") from exc

    if df is None or df.empty or df.shape[1] == 0:
        raise ValueError("The selected dataset/sheet contains no data.")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def _read_csv_with_fallback(source: Union[str, bytes, io.BytesIO]) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    last_err = None
    for enc in encodings:
        try:
            if isinstance(source, bytes):
                return pd.read_csv(io.BytesIO(source), encoding=enc, low_memory=False)
            elif isinstance(source, io.BytesIO):
                source.seek(0)
                return pd.read_csv(source, encoding=enc, low_memory=False)
            else:
                return pd.read_csv(source, encoding=enc, low_memory=False)
        except UnicodeDecodeError as err:
            last_err = err
            continue
    raise ValueError(f"Could not decode CSV file with standard encodings: {last_err}")


def classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Automatically classify columns into numerical, categorical, datetime, and boolean."""
    numerical = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    boolean_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    categorical = [
        c for c in df.columns
        if c not in numerical and c not in datetime_cols and c not in boolean_cols
    ]
    return {
        "numerical": numerical,
        "categorical": categorical,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
    }


def detect_column_type_suggestions(df: pd.DataFrame, sample_limit: int = 5000) -> pd.DataFrame:
    """
    Bonus Feature: Automatic data type detection.
    Finds object/string columns that are mostly numeric or mostly datetime values.
    """
    if (
        isinstance(sample_limit, (bool, np.bool_))
        or not isinstance(sample_limit, (int, np.integer))
        or sample_limit < 1
    ):
        raise ValueError("sample_limit must be a positive integer.")

    suggestions = []
    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in text_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        sample = non_null.sample(min(len(non_null), sample_limit), random_state=42)
        cleaned_str = sample.astype(str).str.strip()

        num_converted = pd.to_numeric(cleaned_str, errors="coerce")
        num_ratio = float(num_converted.notna().mean())
        if num_ratio >= 0.80:
            suggestions.append({
                "Column": col,
                "Current Type": str(df[col].dtype),
                "Suggested Type": "numeric",
                "Match Ratio (%)": round(num_ratio * 100, 2),
                "Reason": "Contains mostly numeric values stored as text (likely mixed with missing tokens or spaces)."
            })
            continue

        if cleaned_str.str.len().median() >= 6:
            try:
                dt_converted = pd.to_datetime(cleaned_str, errors="coerce", format="mixed")
                dt_ratio = float(dt_converted.notna().mean())
                if dt_ratio >= 0.80:
                    suggestions.append({
                        "Column": col,
                        "Current Type": str(df[col].dtype),
                        "Suggested Type": "datetime",
                        "Match Ratio (%)": round(dt_ratio * 100, 2),
                        "Reason": "Contains date/time formatted values stored as text."
                    })
            except Exception:
                pass

    if not suggestions:
        return pd.DataFrame(columns=["Column", "Current Type", "Suggested Type", "Match Ratio (%)", "Reason"])
    return pd.DataFrame(suggestions)


def get_dataset_overview(df: pd.DataFrame) -> Dict[str, object]:
    """Return core Data Explorer overview metrics & tables."""
    col_groups = classify_columns(df)
    total_cells = int(df.shape[0] * df.shape[1])
    total_missing = int(df.isnull().sum().sum())
    missing_pct = round((total_missing / total_cells * 100), 2) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)

    schema_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Missing Count": df.isnull().sum().values,
        "Missing (%)": (df.isnull().mean() * 100).round(2).values,
        "Unique Values": df.nunique(dropna=True).values,
    })

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_columns": col_groups["numerical"],
        "categorical_columns": col_groups["categorical"],
        "datetime_columns": col_groups["datetime"],
        "boolean_columns": col_groups["boolean"],
        "total_missing": total_missing,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "memory_mb": memory_mb,
        "schema": schema_df,
    }


def get_descriptive_statistics(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return numerical and categorical descriptive statistics safely."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    num_stats = df[num_cols].describe().T.round(3) if num_cols else pd.DataFrame()
    cat_stats = df[cat_cols].astype("object").describe().T if cat_cols else pd.DataFrame()
    return num_stats, cat_stats


def generate_data_quality_report(df: pd.DataFrame) -> Dict[str, object]:
    """
    Bonus Feature: Automatic Data Quality Report.
    Identifies missing cells, hidden missing tokens, duplicates, constant columns,
    all-null columns, high-cardinality columns, and computes a 0-100 quality score.
    """
    overview = get_dataset_overview(df)
    total_rows = max(overview["rows"], 1)

    all_null_cols = [c for c in df.columns if df[c].isnull().all()]
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    high_cardinality_cols = [
        c for c in overview["categorical_columns"]
        if df[c].nunique(dropna=True) > 50
    ]

    hidden_tokens = {}
    for col in overview["categorical_columns"]:
        norm = df[col].dropna().astype(str).str.strip().str.lower()
        cnt = int(norm.isin(COMMON_MISSING_TOKENS).sum())
        if cnt > 0:
            hidden_tokens[col] = cnt

    type_suggestions = detect_column_type_suggestions(df)

    missing_penalty = min(overview["missing_pct"] * 0.6, 40.0)
    dup_pct = (overview["duplicate_rows"] / total_rows) * 100
    dup_penalty = min(dup_pct * 2.0, 20.0)
    type_penalty = min(len(type_suggestions) * 4.0, 20.0)
    hidden_penalty = min(len(hidden_tokens) * 1.5, 15.0)
    constant_penalty = min(len(all_null_cols) * 5.0, 5.0)

    quality_score = round(
        max(0.0, 100.0 - (missing_penalty + dup_penalty + type_penalty + hidden_penalty + constant_penalty)),
        1,
    )

    return {
        "quality_score": quality_score,
        "completeness_pct": round(100.0 - overview["missing_pct"], 2),
        "duplicate_rows": overview["duplicate_rows"],
        "duplicate_pct": round(dup_pct, 2),
        "all_null_columns": all_null_cols,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "hidden_missing_tokens": hidden_tokens,
        "total_hidden_missing_tokens": sum(hidden_tokens.values()),
        "type_suggestions": type_suggestions,
    }