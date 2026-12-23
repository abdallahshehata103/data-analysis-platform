"""
Automated End-to-End & Generalization Test Suite
Automated Data Analysis & Visualization Platform

Verifies:
  1. Dynamic loading (CSV & Excel multi-sheet) + Data Explorer + Auto Type Detection + Data Quality Report
  2. Data Cleaning (Missing values, Hidden tokens, Duplicates, Type conversion, Text standardization, IQR Outliers)
  3. Exploratory Data Analysis (Descriptive stats incl. Mode, Frequency distributions, GroupBy, Correlation, Relationships)
  4. All 7 Required Dynamic Visualizations (Histogram, Bar, Pie, Box, Scatter, Line, Correlation Heatmap)
  5. Data Preprocessing (SimpleImputer, Label Encoding, One-Hot Encoding with safeguard, StandardScaler, MinMaxScaler)
  6. Export Suite (CSV, styled Excel, HTML report, PDF report, Charts ZIP bundle)
  7. Generalization on a brand-new unseen dataset without modifying source code + Edge-case error handling

Run from project root:
    python tests/test_pipeline.py
"""

import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

# Ensure project root is on sys.path when run as `python tests/test_pipeline.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.cleaner import (
    convert_column_types,
    detect_duplicates,
    detect_missing_values,
    detect_outliers_iqr,
    handle_missing_values,
    handle_outliers_iqr,
    remove_duplicates,
    standardize_missing_tokens,
    standardize_text_columns,
)
from modules.eda import (
    analyze_column_relationship,
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_frequency_distribution,
    perform_groupby_aggregation,
)
from modules.exporter import (
    export_charts_to_zip,
    export_dataframe_to_csv,
    export_dataframe_to_excel,
    generate_html_report,
    generate_pdf_report,
)
from modules.loader import (
    classify_columns,
    detect_column_type_suggestions,
    detect_default_data_sheet,
    generate_data_quality_report,
    get_dataset_overview,
    load_dataset,
)
from modules.preprocessor import (
    apply_label_encoding,
    apply_minmax_scaler,
    apply_one_hot_encoding,
    apply_standard_scaler,
    get_preprocessing_readiness,
    impute_missing_data,
)
from modules.visualizer import (
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    export_figure_to_html,
)


def run_full_dynamic_pipeline(file_path: str, label: str) -> dict:
    """
    Execute the complete end-to-end platform pipeline on ANY CSV or Excel file
    without hardcoding a single column name.
    """
    print(f"\n{'=' * 70}")
    print(f"RUNNING FULL DYNAMIC PIPELINE TEST: {label}")
    print(f"File: {file_path}")
    print(f"{'=' * 70}")

    filename = os.path.basename(file_path)
    sheet_name = None
    if filename.lower().endswith((".xlsx", ".xls")):
        sheets, sheet_name = detect_default_data_sheet(file_path)
        print(f"  [1/6 Loader] Excel sheets detected: {sheets} | Auto-selected: '{sheet_name}'")

    # 1. Load & Data Explorer
    df_orig = load_dataset(file_path, filename=filename, sheet_name=sheet_name)
    orig_shape = df_orig.shape
    overview = get_dataset_overview(df_orig)
    quality_before = generate_data_quality_report(df_orig)
    type_suggestions = detect_column_type_suggestions(df_orig)
    print(
        f"  [1/6 Loader] Shape={orig_shape[0]:,}x{orig_shape[1]} | "
        f"Missing={overview['missing_pct']}% | Dups={overview['duplicate_rows']} | "
        f"QualityScore={quality_before['quality_score']}/100 | "
        f"AutoTypeSuggestions={len(type_suggestions)}"
    )
    assert overview["rows"] > 0 and overview["columns"] > 0

    # 2. Data Cleaning (100% dynamic — driven only by auto-detection & column types)
    log = []
    df_clean = df_orig.copy()
    miss_report = detect_missing_values(df_clean, include_hidden_tokens=True)
    assert not miss_report.empty

    df_clean, s_tok = standardize_missing_tokens(df_clean)
    if s_tok["total_converted"] > 0:
        log.append(f"Standardized {s_tok['total_converted']} hidden missing tokens")

    dup_info = detect_duplicates(df_clean)
    df_clean, s_dup = remove_duplicates(df_clean)
    if s_dup["rows_removed"] > 0:
        log.append(f"Removed {s_dup['rows_removed']} duplicate rows")

    if not type_suggestions.empty:
        type_map = dict(zip(type_suggestions["Column"], type_suggestions["Suggested Type"]))
        df_clean, _ = convert_column_types(df_clean, type_map, strip_numeric_noise=True)
        log.append(f"Auto-converted types: {type_map}")

    df_clean, _ = standardize_text_columns(df_clean, strip_whitespace=True, case="none")

    groups = classify_columns(df_clean)
    num_cols = [c for c in groups["numerical"] if df_clean[c].nunique(dropna=True) > 2]
    cat_cols = [c for c in groups["categorical"] if 2 <= df_clean[c].nunique(dropna=True) <= 40]
    all_cat_cols = groups["categorical"]

    # IQR outlier detection & capping on detected numerical columns
    iqr_report = detect_outliers_iqr(df_clean, columns=num_cols)
    if num_cols:
        df_clean, s_iqr = handle_outliers_iqr(df_clean, columns=num_cols[:4], action="cap", factor=1.5)
        log.append(f"Capped {s_iqr['total_outliers_affected']} IQR outliers")

    # Impute a subset of missing values via cleaner
    if num_cols:
        df_clean, _ = handle_missing_values(df_clean, strategy="median", columns=num_cols[:3])
    if cat_cols:
        df_clean, _ = handle_missing_values(df_clean, strategy="mode", columns=cat_cols[:2])

    quality_after = generate_data_quality_report(df_clean)
    assert df_orig.shape == orig_shape, "Original DataFrame must remain untouched!"
    print(
        f"  [2/6 Cleaner] HiddenTokens={s_tok['total_converted']} | "
        f"DupsRemoved={s_dup['rows_removed']} | "
        f"IQRColsScanned={len(iqr_report)} | "
        f"QualityScore: {quality_before['quality_score']} -> {quality_after['quality_score']}"
    )

    # 3. Exploratory Data Analysis (EDA)
    num_stats = compute_descriptive_stats(df_clean)
    cat_stats = compute_categorical_summary(df_clean)
    assert not num_stats.empty, "Expected numerical descriptive statistics"
    assert {"Mean", "Median", "Mode", "Std", "Min", "Max"}.issubset(set(num_stats.columns))

    primary_cat = cat_cols[0] if cat_cols else all_cat_cols[0]
    primary_num = num_cols[0]
    secondary_num = num_cols[1] if len(num_cols) >= 2 else num_cols[0]

    freq_df = compute_frequency_distribution(df_clean, primary_cat, top_n=10)
    assert not freq_df.empty

    grp_df = perform_groupby_aggregation(
        df_clean, group_cols=[primary_cat], value_cols=[primary_num], agg_funcs=["count", "mean", "median"]
    )
    assert not grp_df.empty

    corr_mat, corr_pairs = compute_correlation_matrix(df_clean, method="pearson")
    assert not corr_mat.empty

    rel_cn = analyze_column_relationship(df_clean, primary_cat, primary_num)
    assert not rel_cn["table"].empty
    if len(num_cols) >= 2:
        rel_nn = analyze_column_relationship(df_clean, num_cols[0], num_cols[1])
        assert not rel_nn["table"].empty

    print(
        f"  [3/6 EDA] NumStats={len(num_stats)} cols | CatStats={len(cat_stats)} cols | "
        f"GroupByRows={len(grp_df)} | CorrPairs={len(corr_pairs)}"
    )

    # 4. All 7 Required Dynamic Visualizations
    # Choose best scatter & line columns dynamically
    sx, sy = (str(corr_pairs.iloc[0]["Feature 1"]), str(corr_pairs.iloc[0]["Feature 2"])) if not corr_pairs.empty else (primary_num, secondary_num)
    line_x = groups["datetime"][0] if groups["datetime"] else primary_cat

    charts = {
        "01_Histogram": create_histogram(df_clean, primary_num, color_col=primary_cat),
        "02_BarChart": create_bar_chart(df_clean, x_col=primary_cat, y_col=primary_num, agg_func="mean"),
        "03_PieChart": create_pie_chart(df_clean, names_col=primary_cat, top_n=7, donut=True),
        "04_BoxPlot": create_box_plot(df_clean, y_col=primary_num, x_col=primary_cat),
        "05_ScatterPlot": create_scatter_plot(df_clean, x_col=sx, y_col=sy, color_col=primary_cat, show_trendline=True),
        "06_LineChart": create_line_chart(df_clean, x_col=line_x, y_col=primary_num, agg_func="mean"),
        "07_CorrelationHeatmap": create_correlation_heatmap(df_clean, method="pearson"),
    }
    for cname, fig in charts.items():
        html_bytes = export_figure_to_html(fig)
        assert len(html_bytes) > 500, f"Chart {cname} HTML export looks too small"
    print(f"  [4/6 Visualizer] All {len(charts)}/7 required Plotly charts generated & verified!")

    # 5. Data Preprocessing (Imputation, Label Encoding, One-Hot Encoding, StandardScaler, MinMaxScaler)
    df_prep = df_clean.copy()
    rd_before = get_preprocessing_readiness(df_prep)
    df_prep, s_imp = impute_missing_data(df_prep, numeric_strategy="median", categorical_strategy="most_frequent")

    low_card_cats = [c for c in rd_before["low_cardinality_categoricals"] if c in df_prep.columns]
    if len(low_card_cats) >= 2:
        df_prep, s_le = apply_label_encoding(df_prep, columns=[low_card_cats[0]])
        df_prep, s_ohe = apply_one_hot_encoding(df_prep, columns=[low_card_cats[1]], drop_first=True)
    elif len(low_card_cats) == 1:
        df_prep_le, s_le = apply_label_encoding(df_prep, columns=[low_card_cats[0]])
        df_prep, s_ohe = apply_one_hot_encoding(df_prep, columns=[low_card_cats[0]], drop_first=True)

    scale_targets = num_cols[:2]
    df_std, s_std = apply_standard_scaler(df_prep, columns=scale_targets)
    df_mm, s_mm = apply_minmax_scaler(df_prep, columns=scale_targets, feature_range=(0.0, 1.0))

    assert abs(float(s_std["comparison"].iloc[0]["Mean After"])) < 1e-2
    assert abs(float(s_mm["comparison"].iloc[0]["Min After"]) - 0.0) < 1e-2
    assert abs(float(s_mm["comparison"].iloc[0]["Max After"]) - 1.0) < 1e-2
    print(
        f"  [5/6 Preprocessor] Imputed={s_imp['missing_resolved']} | "
        f"LabelEnc OK | OneHot (+{s_ohe['new_columns_count']} cols) | "
        f"StandardScaler OK | MinMaxScaler OK"
    )

    # 6. Export Suite (CSV, Excel, HTML Report, PDF Report, Charts ZIP)
    csv_bytes = export_dataframe_to_csv(df_clean)
    xlsx_bytes = export_dataframe_to_excel(df_clean.head(500), sheet_name="Cleaned", include_summary_sheet=True, pipeline_log=log)
    html_bytes = generate_html_report(df_clean, dataset_name=filename, dataset_stage="Cleaned Dataset", pipeline_log=log)
    pdf_bytes = generate_pdf_report(df_clean, dataset_name=filename, dataset_stage="Cleaned Dataset", pipeline_log=log)
    zip_bytes, _ = export_charts_to_zip(charts, include_png=False)

    assert len(csv_bytes) > 100
    assert len(xlsx_bytes) > 1000
    assert b"Automated Data Analysis" in html_bytes
    assert pdf_bytes[:4] == b"%PDF"
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert len(zf.namelist()) == 7

    print(
        f"  [6/6 Exporter] CSV={len(csv_bytes):,}B | XLSX={len(xlsx_bytes):,}B | "
        f"HTML={len(html_bytes):,}B | PDF={len(pdf_bytes):,}B | ChartsZIP=7 files OK"
    )
    return {
        "dataset": label,
        "rows": orig_shape[0],
        "cols": orig_shape[1],
        "quality_before": quality_before["quality_score"],
        "quality_after": quality_after["quality_score"],
        "charts_passed": f"{len(charts)}/7",
        "status": "PASS",
    }


def run_edge_case_and_error_handling_tests() -> dict:
    """Verify Improved Error Handling (Bonus) & edge-case resilience."""
    print(f"\n{'=' * 70}")
    print("RUNNING EDGE-CASE & ERROR-HANDLING VERIFICATION")
    print(f"{'=' * 70}")

    # 1. Unsupported extension
    try:
        load_dataset(b"plain text", "invalid.txt")
        raise AssertionError("Should reject .txt files")
    except ValueError:
        print("  [PASS] Rejects unsupported file extension (.txt)")

    # 2. Empty CSV
    try:
        load_dataset(b"", "empty.csv")
        raise AssertionError("Should reject empty CSV")
    except ValueError:
        print("  [PASS] Rejects empty file safely")

    # 3. Invalid auto-detection sample limits
    for sample_limit in (0, -1, 1.5, True):
        try:
            detect_column_type_suggestions(pd.DataFrame({"value": ["1", "2"]}), sample_limit=sample_limit)
            raise AssertionError("Should reject invalid sample limits")
        except ValueError:
            pass
    print("  [PASS] Rejects invalid auto-detection sample limits")

    # 4. All-categorical dataset with special XML/HTML characters
    df_cat = pd.DataFrame({
        "City & Region": ["Cairo <EG>", "Alex & Coast", "Cairo <EG>", "Giza"],
        "Tier": ["A", "B", "A", "C"],
    })
    corr_mat, corr_pairs = compute_correlation_matrix(df_cat)
    assert corr_mat.empty and corr_pairs.empty
    pdf_bytes = generate_pdf_report(df_cat, dataset_name="Edge <Test & Co>")
    assert pdf_bytes[:4] == b"%PDF"
    print("  [PASS] Handles 0-numerical-column datasets & XML/HTML special chars in PDF/HTML")

    # 5. High-cardinality safeguard on One-Hot Encoding
    df_hc = pd.DataFrame({"HighCard": [f"Val_{i}" for i in range(120)], "Num": np.arange(120)})
    try:
        apply_one_hot_encoding(df_hc, columns=["HighCard"], max_cardinality=50)
        raise AssertionError("Should block high-cardinality OHE explosion")
    except ValueError:
        print("  [PASS] High-cardinality One-Hot Encoding safeguard triggered cleanly")

    return {
        "dataset": "Edge Cases & Error Handling",
        "rows": "-",
        "cols": "-",
        "quality_before": "-",
        "quality_after": "-",
        "charts_passed": "N/A",
        "status": "PASS",
    }


def main() -> None:
    results = []

    # Test 1: Brand-new unseen dataset (Generalization requirement!)
    unseen_path = os.path.join(PROJECT_ROOT, "data", "test_unseen_ecommerce_sales.csv")
    assert os.path.exists(unseen_path), f"Missing unseen test dataset: {unseen_path}"
    results.append(run_full_dynamic_pipeline(unseen_path, "Unseen E-Commerce Sales (Generalization Test)"))

    # Test 2: Official Stack Overflow 2026 dataset (runs automatically when present in data/)
    so_path = os.path.join(PROJECT_ROOT, "data", "StackOverflow_Developer_Survey_2026_Dataset.xlsx")
    if os.path.exists(so_path):
        results.append(run_full_dynamic_pipeline(so_path, "Stack Overflow Developer Survey 2026 (Official)"))
    else:
        print(f"\n[INFO] Official dataset not found at '{so_path}' — skipped in this environment.")

    # Test 3: Edge cases & error handling
    results.append(run_edge_case_and_error_handling_tests())

    print(f"\n{'=' * 70}")
    print("TEST EXECUTION SUMMARY")
    print(f"{'=' * 70}")
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))
    print("\nALL AUTOMATED & GENERALIZATION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
