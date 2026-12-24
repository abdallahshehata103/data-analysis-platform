import inspect
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
    ALLOWED_AGG_FUNCS,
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
    SUPPORTED_EXTENSIONS,
    classify_columns,
    detect_column_type_suggestions,
    detect_default_data_sheet,
    generate_data_quality_report,
    get_dataset_overview,
    get_descriptive_statistics,
    get_file_extension,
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
    CHART_TYPES,
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    export_figure_to_html,
    export_figure_to_png,
)

# =========================================================
# PAGE CONFIG & MODERN ADAPTIVE CSS (DARK & LIGHT FRIENDLY)
# =========================================================

st.set_page_config(
    page_title="AutoData Studio | Automated Data Analysis & Visualization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
            padding: 1.45rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(14, 165, 233, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0.35rem 0 0.75rem 0;
            font-size: 0.95rem;
            color: rgba(255, 255, 255, 0.88);
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.4rem;
        }
        .pill {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.16);
            color: #ffffff;
            border: 1px solid rgba(255, 255, 255, 0.22);
        }
        .pill-green {
            background: rgba(16, 185, 129, 0.25);
            border-color: rgba(52, 211, 153, 0.5);
        }
        .pill-amber {
            background: rgba(245, 158, 11, 0.25);
            border-color: rgba(251, 191, 36, 0.5);
        }

        /* KPI Cards */
        .kpi-card {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(15, 23, 42, 0.55) 100%);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-top: 3px solid #38bdf8;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.6rem;
        }
        .kpi-card.accent-emerald { border-top-color: #10b981; }
        .kpi-card.accent-amber { border-top-color: #f59e0b; }
        .kpi-card.accent-rose { border-top-color: #f43f5e; }
        .kpi-card.accent-violet { border-top-color: #8b5cf6; }
        .kpi-title {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.78;
            font-weight: 600;
        }
        .kpi-val {
            font-size: 1.55rem;
            font-weight: 800;
            margin-top: 0.2rem;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.76rem;
            opacity: 0.72;
            margin-top: 0.15rem;
        }

        /* Insight Cards */
        .insight-box {
            background: rgba(56, 189, 248, 0.08);
            border-left: 4px solid #38bdf8;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.55rem;
            font-size: 0.9rem;
        }
        .insight-box.warn {
            background: rgba(245, 158, 11, 0.09);
            border-left-color: #f59e0b;
        }
        .insight-box.good {
            background: rgba(16, 185, 129, 0.09);
            border-left-color: #10b981;
        }

        /* Feature Landing Cards */
        .feature-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
            margin-bottom: 0.8rem;
        }
        .feature-card h4 {
            margin: 0 0 0.35rem 0;
            font-size: 1rem;
        }
        .feature-card p {
            margin: 0;
            font-size: 0.85rem;
            opacity: 0.82;
            line-height: 1.45;
        }

        /* Sidebar Brand */
        .sidebar-brand {
            background: linear-gradient(135deg, #1e3a8a 0%, #0ea5e9 100%);
            padding: 0.9rem 1rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand h2 {
            margin: 0;
            font-size: 1.15rem;
            color: #ffffff;
        }
        .sidebar-brand span {
            font-size: 0.76rem;
            color: rgba(255, 255, 255, 0.88);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: str, subtitle: str = "", accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    sub_html = f"<div class='kpi-sub'>{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"<div class='{cls}'><div class='kpi-title'>{title}</div>"
        f"<div class='kpi-val'>{value}</div>{sub_html}</div>",
        unsafe_allow_html=True,
    )


# =========================================================
# STREAMLIT VERSION-SAFE DISPLAY & THEME-ADAPTIVE CHARTS
# =========================================================

def _supports_param(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except Exception:
        return False


_DF_WIDTH = _supports_param(st.dataframe, "width")
_CHART_WIDTH = _supports_param(st.plotly_chart, "width")


def show_df(df: pd.DataFrame, height: Optional[int] = None) -> None:
    kwargs = {"height": height} if height is not None else {}
    if _DF_WIDTH:
        try:
            st.dataframe(df, width="stretch", **kwargs)
            return
        except TypeError:
            pass
    st.dataframe(df, use_container_width=True, **kwargs)


def style_figure_for_ui(fig: go.Figure, height: Optional[int] = None) -> go.Figure:
    """Make Plotly figures blend smoothly into both dark and light Streamlit themes."""
    layout_updates = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, sans-serif"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
    )
    if height is not None:
        layout_updates["height"] = height
    fig.update_layout(**layout_updates)
    return fig


def show_chart(fig: go.Figure, height: Optional[int] = None) -> None:
    styled = style_figure_for_ui(fig, height=height)
    if _CHART_WIDTH:
        try:
            st.plotly_chart(styled, width="stretch")
            return
        except TypeError:
            pass
    st.plotly_chart(styled, use_container_width=True)


# =========================================================
# DYNAMIC VISUAL & SMART INSIGHTS ENGINE (ZERO HARDCODING)
# =========================================================

def build_quality_gauge(score: float) -> go.Figure:
    bar_color = "#10b981" if score >= 75 else ("#f59e0b" if score >= 50 else "#f43f5e")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28}},
            title={"text": "Data Quality Score", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(148,163,184,0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(244,63,94,0.18)"},
                    {"range": [50, 75], "color": "rgba(245,158,11,0.18)"},
                    {"range": [75, 100], "color": "rgba(16,185,129,0.18)"},
                ],
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=15))
    return style_figure_for_ui(fig)


def build_missing_bar_chart(df: pd.DataFrame, top_n: int = 10) -> Optional[go.Figure]:
    miss_pct = (df.isnull().mean() * 100).round(2)
    miss_pct = miss_pct[miss_pct > 0].sort_values(ascending=False).head(top_n)
    if miss_pct.empty:
        return None
    mdf = miss_pct.reset_index()
    mdf.columns = ["Column", "Missing (%)"]
    mdf = mdf.iloc[::-1]
    fig = px.bar(
        mdf,
        x="Missing (%)",
        y="Column",
        orientation="h",
        text="Missing (%)",
        color="Missing (%)",
        color_continuous_scale="YlOrRd",
        title=f"Top {len(mdf)} Columns by Missing Percentage",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(height=320, margin=dict(l=20, r=40, t=50, b=20), coloraxis_showscale=False)
    return style_figure_for_ui(fig)


def build_column_types_donut(overview: Dict[str, object]) -> go.Figure:
    data = [
        ("Numerical", len(overview["numerical_columns"])),
        ("Categorical / Text", len(overview["categorical_columns"])),
        ("Datetime", len(overview["datetime_columns"])),
        ("Boolean", len(overview["boolean_columns"])),
    ]
    tdf = pd.DataFrame([(k, v) for k, v in data if v > 0], columns=["Type", "Count"])
    fig = px.pie(
        tdf,
        names="Type",
        values="Count",
        hole=0.55,
        title="Column Type Composition",
        color_discrete_sequence=["#38bdf8", "#8b5cf6", "#10b981", "#f59e0b"],
    )
    fig.update_traces(textinfo="value+label")
    fig.update_layout(height=300, margin=dict(l=15, r=15, t=45, b=15), showlegend=False)
    return style_figure_for_ui(fig)


def generate_smart_insights(df: pd.DataFrame, overview: Dict[str, object], quality: Dict[str, object]) -> List[Tuple[str, str]]:
    """
    100% dataset-independent automated insight generator.
    Returns list of (level, html_message) where level in {'info', 'warn', 'good'}.
    """
    insights: List[Tuple[str, str]] = []

    if overview["missing_pct"] == 0:
        insights.append(("good", "<strong>Zero missing values!</strong> Every cell in the active view is populated."))
    else:
        top_miss = (df.isnull().mean() * 100).sort_values(ascending=False)
        top_col, top_val = top_miss.index[0], round(float(top_miss.iloc[0]), 2)
        insights.append((
            "warn",
            f"<strong>Missing Data Alert:</strong> Overall missingness is <b>{overview['missing_pct']}%</b>. "
            f"Highest missing column is <code>{top_col}</code> (<b>{top_val}%</b> missing).",
        ))

    if quality["total_hidden_missing_tokens"] > 0:
        insights.append((
            "warn",
            f"<strong>Hidden Missing Tokens:</strong> Found <b>{quality['total_hidden_missing_tokens']:,}</b> text placeholders "
            f"(like <code>unknown</code>, <code>N/A</code>, <code>missing</code>) across "
            f"<b>{len(quality['hidden_missing_tokens'])}</b> column(s).",
        ))

    if not quality["type_suggestions"].empty:
        cols_preview = ", ".join(f"<code>{c}</code>" for c in quality["type_suggestions"]["Column"].tolist()[:5])
        insights.append((
            "warn",
            f"<strong>Auto Type Detection:</strong> Found <b>{len(quality['type_suggestions'])}</b> text column(s) "
            f"storing numeric/date values ({cols_preview}). Convert them in one click to unlock full EDA & charts!",
        ))

    if overview["duplicate_rows"] > 0:
        insights.append((
            "warn",
            f"<strong>Duplicates Found:</strong> <b>{overview['duplicate_rows']:,}</b> exact duplicate rows "
            f"({quality['duplicate_pct']}%) can be removed cleanly.",
        ))

    # Numerical insights (skewness + strongest correlation + outliers)
    num_cols = [c for c in overview["numerical_columns"] if df[c].nunique(dropna=True) > 1]
    if num_cols:
        iqr_df = detect_outliers_iqr(df, columns=num_cols)
        if not iqr_df.empty and int(iqr_df["Outlier Count"].sum()) > 0:
            top_out = iqr_df.iloc[0]
            insights.append((
                "info",
                f"<strong>IQR Outlier Spotlight:</strong> <code>{top_out['Column']}</code> has the most outliers "
                f"(<b>{int(top_out['Outlier Count']):,}</b> records, <b>{top_out['Outlier (%)']}%</b>).",
            ))

    if len(num_cols) >= 2:
        _, pairs = compute_correlation_matrix(df, columns=num_cols, method="pearson")
        if not pairs.empty:
            best = pairs.iloc[0]
            insights.append((
                "good" if best["Abs Correlation"] >= 0.4 else "info",
                f"<strong>Strongest Correlation:</strong> <code>{best['Feature 1']}</code> &amp; "
                f"<code>{best['Feature 2']}</code> show a <b>{best['Strength'].lower()}</b> correlation "
                f"(<b>r = {best['Correlation']}</b>).",
            ))

    # Categorical spotlight
    cat_cols = [c for c in overview["categorical_columns"] if 2 <= df[c].nunique(dropna=True) <= 40]
    if cat_cols:
        primary_cat = cat_cols[0]
        vc = df[primary_cat].dropna().value_counts()
        if not vc.empty:
            pct = round((vc.iloc[0] / vc.sum()) * 100, 1)
            insights.append((
                "info",
                f"<strong>Top Category Spotlight:</strong> In <code>{primary_cat}</code>, "
                f"<b>{vc.index[0]}</b> is the most frequent value (<b>{int(vc.iloc[0]):,}</b> rows, <b>{pct}%</b>).",
            ))

    return insights


def pick_best_columns_for_auto_viz(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Dynamically pick sensible default columns for any unseen dataset (no hardcoding)."""
    groups = classify_columns(df)
    num_cols = [c for c in groups["numerical"] if df[c].nunique(dropna=True) > 2]
    # Prefer non-ID-like numeric columns (deprioritize monotonic integer IDs, keep continuous floats like Salary)
    def _looks_like_id(col_name: str) -> bool:
        s = df[col_name].dropna()
        if s.empty:
            return False
        name_hint = col_name.lower().endswith("id") or col_name.lower() == "id"
        is_int_like = pd.api.types.is_integer_dtype(s) or bool((s % 1 == 0).all())
        is_almost_unique = s.nunique() >= 0.98 * len(s)
        return is_int_like and is_almost_unique and (name_hint or s.is_monotonic_increasing)

    non_id_nums = [c for c in num_cols if not _looks_like_id(c)]
    chosen_nums = non_id_nums if non_id_nums else num_cols

    # Prefer medium/low cardinality categorical columns (2 to 30 unique values)
    cat_cols = groups["categorical"]
    good_cats = [c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 30]
    chosen_cats = good_cats if good_cats else [c for c in cat_cols if df[c].nunique(dropna=True) >= 2]

    # Pick strongest correlated pair for Scatter Plot if available
    scatter_x = chosen_nums[0] if len(chosen_nums) >= 1 else None
    scatter_y = chosen_nums[1] if len(chosen_nums) >= 2 else None
    if len(chosen_nums) >= 2:
        _, pairs = compute_correlation_matrix(df, columns=chosen_nums)
        if not pairs.empty:
            scatter_x = str(pairs.iloc[0]["Feature 1"])
            scatter_y = str(pairs.iloc[0]["Feature 2"])

    # Pick x-axis for Line Chart (prefer datetime, else ordered numeric with moderate unique count)
    line_x = None
    if groups["datetime"]:
        line_x = groups["datetime"][0]
    elif chosen_nums:
        line_x = chosen_nums[0]
    elif chosen_cats:
        line_x = chosen_cats[0]

    line_y = None
    if chosen_nums:
        for c in chosen_nums:
            if c != line_x:
                line_y = c
                break
        if line_y is None:
            line_y = chosen_nums[0]

    return {
        "num_primary": chosen_nums[0] if chosen_nums else None,
        "num_secondary": chosen_nums[1] if len(chosen_nums) >= 2 else None,
        "cat_primary": chosen_cats[0] if chosen_cats else None,
        "cat_secondary": chosen_cats[1] if len(chosen_cats) >= 2 else (chosen_cats[0] if chosen_cats else None),
        "scatter_x": scatter_x,
        "scatter_y": scatter_y,
        "line_x": line_x,
        "line_y": line_y,
    }


def generate_auto_visual_suite(df: pd.DataFrame) -> Dict[str, go.Figure]:
    """Dynamically build all applicable charts (up to all 7 required types) for any dataset."""
    picks = pick_best_columns_for_auto_viz(df)
    charts: Dict[str, go.Figure] = {}

    if picks["num_primary"]:
        try:
            charts[f"Auto_Histogram_{picks['num_primary']}"] = create_histogram(
                df, picks["num_primary"], color_col=picks["cat_primary"]
            )
        except Exception:
            pass

    if picks["cat_primary"]:
        try:
            charts[f"Auto_BarChart_{picks['cat_primary']}"] = create_bar_chart(
                df, x_col=picks["cat_primary"], top_n=12, horizontal=True
            )
        except Exception:
            pass
        try:
            charts[f"Auto_PieChart_{picks['cat_primary']}"] = create_pie_chart(
                df, names_col=picks["cat_primary"], top_n=7, donut=True
            )
        except Exception:
            pass

    if picks["num_primary"]:
        try:
            charts[f"Auto_BoxPlot_{picks['num_primary']}"] = create_box_plot(
                df, y_col=picks["num_primary"], x_col=picks["cat_primary"], top_n_groups=8
            )
        except Exception:
            pass

    if picks["scatter_x"] and picks["scatter_y"] and picks["scatter_x"] != picks["scatter_y"]:
        try:
            charts[f"Auto_Scatter_{picks['scatter_x']}_vs_{picks['scatter_y']}"] = create_scatter_plot(
                df, picks["scatter_x"], picks["scatter_y"], color_col=picks["cat_primary"], show_trendline=True
            )
        except Exception:
            pass

    if picks["line_x"] and picks["line_y"] and picks["line_x"] != picks["line_y"]:
        try:
            charts[f"Auto_LineChart_{picks['line_y']}_by_{picks['line_x']}"] = create_line_chart(
                df, picks["line_x"], picks["line_y"], agg_func="mean"
            )
        except Exception:
            pass

    num_usable = [c for c in classify_columns(df)["numerical"] if df[c].nunique(dropna=True) > 1]
    if len(num_usable) >= 2:
        try:
            charts["Auto_Correlation_Heatmap"] = create_correlation_heatmap(df, columns=num_usable[:15], method="pearson")
        except Exception:
            pass

    return charts


from cleaner import reset_dataset

if st.button("Reset Dataset"):
    st.session_state.df = reset_dataset(
        st.session_state.original_df
    )

    st.success("Dataset restored successfully!")
    st.rerun()

# =========================================================
# CACHING, SESSION STATE & INTERACTIVE FILTERS
# =========================================================

@st.cache_data(show_spinner=False)
def cached_detect_sheets(file_bytes: bytes) -> Tuple[List[str], str]:
    return detect_default_data_sheet(file_bytes)


@st.cache_data(show_spinner=False)
def cached_load(file_bytes: bytes, filename: str, sheet_name: Optional[str]) -> pd.DataFrame:
    return load_dataset(file_bytes, filename=filename, sheet_name=sheet_name)


def list_local_files(data_dir: str = "data") -> List[str]:
    if not os.path.isdir(data_dir):
        return []
    return [
        os.path.join(data_dir, f)
        for f in sorted(os.listdir(data_dir))
        if get_file_extension(f) in SUPPORTED_EXTENSIONS
    ]


def init_state() -> None:
    defaults = {
        "dataset_key": None,
        "dataset_name": None,
        "selected_sheet": None,
        "excel_sheets": [],
        "raw_file_bytes": None,
        "original_df": None,
        "cleaned_df": None,
        "preprocessed_df": None,
        "cleaning_log": [],
        "preprocessing_log": [],
        "saved_charts": {},
        "last_le_mappings": {},
        "last_scale_comparison": None,
        "last_scale_before_series": None,
        "last_scale_after_series": None,
        "last_scale_col_name": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def set_dataset(df: pd.DataFrame, key: str, name: str, raw: bytes, sheets: List[str], sheet: Optional[str]) -> None:
    st.session_state.update({
        "dataset_key": key,
        "dataset_name": name,
        "raw_file_bytes": raw,
        "excel_sheets": sheets,
        "selected_sheet": sheet,
        "original_df": df.copy(),
        "cleaned_df": df.copy(),
        "preprocessed_df": None,
        "cleaning_log": [],
        "preprocessing_log": [],
        "saved_charts": {},
        "last_le_mappings": {},
        "last_scale_comparison": None,
        "last_scale_before_series": None,
        "last_scale_after_series": None,
        "last_scale_col_name": None,
    })


def run_smart_quick_clean() -> List[str]:
    """One-click safe non-destructive quick-clean: hidden missing tokens + exact duplicates + auto-detected types."""
    df = st.session_state["cleaned_df"].copy()
    actions: List[str] = []

    df, s_tok = standardize_missing_tokens(df)
    if s_tok["total_converted"] > 0:
        actions.append(f"Standardized {s_tok['total_converted']:,} hidden missing tokens to NaN")

    df, s_dup = remove_duplicates(df)
    if s_dup["rows_removed"] > 0:
        actions.append(f"Removed {s_dup['rows_removed']:,} exact duplicate rows")

    sug = detect_column_type_suggestions(df)
    if not sug.empty:
        tmap = dict(zip(sug["Column"], sug["Suggested Type"]))
        df, _ = convert_column_types(df, tmap, strip_numeric_noise=True)
        actions.append(f"Auto-converted column types: {', '.join(f'{k}->{v}' for k, v in tmap.items())}")

    st.session_state["cleaned_df"] = df
    st.session_state["cleaning_log"].extend(actions)
    return actions


def get_pipeline_log() -> List[str]:
    return [f"[Cleaning] {x}" for x in st.session_state["cleaning_log"]] + [
        f"[Preprocessing] {x}" for x in st.session_state["preprocessing_log"]
    ]


def render_hero_header(section_title: str, subtitle: str) -> None:
    dname = st.session_state.get("dataset_name") or "No Dataset Loaded"
    sheet = st.session_state.get("selected_sheet")
    n_clean = len(st.session_state.get("cleaning_log", []))
    n_prep = len(st.session_state.get("preprocessing_log", []))
    n_charts = len(st.session_state.get("saved_charts", {}))

    badges = [f"<span class='pill'>📁 {dname}</span>"]
    if sheet:
        badges.append(f"<span class='pill'>📄 Sheet: {sheet}</span>")
    badges.append(
        f"<span class='pill {'pill-green' if n_clean > 0 else 'pill-amber'}'>"
        f"🧹 Cleaning Steps: {n_clean}</span>"
    )
    badges.append(
        f"<span class='pill {'pill-green' if n_prep > 0 else ''}'>"
        f"⚙️ Preprocessing Steps: {n_prep}</span>"
    )
    badges.append(f"<span class='pill'>🎨 Saved Charts: {n_charts}</span>")

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{section_title}</h1>
            <p>{subtitle}</p>
            <div class="badge-row">{''.join(badges)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pick_view_df() -> Tuple[pd.DataFrame, str]:
    options = ["Cleaned Dataset", "Original Dataset"]
    if st.session_state["preprocessed_df"] is not None:
        options.append("Preprocessed Dataset")
    choice = st.selectbox(
        "Active Dataset Version",
        options,
        key=f"ver_{st.session_state.get('current_section', 'p')}",
    )
    if choice == "Original Dataset":
        return st.session_state["original_df"], choice
    if choice == "Preprocessed Dataset" and st.session_state["preprocessed_df"] is not None:
        return st.session_state["preprocessed_df"], choice
    return st.session_state["cleaned_df"], "Cleaned Dataset"


def apply_filters(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    with st.expander("🎛️ Advanced Interactive Filters (Live slice — does not alter stored data)", expanded=False):
        cols = st.multiselect("Select columns to filter by", df.columns.tolist(), key=f"{prefix}_fcols")
        if not cols:
            st.caption("Pick any numerical or categorical column to dynamically filter charts and tables below.")
            return df
        filtered = df.copy()
        for col in cols:
            is_num = pd.api.types.is_numeric_dtype(filtered[col]) and not pd.api.types.is_bool_dtype(filtered[col])
            if is_num:
                valid = filtered[col].dropna().astype(float)
                if valid.empty or valid.nunique() <= 1:
                    continue
                lo, hi = float(valid.min()), float(valid.max())
                sel = st.slider(f"Range for {col}", lo, hi, (lo, hi), key=f"{prefix}_num_{col}")
                inc_na = st.checkbox(f"Include missing values in {col}", value=False, key=f"{prefix}_na_{col}")
                mask = filtered[col].astype(float).between(sel[0], sel[1])
                if inc_na:
                    mask = mask | filtered[col].isna()
                filtered = filtered.loc[mask]
            else:
                vals = filtered[col].dropna().astype(str).value_counts().head(50).index.tolist()
                if not vals:
                    continue
                sel = st.multiselect(f"Values for {col}", vals, key=f"{prefix}_cat_{col}")
                if sel:
                    filtered = filtered[filtered[col].astype(str).isin(sel)]
        pct = round((len(filtered) / max(len(df), 1)) * 100, 1)
        st.info(f"Showing **{len(filtered):,}** of **{len(df):,}** rows (**{pct}%**).")
        return filtered


# =========================================================
# SIDEBAR: DATA UPLOAD & 7-SECTION NAVIGATION
# =========================================================

def render_sidebar() -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <h2>⚡ AutoData Studio</h2>
            <span>Dynamic • Zero-Code • Any CSV/Excel</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### 1. Upload Dataset")
    uploaded = st.sidebar.file_uploader(
        "Upload any CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload ANY unseen dataset — the entire platform adapts automatically.",
    )

    local_files = list_local_files("data")
    local_choice = None
    if uploaded is None and local_files:
        opts = ["-- Quick-load from data/ --"] + local_files
        pick = st.sidebar.selectbox("Or load from local `data/` folder", opts)
        if pick != opts[0]:
            local_choice = pick

    raw_bytes, fname, src_id = None, None, None
    if uploaded is not None:
        raw_bytes, fname = uploaded.getvalue(), uploaded.name
        src_id = f"up::{fname}::{len(raw_bytes)}"
    elif local_choice is not None:
        try:
            with open(local_choice, "rb") as f:
                raw_bytes = f.read()
            fname = os.path.basename(local_choice)
            src_id = f"loc::{local_choice}::{len(raw_bytes)}"
        except Exception as exc:
            st.sidebar.error(f"Could not read file: {exc}")

    if raw_bytes is not None and fname is not None and src_id is not None:
        sheets, sheet = [], None
        try:
            if get_file_extension(fname) in (".xlsx", ".xls"):
                sheets, default_sh = cached_detect_sheets(raw_bytes)
                idx = sheets.index(default_sh) if default_sh in sheets else 0
                sheet = st.sidebar.selectbox("Excel Worksheet", sheets, index=idx)
            full_key = f"{src_id}::{sheet}"
            if st.session_state["dataset_key"] != full_key:
                with st.spinner(f"Analyzing {fname}..."):
                    df_loaded = cached_load(raw_bytes, fname, sheet)
                set_dataset(df_loaded, full_key, fname, raw_bytes, sheets, sheet)
        except Exception as exc:
            st.sidebar.error(f"Dataset Load Error: {exc}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 2. Platform Sections")
    sections = [
        "1. Dashboard",
        "2. Data Explorer",
        "3. Data Cleaning",
        "4. Exploratory Data Analysis",
        "5. Visualization",
        "6. Data Preprocessing",
        "7. Export & Download",
    ]
    sec = st.sidebar.radio("Navigate", sections, label_visibility="collapsed")
    st.session_state["current_section"] = sec

    if st.session_state["original_df"] is not None:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 3. Live Pipeline Status")
        o = st.session_state["original_df"]
        c = st.session_state["cleaned_df"]
        p = st.session_state["preprocessed_df"]
        st.sidebar.write(f"• **Original:** `{o.shape[0]:,} × {o.shape[1]}`")
        st.sidebar.write(f"• **Cleaned:** `{c.shape[0]:,} × {c.shape[1]}`")
        st.sidebar.write(
            f"• **Preprocessed:** `{p.shape[0]:,} × {p.shape[1]}`"
            if p is not None else "• **Preprocessed:** Not initialized"
        )

    return sec


# =========================================================
# SECTION 1: EXECUTIVE DASHBOARD
# =========================================================

def render_dashboard() -> None:
    render_hero_header(
        "📊 Executive Data Dashboard",
        "Automatic profiling, quality scoring, instant smart insights, and live overview charts — dynamically adapted to your dataset.",
    )

    top_l, top_r = st.columns([2, 1.3])
    with top_l:
        df_view, label = pick_view_df()
    with top_r:
        st.write("")
        st.write("")
        if st.button("⚡ 1-Click Smart Quick-Clean (Tokens + Dups + Types)", type="primary"):
            actions = run_smart_quick_clean()
            if actions:
                st.success("Smart Quick-Clean completed: " + " | ".join(actions))
                st.rerun()
            else:
                st.info("Dataset already has no hidden tokens, exact duplicates, or pending type conversions!")

    df = apply_filters(df_view, "dash")
    if df.empty:
        st.warning("No rows match your filter criteria.")
        return

    ov = get_dataset_overview(df)
    qr = generate_data_quality_report(df)

    # Row 1: Styled KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Rows", f"{ov['rows']:,}", f"Memory: {ov['memory_mb']} MB")
    with k2:
        render_kpi_card("Total Columns", f"{ov['columns']:,}", f"{len(ov['numerical_columns'])} Num • {len(ov['categorical_columns'])} Cat", "accent-violet")
    with k3:
        comp_accent = "accent-emerald" if qr["completeness_pct"] >= 90 else ("accent-amber" if qr["completeness_pct"] >= 60 else "accent-rose")
        render_kpi_card("Completeness", f"{qr['completeness_pct']}%", f"{ov['total_missing']:,} missing cells", comp_accent)
    with k4:
        dup_accent = "accent-emerald" if ov["duplicate_rows"] == 0 else "accent-amber"
        render_kpi_card("Duplicate Rows", f"{ov['duplicate_rows']:,}", f"{qr['duplicate_pct']}% of dataset", dup_accent)
    with k5:
        q_accent = "accent-emerald" if qr["quality_score"] >= 75 else ("accent-amber" if qr["quality_score"] >= 50 else "accent-rose")
        render_kpi_card("Quality Score", f"{qr['quality_score']} / 100", f"{len(qr['type_suggestions'])} type fix suggestions", q_accent)

    # Row 2: Quality Gauge + Smart Auto-Insights
    col_g, col_ins = st.columns([1, 1.45])
    with col_g:
        show_chart(build_quality_gauge(qr["quality_score"]))
        show_chart(build_column_types_donut(ov))

    with col_ins:
        st.subheader("🧠 Automated Smart Insights")
        insights = generate_smart_insights(df, ov, qr)
        for lvl, msg in insights:
            css_cls = "insight-box" if lvl == "info" else f"insight-box {lvl}"
            st.markdown(f"<div class='{css_cls}'>{msg}</div>", unsafe_allow_html=True)

        miss_fig = build_missing_bar_chart(df, top_n=8)
        if miss_fig is not None:
            show_chart(miss_fig)
        else:
            st.success("✅ 0% missing values across all columns!")

    # Row 3: Dynamic Auto-Spotlight Visuals (Works for ANY dataset!)
    st.markdown("---")
    st.subheader("✨ Live Auto-Generated Spotlight Charts")
    picks = pick_best_columns_for_auto_viz(df)
    sp1, sp2 = st.columns(2)
    with sp1:
        if picks["num_primary"]:
            try:
                show_chart(create_histogram(df, picks["num_primary"], show_marginal_box=True, show_mean_line=True), height=370)
            except Exception:
                st.info("Could not plot numerical distribution.")
        else:
            st.info("Convert numeric text columns (use 1-Click Smart Quick-Clean above) to unlock live numerical distributions!")
    with sp2:
        if picks["cat_primary"]:
            try:
                show_chart(create_bar_chart(df, x_col=picks["cat_primary"], top_n=10, horizontal=True), height=370)
            except Exception:
                st.info("Could not plot categorical breakdown.")
        elif picks["num_secondary"]:
            try:
                show_chart(create_box_plot(df, y_col=picks["num_secondary"]), height=370)
            except Exception:
                pass

    # Row 4: Supporting Excel Workbook Sheets (Data Dictionary / Analysis Questions / Preprocessing Notes)
    extra_sheets = [s for s in st.session_state["excel_sheets"] if s != st.session_state["selected_sheet"]]
    if extra_sheets and st.session_state["raw_file_bytes"] is not None:
        st.markdown("---")
        st.subheader("📚 Additional Excel Workbook Sheets")
        ref = st.selectbox("Select reference sheet to inspect", extra_sheets)
        try:
            ref_df = cached_load(st.session_state["raw_file_bytes"], st.session_state["dataset_name"], ref)
            st.caption(f"Sheet `{ref}` — {ref_df.shape[0]:,} rows × {ref_df.shape[1]} columns")
            show_df(ref_df, height=300)
        except Exception as exc:
            st.warning(f"Could not read sheet '{ref}': {exc}")

    st.markdown("---")
    st.subheader(f"📋 Live Data Preview — {label} (First 15 Rows)")
    show_df(df.head(15))


# =========================================================
# SECTION 2: DATA EXPLORER
# =========================================================

def render_explorer() -> None:
    render_hero_header(
        "🔍 Data Explorer & Column Profiler",
        "Inspect dimensions, schema, first/last records, numerical vs categorical fields, descriptive statistics, and live per-column profiles.",
    )
    df_view, label = pick_view_df()
    df = apply_filters(df_view, "exp")
    if df.empty:
        st.warning("No rows match your filter criteria.")
        return

    ov = get_dataset_overview(df)
    sug = detect_column_type_suggestions(df)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Rows", f"{ov['rows']:,}")
    with m2:
        render_kpi_card("Columns", f"{ov['columns']:,}", accent="accent-violet")
    with m3:
        render_kpi_card("Memory Usage", f"{ov['memory_mb']} MB", accent="accent-emerald")
    with m4:
        render_kpi_card("Missing Cells", f"{ov['total_missing']:,}", f"{ov['missing_pct']}%", "accent-amber")

    t1, t2, t3, t4, t5 = st.tabs([
        "First & Last Rows",
        "Schema & Auto Type Detection",
        "Numerical vs Categorical",
        "Descriptive Statistics",
        "Live Column Profiler",
    ])

    with t1:
        n = st.slider("Number of rows to preview", 5, 50, 10, 5)
        st.markdown(f"**First {n} Rows (`head`)**")
        show_df(df.head(n))
        st.markdown(f"**Last {n} Rows (`tail`)**")
        show_df(df.tail(n))

    with t2:
        show_df(ov["schema"], height=390)
        if not sug.empty:
            st.markdown("**✨ Automatic Data Type Detection Suggestions (Bonus)**")
            show_df(sug)
            if label == "Cleaned Dataset" and st.button("Apply All Suggested Type Conversions", type="primary"):
                tmap = dict(zip(sug["Column"], sug["Suggested Type"]))
                upd, _ = convert_column_types(st.session_state["cleaned_df"], tmap, strip_numeric_noise=True)
                st.session_state["cleaned_df"] = upd
                st.session_state["cleaning_log"].append(f"Auto-converted types: {', '.join(f'{k}->{v}' for k, v in tmap.items())}")
                st.success("Applied all suggested type conversions!")
                st.rerun()

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Numerical Columns ({len(ov['numerical_columns'])})**")
            show_df(pd.DataFrame({"Numerical Column": ov["numerical_columns"]})) if ov["numerical_columns"] else st.info("No numerical columns yet.")
        with c2:
            st.markdown(f"**Categorical / Text Columns ({len(ov['categorical_columns'])})**")
            show_df(pd.DataFrame({"Categorical Column": ov["categorical_columns"]})) if ov["categorical_columns"] else st.info("No categorical columns.")

    with t4:
        num_s, cat_s = get_descriptive_statistics(df)
        st.markdown("**Numerical Descriptive Statistics**")
        show_df(num_s.reset_index().rename(columns={"index": "Column"})) if not num_s.empty else st.info("No numerical columns.")
        st.markdown("**Categorical Descriptive Statistics**")
        show_df(cat_s.reset_index().rename(columns={"index": "Column"})) if not cat_s.empty else st.info("No categorical columns.")

    with t5:
        st.subheader("Interactive Column Deep-Dive")
        col_pick = st.selectbox("Select any column to inspect", df.columns.tolist())
        ser = df[col_pick]
        is_num = pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser)
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Data Type", str(ser.dtype))
        p2.metric("Non-Null", f"{int(ser.notna().sum()):,}")
        p3.metric("Missing (%)", f"{round(float(ser.isnull().mean() * 100), 2)}%")
        p4.metric("Unique Values", f"{int(ser.nunique(dropna=True)):,}")
        try:
            if is_num:
                show_chart(create_histogram(df, col_pick, nbins=30, show_marginal_box=True, show_mean_line=True), height=400)
            else:
                show_chart(create_bar_chart(df, x_col=col_pick, top_n=12, horizontal=True), height=400)
        except Exception as exc:
            st.info(f"Could not render preview chart: {exc}")


# =========================================================
# SECTION 3: DATA CLEANING
# =========================================================

def render_cleaning() -> None:
    render_hero_header(
        "🧹 Interactive Data Cleaning Studio",
        "Detect & resolve missing values, hidden text tokens, duplicates, data types, text formatting, and IQR outliers — with full audit log & reset.",
    )
    df, orig = st.session_state["cleaned_df"], st.session_state["original_df"]

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.35, 1.15])
    c1.metric("Cleaned Rows", f"{df.shape[0]:,}", delta=f"{df.shape[0] - orig.shape[0]:,}")
    c2.metric("Cleaned Cols", f"{df.shape[1]:,}", delta=f"{df.shape[1] - orig.shape[1]:,}")
    c3.metric("Missing Cells", f"{int(df.isnull().sum().sum()):,}")
    with c4:
        st.write("")
        if st.button("⚡ 1-Click Smart Quick-Clean", type="primary"):
            acts = run_smart_quick_clean()
            if acts:
                st.success("Applied: " + " | ".join(acts))
                st.rerun()
            else:
                st.info("No hidden tokens, exact duplicates, or auto-type fixes remaining.")
    with c5:
        st.write("")
        if st.button("↺ Reset to Original"):
            st.session_state["cleaned_df"] = orig.copy()
            st.session_state["cleaning_log"] = []
            st.rerun()

    t_miss, t_dup, t_type, t_out = st.tabs(["1. Missing Values", "2. Duplicates", "3. Data Types & Text", "4. Outliers (IQR)"])

    with t_miss:
        miss_df = detect_missing_values(df, include_hidden_tokens=True)
        col_tbl, col_viz = st.columns([1.25, 1])
        with col_tbl:
            show_df(miss_df, height=300)
        with col_viz:
            mfig = build_missing_bar_chart(df, top_n=10)
            if mfig is not None:
                show_chart(mfig, height=300)
            else:
                st.success("No missing values remaining!")

        hidden = int(miss_df["Hidden Tokens"].sum()) if not miss_df.empty else 0
        if hidden > 0:
            st.warning(f"Detected **{hidden:,}** hidden missing text tokens (`unknown`, `N/A`, `missing`, `Not Specified`).")
            if st.button("Convert All Hidden Missing Tokens to NaN"):
                upd, s = standardize_missing_tokens(df)
                st.session_state["cleaned_df"] = upd
                st.session_state["cleaning_log"].append(f"Standardized {s['total_converted']:,} hidden missing tokens to NaN")
                st.rerun()

        st.markdown("---")
        strat_map = {
            "median": "Fill Numerical with Median",
            "mean": "Fill Numerical with Mean",
            "mode": "Fill Selected with Mode",
            "constant": "Fill Selected with Constant",
            "drop_rows": "Drop Rows with Missing Values",
            "drop_columns": "Drop Columns Above Missing %",
            "ffill": "Forward Fill (ffill)",
            "bfill": "Backward Fill (bfill)",
        }
        a, b = st.columns(2)
        strategy = a.selectbox("Missing Strategy", list(strat_map.keys()), format_func=lambda k: strat_map[k])
        sel_cols = b.multiselect("Target Columns (empty = all)", df.columns.tolist())
        fill_v = st.text_input("Constant Fill Value", "Unknown") if strategy == "constant" else None
        thresh = st.slider("Missing % Threshold", 10.0, 100.0, 60.0, 5.0) if strategy == "drop_columns" else 50.0
        if st.button("Apply Missing Value Handling", type="primary"):
            try:
                upd, s = handle_missing_values(df, strategy=strategy, columns=sel_cols or None, fill_value=fill_v, col_threshold_pct=thresh)
                st.session_state["cleaned_df"] = upd
                st.session_state["cleaning_log"].append(
                    f"Missing ({strategy}): resolved {s['missing_resolved']:,}, rows {s['rows_before']:,}->{s['rows_after']:,}"
                )
                st.success(f"Resolved {s['missing_resolved']:,} missing cells.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with t_dup:
        sub_cols = st.multiselect("Duplicate Check Columns (empty = exact full-row duplicates)", df.columns.tolist())
        dinfo = detect_duplicates(df, subset=sub_cols or None)
        d1, d2 = st.columns(2)
        d1.metric("Duplicates Found", f"{dinfo['duplicate_count']:,}")
        d2.metric("Duplicate (%)", f"{dinfo['duplicate_pct']}%")
        if dinfo["duplicate_count"] > 0:
            show_df(dinfo["sample_duplicates"], height=220)
            keep_opt = st.selectbox("Keep which duplicate?", ["first", "last", "none"])
            if st.button("Remove Duplicate Rows", type="primary"):
                upd, s = remove_duplicates(df, subset=sub_cols or None, keep=keep_opt)
                st.session_state["cleaned_df"] = upd
                st.session_state["cleaning_log"].append(f"Removed {s['rows_removed']:,} duplicate rows (keep={keep_opt})")
                st.rerun()
        else:
            st.success("No duplicate rows found for the selected criteria.")

    with t_type:
        sug = detect_column_type_suggestions(df)
        if not sug.empty:
            st.markdown("**✨ Auto-Detected Type Conversions**")
            show_df(sug)
            if st.button("Apply All Auto-Detected Type Conversions"):
                tmap = dict(zip(sug["Column"], sug["Suggested Type"]))
                upd, _ = convert_column_types(df, tmap, strip_numeric_noise=True)
                st.session_state["cleaned_df"] = upd
                st.session_state["cleaning_log"].append(f"Auto-converted: {', '.join(f'{k}->{v}' for k, v in tmap.items())}")
                st.rerun()

        st.markdown("**Manual Type Conversion**")
        c_col, c_tp = st.columns(2)
        cols_conv = c_col.multiselect("Columns to Convert", df.columns.tolist())
        target_t = c_tp.selectbox("Target Type", ["numeric", "integer", "string", "datetime", "category", "boolean"])
        strip_n = st.checkbox("Strip symbols ($, %, commas) before numeric conversion", value=True)
        if st.button("Convert Selected Columns", type="primary"):
            if not cols_conv:
                st.warning("Select at least one column.")
            else:
                try:
                    upd, _ = convert_column_types(df, {c: target_t for c in cols_conv}, strip_numeric_noise=strip_n)
                    st.session_state["cleaned_df"] = upd
                    st.session_state["cleaning_log"].append(f"Converted {', '.join(cols_conv)} to {target_t}")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.markdown("---")
        st.markdown("**Text Standardization**")
        t_cols = classify_columns(df)["categorical"]
        x1, x2 = st.columns(2)
        std_c = x1.multiselect("Text Columns (empty = all)", t_cols)
        case_o = x2.selectbox("Letter Case", ["none", "title", "lower", "upper"])
        trim_ws = st.checkbox("Trim whitespace", value=True)
        if st.button("Standardize Text"):
            upd, s = standardize_text_columns(df, columns=std_c or None, strip_whitespace=trim_ws, case=case_o)
            st.session_state["cleaned_df"] = upd
            st.session_state["cleaning_log"].append(f"Standardized text in {len(s['affected_columns'])} column(s)")
            st.rerun()

    with t_out:
        num_cols = classify_columns(df)["numerical"]
        if not num_cols:
            st.info("No numerical columns yet. Click **1-Click Smart Quick-Clean** or convert columns in Tab 3 first.")
        else:
            factor = st.slider("IQR Factor (Standard = 1.5)", 1.0, 3.0, 1.5, 0.25)
            iqr_df = detect_outliers_iqr(df, factor=factor)
            show_df(iqr_df, height=240)

            # Live visual Box Plot preview for selected column
            preview_col = st.selectbox("Inspect Outliers Visually (Live Box Plot)", num_cols, key="iqr_viz_col")
            try:
                show_chart(create_box_plot(df, y_col=preview_col, show_points="outliers"), height=330)
            except Exception:
                pass

            o1, o2 = st.columns(2)
            out_c = o1.multiselect("Select Numerical Columns to Handle", num_cols, default=[preview_col])
            act_map = {
                "cap": "Cap / Clip to IQR Bounds (Preserves all rows)",
                "replace_nan": "Replace Outliers with NaN (For later imputation)",
                "remove": "Remove Outlier Rows",
            }
            out_act = o2.selectbox("Handling Action", list(act_map.keys()), format_func=lambda k: act_map[k])
            if st.button("Apply IQR Outlier Handling", type="primary"):
                if not out_c:
                    st.warning("Select at least one numerical column.")
                else:
                    try:
                        upd, s = handle_outliers_iqr(df, columns=out_c, action=out_act, factor=factor)
                        st.session_state["cleaned_df"] = upd
                        st.session_state["cleaning_log"].append(
                            f"IQR ({out_act}, factor={factor}) on {', '.join(out_c)}: {s['total_outliers_affected']:,} affected"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    if st.session_state["cleaning_log"]:
        with st.expander(f"📜 Applied Cleaning Audit Log ({len(st.session_state['cleaning_log'])} steps)"):
            for i, step in enumerate(st.session_state["cleaning_log"], 1):
                st.write(f"{i}. {step}")


# =========================================================
# SECTION 4: EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================

def render_eda() -> None:
    render_hero_header(
        "📈 Exploratory Data Analysis (EDA)",
        "Mean, median, mode, std, min, max, frequency distributions, dynamic GroupBy aggregations, correlations, and visual relationship discovery.",
    )
    df_view, _ = pick_view_df()
    df = apply_filters(df_view, "eda")
    if df.empty:
        st.warning("No rows match your filter criteria.")
        return

    groups = classify_columns(df)
    num_cols, cat_cols = groups["numerical"], groups["categorical"]

    t1, t2, t3, t4, t5 = st.tabs([
        "Descriptive Stats",
        "Frequency Distributions",
        "Group-By & Aggregation",
        "Correlation Analysis",
        "Column Relationships",
    ])

    with t1:
        st.subheader("Numerical Statistics (Mean, Median, Mode, Std, Min, Max, IQR, Skewness)")
        if num_cols:
            sel = st.multiselect("Filter Numerical Columns (empty = all)", num_cols)
            show_df(compute_descriptive_stats(df, columns=sel or None), height=340)
        else:
            st.info("No numerical columns available. Convert numeric text columns in Data Cleaning first.")
        st.subheader("Categorical Summary (Mode & Cardinality)")
        show_df(compute_categorical_summary(df), height=300) if cat_cols else st.info("No categorical columns.")

    with t2:
        f1, f2, f3 = st.columns([2, 1, 1])
        fcol = f1.selectbox("Column", df.columns.tolist())
        topn = f2.slider("Top N", 5, 50, 15)
        delim = f3.text_input("Split Multi-Select By", "", placeholder="e.g. ;")
        sd = delim if delim else None
        fdf = compute_frequency_distribution(df, fcol, top_n=topn, split_delimiter=sd)
        show_df(fdf, height=300)
        if not fdf.empty:
            try:
                show_chart(create_bar_chart(df, x_col=fcol, top_n=min(topn, 20), horizontal=True, split_delimiter=sd))
            except Exception as exc:
                st.warning(str(exc))

    with t3:
        g1, g2, g3 = st.columns(3)
        gcols = g1.multiselect("Group By", df.columns.tolist())
        vcols = g2.multiselect("Target Value Columns", num_cols or df.columns.tolist())
        afuncs = g3.multiselect("Aggregations", ALLOWED_AGG_FUNCS, default=["count", "mean", "median"])
        if gcols:
            try:
                grp_res = perform_groupby_aggregation(df, gcols, vcols, afuncs or ["count"])
                show_df(grp_res, height=340)
                # Auto-chart first metric of GroupBy result
                metric_cols = [c for c in grp_res.columns if c not in gcols and pd.api.types.is_numeric_dtype(grp_res[c])]
                if len(gcols) == 1 and metric_cols and not grp_res.empty:
                    plot_g = grp_res.head(15).iloc[::-1]
                    fig_g = px.bar(
                        plot_g,
                        x=metric_cols[0],
                        y=gcols[0],
                        orientation="h",
                        color=metric_cols[0],
                        color_continuous_scale="Tealgrn",
                        title=f"Top {len(plot_g)} Groups by {metric_cols[0]}",
                    )
                    show_chart(fig_g, height=380)
            except Exception as exc:
                st.error(str(exc))
        else:
            st.info("Select one or more Group By columns to compute aggregations and visualize results.")

    with t4:
        if len(num_cols) < 2:
            st.info("Need at least 2 numerical columns for correlation analysis.")
        else:
            c1, c2 = st.columns([1, 2])
            method = c1.selectbox("Method", ["pearson", "spearman", "kendall"])
            ccols = c2.multiselect("Numerical Columns (empty = all)", num_cols)
            mat, pairs = compute_correlation_matrix(df, columns=ccols or None, method=method)
            if mat.empty:
                st.warning("Need at least 2 non-constant numerical columns.")
            else:
                show_df(mat.reset_index().rename(columns={"index": "Feature"}))
                st.markdown("**Top Correlated Pairs**")
                show_df(pairs.head(20))
                try:
                    show_chart(create_correlation_heatmap(df, columns=ccols or None, method=method))
                except Exception as exc:
                    st.warning(str(exc))

    with t5:
        all_c = df.columns.tolist()
        if len(all_c) < 2:
            st.info("Need at least 2 columns.")
        else:
            r1, r2 = st.columns(2)
            cx = r1.selectbox("Column X", all_c, index=0)
            cy = r2.selectbox("Column Y", all_c, index=1)
            if cx == cy:
                st.warning("Choose two different columns.")
            else:
                try:
                    rel = analyze_column_relationship(df, cx, cy)
                    st.markdown(f"<div class='insight-box good'>{rel['interpretation']}</div>", unsafe_allow_html=True)
                    if not rel["table"].empty:
                        show_df(rel["table"])
                    if rel["relationship_type"] == "categorical_categorical" and "percentage_table" in rel:
                        st.markdown("**Row Percentages (%)**")
                        show_df(rel["percentage_table"])

                    # Dynamic auto-matching chart for the relationship!
                    if rel["relationship_type"] == "numeric_numeric":
                        show_chart(create_scatter_plot(df, cx, cy, show_trendline=True), height=420)
                    elif rel["relationship_type"] == "categorical_numeric":
                        show_chart(
                            create_box_plot(df, y_col=rel["numerical_column"], x_col=rel["categorical_column"], top_n_groups=10),
                            height=420,
                        )
                    elif rel["relationship_type"] == "categorical_categorical" and "percentage_table" in rel:
                        pct_df = rel["percentage_table"].reset_index().melt(id_vars=cx, var_name=cy, value_name="Percentage (%)")
                        fig_rel = px.bar(
                            pct_df,
                            x=cx,
                            y="Percentage (%)",
                            color=cy,
                            barmode="stack",
                            title=f"{cy} Share Across {cx} (%)",
                            color_discrete_sequence=px.colors.qualitative.Set2,
                        )
                        show_chart(fig_rel, height=420)
                except Exception as exc:
                    st.error(str(exc))


# =========================================================
# SECTION 5: DYNAMIC VISUALIZATION STUDIO (ALL 7 CHARTS + AUTO-SUITE)
# =========================================================

def render_visualization() -> None:
    render_hero_header(
        "🎨 Dynamic Visualization Studio",
        "Build any of the 7 required interactive Plotly charts with full column selection — or launch the 1-Click Auto-Visual Suite on any dataset.",
    )
    df_view, _ = pick_view_df()
    df = apply_filters(df_view, "viz")
    if df.empty:
        st.warning("No rows match your filter criteria.")
        return

    tab_custom, tab_auto = st.tabs(["🛠️ Custom Chart Studio (All 7 Charts)", "⚡ 1-Click Auto-Visual Suite"])

    with tab_custom:
        groups = classify_columns(df)
        all_c, num_c, cat_c = df.columns.tolist(), groups["numerical"], groups["categorical"]

        top1, top2 = st.columns([1.4, 1.6])
        ctype = top1.selectbox("Select Chart Type", CHART_TYPES)
        custom_title = top2.text_input("Custom Chart Title (Optional)", value="", placeholder="Auto-generated if left blank")
        title_arg = custom_title.strip() or None

        fig, label = None, ctype

        try:
            if ctype == "Histogram":
                if not num_c:
                    st.warning("Histogram requires a numerical column. Convert numeric columns in Data Cleaning first.")
                    return
                c1, c2, c3 = st.columns(3)
                x = c1.selectbox("Numerical Column", num_c)
                clr = c2.selectbox("Color By (Optional)", ["None"] + all_c)
                bins = c3.slider("Bins", 5, 100, 30)
                o1, o2 = st.columns(2)
                fig = create_histogram(
                    df, x, nbins=bins, color_col=None if clr == "None" else clr,
                    show_marginal_box=o1.checkbox("Marginal Box", True),
                    show_mean_line=o2.checkbox("Mean Line", True),
                    title=title_arg,
                )
                label = f"Histogram_{x}"

            elif ctype == "Bar Chart":
                c1, c2, c3 = st.columns(3)
                x = c1.selectbox("Category (X)", cat_c or all_c)
                y = c2.selectbox("Value (Y — Optional)", ["Count (Frequency)"] + num_c)
                agg = c3.selectbox("Aggregation", ["mean", "median", "sum", "count", "min", "max"])
                o1, o2, o3 = st.columns(3)
                fig = create_bar_chart(
                    df, x, y_col=None if y == "Count (Frequency)" else y, agg_func=agg,
                    top_n=o1.slider("Top N", 3, 30, 12),
                    horizontal=o2.checkbox("Horizontal", True),
                    split_delimiter=o3.text_input("Split By", "", placeholder="e.g. ;") or None,
                    title=title_arg,
                )
                label = f"BarChart_{x}"

            elif ctype == "Pie Chart":
                c1, c2, c3 = st.columns(3)
                n = c1.selectbox("Category", cat_c or all_c)
                v = c2.selectbox("Values (Optional)", ["Count (Frequency)"] + num_c)
                topn = c3.slider("Top Slices", 3, 15, 8)
                o1, o2, o3 = st.columns(3)
                fig = create_pie_chart(
                    df, n, values_col=None if v == "Count (Frequency)" else v, top_n=topn,
                    donut=o1.checkbox("Donut", True),
                    group_others=o2.checkbox("Group 'Other'", True),
                    split_delimiter=o3.text_input("Split By", "", placeholder="e.g. ;") or None,
                    title=title_arg,
                )
                label = f"PieChart_{n}"

            elif ctype == "Box Plot":
                if not num_c:
                    st.warning("Box Plot requires a numerical column.")
                    return
                c1, c2, c3 = st.columns(3)
                y = c1.selectbox("Numerical (Y)", num_c)
                x = c2.selectbox("Group By (X — Optional)", ["None"] + cat_c + num_c)
                pts = c3.selectbox("Points", ["outliers", "none", "suspectedoutliers"])
                fig = create_box_plot(
                    df, y_col=y, x_col=None if x == "None" else x,
                    top_n_groups=st.slider("Max Groups", 3, 20, 10), show_points=pts,
                    title=title_arg,
                )
                label = f"BoxPlot_{y}"

            elif ctype == "Scatter Plot":
                if len(num_c) < 2:
                    st.warning("Scatter Plot requires at least 2 numerical columns.")
                    return
                c1, c2, c3 = st.columns(3)
                x = c1.selectbox("X (Numerical)", num_c, index=0)
                y = c2.selectbox("Y (Numerical)", num_c, index=1)
                clr = c3.selectbox("Color By (Optional)", ["None"] + all_c)
                o1, o2 = st.columns(2)
                sz = o1.selectbox("Size By (Optional)", ["None"] + num_c)
                fig = create_scatter_plot(
                    df, x, y, color_col=None if clr == "None" else clr,
                    size_col=None if sz == "None" else sz,
                    show_trendline=o2.checkbox("Linear Trendline", True),
                    title=title_arg,
                )
                label = f"Scatter_{x}_vs_{y}"

            elif ctype == "Line Chart":
                if not num_c:
                    st.warning("Line Chart requires a numerical Y column.")
                    return
                c1, c2, c3, c4 = st.columns(4)
                x = c1.selectbox("X-Axis", all_c)
                y = c2.selectbox("Y-Axis (Numerical)", num_c)
                agg = c3.selectbox("Aggregation", ["mean", "median", "sum", "min", "max", "count"])
                clr = c4.selectbox("Split Line By", ["None"] + cat_c)
                fig = create_line_chart(
                    df, x, y, agg_func=agg, color_col=None if clr == "None" else clr,
                    title=title_arg,
                )
                label = f"LineChart_{y}_by_{x}"

            elif ctype == "Correlation Heatmap":
                if len(num_c) < 2:
                    st.warning("Correlation Heatmap requires at least 2 numerical columns.")
                    return
                c1, c2 = st.columns([1, 2])
                m = c1.selectbox("Method", ["pearson", "spearman", "kendall"])
                sel = c2.multiselect("Numerical Columns (empty = all)", num_c)
                fig = create_correlation_heatmap(df, columns=sel or None, method=m, title=title_arg)
                label = f"Heatmap_{m}"
        except Exception as exc:
            st.error(f"Could not generate {ctype}: {exc}")
            return

        if fig is not None:
            show_chart(fig)
            b1, b2, b3 = st.columns(3)
            b1.download_button("⬇ Download HTML", data=export_figure_to_html(fig), file_name=f"{label}.html", mime="text/html")
            with b2:
                if st.button("🖼️ Prepare PNG Image"):
                    with st.spinner("Rendering PNG..."):
                        png, _ = export_figure_to_png(fig)
                    if png:
                        st.download_button("⬇ Download PNG", data=png, file_name=f"{label}.png", mime="image/png", key=f"png_{label}")
                    else:
                        st.warning("PNG export unavailable on this machine; use HTML download or chart camera icon.")
            with b3:
                if st.button("💾 Save to Export Gallery"):
                    k, n = label, 2
                    while k in st.session_state["saved_charts"]:
                        k = f"{label}_{n}"
                        n += 1
                    st.session_state["saved_charts"][k] = fig
                    st.success(f"Saved '{k}' ({len(st.session_state['saved_charts'])} total).")

    with tab_auto:
        st.markdown(
            "Automatically analyzes your uploaded dataset's schema and builds **every applicable chart type** "
            "(Histogram, Bar, Pie, Box, Scatter, Line, Correlation Heatmap) with zero manual setup."
        )
        auto_charts = generate_auto_visual_suite(df)
        if not auto_charts:
            st.warning("No charts could be auto-generated. Try converting numeric columns in Data Cleaning first.")
        else:
            if st.button(f"💾 Save All {len(auto_charts)} Auto-Charts to Export Gallery", type="primary"):
                for cname, cfig in auto_charts.items():
                    st.session_state["saved_charts"][cname] = cfig
                st.success(f"Saved {len(auto_charts)} charts to Export Gallery!")

            chart_items = list(auto_charts.items())
            for i in range(0, len(chart_items), 2):
                cols = st.columns(2)
                for j in range(2):
                    if i + j < len(chart_items):
                        cname, cfig = chart_items[i + j]
                        with cols[j]:
                            show_chart(cfig, height=400)


# =========================================================
# SECTION 6: DATA PREPROCESSING
# =========================================================

def render_preprocessing() -> None:
    render_hero_header(
        "⚙️ ML Data Preprocessing Pipeline",
        "Configure imputation, Label Encoding, One-Hot Encoding, StandardScaler, and MinMaxScaler on an isolated ML-ready dataset.",
    )
    if st.session_state["preprocessed_df"] is None:
        st.session_state["preprocessed_df"] = st.session_state["cleaned_df"].copy()

    df_p = st.session_state["preprocessed_df"]
    rd = get_preprocessing_readiness(df_p)

    # Visual ML-Readiness Score
    total_cells = max(rd["rows"] * rd["columns"], 1)
    comp_score = (1.0 - rd["total_missing"] / total_cells) * 50.0
    enc_score = (len(rd["numerical_columns"]) / max(rd["columns"], 1)) * 50.0
    ml_ready_pct = int(round(min(100.0, comp_score + enc_score)))

    m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 1.35])
    m1.metric("Rows", f"{rd['rows']:,}")
    m2.metric("Columns", f"{rd['columns']:,}")
    m3.metric("Missing Cells", f"{rd['total_missing']:,}")
    m4.metric("Categorical Left", f"{len(rd['categorical_columns'])}")
    with m5:
        st.write("")
        if st.button("↺ Sync / Reset from Cleaned"):
            st.session_state["preprocessed_df"] = st.session_state["cleaned_df"].copy()
            st.session_state["preprocessing_log"] = []
            st.session_state["last_le_mappings"] = {}
            st.session_state["last_scale_comparison"] = None
            st.session_state["last_scale_before_series"] = None
            st.session_state["last_scale_after_series"] = None
            st.rerun()

    st.progress(ml_ready_pct / 100.0, text=f"ML Readiness Progress: {ml_ready_pct}% (Completeness + Numeric Encoding)")
    st.info("**ML Best Practice:** Fit imputers and scalers on training splits only in supervised modeling to prevent data leakage.")

    t_imp, t_enc, t_sc = st.tabs(["1. Missing Imputation", "2. Label & One-Hot Encoding", "3. Standard & MinMax Scaling"])

    with t_imp:
        i1, i2, i3 = st.columns(3)
        icols = i1.multiselect("Columns (empty = all)", df_p.columns.tolist())
        n_st = i2.selectbox("Numerical Strategy", ["median", "mean", "most_frequent", "constant", "none"])
        c_st = i3.selectbox("Categorical Strategy", ["most_frequent", "constant", "none"])
        n_val = st.number_input("Numeric Constant", value=0.0) if n_st == "constant" else 0.0
        c_val = st.text_input("Categorical Constant", value="Missing") if c_st == "constant" else "Missing"
        if st.button("Apply Imputation", type="primary"):
            try:
                upd, s = impute_missing_data(df_p, icols or None, n_st, c_st, n_val, c_val)
                st.session_state["preprocessed_df"] = upd
                st.session_state["preprocessing_log"].append(f"Imputed ({n_st}/{c_st}): resolved {s['missing_resolved']:,} cells")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with t_enc:
        cats = rd["categorical_columns"]
        if not cats:
            st.success("All columns are already numeric/encoded!")
        else:
            col_le, col_ohe = st.columns(2)
            with col_le:
                st.subheader("Label Encoding")
                le_c = st.multiselect("Columns for Label Encoding", cats, key="le_c")
                le_pol = st.selectbox("Missing Policy", ["preserve", "encode_as_missing"])
                if st.button("Apply Label Encoding", type="primary"):
                    if not le_c:
                        st.warning("Select at least one column.")
                    else:
                        try:
                            upd, s = apply_label_encoding(df_p, le_c, missing_policy=le_pol)
                            st.session_state["preprocessed_df"] = upd
                            st.session_state["last_le_mappings"] = s["mappings"]
                            st.session_state["preprocessing_log"].append(f"Label Encoded: {', '.join(s['encoded_columns'])}")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
            with col_ohe:
                st.subheader("One-Hot Encoding")
                ohe_c = st.multiselect("Columns for One-Hot Encoding", cats, key="ohe_c")
                o1, o2 = st.columns(2)
                dfirst = o1.checkbox("Drop First", True)
                dna = o2.checkbox("Dummy NA", False)
                maxc = st.slider("High-Cardinality Limit", 10, 200, 50, 10)
                if st.button("Apply One-Hot Encoding", type="primary"):
                    if not ohe_c:
                        st.warning("Select at least one column.")
                    else:
                        try:
                            upd, s = apply_one_hot_encoding(df_p, ohe_c, drop_first=dfirst, dummy_na=dna, max_cardinality=maxc)
                            st.session_state["preprocessed_df"] = upd
                            st.session_state["preprocessing_log"].append(
                                f"One-Hot Encoded {', '.join(s['encoded_columns'])} (+{s['new_columns_count']} cols)"
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
        if st.session_state["last_le_mappings"]:
            with st.expander("Last Label Encoding Mappings"):
                for cname, mp in st.session_state["last_le_mappings"].items():
                    st.markdown(f"**{cname}**")
                    show_df(pd.DataFrame(list(mp.items()), columns=["Label", "Code"]).head(30))

    with t_sc:
        nums = rd["numerical_columns"]
        if not nums:
            st.warning("No numerical columns available.")
        else:
            s1, s2 = st.columns(2)
            scols = s1.multiselect("Numerical Columns to Scale", nums)
            stype = s2.selectbox("Scaler", ["StandardScaler", "MinMaxScaler"])
            lo, hi = 0.0, 1.0
            if stype == "MinMaxScaler":
                r1, r2 = st.columns(2)
                lo, hi = r1.number_input("Min", value=0.0), r2.number_input("Max", value=1.0)
            if st.button("Apply Scaling", type="primary"):
                if not scols:
                    st.warning("Select at least one numerical column.")
                else:
                    try:
                        first_col = scols[0]
                        before_vals = df_p[first_col].dropna().astype(float).head(2000).tolist()
                        upd, s = apply_standard_scaler(df_p, scols) if stype == "StandardScaler" else apply_minmax_scaler(df_p, scols, (lo, hi))
                        after_vals = upd[first_col].dropna().astype(float).head(2000).tolist()
                        st.session_state["preprocessed_df"] = upd
                        st.session_state["last_scale_comparison"] = s["comparison"]
                        st.session_state["last_scale_col_name"] = first_col
                        st.session_state["last_scale_before_series"] = before_vals
                        st.session_state["last_scale_after_series"] = after_vals
                        st.session_state["preprocessing_log"].append(f"Applied {s['method']} to {', '.join(s['scaled_columns'])}")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        if st.session_state["last_scale_comparison"] is not None:
            st.markdown("**Before vs After Scaling Summary**")
            show_df(st.session_state["last_scale_comparison"])
            if st.session_state["last_scale_before_series"] and st.session_state["last_scale_after_series"]:
                b_col, a_col = st.columns(2)
                cname = st.session_state["last_scale_col_name"]
                with b_col:
                    fig_b = px.histogram(x=st.session_state["last_scale_before_series"], nbins=30, title=f"Before Scaling: {cname}", color_discrete_sequence=["#94a3b8"])
                    show_chart(fig_b, height=300)
                with a_col:
                    fig_a = px.histogram(x=st.session_state["last_scale_after_series"], nbins=30, title=f"After Scaling: {cname}", color_discrete_sequence=["#10b981"])
                    show_chart(fig_a, height=300)

    st.markdown("---")
    st.subheader("Preprocessed Dataset Preview (First 15 Rows)")
    show_df(st.session_state["preprocessed_df"].head(15))


# =========================================================
# SECTION 7: EXPORT & DOWNLOAD
# =========================================================

def render_export() -> None:
    render_hero_header(
        "📥 Export & Download Center",
        "Download cleaned or preprocessed datasets (CSV / Excel), generate executive HTML & PDF reports, and bundle saved interactive visualizations.",
    )
    dname = st.session_state["dataset_name"] or "dataset"
    base = os.path.splitext(dname)[0]
    log = get_pipeline_log()

    versions: Dict[str, pd.DataFrame] = {
        "Cleaned Dataset": st.session_state["cleaned_df"],
        "Original Dataset": st.session_state["original_df"],
    }
    if st.session_state["preprocessed_df"] is not None:
        versions["Preprocessed Dataset"] = st.session_state["preprocessed_df"]

    st.subheader("1. Download Dataset (CSV / Excel)")
    sel = st.selectbox("Dataset Version", list(versions.keys()), key="exp_v")
    edf = versions[sel]
    slug = sel.lower().replace(" ", "_")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download CSV (.csv)", data=export_dataframe_to_csv(edf), file_name=f"{base}_{slug}.csv", mime="text/csv")
    with c2:
        if st.button("Prepare Excel (.xlsx)"):
            with st.spinner("Building styled Excel workbook..."):
                xbytes = export_dataframe_to_excel(edf, sheet_name=sel, include_summary_sheet=True, pipeline_log=log)
            st.download_button(
                "⬇ Click to Download Excel (.xlsx)",
                data=xbytes,
                file_name=f"{base}_{slug}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    st.markdown("---")
    st.subheader("2. Export Analysis & Quality Report (HTML & PDF Bonus)")
    rver = st.selectbox("Report Dataset Version", list(versions.keys()), key="rep_v")
    rdf = versions[rver]
    r1, r2 = st.columns(2)
    with r1:
        if st.button("Generate HTML Analysis Report"):
            with st.spinner("Generating HTML report..."):
                hbytes = generate_html_report(rdf, dataset_name=dname, dataset_stage=rver, pipeline_log=log)
            st.download_button("⬇ Download HTML Report", data=hbytes, file_name=f"{base}_report.html", mime="text/html")
    with r2:
        if st.button("Generate PDF Report (Bonus)", type="primary"):
            with st.spinner("Generating formatted PDF report..."):
                pbytes = generate_pdf_report(rdf, dataset_name=dname, dataset_stage=rver, pipeline_log=log)
            st.download_button("⬇ Download PDF Report", data=pbytes, file_name=f"{base}_report.pdf", mime="application/pdf")

    st.markdown("---")
    st.subheader("3. Download Generated Visualizations")
    charts = st.session_state["saved_charts"]
    if not charts:
        st.info("No saved charts yet. Go to **5. Visualization** (Custom Studio or 1-Click Auto-Visual Suite) and click Save.")
    else:
        inc_png = st.checkbox("Include high-res PNG images in ZIP (if supported)", True)
        if st.button("Prepare All Saved Charts (ZIP)", type="primary"):
            with st.spinner("Bundling visualizations..."):
                zbytes, warns = export_charts_to_zip(charts, include_png=inc_png)
            st.download_button("⬇ Download Charts ZIP", data=zbytes, file_name=f"{base}_charts.zip", mime="application/zip")
            if warns:
                st.caption("Some PNG exports were skipped; interactive HTML charts are included.")
        for lbl, fig in list(charts.items()):
            with st.expander(f"Chart: {lbl}"):
                show_chart(fig)
                st.download_button(f"⬇ Download {lbl} (HTML)", data=export_figure_to_html(fig), file_name=f"{lbl}.html", mime="text/html", key=f"dl_{lbl}")


# =========================================================
# LANDING PAGE & MAIN ENTRYPOINT
# =========================================================

def render_landing() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>⚡ AutoData Studio — Automated Data Analysis &amp; Visualization Platform</h1>
            <p>Upload ANY CSV or Excel dataset from the sidebar to automatically profile, clean, explore, visualize, preprocess, and export — with zero code changes.</p>
            <div class="badge-row">
                <span class="pill pill-green">✅ 100% Dataset-Independent</span>
                <span class="pill">📊 7 Official Sections</span>
                <span class="pill">🎨 7 Dynamic Chart Types + Auto-Suite</span>
                <span class="pill pill-amber">⭐ All 6 Bonus Features Included</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1 = st.columns(4)
    cards_row1 = [
        ("1. Executive Dashboard", "Instant KPI cards, Data Quality Gauge (0–100), automated smart insights, live overview charts & 1-Click Quick-Clean."),
        ("2. Data Explorer", "Dimensions, full schema, head/tail preview, numerical vs categorical split, auto type detection & live Column Profiler."),
        ("3. Data Cleaning", "Missing values (8 strategies + hidden tokens), duplicates, type conversion, text standardization & visual IQR Outlier studio."),
        ("4. EDA Engine", "Mean, Median, Mode, Std, Min, Max, frequencies (with multi-select split), dynamic GroupBy, correlations & auto-charted relationships."),
    ]
    for col, (title, desc) in zip(r1, cards_row1):
        with col:
            st.markdown(f"<div class='feature-card'><h4>{title}</h4><p>{desc}</p></div>", unsafe_allow_html=True)

    r2 = st.columns(3)
    cards_row2 = [
        ("5. Visualization Studio", "Histogram, Bar, Pie, Box, Scatter, Line, Correlation Heatmap + 1-Click Auto-Visual Suite + HTML/PNG export."),
        ("6. ML Preprocessing", "SimpleImputer, Label Encoding (with mappings), One-Hot Encoding (with safeguard), StandardScaler & MinMaxScaler + visual before/after."),
        ("7. Export & Download", "Export Cleaned or Preprocessed CSV/Excel, executive HTML & PDF reports, and ZIP bundles of all saved charts."),
    ]
    for col, (title, desc) in zip(r2, cards_row2):
        with col:
            st.markdown(f"<div class='feature-card'><h4>{title}</h4><p>{desc}</p></div>", unsafe_allow_html=True)


def main() -> None:
    inject_custom_css()
    init_state()
    section = render_sidebar()

    if st.session_state["original_df"] is None:
        render_landing()
        return

    pages = {
        "1. Dashboard": render_dashboard,
        "2. Data Explorer": render_explorer,
        "3. Data Cleaning": render_cleaning,
        "4. Exploratory Data Analysis": render_eda,
        "5. Visualization": render_visualization,
        "6. Data Preprocessing": render_preprocessing,
        "7. Export & Download": render_export,
    }
    pages[section]()


if __name__ == "__main__":
    main()
