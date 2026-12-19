from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


CHART_TYPES = [
    "Histogram",
    "Bar Chart",
    "Pie Chart",
    "Box Plot",
    "Scatter Plot",
    "Line Chart",
    "Correlation Heatmap",
]

DEFAULT_TEMPLATE = "plotly_white"


def _apply_common_layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16)),
        template=DEFAULT_TEMPLATE,
        height=height,
        margin=dict(l=40, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


def _is_numeric_series(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])


# =========================================================
# 1. HISTOGRAM
# =========================================================

def create_histogram(
    df: pd.DataFrame,
    x_col: str,
    nbins: int = 30,
    color_col: Optional[str] = None,
    show_marginal_box: bool = True,
    show_mean_line: bool = True,
    title: Optional[str] = None,
) -> go.Figure:
    if not _is_numeric_series(df, x_col):
        raise ValueError(f"Histogram requires a numerical column. '{x_col}' is not numerical.")

    cols = [x_col] + ([color_col] if color_col and color_col in df.columns and color_col != x_col else [])
    plot_df = df[cols].dropna(subset=[x_col])
    if plot_df.empty:
        raise ValueError(f"Column '{x_col}' has no non-null values to plot.")

    use_color = color_col if (color_col and color_col in plot_df.columns and color_col != x_col) else None
    if use_color and plot_df[use_color].nunique(dropna=True) > 12:
        top_vals = plot_df[use_color].value_counts().head(10).index
        plot_df = plot_df[plot_df[use_color].isin(top_vals)]

    fig = px.histogram(
        plot_df,
        x=x_col,
        nbins=nbins,
        color=use_color,
        marginal="box" if show_marginal_box else None,
        opacity=0.85,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )

    if show_mean_line:
        mean_val = float(plot_df[x_col].mean())
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#D9534F",
            annotation_text=f"Mean: {mean_val:,.2f}",
            annotation_position="top right",
        )

    chart_title = title or f"Histogram of {x_col}"
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 2. BAR CHART
# =========================================================

def create_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str] = None,
    agg_func: str = "mean",
    top_n: int = 15,
    horizontal: bool = False,
    split_delimiter: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    if x_col not in df.columns:
        raise ValueError(f"Column '{x_col}' not found in dataset.")

    # Mode A: Frequency count bar chart (when y_col is None)
    if not y_col:
        if split_delimiter:
            non_null = df[x_col].dropna().astype(str)
            exploded = non_null.str.split(split_delimiter).explode().str.strip()
            exploded = exploded[exploded != ""]
            counts = exploded.value_counts().head(top_n)
        else:
            counts = df[x_col].dropna().astype(str).value_counts().head(top_n)

        if counts.empty:
            raise ValueError(f"No valid values in '{x_col}' to plot.")

        plot_df = counts.reset_index()
        plot_df.columns = [x_col, "Count"]
        metric_label = "Count"
        chart_title = title or f"Top {len(plot_df)} Categories in {x_col} (Count)"
    else:
        # Mode B: Aggregated numeric Y by category X
        if not _is_numeric_series(df, y_col):
            raise ValueError(f"Y-axis column '{y_col}' must be numerical for aggregated Bar Chart.")
        valid_aggs = {"mean", "median", "sum", "count", "min", "max"}
        if agg_func not in valid_aggs:
            raise ValueError(f"Invalid aggregation '{agg_func}'. Choose from {sorted(valid_aggs)}.")

        sub = df[[x_col, y_col]].dropna()
        if sub.empty:
            raise ValueError(f"No valid paired records for '{x_col}' and '{y_col}'.")

        top_cats = sub[x_col].value_counts().head(top_n).index
        sub = sub[sub[x_col].isin(top_cats)]

        plot_df = (
            sub.groupby(x_col, observed=True)[y_col]
            .agg(agg_func)
            .reset_index()
        )
        metric_label = f"{agg_func.title()} of {y_col}"
        plot_df.columns = [x_col, metric_label]
        plot_df[x_col] = plot_df[x_col].astype(str)
        plot_df[metric_label] = plot_df[metric_label].round(2)
        plot_df = plot_df.sort_values(by=metric_label, ascending=False)
        chart_title = title or f"{metric_label} by {x_col} (Top {len(plot_df)})"

    if horizontal:
        plot_df = plot_df.iloc[::-1]
        fig = px.bar(
            plot_df,
            x=metric_label,
            y=x_col,
            orientation="h",
            text=metric_label,
            color=metric_label,
            color_continuous_scale="Tealgrn",
        )
    else:
        fig = px.bar(
            plot_df,
            x=x_col,
            y=metric_label,
            text=metric_label,
            color=x_col,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )

    fig.update_traces(texttemplate="%{text:,.2~s}" if y_col else "%{text:,}", textposition="outside")
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 3. PIE CHART
# =========================================================

def create_pie_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: Optional[str] = None,
    agg_func: str = "sum",
    top_n: int = 8,
    group_others: bool = True,
    donut: bool = False,
    split_delimiter: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    if names_col not in df.columns:
        raise ValueError(f"Column '{names_col}' not found in dataset.")

    if not values_col:
        if split_delimiter:
            non_null = df[names_col].dropna().astype(str)
            exploded = non_null.str.split(split_delimiter).explode().str.strip()
            exploded = exploded[exploded != ""]
            counts = exploded.value_counts()
        else:
            counts = df[names_col].dropna().astype(str).value_counts()

        if counts.empty:
            raise ValueError(f"No valid values in '{names_col}' to plot.")

        if len(counts) > top_n:
            top_part = counts.head(top_n)
            if group_others:
                others_sum = counts.iloc[top_n:].sum()
                top_part = pd.concat([top_part, pd.Series({"Other": others_sum})])
            counts = top_part

        plot_df = counts.reset_index()
        plot_df.columns = [names_col, "Count"]
        val_label = "Count"
        chart_title = title or f"Distribution of {names_col}"
    else:
        if not _is_numeric_series(df, values_col):
            raise ValueError(f"Values column '{values_col}' must be numerical for Pie Chart.")
        sub = df[[names_col, values_col]].dropna()
        sub = sub[sub[values_col] >= 0]
        if sub.empty:
            raise ValueError(f"No non-negative values available for '{values_col}'.")

        grouped = sub.groupby(names_col, observed=True)[values_col].agg(agg_func).sort_values(ascending=False)
        if len(grouped) > top_n:
            top_part = grouped.head(top_n)
            if group_others:
                others_val = grouped.iloc[top_n:].sum()
                top_part = pd.concat([top_part, pd.Series({"Other": others_val})])
            grouped = top_part

        plot_df = grouped.reset_index()
        val_label = f"{agg_func.title()} of {values_col}"
        plot_df.columns = [names_col, val_label]
        plot_df[names_col] = plot_df[names_col].astype(str)
        chart_title = title or f"{val_label} Share by {names_col}"

    fig = px.pie(
        plot_df,
        names=names_col,
        values=val_label,
        hole=0.35 if donut else 0.0,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 4. BOX PLOT
# =========================================================

def create_box_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    top_n_groups: int = 12,
    show_points: str = "outliers",
    title: Optional[str] = None,
) -> go.Figure:
    if not _is_numeric_series(df, y_col):
        raise ValueError(f"Box Plot requires a numerical Y column. '{y_col}' is not numerical.")

    cols = [y_col] + ([x_col] if x_col and x_col in df.columns and x_col != y_col else [])
    plot_df = df[cols].dropna(subset=[y_col])
    if plot_df.empty:
        raise ValueError(f"Column '{y_col}' has no non-null values to plot.")

    use_x = x_col if (x_col and x_col in plot_df.columns and x_col != y_col) else None
    if use_x:
        plot_df = plot_df.dropna(subset=[use_x])
        if plot_df[use_x].nunique() > top_n_groups:
            top_cats = plot_df[use_x].value_counts().head(top_n_groups).index
            plot_df = plot_df[plot_df[use_x].isin(top_cats)]
        plot_df[use_x] = plot_df[use_x].astype(str)

    points_arg = False if show_points == "none" else show_points
    fig = px.box(
        plot_df,
        x=use_x,
        y=y_col,
        color=use_x,
        points=points_arg,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )

    chart_title = title or (f"Box Plot of {y_col} by {use_x}" if use_x else f"Box Plot of {y_col}")
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 5. SCATTER PLOT
# =========================================================

def create_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    show_trendline: bool = True,
    max_points: int = 5000,
    title: Optional[str] = None,
) -> go.Figure:
    if not _is_numeric_series(df, x_col) or not _is_numeric_series(df, y_col):
        raise ValueError("Scatter Plot requires two numerical columns for X and Y.")
    if x_col == y_col:
        raise ValueError("Please select two different numerical columns for Scatter Plot.")

    cols = [x_col, y_col]
    use_color = color_col if (color_col and color_col in df.columns and color_col not in cols) else None
    use_size = size_col if (size_col and _is_numeric_series(df, size_col) and size_col not in cols) else None
    if use_color:
        cols.append(use_color)
    if use_size:
        cols.append(use_size)

    plot_df = df[cols].dropna(subset=[x_col, y_col])
    if use_size:
        plot_df = plot_df.dropna(subset=[use_size])
        plot_df = plot_df[plot_df[use_size] >= 0]

    if plot_df.empty:
        raise ValueError(f"No valid paired numeric records for '{x_col}' and '{y_col}'.")

    sampled_note = ""
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(max_points, random_state=42)
        sampled_note = f" (Sampled {max_points:,} points)"

    if use_color and not _is_numeric_series(plot_df, use_color) and plot_df[use_color].nunique(dropna=True) > 12:
        top_vals = plot_df[use_color].value_counts().head(10).index
        plot_df = plot_df[plot_df[use_color].isin(top_vals)]

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color=use_color,
        size=use_size,
        opacity=0.65,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )

    if show_trendline and len(plot_df) >= 3 and plot_df[x_col].nunique() > 1:
        x_vals = plot_df[x_col].astype(float)
        y_vals = plot_df[y_col].astype(float)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name="Linear Trendline",
                line=dict(color="#1F2937", width=2.2, dash="dash"),
            )
        )

    chart_title = title or f"Scatter Plot: {x_col} vs {y_col}{sampled_note}"
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 6. LINE CHART
# =========================================================

def create_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    agg_func: str = "mean",
    color_col: Optional[str] = None,
    max_x_points: int = 100,
    title: Optional[str] = None,
) -> go.Figure:
    if x_col not in df.columns:
        raise ValueError(f"X-axis column '{x_col}' not found in dataset.")
    if not _is_numeric_series(df, y_col):
        raise ValueError(f"Line Chart requires a numerical Y-axis column. '{y_col}' is not numerical.")

    valid_aggs = {"mean", "median", "sum", "min", "max", "count"}
    if agg_func not in valid_aggs:
        raise ValueError(f"Invalid aggregation '{agg_func}'. Choose from {sorted(valid_aggs)}.")

    use_color = color_col if (color_col and color_col in df.columns and color_col not in (x_col, y_col)) else None
    cols = [x_col, y_col] + ([use_color] if use_color else [])
    sub = df[cols].dropna(subset=[x_col, y_col])
    if use_color:
        sub = sub.dropna(subset=[use_color])
        if sub[use_color].nunique() > 8:
            top_c = sub[use_color].value_counts().head(6).index
            sub = sub[sub[use_color].isin(top_c)]

    if sub.empty:
        raise ValueError(f"No valid paired records for '{x_col}' and '{y_col}'.")

    group_keys = [x_col, use_color] if use_color else [x_col]
    agg_df = (
        sub.groupby(group_keys, observed=True)[y_col]
        .agg(agg_func)
        .reset_index()
        .sort_values(by=x_col)
    )

    if agg_df[x_col].nunique() > max_x_points:
        unique_x = agg_df[x_col].drop_duplicates().tolist()
        step = max(1, len(unique_x) // max_x_points)
        keep_x = set(unique_x[::step])
        agg_df = agg_df[agg_df[x_col].isin(keep_x)]

    y_label = f"{agg_func.title()} of {y_col}"
    agg_df = agg_df.rename(columns={y_col: y_label})

    fig = px.line(
        agg_df,
        x=x_col,
        y=y_label,
        color=use_color,
        markers=True,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )

    chart_title = title or f"Line Chart: {y_label} across {x_col}"
    return _apply_common_layout(fig, chart_title)


# =========================================================
# 7. CORRELATION HEATMAP
# =========================================================

def create_correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    title: Optional[str] = None,
) -> go.Figure:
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
        raise ValueError(
            "Correlation Heatmap requires at least 2 non-constant numerical columns. "
            "Convert numeric text columns in Data Cleaning first if needed."
        )

    corr_mat = df[usable_cols].corr(method=method).round(2)

    fig = px.imshow(
        corr_mat,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )

    dynamic_height = max(480, min(900, 45 * len(usable_cols) + 180))
    chart_title = title or f"Correlation Heatmap ({method.title()})"
    return _apply_common_layout(fig, chart_title, height=dynamic_height)


# =========================================================
# CHART EXPORT HELPERS (PNG + INTERACTIVE HTML)
# =========================================================

def export_figure_to_html(fig: go.Figure) -> bytes:
    """Export any Plotly figure as a standalone interactive HTML file (bytes)."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")


def export_figure_to_png(fig: go.Figure, width: int = 1100, height: int = 650, scale: int = 2) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Export any Plotly figure as a high-resolution PNG image (requires kaleido).
    Returns (png_bytes, error_message) so the UI can gracefully fall back to HTML export if needed.
    """
    try:
        png_bytes = fig.to_image(format="png", width=width, height=height, scale=scale)
        return png_bytes, None
    except Exception as exc:
        return None, str(exc)