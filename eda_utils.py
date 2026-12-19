"""
eda_utils.py
Statistics and charts. All functions take column names from the user,
so they work with any dataset.
"""
import pandas as pd
import plotly.express as px

from data_utils import split_columns


def describe_numeric(df):
    """mean, median, mode, std, min, max for every numeric column."""
    numeric = split_columns(df)[0]
    if not numeric:
        return pd.DataFrame()
    t = pd.DataFrame({
        "mean": df[numeric].mean(),
        "median": df[numeric].median(),
        "mode": df[numeric].mode().iloc[0],
        "std": df[numeric].std(),
        "min": df[numeric].min(),
        "max": df[numeric].max(),
        "skew": df[numeric].skew(),
    })
    return t.round(3)


def frequency_table(df, col):
    """Frequency distribution of one column."""
    t = df[col].value_counts(dropna=False).reset_index()
    t.columns = [col, "count"]
    t["percent"] = (t["count"] / t["count"].sum() * 100).round(2)
    return t


def group_stats(df, group_col, value_col, func):
    """Group-by and aggregation."""
    if group_col == value_col:
        raise ValueError("Choose different columns for group-by and value.")
    return df.groupby(group_col)[value_col].agg(func).reset_index()


def correlation_table(df):
    numeric = split_columns(df)[0]
    return df[numeric].corr().round(3)


def top_correlations(df, n=10):
    """Strongest pairs of numeric columns (ignores the diagonal)."""
    corr = correlation_table(df)
    pairs = corr.where(~pd.DataFrame(
        [[i >= j for j in range(len(corr))] for i in range(len(corr))],
        index=corr.index, columns=corr.columns)).stack().reset_index()
    pairs.columns = ["column 1", "column 2", "correlation"]
    return pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).head(n)


def auto_insights(df, target=None):
    """A few sentences that describe the data. Built from the data itself."""
    notes = []
    numeric, categorical = split_columns(df)
    pairs = top_correlations(df, 3) if len(numeric) > 1 else pd.DataFrame()
    for _, r in pairs.iterrows():
        if abs(r["correlation"]) >= 0.5:
            way = "positively" if r["correlation"] > 0 else "negatively"
            notes.append(f"'{r['column 1']}' and '{r['column 2']}' are strongly {way} "
                         f"correlated (r = {r['correlation']}).")
    skewed = [c for c in numeric if abs(df[c].skew()) > 1]
    if skewed:
        notes.append("Skewed columns: " + ", ".join(skewed[:6]) + ".")
    if target is not None and target in df.columns and df[target].nunique() <= 10:
        share = df[target].value_counts(normalize=True) * 100
        notes.append("Target distribution: " + ", ".join(f"{k} = {v:.1f}%" for k, v in share.items()) + ".")
        if numeric:
            num = [c for c in numeric if c != target]
            if num:
                means = df.groupby(target)[num].mean()
                spread = (means.max() - means.min()) / (df[num].std() + 1e-9)
                best = spread.sort_values(ascending=False).head(3).index.tolist()
                notes.append("Columns whose average differs most between target groups: "
                             + ", ".join(best) + ".")
    return notes


# ---------------------------------------------------------------- charts
CHART_TYPES = ["Histogram", "Bar chart", "Pie chart", "Box plot", "Scatter plot",
               "Line chart", "Count plot", "Correlation heatmap"]


def make_chart(df, chart, x=None, y=None, color=None):
    """Build one plotly figure. The x, y, color columns come from the user."""
    if chart == "Histogram":
        fig = px.histogram(df, x=x, color=color, marginal="box", title=f"Distribution of {x}")
    elif chart == "Bar chart":
        data = df.groupby(x)[y].mean().reset_index()
        fig = px.bar(data, x=x, y=y, title=f"Average {y} by {x}")
    elif chart == "Pie chart":
        data = frequency_table(df, x)
        fig = px.pie(data, names=x, values="count", title=f"Share of each value of {x}")
    elif chart == "Box plot":
        fig = px.box(df, x=color, y=x, color=color, title=f"Box plot of {x}")
    elif chart == "Scatter plot":
        fig = px.scatter(df, x=x, y=y, color=color, title=f"{y} vs {x}")
    elif chart == "Line chart":
        data = df.sort_values(x)
        fig = px.line(data, x=x, y=y, color=color, title=f"{y} over {x}")
    elif chart == "Count plot":
        fig = px.histogram(df, x=x, color=color, barmode="group", title=f"Count of {x}")
        fig.update_xaxes(type="category")
    else:  # Correlation heatmap
        corr = correlation_table(df)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Correlation heatmap")
    return fig
