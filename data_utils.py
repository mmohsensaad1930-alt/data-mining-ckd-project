"""
data_utils.py
Functions for loading and cleaning a dataset.
Nothing here depends on specific column names, so it works with any dataset.
"""
import numpy as np
import pandas as pd

# values that we treat as "missing"
MISSING_MARKS = ["?", "", "NA", "N/A", "na", "n/a", "NaN", "nan", "null", "None", "-"]


def load_file(uploaded_file):
    """Read a CSV or Excel file (path or Streamlit upload) into a DataFrame."""
    name = getattr(uploaded_file, "name", str(uploaded_file)).lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file, na_values=MISSING_MARKS, skipinitialspace=True)
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file, na_values=MISSING_MARKS)
    else:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")
    if df.empty:
        raise ValueError("The file is empty.")
    return df


def split_columns(df):
    """Return (numeric_columns, categorical_columns)."""
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    return numeric, categorical


def overview(df):
    """Small dictionary with the main facts about the dataset."""
    numeric, categorical = split_columns(df)
    return {
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Numeric columns": len(numeric),
        "Categorical columns": len(categorical),
        "Missing values": int(df.isna().sum().sum()),
        "Duplicate rows": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------------- cleaning
def fix_text_columns(df):
    """Fix categorical inconsistencies: remove spaces tabs, make lowercase.
    Example: ' Yes', 'yes\\t' and 'YES' all become 'yes'."""
    df = df.copy()
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype("object")
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip().str.lower()
        df[col] = df[col].replace(MISSING_MARKS, np.nan)
    return df


def numbers_stored_as_text(df):
    """Find text columns where almost all values are really numbers."""
    found = []
    for col in df.select_dtypes(exclude="number").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if df[col].notna().sum() > 0 and converted.notna().sum() >= 0.9 * df[col].notna().sum():
            found.append(col)
    return found


def convert_type(df, col, new_type):
    """Convert a column to numeric / text / category. Bad values become NaN."""
    df = df.copy()
    if new_type == "numeric":
        df[col] = pd.to_numeric(df[col], errors="coerce")
    elif new_type == "text":
        df[col] = df[col].astype("object")
    elif new_type == "category":
        df[col] = df[col].astype("category")
    return df


def missing_table(df):
    """Table with the count and percentage of missing values per column."""
    t = pd.DataFrame({"missing": df.isna().sum(), "percent": (df.isna().mean() * 100).round(2)})
    return t[t["missing"] > 0].sort_values("missing", ascending=False)


def fill_missing(df, num_method="median", cat_method="mode", drop_col_above=None):
    """Handle missing values.
    num_method: mean / median / zero / drop_rows
    cat_method: mode / unknown / drop_rows
    drop_col_above: drop columns whose missing percent is bigger than this number
    """
    df = df.copy()
    if drop_col_above is not None:
        too_many = df.columns[df.isna().mean() * 100 > drop_col_above]
        df = df.drop(columns=too_many)
    numeric, categorical = split_columns(df)

    if num_method == "drop_rows":
        df = df.dropna(subset=numeric)
    else:
        for col in numeric:
            if df[col].isna().any():
                value = {"mean": df[col].mean(), "median": df[col].median(), "zero": 0}[num_method]
                df[col] = df[col].fillna(value)

    if cat_method == "drop_rows":
        df = df.dropna(subset=categorical)
    else:
        for col in categorical:
            if df[col].isna().any():
                if cat_method == "mode":
                    df[col] = df[col].fillna(df[col].mode().iloc[0])
                else:
                    df[col] = df[col].fillna("unknown")
    return df.reset_index(drop=True)


def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


# ---------------------------------------------------------------- outliers
def outlier_mask(series, method="IQR", threshold=None):
    """True for every value that is an outlier.
    IQR: outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]      Z-score: |z| > 3"""
    s = series.dropna()
    if method == "IQR":
        k = threshold or 1.5
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        return (series < low) | (series > high), low, high
    z_limit = threshold or 3
    mean, std = s.mean(), s.std()
    if std == 0:
        return pd.Series(False, index=series.index), mean, mean
    low, high = mean - z_limit * std, mean + z_limit * std
    return (series < low) | (series > high), low, high


def outlier_summary(df, method="IQR"):
    """Number of outliers in every numeric column."""
    rows = []
    for col in split_columns(df)[0]:
        mask, low, high = outlier_mask(df[col], method)
        rows.append({"column": col, "outliers": int(mask.sum()),
                     "percent": round(mask.mean() * 100, 2),
                     "lower_limit": round(low, 3), "upper_limit": round(high, 3)})
    return pd.DataFrame(rows).sort_values("outliers", ascending=False)


def handle_outliers(df, cols, method="IQR", action="cap"):
    """action = 'cap' (replace by the limit) or 'remove' (delete the rows)."""
    df = df.copy()
    for col in cols:
        mask, low, high = outlier_mask(df[col], method)
        if action == "cap":
            df[col] = df[col].clip(lower=low, upper=high)
        else:
            df = df[~mask.reindex(df.index, fill_value=False)]
    return df.reset_index(drop=True)


def quality_report(df):
    """Automatic data quality report (bonus). Returns text in markdown."""
    info = overview(df)
    lines = ["# Data Quality Report", ""]
    for k, v in info.items():
        lines.append(f"- **{k}:** {v}")
    mt = missing_table(df)
    lines += ["", "## Missing values"]
    lines.append("No missing values." if mt.empty else mt.to_markdown())
    out = outlier_summary(df)
    out = out[out["outliers"] > 0]
    lines += ["", "## Outliers (IQR method)"]
    lines.append("No outliers." if out.empty else out.to_markdown(index=False))
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    lines += ["", "## Constant columns", ", ".join(const) if const else "None."]
    return "\n".join(lines)


def replace_with_nan(df, cols, value):
    """Treat a value as missing. Example: in some datasets 0 in 'BloodPressure'
    is impossible, so the user can turn those zeros into NaN and then fill them."""
    df = df.copy()
    for col in cols:
        df[col] = df[col].replace(value, np.nan)
    return df
