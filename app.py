"""
app.py  -  main Streamlit application
Run with:  streamlit run app.py

A general data analysis + machine learning app. It works with any CSV / Excel
file because no column name is written inside the code.
"""
from io import BytesIO
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import data_utils as du
import eda_utils as eu
import ml_utils as ml
import report_utils as ru

st.set_page_config(page_title="Data Analysis & ML App", page_icon="📊", layout="wide")

PAGES = ["Dashboard", "Data Explorer", "Data Cleaning", "Exploratory Data Analysis",
         "Visualization", "Data Preprocessing", "Machine Learning", "Export & Download"]

# ------------------------------------------------------------ session state
defaults = {"raw": None, "df": None, "name": None, "log": [], "target": None,
            "prep": {"scaler": "standard", "encoding": "onehot", "num_impute": "median",
                     "k_best": None, "balance": False},
            "results": None}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_data(df, name):
    st.session_state.raw = df
    st.session_state.df = df.copy()
    st.session_state.name = name
    st.session_state.log = []
    st.session_state.results = None
    st.session_state.target = None


# ------------------------------------------------------------ sidebar
st.sidebar.title("📊 Data Analysis App")
uploaded = st.sidebar.file_uploader("Upload a dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
if uploaded is not None and uploaded.name != st.session_state.name:
    try:
        set_data(du.load_file(uploaded), uploaded.name)
    except Exception as e:
        st.sidebar.error(f"Could not read the file: {e}")

page = st.sidebar.radio("Go to", PAGES)
if st.session_state.df is not None:
    st.sidebar.success(f"Loaded: {st.session_state.name}")
    st.sidebar.caption(f"{st.session_state.df.shape[0]} rows x {st.session_state.df.shape[1]} columns")
    if st.sidebar.button("Reset to original data"):
        set_data(st.session_state.raw, st.session_state.name)
        st.rerun()

if st.session_state.df is None:
    st.title("📊 Data Analysis & Machine Learning App")
    st.info("Upload a CSV or Excel file from the sidebar to start.")
    st.stop()

df = st.session_state.df
numeric_cols, cat_cols = du.split_columns(df)


def log(text):
    st.session_state.log.append(text)


# ============================================================ 1. Dashboard
def page_dashboard():
    st.title("Dashboard")
    info = du.overview(df)
    cols = st.columns(len(info))
    for c, (k, v) in zip(cols, info.items()):
        c.metric(k, v)

    left, right = st.columns(2)
    mt = du.missing_table(df)
    with left:
        st.subheader("Missing values per column")
        if mt.empty:
            st.success("No missing values.")
        else:
            fig = px.bar(mt.reset_index(), x="index", y="percent", labels={"index": "column", "percent": "% missing"})
            st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Column types")
        types = pd.DataFrame({"type": ["Numeric", "Categorical"], "count": [len(numeric_cols), len(cat_cols)]})
        st.plotly_chart(px.pie(types, names="type", values="count"), width="stretch")

    with st.expander("Automatic data quality report"):
        st.markdown(du.quality_report(df))


# ============================================================ 2. Data Explorer
def page_explorer():
    st.title("Data Explorer")
    n = st.slider("Number of rows to show", 5, 50, 10)
    c1, c2 = st.columns(2)
    c1.subheader("First records")
    c1.dataframe(df.head(n), width="stretch")
    c2.subheader("Last records")
    c2.dataframe(df.tail(n), width="stretch")

    st.subheader("Columns and data types")
    types = pd.DataFrame({"type": df.dtypes.astype(str), "unique values": df.nunique(),
                          "missing": df.isna().sum()})
    st.dataframe(types, width="stretch")

    c3, c4 = st.columns(2)
    c3.subheader(f"Numeric columns ({len(numeric_cols)})")
    c3.write(", ".join(numeric_cols) or "None")
    c4.subheader(f"Categorical columns ({len(cat_cols)})")
    c4.write(", ".join(cat_cols) or "None")

    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(include="all").T, width="stretch")


# ============================================================ 3. Data Cleaning
def page_cleaning():
    st.title("Data Cleaning")
    st.caption("Every operation is applied to the current data and written in the cleaning log.")
    tabs = st.tabs(["Text & types", "Missing values", "Duplicates", "Outliers", "Log"])

    with tabs[0]:
        st.write("**Categorical inconsistencies**: remove extra spaces and make text lowercase "
                 "(so ' Yes', 'yes\\t' and 'YES' become the same value).")
        if st.button("Fix text columns"):
            st.session_state.df = du.fix_text_columns(df)
            log("Fixed text columns (strip spaces, lowercase).")
            st.rerun()
        suspects = du.numbers_stored_as_text(df)
        if suspects:
            st.warning("These text columns look numeric: " + ", ".join(suspects))
        st.write("**Convert a column type**")
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", df.columns, key="conv_col")
        new_type = c2.selectbox("New type", ["numeric", "text", "category"])
        if st.button("Convert"):
            st.session_state.df = du.convert_type(df, col, new_type)
            log(f"Converted '{col}' to {new_type}.")
            st.rerun()

        st.write("**Treat a value as missing** (for example 0 in a column where 0 is impossible)")
        c3, c4 = st.columns(2)
        cols_sel = c3.multiselect("Columns", numeric_cols, key="nan_cols")
        val = c4.number_input("Value to replace by NaN", value=0.0)
        if st.button("Replace by NaN") and cols_sel:
            st.session_state.df = du.replace_with_nan(df, cols_sel, val)
            log(f"Replaced the value {val} by NaN in: {', '.join(cols_sel)}.")
            st.rerun()

    with tabs[1]:
        mt = du.missing_table(df)
        if mt.empty:
            st.success("No missing values.")
        else:
            st.dataframe(mt, width="stretch")
            c1, c2, c3 = st.columns(3)
            num_m = c1.selectbox("Numeric columns", ["median", "mean", "zero", "drop_rows"])
            cat_m = c2.selectbox("Categorical columns", ["mode", "unknown", "drop_rows"])
            drop_above = c3.number_input("Drop columns with more than X% missing (0 = do not drop)", 0, 100, 0)
            st.caption("Median is safer than mean when the column has outliers. "
                       "Mode is used for categories.")
            if st.button("Apply missing value handling"):
                st.session_state.df = du.fill_missing(df, num_m, cat_m, drop_above or None)
                log(f"Missing values: numeric={num_m}, categorical={cat_m}, drop columns above {drop_above}%.")
                st.rerun()

    with tabs[2]:
        d = int(df.duplicated().sum())
        st.metric("Duplicate rows", d)
        if d and st.button("Remove duplicates"):
            st.session_state.df = du.remove_duplicates(df)
            log(f"Removed {d} duplicate rows.")
            st.rerun()

    with tabs[3]:
        if not numeric_cols:
            st.info("No numeric columns.")
        else:
            method = st.radio("Method", ["IQR", "Z-score"], horizontal=True)
            st.dataframe(du.outlier_summary(df, method), width="stretch")
            c1, c2 = st.columns(2)
            cols_sel = c1.multiselect("Columns to treat", numeric_cols, key="out_cols")
            action = c2.selectbox("Action", ["cap", "remove"])
            st.caption("cap = replace the outlier by the limit | remove = delete the rows")
            if st.button("Apply outlier handling") and cols_sel:
                st.session_state.df = du.handle_outliers(df, cols_sel, method, action)
                log(f"Outliers ({method}, {action}) in: {', '.join(cols_sel)}.")
                st.rerun()

    with tabs[4]:
        if st.session_state.log:
            for i, s in enumerate(st.session_state.log, 1):
                st.write(f"{i}. {s}")
        else:
            st.write("No cleaning step yet.")


# ============================================================ 4. EDA
def page_eda():
    st.title("Exploratory Data Analysis")
    tabs = st.tabs(["Statistics", "Frequency", "Group-by", "Correlation", "Insights"])
    with tabs[0]:
        stats = eu.describe_numeric(df)
        st.dataframe(stats, width="stretch") if not stats.empty else st.info("No numeric columns.")
    with tabs[1]:
        col = st.selectbox("Column", df.columns, key="freq_col")
        st.dataframe(eu.frequency_table(df, col), width="stretch")
    with tabs[2]:
        if numeric_cols:
            c1, c2, c3 = st.columns(3)
            g = c1.selectbox("Group by", df.columns, key="g1")
            v = c2.selectbox("Value column", [c for c in numeric_cols if c != g] or numeric_cols, key="g2")
            f = c3.selectbox("Function", ["mean", "median", "sum", "min", "max", "count", "std"])
            try:
                st.dataframe(eu.group_stats(df, g, v, f), width="stretch")
            except ValueError as e:
                st.warning(str(e))
        else:
            st.info("No numeric columns.")
    with tabs[3]:
        if len(numeric_cols) > 1:
            st.plotly_chart(eu.make_chart(df, "Correlation heatmap"), width="stretch")
            st.write("**Strongest correlations**")
            st.dataframe(eu.top_correlations(df, 10), width="stretch")
        else:
            st.info("Need at least two numeric columns.")
    with tabs[4]:
        target = st.selectbox("Target column (optional)", ["(none)"] + list(df.columns), key="ins_t")
        for note in eu.auto_insights(df, None if target == "(none)" else target):
            st.write("- " + note)


# ============================================================ 5. Visualization
def page_visualization():
    st.title("Visualization")
    fdf = df
    with st.expander("Filter the data (optional)"):
        fcol = st.selectbox("Filter column", ["(none)"] + list(df.columns))
        if fcol != "(none)":
            if fcol in numeric_cols:
                lo, hi = float(df[fcol].min()), float(df[fcol].max())
                if lo < hi:
                    a, b = st.slider("Range", lo, hi, (lo, hi))
                    fdf = df[df[fcol].between(a, b)]
            else:
                values = st.multiselect("Keep values", df[fcol].dropna().unique().tolist(),
                                        default=df[fcol].dropna().unique().tolist())
                fdf = df[df[fcol].isin(values)]
        st.caption(f"{len(fdf)} rows after filtering")

    chart = st.selectbox("Chart type", eu.CHART_TYPES)
    x = y = color = None
    if chart != "Correlation heatmap":
        c1, c2, c3 = st.columns(3)
        if chart in ("Scatter plot", "Line chart"):
            x = c1.selectbox("X axis", df.columns)
            y = c2.selectbox("Y axis", numeric_cols or list(df.columns))
        elif chart == "Bar chart":
            x = c1.selectbox("Category (X)", df.columns)
            y = c2.selectbox("Value (Y, average)", numeric_cols or list(df.columns))
        elif chart in ("Histogram", "Box plot"):
            x = c1.selectbox("Numeric column", numeric_cols or list(df.columns))
        else:
            x = c1.selectbox("Column", df.columns)
        color_opt = c3.selectbox("Color / group by (optional)", ["(none)"] + list(df.columns))
        color = None if color_opt == "(none)" else color_opt
    try:
        fig = eu.make_chart(fdf, chart, x, y, color)
        st.plotly_chart(fig, width="stretch")
        st.download_button("Download chart (HTML)", fig.to_html().encode("utf-8"),
                           file_name="chart.html", mime="text/html")
    except Exception as e:
        st.error(f"Cannot draw this chart with the selected columns: {e}")


# ============================================================ 6. Preprocessing
def page_preprocessing():
    st.title("Data Preprocessing")
    st.write("Choose how the data is prepared before training. All steps run **inside a pipeline** "
             "that is fitted on the training set only, so there is no data leakage.")
    p = st.session_state.prep

    target = st.selectbox("Target column (what we want to predict)", ["(none - clustering)"] + list(df.columns),
                          index=(list(df.columns).index(st.session_state.target) + 1
                                 if st.session_state.target in df.columns else 0))
    st.session_state.target = None if target.startswith("(none") else target

    c1, c2, c3 = st.columns(3)
    p["scaler"] = c1.selectbox("Feature scaling", ["standard", "minmax", "none"],
                               index=["standard", "minmax", "none"].index(p["scaler"]))
    p["encoding"] = c2.selectbox("Categorical encoding", ["onehot", "label"],
                                 index=["onehot", "label"].index(p["encoding"]))
    p["num_impute"] = c3.selectbox("Imputation for numeric columns", ["median", "mean"],
                                   index=["median", "mean"].index(p["num_impute"]))
    use_k = st.checkbox("Feature selection (keep the K best features)", value=p["k_best"] is not None)
    p["k_best"] = st.slider("K", 1, 40, p["k_best"] or 10) if use_k else None
    p["balance"] = st.checkbox("Handle imbalanced classes (class_weight = balanced)", value=p["balance"])

    with st.expander("Why these choices?"):
        st.markdown("- **StandardScaler**: needed by KNN, SVM and Logistic Regression (they use distances / gradients).\n"
                    "- **MinMaxScaler**: puts all values in [0, 1]; useful when there are no big outliers.\n"
                    "- **One-Hot**: no fake order between categories. **Label**: shorter, good for trees.\n"
                    "- **Feature selection** (ANOVA F-test) removes weak features.\n"
                    "- **class_weight balanced** gives more importance to the small class.")

    features = [c for c in df.columns if c != st.session_state.target]
    st.subheader("Preview of the transformed data")
    st.caption("Preview only. The real training pipeline is fitted on the training part alone.")
    try:
        prev = ml.preview_preprocessing(df[features], scaler=p["scaler"], encoding=p["encoding"],
                                        num_impute=p["num_impute"])
        st.write(f"{prev.shape[1]} features after encoding")
        st.dataframe(prev.head(10), width="stretch")
    except Exception as e:
        st.error(f"Preprocessing failed: {e}")


# ============================================================ 7. Machine Learning
def ensemble_summary(res):
    """Sentences that compare ensemble models with single models."""
    t, m = res["table"], res["main_metric"]
    single, ens = t[t["Type"] == "Single"], t[t["Type"] == "Ensemble"]
    if single.empty or ens.empty:
        return ["Select both single and ensemble models to compare them."]
    bs, be = single.iloc[0], ens.iloc[0]
    diff = be[m] - bs[m]
    lines = [f"Best single model: {bs['Model']} ({m} = {bs[m]:.3f}).",
             f"Best ensemble model: {be['Model']} ({m} = {be[m]:.3f}).",
             f"Overall best model: {t.iloc[0]['Model']}."]
    if diff > 0.005:
        lines.append(f"The ensemble improved {m} by {diff:.3f}. Combining many models reduces variance "
                     f"(bagging) or bias (boosting).")
    elif diff < -0.005:
        lines.append(f"The ensemble did NOT improve the result (difference {diff:.3f}). The data may be small or "
                     f"easy enough for a simple model.")
    else:
        lines.append("The ensemble and the best single model perform about the same.")
    lines.append("Advantages of ensembles: usually more accurate and more stable. "
                 "Limitations: slower, harder to interpret.")
    return lines


def page_ml():
    st.title("Machine Learning")
    target = st.session_state.target
    if target is None:
        clustering_ui()
        return

    problem_auto = ml.detect_problem(df[target])
    c1, c2 = st.columns(2)
    problem = c1.selectbox("Problem type", ["classification", "regression"],
                           index=["classification", "regression"].index(problem_auto))
    c1.caption(f"Detected automatically: {problem_auto}")
    features = c2.multiselect("Features", [c for c in df.columns if c != target],
                              default=[c for c in df.columns if c != target])

    names = list(ml.get_models(problem).keys())
    selected = st.multiselect("Models", names, default=names)
    c3, c4, c5 = st.columns(3)
    test_size = c3.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    cv = c4.slider("Cross-validation folds", 3, 10, 5)
    tune = c5.checkbox("Tune Random Forest (GridSearchCV)")
    pos_label = None
    if problem == "classification" and df[target].nunique() == 2:
        pos_label = st.selectbox("Positive class (used for precision, recall, F1, ROC)",
                                 df[target].dropna().unique().tolist())

    if st.button("Train models", type="primary"):
        if not features or not selected:
            st.error("Choose at least one feature and one model.")
        elif df[features].isna().all().any():
            st.error("A selected feature has only missing values. Remove it.")
        else:
            p = st.session_state.prep
            try:
                with st.spinner("Training..."):
                    st.session_state.results = ml.train_supervised(
                        df, target, features, problem, selected, test_size, p["scaler"], p["encoding"],
                        p["num_impute"], p["k_best"], p["balance"], tune, cv, pos_label)
                    st.session_state.results["summary"] = ensemble_summary(st.session_state.results)
            except Exception as e:
                st.error(f"Training failed: {e}")

    res = st.session_state.results
    if res is None or res["target"] != target:
        return
    show_results(res)


def show_results(res):
    st.success(f"Trained on {res['train_size']} rows, tested on {res['test_size']} rows. "
               f"Main metric: {res['main_metric']}.")
    tabs = st.tabs(["Results", "Ensemble vs single", "Confusion matrix / Predictions", "ROC", "Feature importance", "Predict"])
    table, m = res["table"], res["main_metric"]

    with tabs[0]:
        st.dataframe(table.style.format(precision=3, na_rep="-").highlight_max(subset=[m], color="#c8e6c9"),
                     width="stretch")
        st.plotly_chart(px.bar(table, x="Model", y=m, color="Type", title=f"{m} of every model"),
                        width="stretch")
    with tabs[1]:
        for line in res["summary"]:
            st.write("- " + line)
        avg = table.groupby("Type")[m].mean().reset_index()
        st.plotly_chart(px.bar(avg, x="Type", y=m, title=f"Average {m}: single vs ensemble"), width="stretch")
    with tabs[2]:
        model = st.selectbox("Model", table["Model"].tolist(), key="cm_model")
        if res["problem"] == "classification":
            cm = res["details"]["confusion"][model]
            labels = res["class_names"]
            st.plotly_chart(px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                                      labels=dict(x="Predicted", y="Actual")), width="stretch")
        else:
            pred = res["details"]["predictions"][model]
            d = pd.DataFrame({"Actual": res["y_test"].values, "Predicted": pred})
            fig = px.scatter(d, x="Actual", y="Predicted", title="Actual vs predicted")
            fig.add_shape(type="line", x0=d.Actual.min(), y0=d.Actual.min(), x1=d.Actual.max(), y1=d.Actual.max())
            st.plotly_chart(fig, width="stretch")
    with tabs[3]:
        if res["problem"] == "classification" and "roc" in res["details"]:
            import plotly.graph_objects as go
            fig = go.Figure()
            for name, (fpr, tpr) in res["details"]["roc"].items():
                auc = table.loc[table.Model == name, "ROC AUC"].iloc[0]
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC={auc:.3f})"))
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("ROC curve is available for binary classification only.")
    with tabs[4]:
        model = st.selectbox("Model", table["Model"].tolist(), key="fi_model")
        fi = ml.feature_importance(res["pipes"][model])
        if fi is None:
            st.info("This model has no feature importance.")
        else:
            st.plotly_chart(px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h"),
                            width="stretch")
    with tabs[5]:
        predict_ui(res)


def predict_ui(res):
    model = st.selectbox("Model used for prediction", res["table"]["Model"].tolist(), key="pred_model")
    st.write("**Enter values for one record**")
    values = {}
    cols = st.columns(3)
    for i, f in enumerate(res["features"]):
        box = cols[i % 3]
        if f in numeric_cols:
            values[f] = box.number_input(f, value=float(df[f].median()))
        else:
            values[f] = box.selectbox(f, df[f].dropna().unique().tolist())
    if st.button("Predict"):
        out = ml.predict_rows(res, model, pd.DataFrame([values]))
        st.success(f"Prediction: {out['prediction'].iloc[0]}")
        if "confidence" in out:
            st.write(f"Confidence: {out['confidence'].iloc[0]}")

    st.write("**Or upload a file with new records**")
    new = st.file_uploader("CSV / Excel with the same feature columns", type=["csv", "xlsx"], key="newdata")
    if new is not None:
        try:
            new_df = du.load_file(new)
            missing = [f for f in res["features"] if f not in new_df.columns]
            if missing:
                st.error("Missing columns in the file: " + ", ".join(missing))
            else:
                out = ml.predict_rows(res, model, new_df)
                st.dataframe(out, width="stretch")
                st.download_button("Download predictions", out.to_csv(index=False).encode(), "predictions.csv")
        except Exception as e:
            st.error(f"Prediction failed: {e}")


def clustering_ui():
    st.info("No target selected, so we use unsupervised learning (clustering). "
            "Choose a target in the Data Preprocessing page for prediction.")
    if len(df.columns) < 2:
        st.error("Need at least two columns.")
        return
    features = st.multiselect("Features", list(df.columns), default=numeric_cols[:8])
    c1, c2, c3 = st.columns(3)
    algo = c1.selectbox("Algorithm", ["KMeans", "Hierarchical", "DBSCAN"])
    k = c2.slider("Number of clusters (k)", 2, 10, 3)
    eps = c3.slider("eps (DBSCAN only)", 0.1, 5.0, 1.5)
    if not features:
        return
    try:
        if algo == "KMeans" and st.checkbox("Show elbow / silhouette table"):
            st.dataframe(ml.elbow_table(df, features), width="stretch")
        out = ml.run_clustering(df, features, algo, k, eps, st.session_state.prep["scaler"])
        a, b, c = st.columns(3)
        a.metric("Clusters found", out["n_clusters"])
        b.metric("Silhouette (higher is better)", "-" if pd.isna(out["silhouette"]) else round(out["silhouette"], 3))
        c.metric("Davies-Bouldin (lower is better)", "-" if pd.isna(out["davies_bouldin"]) else round(out["davies_bouldin"], 3))
        st.plotly_chart(px.scatter(out["view"], x="PC1", y="PC2", color="cluster", title="Clusters (PCA 2D view)"),
                        width="stretch")
        labeled = df.copy()
        labeled["cluster"] = out["labels"]
        st.write("**Cluster profile (average of numeric columns)**")
        st.dataframe(labeled.groupby("cluster")[numeric_cols].mean().round(2), width="stretch")
        st.session_state.cluster_df = labeled
    except Exception as e:
        st.error(f"Clustering failed: {e}")


# ============================================================ 8. Export
def page_export():
    st.title("Export & Download")
    name = st.session_state.name
    st.subheader("Cleaned dataset")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", df.to_csv(index=False).encode(), "cleaned_data.csv", "text/csv")
    buf = BytesIO()
    df.to_excel(buf, index=False)
    c2.download_button("Download Excel", buf.getvalue(), "cleaned_data.xlsx")

    res = st.session_state.results
    if res is not None:
        st.subheader("Model results")
        st.download_button("Download evaluation results (CSV)", res["table"].to_csv(index=False).encode(),
                           "model_results.csv")
        model = st.selectbox("Model to save", res["table"]["Model"].tolist())
        buf2 = BytesIO()
        joblib.dump({"pipeline": res["pipes"][model], "features": res["features"], "target": res["target"],
                     "problem": res["problem"], "class_names": res["class_names"]}, buf2)
        st.download_button("Save trained model (.joblib)", buf2.getvalue(), f"{model.replace(' ', '_')}.joblib")
    else:
        st.info("Train models first to export results and models.")

    st.subheader("Reports")
    info = du.overview(df)
    notes = eu.auto_insights(df, st.session_state.target)
    quality = du.quality_report(df)
    st.download_button("Download data quality report (Markdown)", quality.encode(), "quality_report.md")
    st.download_button("Download analysis report (Markdown)",
                       ru.build_markdown(name, info, st.session_state.log, res, notes, quality).encode(),
                       "analysis_report.md")
    if st.button("Generate PDF report"):
        pdf = ru.build_pdf(name, info, st.session_state.log, res, notes, quality)
        st.download_button("Download PDF report", pdf, "analysis_report.pdf", "application/pdf")
    st.caption("Charts can be downloaded from the Visualization page.")


{"Dashboard": page_dashboard, "Data Explorer": page_explorer, "Data Cleaning": page_cleaning,
 "Exploratory Data Analysis": page_eda, "Visualization": page_visualization,
 "Data Preprocessing": page_preprocessing, "Machine Learning": page_ml,
 "Export & Download": page_export}[page]()
