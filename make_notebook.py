"""Builds the Jupyter notebook (and runs it) for a given dataset config."""
import sys
import nbformat as nbf
from nbclient import NotebookClient

M = lambda s: nbf.v4.new_markdown_cell(s.strip())
C = lambda s: nbf.v4.new_code_cell(s.strip())


def build(title, path, target, positive, zeros, out_file):
    cells = []
    cells.append(M(f"""
# {title}
**Data Mining Final Project 2026/2027**

This notebook follows the project requirements step by step:
1. Data understanding  2. Data cleaning  3. EDA  4. Visualization  5. Preprocessing
6. Machine learning models  7. Ensemble learning  8. Evaluation and comparison  9. Prediction

**The notebook is general.** To use another dataset, change only the first code cell (the settings) and press *Run All*.
(No column name is used anywhere else in the code.)
"""))

    cells.append(M("## 0. Settings (the only cell to change for a new dataset)"))
    cells.append(C(f"""
DATA_PATH = "{path}"        # CSV or Excel file
TARGET = "{target}"             # the column we want to predict (binary classification)
POSITIVE_CLASS = {positive!r}     # the class we care about (used for precision / recall / F1 / ROC)
ZERO_AS_MISSING = {zeros!r}   # columns where 0 is impossible (zero means missing), [] if none
TEST_SIZE = 0.2
SEED = 42
"""))

    cells.append(M("## 1. Import libraries"))
    cells.append(C("""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
                              BaggingClassifier, StackingClassifier)

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay, classification_report)

sns.set_style("whitegrid")
pd.set_option("display.max_columns", 50)
"""))

    cells.append(M("## 2. Load the data\nMissing values in the file can be written as `?`, an empty cell or `NA`, so we tell pandas to read all of them as NaN."))
    cells.append(C("""
missing_marks = ["?", "", "NA", "N/A", "na", "null", "None"]

if DATA_PATH.endswith(".csv"):
    df = pd.read_csv(DATA_PATH, na_values=missing_marks, skipinitialspace=True)
else:
    df = pd.read_excel(DATA_PATH, na_values=missing_marks)

df.head()
"""))

    cells.append(M("## 3. Data understanding"))
    cells.append(C("""
print("Rows, columns:", df.shape)
print()
df.info()
"""))
    cells.append(C("""
print("Last 5 records")
df.tail()
"""))
    cells.append(C("""
# separate numeric and categorical columns (without the target)
numeric_cols = df.select_dtypes(include="number").columns.drop(TARGET, errors="ignore").tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.drop(TARGET, errors="ignore").tolist()

print("Numeric columns    :", len(numeric_cols), numeric_cols)
print("Categorical columns:", len(categorical_cols), categorical_cols)
"""))
    cells.append(C("""
df.describe().T
"""))

    cells.append(M("""
## 4. Data cleaning
### 4.1 Categorical inconsistencies
Text values can have hidden spaces or different cases (`'Yes'`, `' yes'`, `'yes\\t'`). They look the same to us but pandas sees different values. We remove spaces and make everything lowercase.
"""))
    cells.append(C("""
for col in df.select_dtypes(exclude="number").columns:
    df[col] = df[col].str.strip().str.lower()

# check one more time: unique values of every categorical column
for col in categorical_cols:
    print(col, "->", df[col].dropna().unique())
"""))

    cells.append(M("### 4.2 Wrong values\nSome columns use `0` to mean *missing* (for example blood pressure can never be 0). We change those zeros to NaN. (The list is in the settings cell.)"))
    cells.append(C("""
for col in ZERO_AS_MISSING:
    print(col, ": zeros =", (df[col] == 0).sum())
    df[col] = df[col].replace(0, np.nan)

if not ZERO_AS_MISSING:
    print("No zero-as-missing columns for this dataset.")
"""))

    cells.append(M("""
### 4.3 Missing values
First we **look** at them. Then we decide:
- Rows with a missing **target** are deleted (we cannot learn from them).
- Columns with more than 60% missing are deleted.
- All other missing values are **filled later inside the pipeline** (median for numbers, most frequent for categories). We do it after the train/test split so that no information from the test set leaks into training (*data leakage*).
"""))
    cells.append(C("""
missing = df.isna().sum()
missing_percent = (missing / len(df) * 100).round(1)
missing_table = pd.DataFrame({"missing": missing, "percent": missing_percent})
missing_table = missing_table[missing_table["missing"] > 0].sort_values("missing", ascending=False)
print("Total missing values:", int(missing.sum()))
missing_table
"""))
    cells.append(C("""
if len(missing_table) > 0:
    plt.figure(figsize=(10, 4))
    sns.barplot(x=missing_table.index, y=missing_table["percent"], color="steelblue")
    plt.title("Percentage of missing values per column")
    plt.ylabel("% missing")
    plt.xticks(rotation=60)
    plt.show()
"""))
    cells.append(C("""
df = df.dropna(subset=[TARGET])                      # target must be known

too_many = missing_percent[missing_percent > 60].index.tolist()
df = df.drop(columns=too_many)                       # columns that are mostly empty
print("Dropped columns:", too_many)

numeric_cols = [c for c in numeric_cols if c in df.columns]
categorical_cols = [c for c in categorical_cols if c in df.columns]
print("Shape now:", df.shape)
"""))

    cells.append(M("### 4.4 Duplicate rows"))
    cells.append(C("""
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Shape now:", df.shape)
"""))

    cells.append(M("""
### 4.5 Outliers (IQR method)
A value is an outlier if it is smaller than `Q1 - 1.5*IQR` or bigger than `Q3 + 1.5*IQR`.
"""))
    cells.append(C("""
rows = []
for col in numeric_cols:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = ((df[col] < low) | (df[col] > high)).sum()
    rows.append([col, count, round(count / len(df) * 100, 1), round(low, 2), round(high, 2)])

outliers = pd.DataFrame(rows, columns=["column", "outliers", "percent", "lower limit", "upper limit"])
outliers.sort_values("outliers", ascending=False)
"""))
    cells.append(M("""
**Decision:** we keep the outliers. In medical data an extreme value (for example a very high creatinine) is usually a real sign of the disease, not an error, so deleting it would remove useful information. Tree-based models are not affected by outliers, and for the other models we use scaling.
"""))

    cells.append(M("## 5. Exploratory Data Analysis (EDA)\n### 5.1 Target distribution (is the data balanced?)"))
    cells.append(C("""
counts = df[TARGET].value_counts()
print(counts)
print((counts / counts.sum() * 100).round(1))
"""))
    cells.append(M("### 5.2 Descriptive statistics: mean, median, mode, std, min, max"))
    cells.append(C("""
stats = pd.DataFrame({
    "mean": df[numeric_cols].mean(),
    "median": df[numeric_cols].median(),
    "mode": df[numeric_cols].mode().iloc[0],
    "std": df[numeric_cols].std(),
    "min": df[numeric_cols].min(),
    "max": df[numeric_cols].max(),
    "skew": df[numeric_cols].skew(),
}).round(2)
stats
"""))
    cells.append(M("### 5.3 Group-by: average of each numeric column for every target class"))
    cells.append(C("""
df.groupby(TARGET)[numeric_cols].mean().round(2).T
"""))
    cells.append(M("### 5.4 Frequency of categorical columns"))
    cells.append(C("""
for col in categorical_cols[:6]:
    print(df[col].value_counts(dropna=False).to_string())
    print("-" * 30)
if not categorical_cols:
    print("This dataset has no categorical columns.")
"""))
    cells.append(M("### 5.5 Correlation analysis"))
    cells.append(C("""
corr = df[numeric_cols].corr()

# strongest pairs (upper triangle only, so every pair appears once)
pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().reset_index()
pairs.columns = ["column 1", "column 2", "correlation"]
pairs = pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index)
pairs.head(8)
"""))

    cells.append(M("## 6. Visualization\n### 6.1 Target distribution"))
    cells.append(C("""
plt.figure(figsize=(5, 4))
sns.countplot(x=df[TARGET].astype(str), hue=df[TARGET].astype(str), palette="Set2", legend=False)
plt.title("Target distribution")
plt.show()
"""))
    cells.append(M("### 6.2 Histograms of numeric columns (distribution and skewness)"))
    cells.append(C("""
df[numeric_cols].hist(bins=20, figsize=(14, 10), color="steelblue")
plt.tight_layout()
plt.show()
"""))
    cells.append(M("### 6.3 Box plots: numeric columns for each target class\nIf the two boxes are far from each other, the column helps to separate the classes."))
    cells.append(C("""
# take the 6 columns whose class means differ the most (relative to their std)
means = df.groupby(TARGET)[numeric_cols].mean()
gap = ((means.max() - means.min()) / df[numeric_cols].std()).sort_values(ascending=False)
top_cols = gap.head(6).index.tolist()
print("Most different columns between the classes:", top_cols)

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.ravel(), top_cols):
    sns.boxplot(x=df[TARGET].astype(str), y=df[col], hue=df[TARGET].astype(str), ax=ax, palette="Set2", legend=False)
    ax.set_title(col)
    ax.set_xlabel("")
plt.tight_layout()
plt.show()
"""))
    cells.append(M("### 6.4 Categorical columns against the target"))
    cells.append(C("""
cat_to_plot = categorical_cols[:6]
if cat_to_plot:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), cat_to_plot):
        sns.countplot(x=df[col], hue=df[TARGET].astype(str), ax=ax, palette="Set2")
        ax.set_title(col)
    plt.tight_layout()
    plt.show()
else:
    print("This dataset has no categorical columns.")
"""))
    cells.append(M("### 6.5 Correlation heatmap"))
    cells.append(C("""
plt.figure(figsize=(11, 8))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(numeric_cols) <= 12, fmt=".2f")
plt.title("Correlation heatmap")
plt.show()
"""))
    cells.append(M("### 6.6 Scatter plot of the two most useful columns"))
    cells.append(C("""
plt.figure(figsize=(6, 5))
sns.scatterplot(data=df, x=top_cols[0], y=top_cols[1], hue=df[TARGET].astype(str), palette="Set2")
plt.title(f"{top_cols[1]} vs {top_cols[0]}")
plt.show()
"""))

    cells.append(M("""
## 7. Data preprocessing
### 7.1 Features, target and train/test split
**The split comes first.** Everything that learns something from the data (imputer, scaler, encoder) is fitted on the training set only.
"""))
    cells.append(C("""
X = df.drop(columns=[TARGET])
y = (df[TARGET].astype(str) == str(POSITIVE_CLASS)).astype(int)   # 1 = positive class, 0 = the other class

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)     # stratify keeps the same class ratio

print("Train:", X_train.shape, " Test:", X_test.shape)
print("Positive class share in train:", round(y_train.mean(), 3), " in test:", round(y_test.mean(), 3))
"""))
    cells.append(M("""
### 7.2 Preprocessing pipeline
| Column type | Step 1 (missing) | Step 2 |
|---|---|---|
| numeric | median imputation | StandardScaler |
| categorical | most frequent value | One-Hot encoding |

*Why?* Median is not affected by outliers. Scaling is needed for KNN, SVM and Logistic Regression because they depend on distances. One-Hot avoids a fake order between categories.
"""))
    cells.append(C("""
def make_preprocessor(num_impute="median", scaler="standard"):
    num_steps = [("imputer", SimpleImputer(strategy=num_impute))]
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))

    num_cols_x = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols_x = X_train.select_dtypes(exclude="number").columns.tolist()

    parts = []
    if num_cols_x:
        parts.append(("num", Pipeline(num_steps), num_cols_x))
    if cat_cols_x:
        parts.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      cat_cols_x))
    return ColumnTransformer(parts)


preprocessor = make_preprocessor()
X_train_ready = preprocessor.fit_transform(X_train)
print("Features before encoding:", X_train.shape[1], "-> after encoding:", X_train_ready.shape[1])
print("Missing values left:", int(np.isnan(X_train_ready).sum()))
"""))
    cells.append(M("""
### 7.3 Imbalanced data
We check the class ratio. If one class is much smaller, we give it more weight with `class_weight="balanced"` (supported by Logistic Regression, Decision Tree, SVM and Random Forest).
"""))
    cells.append(C("""
ratio = y_train.value_counts(normalize=True).round(3)
print(ratio.to_dict())
USE_CLASS_WEIGHT = "balanced" if ratio.min() < 0.40 else None
print("class_weight =", USE_CLASS_WEIGHT)
"""))

    cells.append(M("""
## 8. Machine learning models
We use **5 single models** and **5 ensemble models**, all inside the same pipeline.

| Model | Type | Why we use it |
|---|---|---|
| Logistic Regression | single | simple, fast, easy to explain (baseline) |
| Decision Tree | single | easy to interpret, no scaling needed |
| KNN | single | classifies by similarity to the nearest patients |
| SVM | single | good with many features and small data |
| Naive Bayes | single | very fast probabilistic baseline |
| Random Forest | ensemble (bagging) | many trees on random samples, reduces variance |
| Bagging | ensemble (bagging) | many decision trees on bootstrap samples |
| AdaBoost | ensemble (boosting) | trees trained one after another, each fixes the mistakes of the previous |
| Gradient Boosting | ensemble (boosting) | same idea, fits the errors (gradients) |
| Stacking | ensemble (stacking) | a meta-model combines the predictions of other models |
"""))
    cells.append(C("""
single_models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=USE_CLASS_WEIGHT),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight=USE_CLASS_WEIGHT),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True, class_weight=USE_CLASS_WEIGHT, random_state=SEED),
    "Naive Bayes": GaussianNB(),
}

ensemble_models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight=USE_CLASS_WEIGHT),
    "Bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=50, random_state=SEED),
    "AdaBoost": AdaBoostClassifier(random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    "Stacking": StackingClassifier(
        estimators=[("lr", LogisticRegression(max_iter=2000)),
                    ("rf", RandomForestClassifier(n_estimators=50, random_state=SEED)),
                    ("knn", KNeighborsClassifier())],
        final_estimator=LogisticRegression(max_iter=2000)),
}
"""))

    cells.append(M("""
## 9. Training and evaluation
For every model we calculate: Accuracy, Precision, Recall, F1, ROC-AUC on the test set, and the average F1 of a 5-fold cross-validation on the training set (to check that the result is stable).

**Which metric matters?** Accuracy can be misleading when classes are not balanced. In medical problems **Recall** is important (we do not want to miss a sick patient), and **F1** balances precision and recall, so we sort the models by F1.
"""))
    cells.append(C("""
results = []
fitted = {}          # keep every trained pipeline
probabilities = {}   # for the ROC curves

all_models = [(name, m, "Single") for name, m in single_models.items()] + \\
             [(name, m, "Ensemble") for name, m in ensemble_models.items()]

for name, model, kind in all_models:
    pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean()

    results.append({"Model": name, "Type": kind,
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred),
                    "F1": f1_score(y_test, pred),
                    "ROC AUC": roc_auc_score(y_test, proba),
                    "CV F1": cv_f1})
    fitted[name] = pipe
    probabilities[name] = proba

results = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
results.round(3)
"""))
    cells.append(C("""
plt.figure(figsize=(10, 4))
sns.barplot(data=results, x="Model", y="F1", hue="Type", palette={"Single": "#7f8fa6", "Ensemble": "#e17055"})
plt.title("F1 score of every model")
plt.xticks(rotation=45)
plt.ylim(max(0, results["F1"].min() - 0.1), 1.02)
plt.show()
"""))

    cells.append(M("### 9.1 Confusion matrix and classification report of the best model"))
    cells.append(C("""
best_name = results.loc[0, "Model"]
best_pipe = fitted[best_name]
best_pred = best_pipe.predict(X_test)
print("Best model:", best_name)

ConfusionMatrixDisplay.from_predictions(y_test, best_pred, display_labels=["other", f"{POSITIVE_CLASS}"], cmap="Blues")
plt.title(f"Confusion matrix - {best_name}")
plt.show()

print(classification_report(y_test, best_pred, target_names=["other", f"{POSITIVE_CLASS}"]))
"""))
    cells.append(M("### 9.2 ROC curves"))
    cells.append(C("""
plt.figure(figsize=(7, 6))
for name, proba in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves")
plt.legend(fontsize=8)
plt.show()
"""))

    cells.append(M("## 10. Ensemble learning vs single models"))
    cells.append(C("""
best_single = results[results["Type"] == "Single"].iloc[0]
best_ensemble = results[results["Type"] == "Ensemble"].iloc[0]
diff = best_ensemble["F1"] - best_single["F1"]

print(f"Best single model   : {best_single['Model']}  (F1 = {best_single['F1']:.3f})")
print(f"Best ensemble model : {best_ensemble['Model']}  (F1 = {best_ensemble['F1']:.3f})")
print(f"Difference          : {diff:+.3f}")
print()
print("Average F1 by type:")
print(results.groupby("Type")[["Accuracy", "Recall", "F1", "ROC AUC", "CV F1"]].mean().round(3))
"""))
    cells.append(M("""
**How to read this:**
- Bagging (Random Forest) reduces *variance*: many trees voting are more stable than one tree.
- Boosting reduces *bias*: every new model focuses on the examples that the previous models got wrong.
- Advantages of ensembles: usually more accurate and more stable. Limitations: slower to train and harder to explain.
- If the difference above is small or negative, it means the problem is already easy (or the data is small) so a simple model is enough.
"""))

    cells.append(M("## 11. Feature importance (Random Forest)\nWhich columns does the model use the most?"))
    cells.append(C("""
rf_pipe = fitted["Random Forest"]
names = [n.split("__", 1)[1] for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
importance = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
importance.head(12).sort_values().plot(kind="barh", color="#e17055")
plt.title("Top 12 important features")
plt.show()
"""))

    cells.append(M("## 12. Hyperparameter tuning (Random Forest with GridSearchCV)"))
    cells.append(C("""
pipe = Pipeline([("prep", make_preprocessor()),
                 ("model", RandomForestClassifier(random_state=SEED, class_weight=USE_CLASS_WEIGHT))])
grid = {"model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5]}

search = GridSearchCV(pipe, grid, cv=5, scoring="f1")
search.fit(X_train, y_train)

tuned_pred = search.best_estimator_.predict(X_test)
print("Best parameters:", search.best_params_)
print("Best CV F1     :", round(search.best_score_, 3))
print("Test F1 (tuned):", round(f1_score(y_test, tuned_pred), 3))
print("Test F1 (default Random Forest):", round(results.loc[results.Model == "Random Forest", "F1"].iloc[0], 3))
"""))

    cells.append(M("""
## 13. Effect of preprocessing choices on performance
The project asks us to compare different preprocessing choices. We try the combinations of imputation (median / mean) and scaling (standard / minmax / none) with two models: Logistic Regression (sensitive to scaling) and Random Forest (not sensitive).
"""))
    cells.append(C("""
rows = []
for impute in ["median", "mean"]:
    for scaler in ["standard", "minmax", "none"]:
        for name, model in [("Logistic Regression", LogisticRegression(max_iter=2000, class_weight=USE_CLASS_WEIGHT)),
                            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=SEED))]:
            pipe = Pipeline([("prep", make_preprocessor(impute, scaler)), ("model", model)])
            pipe.fit(X_train, y_train)
            rows.append([name, impute, scaler, round(f1_score(y_test, pipe.predict(X_test)), 3),
                         round(cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean(), 3)])

prep_compare = pd.DataFrame(rows, columns=["Model", "Imputation", "Scaling", "Test F1", "CV F1"])
prep_compare.pivot_table(index=["Imputation", "Scaling"], columns="Model", values="CV F1")
"""))

    cells.append(M("## 14. Feature selection (SelectKBest)\nDoes the model still work with fewer features?"))
    cells.append(C("""
n_features = X_train_ready.shape[1]
rows = []
for k in sorted(set(min(k, n_features) for k in [3, 5, 10, n_features])):
    pipe = Pipeline([("prep", make_preprocessor()),
                     ("select", SelectKBest(f_classif, k=k)),
                     ("model", RandomForestClassifier(n_estimators=100, random_state=SEED))])
    pipe.fit(X_train, y_train)
    rows.append([k, round(f1_score(y_test, pipe.predict(X_test)), 3)])
pd.DataFrame(rows, columns=["K features", "Test F1"])
"""))

    cells.append(M("## 15. Save the model and predict a new record"))
    cells.append(C("""
joblib.dump(best_pipe, "best_model.joblib")
print("Saved:", best_name)

loaded = joblib.load("best_model.joblib")

# a new record: we copy one test row and look at the prediction (any record with the same columns works)
new_record = X_test.iloc[[0]]
print(new_record.T.head(8))
print()
print("Prediction (1 =", POSITIVE_CLASS, "):", loaded.predict(new_record)[0])
print("Probability:", loaded.predict_proba(new_record)[0].round(3))
print("Real value :", y_test.iloc[0])
"""))

    cells.append(M("""
## 16. Conclusions
- The data was cleaned (text inconsistencies, wrong zeros, duplicates), missing values were handled inside the pipeline to avoid data leakage.
- EDA and the plots show which columns separate the classes best (see the box plots and feature importance).
- Ten models were compared with accuracy, precision, recall, F1, ROC-AUC and cross-validation. The best model is shown in section 9.
- Ensemble learning is compared with single models in section 10.
- **Limitations:** small dataset, one hospital/source, results on the test set may change with another split; the model is for learning purposes, not for real diagnosis.
- **Improvements:** more data, external validation, more tuning, handling imbalance with SMOTE.
"""))

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
    nbf.write(nb, out_file)
    print("written", out_file)


if __name__ == "__main__":
    build("Chronic Kidney Disease Prediction", "data/ckd.csv", "class", "ckd", [], "notebook_ckd.ipynb")
    build("New Dataset Test: Diabetes Prediction", "data/diabetes.csv", "Outcome", 1,
          ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"], "notebook_diabetes_test.ipynb")
