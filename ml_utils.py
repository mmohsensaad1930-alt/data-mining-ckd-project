"""
ml_utils.py
Preprocessing, model training, evaluation, ensemble learning and clustering.

Important: imputing, encoding and scaling are all inside a sklearn Pipeline.
The pipeline is fitted on the TRAIN data only, so there is no data leakage.
"""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              AdaBoostClassifier, AdaBoostRegressor,
                              BaggingClassifier, BaggingRegressor,
                              StackingClassifier, StackingRegressor)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score, davies_bouldin_score)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA

from data_utils import split_columns

SEED = 42
ENSEMBLE_NAMES = ["Random Forest", "Gradient Boosting", "AdaBoost", "Bagging", "Stacking"]


# ------------------------------------------------------------ problem type
def detect_problem(series):
    """Classification if the target is text or has few unique values, else regression."""
    if not pd.api.types.is_numeric_dtype(series):
        return "classification"
    if series.nunique() <= 10:
        return "classification"
    return "regression"


# ------------------------------------------------------------ preprocessing
def build_preprocessor(X, scaler="standard", encoding="onehot", num_impute="median"):
    """Pipeline for numeric columns (impute + scale) and categorical columns (impute + encode)."""
    numeric, categorical = split_columns(X)
    num_steps = [("imputer", SimpleImputer(strategy=num_impute))]
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))

    if encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:  # label / ordinal encoding
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)]

    parts = []
    if numeric:
        parts.append(("num", Pipeline(num_steps), numeric))
    if categorical:
        parts.append(("cat", Pipeline(cat_steps), categorical))
    return ColumnTransformer(parts)


def preview_preprocessing(X, **options):
    """Transform the data once just to SHOW it to the user (not used for training)."""
    prep = build_preprocessor(X, **options)
    out = prep.fit_transform(X)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    return pd.DataFrame(out, columns=names)


# ------------------------------------------------------------ models
def get_models(problem, balance=False):
    """Dictionary name -> model. Ensemble models are in ENSEMBLE_NAMES."""
    cw = "balanced" if balance else None
    if problem == "classification":
        base = {
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=cw),
            "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight=cw),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(probability=True, class_weight=cw, random_state=SEED),
            "Naive Bayes": GaussianNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight=cw),
            "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
            "AdaBoost": AdaBoostClassifier(random_state=SEED),
            "Bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=50, random_state=SEED),
        }
        base["Stacking"] = StackingClassifier(
            estimators=[("lr", LogisticRegression(max_iter=2000)),
                        ("rf", RandomForestClassifier(n_estimators=50, random_state=SEED)),
                        ("knn", KNeighborsClassifier())],
            final_estimator=LogisticRegression(max_iter=2000))
    else:
        base = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=SEED),
            "KNN": KNeighborsRegressor(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=SEED),
            "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
            "AdaBoost": AdaBoostRegressor(random_state=SEED),
            "Bagging": BaggingRegressor(DecisionTreeRegressor(), n_estimators=50, random_state=SEED),
        }
        base["Polynomial Regression"] = Pipeline([("poly", PolynomialFeatures(2)), ("lr", LinearRegression())])
        base["Stacking"] = StackingRegressor(
            estimators=[("lr", LinearRegression()),
                        ("rf", RandomForestRegressor(n_estimators=50, random_state=SEED)),
                        ("knn", KNeighborsRegressor())],
            final_estimator=LinearRegression())
    return base


def feature_names(pipe):
    """Names of the features that reach the model (after encoding and selection)."""
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    if "select" in pipe.named_steps:
        names = list(np.array(names)[pipe.named_steps["select"].get_support()])
    return names


# ------------------------------------------------------------ training
def train_supervised(df, target, features, problem, selected_models, test_size=0.2,
                     scaler="standard", encoding="onehot", num_impute="median",
                     k_best=None, balance=False, tune_rf=False, cv=5, pos_label=None):
    """Train and evaluate the selected models. Returns a dictionary with everything."""
    data = df[features + [target]].dropna(subset=[target])
    X, y = data[features], data[target]

    # prepare target
    class_names = None
    if problem == "classification":
        if y.nunique() == 2 and pos_label is not None:
            y = (y.astype(str) == str(pos_label)).astype(int)
            other = [c for c in data[target].astype(str).unique() if c != str(pos_label)][0]
            class_names = [other, str(pos_label)]
        else:
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)
            class_names = list(le.classes_)
    is_binary = problem == "classification" and len(class_names) == 2

    stratify = y if problem == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=stratify)

    # number of features after encoding (needed for feature selection)
    n_after = build_preprocessor(X_train, scaler, encoding, num_impute).fit_transform(X_train).shape[1]
    use_select = k_best is not None and k_best < n_after
    score_func = f_classif if problem == "classification" else f_regression
    scoring_cv = "f1_weighted" if problem == "classification" else "r2"
    if is_binary:
        scoring_cv = "f1"

    models = get_models(problem, balance)
    results, pipes, details = [], {}, {}
    for name in selected_models:
        steps = [("prep", build_preprocessor(X_train, scaler, encoding, num_impute))]
        if use_select:
            steps.append(("select", SelectKBest(score_func, k=k_best)))
        steps.append(("model", models[name]))
        pipe = Pipeline(steps)

        start = time.time()
        best_params = ""
        if tune_rf and name == "Random Forest":
            grid = {"model__n_estimators": [50, 100, 200], "model__max_depth": [None, 5, 10]}
            search = GridSearchCV(pipe, grid, cv=3, scoring=scoring_cv)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best_params = str({k.replace("model__", ""): v for k, v in search.best_params_.items()})
        else:
            pipe.fit(X_train, y_train)
        seconds = time.time() - start

        pred = pipe.predict(X_test)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring_cv)
        row = {"Model": name, "Type": "Ensemble" if name in ENSEMBLE_NAMES else "Single"}

        if problem == "classification":
            avg = "binary" if is_binary else "weighted"
            row["Accuracy"] = accuracy_score(y_test, pred)
            row["Precision"] = precision_score(y_test, pred, average=avg, zero_division=0)
            row["Recall"] = recall_score(y_test, pred, average=avg, zero_division=0)
            row["F1"] = f1_score(y_test, pred, average=avg, zero_division=0)
            proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
            auc = np.nan
            if proba is not None:
                try:
                    if is_binary:
                        auc = roc_auc_score(y_test, proba[:, 1])
                        fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
                        details.setdefault("roc", {})[name] = (fpr, tpr)
                    else:
                        auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
                except ValueError:
                    pass
            row["ROC AUC"] = auc
            details.setdefault("confusion", {})[name] = confusion_matrix(y_test, pred)
            row["CV F1 (mean)"] = cv_scores.mean()
        else:
            mse = mean_squared_error(y_test, pred)
            row["MAE"] = mean_absolute_error(y_test, pred)
            row["MSE"] = mse
            row["RMSE"] = np.sqrt(mse)
            row["R2"] = r2_score(y_test, pred)
            row["CV R2 (mean)"] = cv_scores.mean()
            details.setdefault("predictions", {})[name] = pred
        row["Train time (s)"] = seconds
        row["Best params"] = best_params
        results.append(row)
        pipes[name] = pipe

    table = pd.DataFrame(results)
    main_metric = "F1" if problem == "classification" else "R2"
    table = table.sort_values(main_metric, ascending=False).reset_index(drop=True)
    return {"table": table, "pipes": pipes, "details": details, "problem": problem,
            "features": features, "target": target, "class_names": class_names,
            "y_test": y_test, "X_test": X_test, "X_train": X_train,
            "main_metric": main_metric, "n_features_after_encoding": n_after,
            "train_size": len(X_train), "test_size": len(X_test)}


def feature_importance(pipe, top=15):
    """Feature importance for tree models, or coefficients for linear models."""
    model = pipe.named_steps["model"]
    names = feature_names(pipe)
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_)) if np.ndim(model.coef_) == 1 or len(model.coef_) == 1 \
            else np.abs(model.coef_).mean(axis=0)
    else:
        return None
    t = pd.DataFrame({"feature": names, "importance": values})
    return t.sort_values("importance", ascending=False).head(top)


def predict_rows(result, model_name, new_data):
    """Predict for new rows. new_data must contain the feature columns."""
    pipe = result["pipes"][model_name]
    new_data = new_data[result["features"]]
    pred = pipe.predict(new_data)
    out = new_data.copy()
    if result["problem"] == "classification":
        names = result["class_names"]
        out["prediction"] = [names[int(p)] for p in pred]
        if hasattr(pipe, "predict_proba"):
            out["confidence"] = pipe.predict_proba(new_data).max(axis=1).round(3)
    else:
        out["prediction"] = pred
    return out


# ------------------------------------------------------------ clustering
def run_clustering(df, features, algorithm="KMeans", k=3, eps=0.5, scaler="standard"):
    """Cluster the data. Returns labels, metrics and a 2D PCA view."""
    X = df[features]
    X_prep = build_preprocessor(X, scaler=scaler).fit_transform(X)
    if algorithm == "KMeans":
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    elif algorithm == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=k)
    else:
        model = DBSCAN(eps=eps, min_samples=5)
    labels = model.fit_predict(X_prep)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    sil = db = np.nan
    if n_clusters >= 2 and len(set(labels)) < len(labels):
        sil = silhouette_score(X_prep, labels)
        db = davies_bouldin_score(X_prep, labels)
    coords = PCA(n_components=2, random_state=SEED).fit_transform(X_prep)
    view = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": labels.astype(str)})
    return {"labels": labels, "silhouette": sil, "davies_bouldin": db,
            "n_clusters": n_clusters, "view": view, "X_prep": X_prep}


def elbow_table(df, features, k_max=8):
    """Silhouette score and inertia for k = 2..k_max (helps to choose k)."""
    X = df[features]
    X_prep = build_preprocessor(X).fit_transform(X)
    rows = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X_prep)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X_prep, km.labels_)})
    return pd.DataFrame(rows)
