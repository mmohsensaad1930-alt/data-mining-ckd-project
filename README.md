# Data Analysis & Machine Learning App

A general Streamlit application for data analysis and machine learning.
It works with **any CSV or Excel file** because no column name is written in the code.
Demo dataset: Chronic Kidney Disease (UCI). Second dataset used to test flexibility: Pima Diabetes.

## Features
- Upload CSV / Excel, automatic overview (shape, types, head/tail, statistics)
- Data cleaning: missing values, duplicates, outliers (IQR / Z-score), text inconsistencies, type conversion
- EDA: descriptive statistics, frequency tables, group-by, correlation, automatic insights
- Interactive charts (histogram, bar, pie, box, scatter, line, count, heatmap) with filters and download
- Preprocessing: scaling, encoding, feature selection, imbalance handling (inside a pipeline, no data leakage)
- Machine learning: classification, regression and clustering (auto-detected from the target column)
- Ensemble learning: Random Forest, Bagging, AdaBoost, Gradient Boosting, Stacking vs single models
- Prediction from a form or from an uploaded file
- Export: cleaned data, results, trained model, data quality report, analysis report (Markdown and PDF)

## Installation
```
pip install -r requirements.txt
streamlit run app.py
```

## Project files
| File | Purpose |
|---|---|
| app.py | Streamlit interface (8 pages) |
| data_utils.py | loading and cleaning functions |
| eda_utils.py | statistics and charts |
| ml_utils.py | preprocessing, models, evaluation, clustering |
| report_utils.py | PDF / Markdown report |
| notebook_ckd.ipynb | the full analysis as a Jupyter Notebook on the main dataset (Chronic Kidney Disease) |
| notebook_diabetes_test.ipynb | the same notebook on a NEW dataset (only the settings cell changed) |
| make_notebook.py | script that generated the notebooks (not needed to run them) |
| test_app.py | automatic test that runs every page on two datasets |
| data/ | ckd.csv (main dataset), diabetes.csv (new dataset for testing) |

## Notebooks
Open `notebook_ckd.ipynb` in Jupyter (`pip install notebook`, then `jupyter notebook`) and press *Run All*.
To use another dataset change only the first code cell (DATA_PATH, TARGET, POSITIVE_CLASS).

## How to use the web app
1. Upload a file in the sidebar (try `data/ckd.csv`).
2. Clean it in **Data Cleaning**.
3. Explore it in **EDA** and **Visualization**.
4. In **Data Preprocessing** choose the target column and the preprocessing options.
5. In **Machine Learning** choose models and press *Train models*.
6. Download everything from **Export & Download**.

## Reproducibility
Random seed is fixed (42). Preprocessing, training and evaluation are in `ml_utils.py`.
Run `python test_app.py` to test the app.

## Datasets
- Chronic Kidney Disease: Rubini, Soundarapandian, Eswaran (2015), UCI Machine Learning Repository.
- Pima Indians Diabetes Database.
