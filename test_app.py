"""Quick automatic test: runs every page of the app on two datasets."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from streamlit.testing.v1 import AppTest
import data_utils as du

PAGES = ["Dashboard","Data Explorer","Data Cleaning","Exploratory Data Analysis","Visualization",
         "Data Preprocessing","Machine Learning","Export & Download"]

def run(path, target):
    df = du.load_file(path)
    at = AppTest.from_file("app.py", default_timeout=180)
    at.session_state["raw"] = df; at.session_state["df"] = df.copy(); at.session_state["name"] = path
    at.session_state["log"] = []; at.session_state["results"] = None; at.session_state["target"] = None
    at.session_state["prep"] = {"scaler":"standard","encoding":"onehot","num_impute":"median","k_best":None,"balance":True}
    at.run()
    for p in PAGES:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, (path, p, at.exception)
        print(path, "|", p, "OK")
    # ML page: set target, train
    at.session_state["target"] = target
    at.sidebar.radio[0].set_value("Machine Learning").run()
    [b for b in at.button if b.label=="Train models"][0].click().run()
    assert not at.exception, at.exception
    print("errors:", [e.value for e in at.error]); print("trained:", at.session_state["results"]["table"][["Model","F1"]].head(3).to_dict("records"))
    at.sidebar.radio[0].set_value("Export & Download").run(); assert not at.exception
    # clustering page
    at.session_state["target"] = None
    at.sidebar.radio[0].set_value("Machine Learning").run(); assert not at.exception, at.exception
    print("clustering OK, errors:", [e.value for e in at.error])

run("data/ckd.csv", "class")
run("data/diabetes.csv", "Outcome")
