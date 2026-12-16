"""Standalone dashboard.  Run:  streamlit run streamlit_app.py"""
import pandas as pd
import streamlit as st

import sections
from predictor import Predictor

st.set_page_config(page_title="Customer Intelligence", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


pred = load_predictor()

MODELS = {
    "Model 1: Purchase": ("Model 1", "Purchase", "Will the customer buy in the next 30 days?",
                          "purchase_rows_30d", lambda s: s > 0),
    "Model 2: Customer value": ("Model 2", "Customer value", "How much will the customer spend in the next 30 days?",
                                "purchase_value_30d", lambda s: s),
    "Model 3: Repeat purchase": ("Model 3", "Repeat purchase", "Will the customer buy on 2 or more days?",
                                 "purchase_days_30d", lambda s: s > 1),
}
page = st.sidebar.radio("Page", ["Overview", "Data & correlations", *MODELS, "Batch (CSV)"])


def customer_form():
    d = pred.meta["numeric_defaults"]
    record = {}
    cols = st.columns(3)
    derived = {"avg_row_price_365d", "channel_1_ratio_365d"}  # computed by predictor
    for i, name in enumerate(f for f in pred.num if f not in derived):
        label = name.replace("_", " ").capitalize()
        if name == "total_spend_365d":
            record[name] = cols[i % 3].number_input(label, 0.0, value=float(d[name]), format="%.4f")
        else:
            record[name] = cols[i % 3].number_input(label, 0, value=int(d[name]))
    for i, name in enumerate(pred.cat):
        record[name] = cols[i].selectbox(name.replace("_", " ").capitalize(), pred.meta["categories"][name])
    return record


def show_result(name, r):
    if name == "Model 1":
        st.metric("Purchase probability", f"{r['purchase_probability']:.1%}")
        st.write("Likely to buy" if r["will_purchase_30d"] else "Unlikely to buy")
    elif name == "Model 2":
        a, b, c = st.columns(3)
        a.metric("Purchase probability", f"{r['value_stage1_probability']:.1%}")
        b.metric("Value if purchased", f"{r['value_if_purchase']:.4f}")
        c.metric("Expected value", f"{r['expected_value_30d']:.4f}")
    else:
        st.metric("Repeat probability", f"{r['repeat_probability']:.1%}")
        st.write("Likely to repeat" if r["will_repeat_30d"] else "Unlikely to repeat")


if page == "Overview":
    st.title("E-Commerce Customer Intelligence Platform")
    sections.overview()
elif page == "Data & correlations":
    st.title(page)
    sections.eda(pred)
elif page in MODELS:
    name, choice, question, column, rule = MODELS[page]
    st.title(page)
    st.write(question)
    results, prep, corr, attempt = st.tabs(["Results", "Preprocessing", "Correlations", "Try it"])
    with results:
        sections.models(pred, choice)
    with prep:
        sections.preprocessing(pred, name)
    with corr:
        sections.target_correlation(pred, column, rule)
    with attempt:
        record = customer_form()
        if st.button("Predict", type="primary"):
            show_result(name, pred.predict([record])[0])
else:
    st.title("Batch predictions")
    st.write("Upload a CSV with these columns. Missing values are imputed.")
    st.code(", ".join(pred.features))
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        out = pd.DataFrame(pred.predict(data.to_dict("records")))
        res = pd.concat([data.reset_index(drop=True), out], axis=1)
        st.dataframe(res, use_container_width=True)
        st.download_button("Download predictions", res.to_csv(index=False).encode(), "predictions.csv", "text/csv")
