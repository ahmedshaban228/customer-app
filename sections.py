"""Presentation tabs: overview, EDA, preprocessing, models."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "artifacts"


def overview():
    st.subheader("What this platform answers")
    st.table(pd.DataFrame({
        "Model": ["1. Purchase", "2. Customer value", "3. Repeat purchase"],
        "Question (next 30 days)": ["Will the customer buy?", "How much will they spend?", "Will they buy on 2+ days?"],
        "Target": ["purchase_rows_30d > 0", "purchase_value_30d", "purchase_days_30d > 1"],
    }).set_index("Model"))
    st.subheader("Project pipeline")
    st.graphviz_chart("""digraph { rankdir=TB; node [shape=box, style=rounded]
      "Raw data (22 columns)" -> "Cleaning and EDA" -> "Customer-level 80/20 split"
      -> "Preprocessing (fit on train only)" -> "Model training and comparison"
      -> "Saved artifacts" -> "predictor.py" -> "Streamlit app"; "predictor.py" -> "FastAPI" }""")
    st.subheader("Data leakage prevention")
    st.markdown("""
- Only 365-day history is used as input; all future 30-day columns are excluded.
- Train and test are split by customer (GroupShuffleSplit), with zero customer overlap.
- Preprocessors are fitted on training data only.
- The classification threshold is tuned on a validation split, never on the test set.""")


@st.cache_data
def read_csv(src):
    return pd.read_csv(src)


def load_data(up=None):
    local = ART / "data_sample.csv"
    src = up if up is not None else (local if local.exists() else None)
    return None if src is None else read_csv(src)


def eda(pred):
    local = ART / "data_sample.csv"
    up = st.file_uploader("Upload the dataset (CSV with column names)", type="csv", key="eda")
    if up is not None:
        st.session_state["data"] = read_csv(up)
    if up is None and "data" not in st.session_state and not local.exists():
        st.info("Upload a CSV, or save one as artifacts/data_sample.csv to show this tab automatically.")
        return
    df = st.session_state.get("data")
    if df is None:
        df = load_data()
    num = df.select_dtypes("number").drop(columns=["customer_id"], errors="ignore")
    if num.shape[1] < 2:
        st.error("The file needs at least two numeric columns and a header row.")
        return

    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", df.shape[1])
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    d.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    st.subheader("Correlation between features")
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    cols = st.multiselect("Columns", list(num.columns),
                          [x for x in pred.num if x in num] or list(num.columns))
    if len(cols) >= 2:
        corr = num[cols].corr(method=method)
        long = corr.rename_axis("a").reset_index().melt("a", var_name="b", value_name="r")
        base = alt.Chart(long).encode(x=alt.X("b:N", sort=cols, title=None),
                                      y=alt.Y("a:N", sort=cols, title=None))
        heat = base.mark_rect().encode(
            color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", reverse=True, domain=[-1, 1])),
            tooltip=["a", "b", alt.Tooltip("r:Q", format=".3f")])
        text = base.mark_text(fontSize=10).encode(
            text=alt.Text("r:Q", format=".2f"),
            color=alt.condition("abs(datum.r) > 0.6", alt.value("white"), alt.value("black")))
        st.altair_chart((heat + text).properties(height=max(350, 36 * len(cols))), use_container_width=True)

        upper = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
        strong = upper[upper.abs() > 0.7].sort_values(key=abs, ascending=False)
        st.write("**Strongly correlated pairs (|r| > 0.7)**")
        if strong.empty:
            st.write("No pair passes 0.7 for the selected columns.")
        else:
            st.dataframe(strong.rename("r").rename_axis(["Feature A", "Feature B"]).reset_index(), hide_index=True)

    st.subheader("Distributions")
    col = st.selectbox("Feature", list(num.columns))
    values = num[col].dropna()
    counts, edges = np.histogram(values, bins=40)
    hist = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
    st.altair_chart(alt.Chart(hist).mark_bar().encode(
        x=alt.X("start:Q", title=col), x2="end:Q", y="count:Q"), use_container_width=True)
    st.caption(f"Zeros: {(values == 0).mean():.1%} · Median: {values.median():.4g} · 99th percentile: {values.quantile(.99):.4g}")

    st.subheader("Missing values and summary statistics")
    miss = df.isna().mean().mul(100).round(2)
    st.dataframe(miss[miss > 0].rename("missing %")) if miss.any() else st.write("No missing values.")
    st.dataframe(num.describe().T, use_container_width=True)


def preprocessing(pred, name):
    st.subheader("Pipeline")
    st.markdown("""
| Feature type | Step 1 | Step 2 |
|---|---|---|
| Numeric (10) | Median imputation | Standard scaling |
| Categorical (2) | Most-frequent imputation | One-hot encoding (unknowns ignored) |""")
    st.subheader("Engineered features")
    st.code("avg_row_price_365d   = total_spend_365d / transaction_rows_365d\\n"
            "channel_1_ratio_365d = channel_1_rows / (channel_1_rows + channel_2_rows)")

    st.subheader("Values learned from the training data")
    options = {
        "Model 1": pred.m1["preprocessor"],
        "Model 2, stage 1": pred.m2["stage1_preprocessor"],
        "Model 2, stage 2 (buyers only)": pred.m2["stage2_preprocessor"],
        "Model 3": pred.m3["preprocessor"],
    }
    keys = [k for k in options if k.startswith(name)]
    pre = options[keys[0] if len(keys) == 1 else st.radio("Stage", keys, horizontal=True)]
    numeric = pre.named_transformers_["num"]
    st.dataframe(pd.DataFrame({
        "feature": pred.num,
        "median (imputation)": numeric.named_steps["imputer"].statistics_,
        "mean (scaling)": numeric.named_steps["scaler"].mean_,
        "std (scaling)": numeric.named_steps["scaler"].scale_,
    }), hide_index=True, use_container_width=True)
    st.write("Encoded output columns:")
    st.code("\\n".join(pre.get_feature_names_out()))


def models(pred, choice):
    if choice == "Purchase":
        st.markdown("Compared Logistic Regression, Random Forest and XGBoost. **Deployed: Random Forest.**")
        a, b = st.columns(2)
        a.metric("Weighted F1", "0.7487")
        b.metric("ROC AUC", "0.7787")
        importance(pred.m1["model"], pred.m1["preprocessor"])
    elif choice == "Customer value":
        st.markdown("Many targets are zero, so the model has two stages: "
                    "**expected value = P(purchase) × value if purchased** (XGBoost, then Lasso).")
        st.markdown("Also compared: Linear, Ridge, Lasso, Random Forest and XGBoost regressors.")
        a, b = st.columns(2)
        a.metric("R²", "0.1967")
        b.metric("MAE", "0.0396")
        st.write("**Stage 1: purchase probability**")
        importance(pred.m2["stage1_model"], pred.m2["stage1_preprocessor"])
        st.write("**Stage 2: Lasso coefficients**")
        importance(pred.m2["stage2_model"], pred.m2["stage2_preprocessor"])
    else:
        st.markdown("Imbalanced target (about 6.9% positive), handled with class weights.")
        st.dataframe(pd.DataFrame({
            "Metric (test, threshold 0.5)": ["Accuracy", "Precision", "Recall", "F1", "Macro F1", "ROC AUC"],
            "Random Forest": [.8326, .2318, .6124, .3363, .6203, .8239],
            "XGBoost": [.7538, .1846, .7476, .2961, .5735, .8307],
        }), hide_index=True, use_container_width=True)
        st.write("**Random Forest confusion matrix (threshold 0.5)**")
        st.table(pd.DataFrame([[66079, 11753], [2245, 3547]],
                              index=["Actual: no", "Actual: yes"], columns=["Predicted: no", "Predicted: yes"]))
        st.caption(f"Threshold used by this app: {pred.t3:.4f}")
        importance(pred.m3["model"], pred.m3["preprocessor"])


def importance(model, pre):
    if hasattr(model, "feature_importances_"):
        values, title = model.feature_importances_, "importance"
    else:
        values, title = model.coef_, "coefficient"
    data = pd.DataFrame({"feature": pre.get_feature_names_out(), title: np.ravel(values)})
    st.altair_chart(alt.Chart(data).mark_bar().encode(
        x=f"{title}:Q", y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250))
    ), use_container_width=True)


def target_correlation(pred, column, rule):
    st.subheader("Correlation of each feature with the target")
    df = st.session_state.get("data")
    if df is None:
        df = load_data()
    if df is None or column not in df:
        st.info("Load the dataset in the 'Data & correlations' page to see this chart.")
        return
    y = rule(df[column])[df[column].notna()]
    x = df.loc[y.index, [c for c in pred.num if c in df]]
    data = x.corrwith(y.astype(float)).dropna().rename("r").rename_axis("feature").reset_index()
    st.altair_chart(alt.Chart(data).mark_bar().encode(
        x="r:Q", y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250))
    ), use_container_width=True)
