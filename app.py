import streamlit as st
import joblib
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, false_negative_rate

st.set_page_config(page_title="AI Bias & Fairness Analyzer")

st.title("Detecting Bias in Machine Learning Models")
st.write("This app evaluates fairness across sensitive groups.")

model = joblib.load("model.pkl")
X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")

y_pred = model.predict(X_test)

sensitive_option = st.selectbox(
    "Select sensitive attribute",
    ["sex", "age"]
)

if sensitive_option == "sex":
    sensitive = X_test["sex"]
else:
    sensitive = pd.cut(
        X_test["age"],
        bins=[0, 30, 50, 100],
        labels=["Young", "Middle", "Senior"]
    )

metrics = MetricFrame(
    metrics={
        "Selection Rate": selection_rate,
        "False Negative Rate": false_negative_rate
    },
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive
)

st.subheader("Fairness Metrics by Group")
st.dataframe(metrics.by_group)

st.subheader("Ethical Considerations")
st.write("""
Differences in prediction outcomes may indicate bias.
Such biases can result from historical data, imbalance,
or feature correlations. This highlights the need for
responsible AI practices before deployment.
""")
