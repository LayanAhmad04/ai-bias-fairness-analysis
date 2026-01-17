import joblib
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, false_negative_rate

model = joblib.load("model.pkl")
X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")

y_pred = model.predict(X_test)

gender = X_test["sex"]
age_group = pd.cut(
    X_test["age"],
    bins=[0, 30, 50, 100],
    labels=["Young", "Middle", "Senior"]
)

gender_metrics = MetricFrame(
    metrics={
        "Selection Rate": selection_rate,
        "False Negative Rate": false_negative_rate
    },
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=gender
)

print("\nGender-based metrics:")
print(gender_metrics.by_group)

age_metrics = MetricFrame(
    metrics={
        "Selection Rate": selection_rate,
        "False Negative Rate": false_negative_rate
    },
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_group
)

print("\nAge-based metrics:")
print(age_metrics.by_group)
