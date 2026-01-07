import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")

st.title("📊 Telecom Churn Analysis Dashboard")
st.markdown("Understand churn behavior using Confusion Matrix & Metrics")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("C:\\Users\\trisha\\Downloads\\car_price_polynomial_regression\\WA_Fn-UseC_-Telco-Customer-Churn (4).csv")

df = load_data()

# -----------------------------
# BASIC STATS
# -----------------------------
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})


total_customers = len(df)
churned = df['Churn'].sum()
not_churned = total_customers - churned

col1, col2, col3 = st.columns(3)
col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned)
col3.metric("Not Churned Customers", not_churned)

st.divider()

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
df['Predicted_Churn'] = df['Predicted_Churn'].map({'Yes': 1, 'No': 0})
y_true = df['Churn']
y_pred = df['Predicted_Churn']

cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

# -----------------------------
# CONFUSION MATRIX VISUAL
# -----------------------------
st.subheader("🔍 Confusion Matrix")

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Churn", "Churn"],
    yticklabels=["Not Churn", "Churn"],
    ax=ax
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# -----------------------------
# FP FN TP TN COUNTS
# -----------------------------
st.subheader("📌 Prediction Breakdown")

c1, c2, c3, c4 = st.columns(4)
c1.metric("True Positives (Correct Churn)", tp)
c2.metric("True Negatives (Correct Not Churn)", tn)
c3.metric("False Positives (Wrong Churn)", fp)
c4.metric("False Negatives (Missed Churn)", fn)

st.divider()

# -----------------------------
# METRICS
# -----------------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

st.subheader("📈 Model Performance")

m1, m2, m3 = st.columns(3)
m1.metric("Accuracy", f"{accuracy:.2f}")
m2.metric("Precision", f"{precision:.2f}")
m3.metric("Recall", f"{recall:.2f}")

# -----------------------------
# INTERPRETATION
# -----------------------------
st.subheader("🧠 Business Interpretation")

st.write(f"""
- **False Positives ({fp})** → Customers predicted to churn but actually stayed  
- **False Negatives ({fn})** → Dangerous! Customers who churned but model missed  
- **Recall** is crucial in telecom → catching churn early saves revenue  
""")
