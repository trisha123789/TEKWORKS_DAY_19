import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    roc_curve,
    auc
)

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="Telecom Churn Dashboard",
    page_icon="📡",
    layout="wide"
)

# =================================================
# CUSTOM CSS (CARDS)
# =================================================
st.markdown("""
<style>
.card {
    background-color: white;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.08);
    text-align: center;
}
.card h2 {
    font-size: 30px;
    color: #1f77b4;
}
.card p {
    font-size: 15px;
    color: #555;
}
</style>
""", unsafe_allow_html=True)

# =================================================
# TITLE
# =================================================
st.title("📊 Telecom Customer Churn Analysis")
st.caption("End-to-end Machine Learning Dashboard for Churn Prediction")
st.markdown("---")

# =================================================
# LOAD DATA
# =================================================
@st.cache_data
def load_data():
    return pd.read_csv(
        r"C:\Users\trisha\Downloads\car_price_polynomial_regression\WA_Fn-UseC_-Telco-Customer-Churn (4).csv"
    )

df = load_data()

# =================================================
# TARGET ENCODING
# =================================================
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# =================================================
# BUSINESS OVERVIEW (CARDS)
# =================================================
total = len(df)
churned = df["Churn"].sum()
retained = total - churned

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""<div class="card"><p>Total Customers</p><h2>{total}</h2></div>""",
                unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="card"><p>Customers Churned</p><h2>{churned}</h2></div>""",
                unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="card"><p>Customers Retained</p><h2>{retained}</h2></div>""",
                unsafe_allow_html=True)

st.markdown("---")

# =================================================
# FEATURE SELECTION
# =================================================
X = df[
    ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
     'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
     'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
     'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
     'MonthlyCharges', 'TotalCharges']
]

y = df["Churn"]

# =================================================
# ENCODING
# =================================================
cat_cols = X.select_dtypes(include="object").columns
le = LabelEncoder()
for col in cat_cols:
    X[col] = le.fit_transform(X[col])

# =================================================
# TRAIN TEST SPLIT & SCALING
# =================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =================================================
# MODEL TRAINING
# =================================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =================================================
# PREDICTIONS
# =================================================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =================================================
# CONFUSION MATRIX
# =================================================
st.subheader("🔍 Confusion Matrix")

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

fig, ax = plt.subplots(figsize=(4, 4))
sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Churn", "Churn"],
    yticklabels=["Not Churn", "Churn"],
    cbar=False,
    ax=ax
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# =================================================
# CONFUSION MATRIX CARDS
# =================================================
st.subheader("📌 Prediction Breakdown")

cols = st.columns(4)
labels = [
    ("True Positives", tp),
    ("True Negatives", tn),
    ("False Positives", fp),
    ("False Negatives", fn)
]

for col, (label, value) in zip(cols, labels):
    with col:
        st.markdown(
            f"""<div class="card"><p>{label}</p><h2>{value}</h2></div>""",
            unsafe_allow_html=True
        )

st.markdown("---")

# =================================================
# MODEL METRICS (CARDS)
# =================================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

st.subheader("📈 Model Performance")

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(f"""<div class="card"><p>Accuracy</p><h2>{accuracy:.2f}</h2></div>""",
                unsafe_allow_html=True)
with m2:
    st.markdown(f"""<div class="card"><p>Precision</p><h2>{precision:.2f}</h2></div>""",
                unsafe_allow_html=True)
with m3:
    st.markdown(f"""<div class="card"><p>Recall</p><h2>{recall:.2f}</h2></div>""",
                unsafe_allow_html=True)

# =================================================
# ROC CURVE
# =================================================
st.markdown("---")
st.subheader("📉 ROC Curve")

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

fig2, ax2 = plt.subplots(figsize=(5, 4))
ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax2.plot([0, 1], [0, 1], linestyle="--")
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve")
ax2.legend()
st.pyplot(fig2)

# =================================================
# BUSINESS INSIGHTS
# =================================================
st.subheader("🧠 Business Insights")

st.info(
    f"""
• **{churned} customers already left**, impacting revenue  
• **False Negatives ({fn}) are risky** → missed churn customers  
• **High Recall ({recall:.2f})** enables early retention strategies  
• ROC AUC of **{roc_auc:.2f}** shows strong model discrimination  

📌 This model helps telecom companies proactively reduce churn
"""
)
