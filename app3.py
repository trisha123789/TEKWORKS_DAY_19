import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")
st.title("📊 Telecom Customer Churn Dashboard")
st.caption("Understand who left, who stayed, and model performance")

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(
        "C:\\Users\\trisha\\Downloads\\car_price_polynomial_regression\\WA_Fn-UseC_-Telco-Customer-Churn (4).csv"
    )

df = load_data()

# ------------------------------------------------
# TARGET MAPPING
# ------------------------------------------------
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# ------------------------------------------------
# BASIC CHURN COUNTS (BUSINESS VIEW)
# ------------------------------------------------
total_customers = len(df)
churned = df['Churn'].sum()
not_churned = total_customers - churned

c1, c2, c3 = st.columns(3)
c1.metric("Total Customers", total_customers)
c2.metric("Customers Left (Churned)", churned)
c3.metric("Customers Present", not_churned)

st.divider()

# ------------------------------------------------
# FEATURE SELECTION (YOUR GIVEN X COLUMNS)
# ------------------------------------------------
X = df[
    ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
     'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
     'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
     'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
     'MonthlyCharges', 'TotalCharges']
]

y = df['Churn']

# ------------------------------------------------
# ENCODE CATEGORICAL DATA
# ------------------------------------------------
cat_cols = X.select_dtypes(include='object').columns
le = LabelEncoder()

for col in cat_cols:
    X[col] = le.fit_transform(X[col])

# ------------------------------------------------
# TRAIN TEST SPLIT
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scale = StandardScaler()
X_train = scale.fit_transform(X_train)
X_test = scale.transform(X_test)


# ------------------------------------------------
# MODEL TRAINING
# ------------------------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)





st.sidebar.header("🧾 Customer Input")

tenure_input = st.sidebar.number_input(
    "Tenure (Months)", min_value=0, max_value=100, value=12
)

monthly_charges_input = st.sidebar.number_input(
    "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0
)

total_charges_input = st.sidebar.number_input(
    "Total Charges", min_value=0.0, max_value=10000.0, value=800.0
)




# ------------------------------------------------
# PREDICTIONS
# ------------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------
st.subheader("🔍 Confusion Matrix")
tn, fp, fn, tp = confusion_matrix(y_test,y_pred).ravel()


sns.set(font_scale=0.8)   # 🔽 smaller text

fig, ax = plt.subplots(figsize=(4,4)) # 🔽 smaller figure
sns.heatmap(
    confusion_matrix(y_test,y_pred),
    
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






# ------------------------------------------------
# FP FN TP TN DISPLAY
# ------------------------------------------------
st.subheader("📌 Prediction Breakdown")

b1, b2, b3, b4 = st.columns(4)
b1.metric("True Positives (Correct Churn)", tp)
b2.metric("True Negatives (Correct Stay)", tn)
b3.metric("False Positives (Wrong Churn)", fp)
b4.metric("False Negatives (Missed Churn)", fn)

st.divider()

# ------------------------------------------------
# METRICS
# ------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

st.subheader("📈 Model Performance")

m1, m2, m3 = st.columns(3)
m1.metric("Accuracy", f"{accuracy:.2f}")
m2.metric("Precision", f"{precision:.2f}")
m3.metric("Recall", f"{recall:.2f}")

# ------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------
st.subheader("🧠 Business Insight")

st.write(
    f"""
- **{churned} customers have already left**
- **{not_churned} customers are still active**
- **False Negatives ({fn})** are dangerous → customer left but model didn’t detect
- High **Recall** helps telecom companies act early and reduce revenue loss
"""
)


