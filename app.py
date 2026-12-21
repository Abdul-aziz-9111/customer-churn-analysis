import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

DATA_PATH = "Churn_Modelling.csv"
FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary",
            "Geography_France", "Geography_Germany", "Geography_Spain",
            "Gender_Female", "Gender_Male"]

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, verbosity=0),
}

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    dummy = pd.get_dummies(df[["Geography", "Gender"]]).astype(int)
    df = pd.concat([df.drop(columns=["Geography", "Gender"]), dummy], axis=1)
    return df

@st.cache_resource
def train_all():
    df = load_data()
    X, y = df[FEATURES], df["Exited"]

    # Pehle split, phir SMOTE sirf train pe (data leakage se bachne ke liye)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=47, stratify=y)
    X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)   # sirf transform, fit nahi

    trained, rows = {}, []
    for name, m in MODELS.items():
        m.fit(X_tr_s, y_tr)
        p = m.predict(X_te_s)
        trained[name] = m
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, p),
                     "Precision": precision_score(y_te, p),
                     "Recall": recall_score(y_te, p),
                     "F1": f1_score(y_te, p)})
    return trained, scaler, pd.DataFrame(rows)

models, scaler, perf = train_all()

st.title("📉 Customer Churn Prediction")
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Performance", "🔎 Data Insights"])

# ---------- Predict ----------
with tab1:
    model_name = st.selectbox("Model chuno", list(MODELS.keys()), index=1)

    c1, c2, c3 = st.columns(3)
    with c1:
        credit = st.slider("Credit Score", 300, 900, 650)
        age = st.slider("Age", 18, 92, 38)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
    with c2:
        balance = st.number_input("Balance", 0.0, 300000.0, 75000.0, step=1000.0)
        salary = st.number_input("Estimated Salary", 0.0, 250000.0, 100000.0, step=1000.0)
        products = st.selectbox("Number of Products", [1, 2, 3, 4])
    with c3:
        geo = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        card = st.radio("Has Credit Card?", ["Yes", "No"], horizontal=True)
        active = st.radio("Active Member?", ["Yes", "No"], horizontal=True)

    if st.button("Predict Churn", type="primary"):
        row = pd.DataFrame([{
            "CreditScore": credit, "Age": age, "Tenure": tenure,
            "Balance": balance, "NumOfProducts": products,
            "HasCrCard": int(card == "Yes"), "IsActiveMember": int(active == "Yes"),
            "EstimatedSalary": salary,
            "Geography_France": int(geo == "France"),
            "Geography_Germany": int(geo == "Germany"),
            "Geography_Spain": int(geo == "Spain"),
            "Gender_Female": int(gender == "Female"),
            "Gender_Male": int(gender == "Male"),
        }])[FEATURES]

        model = models[model_name]
        row_s = scaler.transform(row)
        pred = model.predict(row_s)[0]
        prob = model.predict_proba(row_s)[0][1]

        if pred == 1:
            st.error(f"⚠️ Customer churn karne ka high chance hai ({prob:.1%})")
        else:
            st.success(f"✅ Customer rukne ka chance hai. Churn probability: {prob:.1%}")
        st.progress(float(prob))

# ---------- Performance ----------
with tab2:
    st.subheader("Model Comparison (Test Set)")
    st.dataframe(perf.set_index("Model").style.format("{:.3f}")
                 .highlight_max(axis=0, color="#2e7d32"), use_container_width=True)
    metric = st.selectbox("Metric", ["Accuracy", "Precision", "Recall", "F1"])
    st.bar_chart(perf.set_index("Model")[metric])

# ---------- Data Insights ----------
with tab3:
    df = load_data()
    a, b = st.columns(2)
    a.metric("Total Customers", f"{len(df):,}")
    b.metric("Churn Rate", f"{df['Exited'].mean():.1%}")
    st.write("**Churn distribution**")
    st.bar_chart(df["Exited"].value_counts().rename({0: "Stayed", 1: "Exited"}))
    st.write("**Age vs Churn**")
    age_churn = df.groupby(
    pd.cut(df["Age"], [17, 30, 40, 50, 60, 100])
    )["Exited"].mean()

    age_churn.index = age_churn.index.astype(str)

    st.bar_chart(age_churn)


    if hasattr(models["Random Forest"], "feature_importances_"):
        st.write("**Feature Importance (Random Forest)**")
        st.bar_chart(pd.Series(models["Random Forest"].feature_importances_,
                               index=FEATURES).sort_values())