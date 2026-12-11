"""
Customer Churn Predictor: interactive demo.

Needs three files from the notebook in the same folder:
  churn_model.pkl, encoders.pkl, feature_columns.pkl
Run with:  streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    encoders = joblib.load("encoders.pkl")
    columns = joblib.load("feature_columns.pkl")
    return model, encoders, columns


try:
    model, encoders, columns = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook first so it saves churn_model.pkl, "
             "encoders.pkl and feature_columns.pkl next to app.py.")
    st.stop()


def options(col):
    """Dropdown choices come from the encoders, so they always match the training data."""
    return list(encoders[col].classes_)


def pick(label, col, default=None, container=st):
    opts = options(col)
    idx = opts.index(default) if default in opts else 0
    return container.selectbox(label, opts, index=idx)


st.title("📉 Customer Churn Predictor")
st.write("Enter a customer's details and get the predicted probability that they will cancel. "
         "The model is a Logistic Regression trained on the IBM Telco Customer Churn dataset.")

with st.form("customer"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Customer")
        gender = pick("Gender", "gender", container=c1)
        senior = c1.radio("Senior citizen", ["No", "Yes"], horizontal=True)
        partner = pick("Has a partner", "Partner", "No", c1)
        dependents = pick("Has dependents", "Dependents", "No", c1)

    with c2:
        st.subheader("Account")
        tenure = c2.slider("Tenure (months with the company)", 0, 72, 3)
        contract = pick("Contract", "Contract", "Month-to-month", c2)
        paperless = pick("Paperless billing", "PaperlessBilling", "Yes", c2)
        payment = pick("Payment method", "PaymentMethod", "Electronic check", c2)
        monthly = c2.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, step=1.0)
        c2.caption("Total charges are calculated as tenure × monthly charges.")

    with c3:
        st.subheader("Services")
        phone = pick("Phone service", "PhoneService", "Yes", c3)
        multiple = pick("Multiple lines", "MultipleLines", "No", c3)
        internet = pick("Internet service", "InternetService", "Fiber optic", c3)
        security = pick("Online security", "OnlineSecurity", "No", c3)
        backup = pick("Online backup", "OnlineBackup", "No", c3)
        protection = pick("Device protection", "DeviceProtection", "No", c3)
        support = pick("Tech support", "TechSupport", "No", c3)
        tv = pick("Streaming TV", "StreamingTV", "No", c3)
        movies = pick("Streaming movies", "StreamingMovies", "No", c3)

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    total = round(monthly * tenure, 2)
    raw = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    X = raw.copy()
    for col, le in encoders.items():          # same text -> number mapping as in training
        if col in X.columns:
            X[col] = le.transform(X[col])
    X = X[columns]

    prob = float(model.predict_proba(X)[0, 1])

    if prob >= 0.7:
        level, colour = "High risk", "red"
    elif prob >= 0.4:
        level, colour = "Medium risk", "orange"
    else:
        level, colour = "Low risk", "green"

    st.divider()
    m1, m2 = st.columns([1, 2])
    m1.metric("Churn probability", f"{prob:.0%}")
    m1.markdown(f"### :{colour}[{level}]")
    m1.progress(prob)
    m1.caption("The model flags a customer as a churner when the probability is 50% or more.")

    # Why: each feature's contribution = coefficient × standardised value (logistic regression)
    scaler = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]
    z = scaler.transform(X)[0]
    contrib = pd.Series(lr.coef_[0] * z, index=columns)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6)

    m2.subheader("What drives this prediction")
    for feat, val in top.items():
        arrow = "🔺 raises" if val > 0 else "🔻 lowers"
        shown = raw.iloc[0][feat]
        m2.write(f"**{feat}** = {shown} → {arrow} churn risk")
    m2.caption("Based on the model's coefficients: features furthest from the average customer "
               "in a risky direction push the probability up.")

    with st.expander("See the encoded input sent to the model"):
        st.dataframe(X)
