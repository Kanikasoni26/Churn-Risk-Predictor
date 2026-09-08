"""
Customer Churn Risk — interactive demo
Run with: streamlit run app.py
(Needs churn_model.pkl, encoders.pkl, feature_columns.pkl saved by the notebook, in the same folder.)
"""

import streamlit as st
import pandas as pd
import joblib
import shap

FEATURE_EXPLANATIONS = {
    "tenure": {
        "up": "They're a fairly new customer ({val} months), and new customers are statistically much more likely to leave.",
        "down": "They've been a customer for {val} months — long-tenured customers are far less likely to leave.",
    },
    "Contract": {
        "up": "They're on a '{val}' contract, which has no long-term commitment, making it easy to cancel anytime.",
        "down": "They're on a '{val}' contract, which locks them in longer and strongly reduces the chance of leaving.",
    },
    "MonthlyCharges": {
        "up": "Their monthly bill (${val:.0f}) is on the higher side, and higher bills are linked to more churn.",
        "down": "Their monthly bill (${val:.0f}) is relatively low, which is linked to less churn.",
    },
    "InternetService": {
        "up": "They use '{val}' internet — fiber optic customers tend to churn more, often due to price or reliability complaints.",
        "down": "Their internet service type ('{val}') is associated with lower churn.",
    },
    "TechSupport": {
        "up": "They do not have Tech Support — customers without support tend to churn more when they hit problems.",
        "down": "They have Tech Support, which is linked to lower churn (fewer unresolved frustrations).",
    },
    "OnlineSecurity": {
        "up": "They don't have the Online Security add-on, which is linked to higher churn.",
        "down": "They have the Online Security add-on, which is linked to lower churn.",
    },
    "OnlineBackup": {
        "up": "They don't have Online Backup, which is linked to higher churn.",
        "down": "They have Online Backup, which is linked to lower churn.",
    },
    "PaymentMethod": {
        "up": "They pay via '{val}' — electronic check especially is statistically linked to higher churn.",
        "down": "They pay via '{val}', a method linked to lower churn (e.g. automatic payments reduce friction).",
    },
    "PaperlessBilling": {
        "up": "They use paperless billing, mildly associated with higher churn in this data.",
        "down": "They don't use paperless billing, associated with slightly lower churn here.",
    },
    "SeniorCitizen": {
        "up": "They're a senior citizen, a group that shows somewhat higher churn in this data.",
        "down": "They're not a senior citizen, a group that shows somewhat lower churn in this data.",
    },
    "Dependents": {
        "up": "They have no dependents, associated with slightly higher churn.",
        "down": "They have dependents, associated with slightly lower churn (more tied to a stable plan).",
    },
    "Partner": {
        "up": "They don't have a partner, associated with slightly higher churn.",
        "down": "They have a partner, associated with slightly lower churn.",
    },
    "MultipleLines": {
        "up": "Their Multiple Lines status ('{val}') is associated with higher churn here.",
        "down": "Their Multiple Lines status ('{val}') is associated with lower churn here.",
    },
    "TotalCharges": {
        "up": "Their total charges so far (${val:.0f}) fits a pattern associated with higher churn.",
        "down": "Their total charges so far (${val:.0f}) fits a pattern associated with lower churn.",
    },
    "StreamingTV": {
        "up": "Their Streaming TV status ('{val}') is associated with higher churn here.",
        "down": "Their Streaming TV status ('{val}') is associated with lower churn here.",
    },
    "StreamingMovies": {
        "up": "Their Streaming Movies status ('{val}') is associated with higher churn here.",
        "down": "Their Streaming Movies status ('{val}') is associated with lower churn here.",
    },
    "DeviceProtection": {
        "up": "They don't have Device Protection, linked to slightly higher churn.",
        "down": "They have Device Protection, linked to slightly lower churn.",
    },
    "PhoneService": {
        "up": "Their Phone Service status is associated with higher churn here.",
        "down": "Their Phone Service status is associated with lower churn here.",
    },
    "gender": {
        "up": "Gender showed a small effect here, but this is a weak signal and shouldn't be relied on.",
        "down": "Gender showed a small effect here, but this is a weak signal and shouldn't be relied on.",
    },
}

def explain_prediction(raw_input, shap_df, max_points=5):
    """Explain the prediction in plain language. Always covers Contract, tenure, and
    Monthly Charges first (the fields people change most), then fills remaining slots
    with whichever other features mattered most for this specific customer."""
    priority = ["Contract", "tenure", "MonthlyCharges"]
    shap_lookup = shap_df.set_index("Feature")["Impact"].to_dict()

    chosen = [f for f in priority if f in shap_lookup]
    remaining = (shap_df[~shap_df["Feature"].isin(chosen)]
                 .sort_values("AbsImpact", ascending=False)["Feature"].tolist())
    chosen += remaining[: max(0, max_points - len(chosen))]

    lines = []
    for feat in chosen:
        impact = shap_lookup[feat]
        direction = "up" if impact > 0 else "down"
        raw_val = raw_input.get(feat, "")
        template = FEATURE_EXPLANATIONS.get(feat, {}).get(direction)
        if template:
            try:
                lines.append("- " + template.format(val=raw_val))
            except Exception:
                lines.append(f"- **{feat}** is pushing risk {direction}.")
        else:
            lines.append(f"- **{feat}** is pushing risk {direction}.")
    return lines

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, encoders, feature_columns

try:
    model, encoders, feature_columns = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run the notebook first (Section 12) so it saves "
        "`churn_model.pkl`, `encoders.pkl`, and `feature_columns.pkl` in this same folder."
    )
    st.stop()

st.title("📉 Customer Churn Risk Predictor")
st.write("Enter a customer's details to estimate their likelihood of churning.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly_charges * tenure), step=10.0)

raw_input = {
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

if st.button("Predict Churn Risk", type="primary"):
    row = {}
    for col in feature_columns:
        val = raw_input[col]
        if col in encoders:
            le = encoders[col]
            if val in le.classes_:
                val = le.transform([val])[0]
            else:
                val = 0  # unseen category fallback
        row[col] = val

    X = pd.DataFrame([row])[feature_columns]
    proba = float(model.predict_proba(X)[0, 1])   # cast away numpy float32, Streamlit needs a plain float
    pred = model.predict(X)[0]

    st.divider()
    if pred == 1:
        st.error(f"⚠️ High churn risk — estimated probability: **{proba:.1%}**")
    else:
        st.success(f"✅ Low churn risk — estimated probability: **{proba:.1%}**")

    st.progress(min(max(proba, 0.0), 1.0))
    st.caption(
        "This is a model estimate based on historical patterns, not a guarantee. "
        "Use it to prioritize outreach, not as the sole decision-maker."
    )

    # --- Explainability: why did the model predict this, for THIS specific customer? ---
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)[0]

    shap_df = pd.DataFrame({"Feature": feature_columns, "Impact": shap_values})
    shap_df["AbsImpact"] = shap_df["Impact"].abs()

    st.subheader("Why this prediction?")

    explanation_lines = explain_prediction(raw_input, shap_df, max_points=5)
    st.markdown("\n".join(explanation_lines))

    st.caption(
        "Only the most influential factors are shown above. A field you changed might not "
        "appear here if it had a small effect on THIS customer's prediction — expand below to "
        "see every factor's exact effect."
    )
    with st.expander("See the effect of every field"):
        full_view = shap_df.copy()
        full_view["Direction"] = full_view["Impact"].apply(lambda v: "Increases risk" if v > 0 else "Decreases risk")
        full_view = full_view.sort_values("AbsImpact", ascending=False)
        st.dataframe(
            full_view[["Feature", "Direction", "Impact"]].rename(columns={"Impact": "Effect size"}),
            hide_index=True,
        )