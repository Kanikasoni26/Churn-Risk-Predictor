# Customer Churn Prediction

Predicts which customers are likely to cancel their subscription, so a retention team can
proactively reach out before they leave. Built on the Telco Customer Churn dataset (~7,000
customers, ~26% churn rate).

## What's in this project

- `Customer_Churn_Prediction.ipynb` — the full analysis: EDA, baseline model, XGBoost + SMOTE,
  cross-validation, SHAP explainability, and model export.
- `app.py` — a small Streamlit demo: enter a customer's details, get a churn risk score.
- `churn_model.pkl`, `encoders.pkl`, `feature_columns.pkl` — saved by the notebook (Section 12),
  loaded by the app.

## Approach

- Naive "everyone stays" baseline would look ~74% accurate while catching zero churners — accuracy
  alone is misleading on this imbalanced problem, so the notebook tracks precision, recall, F1, and
  ROC-AUC instead.
- Logistic Regression (`class_weight='balanced'`) as an interpretable floor to beat.
- XGBoost trained on SMOTE-balanced training data (test set left untouched) as the main model.
- Validated with 5-fold stratified cross-validation, not a single train/test split.
- SHAP used to explain *why* the model flags a customer as high-risk.

## Key findings

- Contract type, tenure, and monthly charges are the strongest churn drivers.
- Month-to-month contracts and short tenure are consistently associated with much higher churn risk
  than long-term contracts and long-tenured customers.

## How to run

1. Open `Customer_Churn_Prediction.ipynb` in Kaggle (or Jupyter locally) and run all cells top to
   bottom. This trains the model and saves the `.pkl` files.
2. To try the interactive demo locally:
   ```bash
   pip install streamlit joblib scikit-learn xgboost pandas
   streamlit run app.py
   ```
   (Needs the three `.pkl` files from step 1 in the same folder.)

## Notes

- This is a decision-support tool, not an automated decision-maker — a churn score should inform
  outreach prioritization, not replace human judgment.
- Threshold/precision-recall balance should be tuned based on the real cost of a retention offer vs.
  the cost of a missed churner, which will vary by business.
