# Customer Churn Prediction

Predicts which telecom customers are likely to cancel, so a retention team can contact them before they leave. Built on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 26.5% churn).

## Approach
- EDA on contract type, tenure and monthly charges
- Compared **Logistic Regression** (standardised, class-weighted) against **XGBoost + SMOTE**
- Judged on precision, recall, F1 and ROC-AUC (accuracy is misleading at 26% churn)
- Fair comparison: both models scored on the **same 5 stratified folds**, with SMOTE applied only inside training folds
- Explainability with model coefficients, cross-checked with SHAP

## Results (5-fold cross-validation)

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.844 ± 0.015** | **0.803** | 0.513 | **0.626** |
| XGBoost + SMOTE | 0.831 ± 0.008 | 0.627 | **0.580** | 0.602 |

**Logistic Regression was selected.** It ranked customers slightly better and caught about 80% of churners against 63% for XGBoost, while staying simpler and directly interpretable. XGBoost had higher precision, which would matter only if each retention offer were expensive.

## Key churn drivers
Short **tenure**, high **monthly charges** and **month-to-month contracts** raise churn risk the most. Both models agree on these.

## Run it
Open `Customer_Churn_Prediction.ipynb` in Google Colab and choose *Runtime → Run all*. Dependencies install in the first cell.
