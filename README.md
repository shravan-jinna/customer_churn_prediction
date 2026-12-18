# Customer Churn Prediction

Machine learning project that predicts which customers are likely to churn, so a business can target retention efforts. Built with Python, pandas, scikit-learn and XGBoost.

## Dataset
- Hugging Face dataset `d0r1h/customer_churn`
- 36,992 customer records with demographic, membership, activity and transaction features

## Approach
1. **Data cleaning:** fixed hidden placeholder values ('?' and 'Error'), and imputed missing values with the median or an 'Unknown' category instead of dropping rows (dropping would have lost 23.3% of the data).
2. **Exploratory analysis:** churn distribution, churn by membership category, correlation heatmap.
3. **Feature engineering:** customer tenure (days), one-hot encoding of 11 categorical features, standardisation of numerical features.
4. **Modelling:** stratified 80/20 train-test split; compared Logistic Regression, Random Forest and XGBoost.
5. **Tuning:** optimised XGBoost with RandomizedSearchCV (3-fold cross-validation).

## Results

| Model | Test accuracy |
|---|---|
| Logistic Regression (baseline) | 86.88% |
| Tuned XGBoost | **93.27%** |

- Balanced precision and recall (about 94%) for the churn class
- Confusion matrix on 7,399 test customers: 246 false positives, 252 false negatives

## Key findings
- Membership category and points in wallet were the strongest predictors of churn.
- Customers with higher wallet points and higher transaction values were less likely to churn.

## Next steps
- Fit imputation and scaling inside a scikit-learn Pipeline to prevent data leakage
- Add ROC-AUC and precision-recall analysis
- Explore model explainability (SHAP) and deployment as a simple app

## Tools
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, Google Colab
