# Home Loan Default Prediction

Predicting whether a loan applicant will default, using the Home Credit dataset, and finding the customer factors linked to default risk.

## Dataset

The Home Credit Default Risk data, also available on [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data):

- `application_train.csv`: 307,511 loan applications with 122 columns. `TARGET = 1` means the applicant defaulted.
- Six supporting tables: `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance` and `installments_payments`.

The files total about 2.6 GB and are not included here. Put the CSV files next to the notebook.

## Approach

1. **EDA:** missing values, the target imbalance (only 8.1% are defaulters), and default rate by education, income type, family status and housing type.
2. **Cleaning:** replaced the `DAYS_EMPLOYED = 365243` placeholder value, created `AGE_YEARS` and `EMPLOYMENT_YEARS`, and dropped columns with more than 50% missing values.
3. **Modelling:** a scikit-learn pipeline (imputation, scaling, one-hot encoding) and a stratified 80/20 split. Three models: Logistic Regression and Random Forest with class weights, and XGBoost with `scale_pos_weight`.
4. **Evaluation:** ROC-AUC and PR-AUC (better than accuracy for imbalanced data), and decision threshold tuning.
5. **Feature engineering on the extra tables:** each table aggregated to one row per customer and merged into an extended dataset with 173 columns. The models were then retrained on it and compared with the application-only baseline.

## Results (test set, 61,503 applications)

The same train/test customers were used for every model.

| Model | Data | ROC-AUC | PR-AUC | Defaulter recall | Defaulter precision |
|---|---|---|---|---|---|
| **XGBoost** | **Extended** | **0.768** | **0.262** | **0.70** | **0.17** |
| Logistic Regression | Extended | 0.762 | 0.243 | 0.69 | 0.17 |
| XGBoost | Application only | 0.750 | 0.238 | 0.68 | 0.16 |
| Logistic Regression | Application only | 0.745 | 0.227 | 0.67 | 0.16 |
| Random Forest | Application only | 0.736 | 0.214 | 0.61 | 0.17 |

- **Adding the customer's credit history improved every metric.** ROC-AUC rose from 0.750 to 0.768 and PR-AUC from 0.238 to 0.262.
- **Strongest predictors:** external credit scores (`EXT_SOURCE_3`, `EXT_SOURCE_2`), education, gender, employment length and age.
- **New features:** 6 of the top 20 features come from the new tables, providing 33.6% of the total importance. Examples are refused previous applications, credit card drawings, installment payment behaviour and the number of bureau loans.
- **Threshold choice** depends on the business goal:
  - At 0.5, the model catches 70% of defaulters but flags 33% of applicants.
  - At 0.7, it flags only 9% of applicants with 88% accuracy, but catches 33% of defaulters.

## Possible improvements

- Ratio features, such as credit/income and annuity/income.
- Hyperparameter tuning with cross-validation.
- LightGBM or CatBoost models.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook home_loan_default_prediction.ipynb
```
