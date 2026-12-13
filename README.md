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
5. **Feature engineering on the extra tables:** each table aggregated to one row per customer and merged into an extended dataset with 173 columns.

## Results (test set, 61,503 applications)

| Model | ROC-AUC | PR-AUC | Defaulter recall | Defaulter precision |
|---|---|---|---|---|
| **XGBoost** | **0.750** | **0.238** | 0.68 | 0.16 |
| Logistic Regression | 0.745 | 0.227 | 0.67 | 0.16 |
| Random Forest | 0.736 | 0.214 | 0.61 | 0.17 |

- The strongest predictors are the external credit scores (`EXT_SOURCE_2`, `EXT_SOURCE_3`), education, gender, employment length and age.
- At a 0.60 threshold, XGBoost reaches 80% accuracy and catches 51% of defaulters.

## Next steps

- Retrain the models on the extended dataset (application data plus bureau, previous application, POS, credit card and installment features) and compare with this baseline.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook home_loan_default_prediction.ipynb
```
