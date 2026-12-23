# Loan Default Prediction Using Predictive Analytics

## 1. Project Overview

Lenders lose money when borrowers default, but rejecting good borrowers also costs business. This project builds and compares machine-learning models that predict the probability that a loan will default, and turns the best model into practical lending recommendations.

The full analysis is in one notebook: `Loan_Default_Prediction_Using_Predictive_Analytics.ipynb`.

## 2. Dataset

- **Source:** [Kaggle: Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- **Size:** 32,581 loan records, 11 features plus the target `loan_status` (1 = default, 0 = repaid)
- **After cleaning:** 32,409 records (165 duplicates and 7 impossible values removed)
- **Class balance:** about 22% defaults and 78% repaid loans

| Feature | Description |
|---|---|
| person_age | Age of the borrower |
| person_income | Annual income |
| person_home_ownership | RENT / OWN / MORTGAGE / OTHER |
| person_emp_length | Employment length (years) |
| loan_intent | Purpose of the loan |
| loan_grade | Lender's risk grade (A = safest to G = riskiest) |
| loan_amnt | Loan amount |
| loan_int_rate | Interest rate |
| loan_percent_income | Loan amount as a share of annual income |
| cb_person_default_on_file | Previous default (Y/N) |
| cb_person_cred_hist_length | Credit history length (years) |

## 3. Method

1. **Data collection:** Kaggle credit risk dataset.
2. **Preprocessing:** removed duplicates and impossible values; stratified 80/20 train/test split; median imputation and IQR outlier capping learned from the training set only; ordinal, binary and one-hot encoding; standard scaling (fitted on training data only to avoid data leakage).
3. **EDA:** target balance, distributions, boxplots by outcome, default rates by category, correlation matrix.
4. **Feature selection:** Pearson correlation and Random Forest importance combined; 17 of 19 encoded features kept, with a ranking table showing every decision.
5. **Model building:** Logistic Regression, Decision Tree, Random Forest and Gradient Boosting (HistGradientBoosting).
6. **Optimization:** GridSearchCV with 5-fold cross-validation, scored on **ROC-AUC** because the classes are imbalanced; the test set was never used for tuning.
7. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, ROC curves, threshold analysis, ensemble check.
8. **Business insights:** permutation importance, risk bands, cost-based threshold, limitations and improvements.

## 4. Results (held-out test set, 6,482 loans)

| Model (tuned) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 84.91% | 72.59% | 49.86% | 59.11% | 86.41% |
| Decision Tree | 93.46% | 95.51% | 73.55% | 83.11% | 92.13% |
| Random Forest | 93.61% | 97.63% | 72.57% | 83.25% | 93.81% |
| **Gradient Boosting (best)** | **93.92%** | **97.76%** | **73.91%** | **84.18%** | **95.20%** |
| Ensemble (RF + GB) | 93.91% | 98.48% | 73.27% | 84.03% | 94.87% |

- Tuning changed the strong models only slightly; the main gain was the Decision Tree (accuracy 90.02% to 93.46%) because tuning reduced its overfitting.
- The ensemble did not beat Gradient Boosting alone, so the single model was kept.
- The scores appear close to the limit of what this data can predict. Raising them much further would require leaking the outcome into the features or tuning on the test set. See Section 8.4 of the notebook.

## 5. Key Findings

- **Strongest predictors:** loan-to-income ratio, income and loan grade, followed by home ownership and loan purpose.
- **Affordability threshold:** default rates are 11.7% to 22.0% when the loan is under 30% of annual income, but 68.8% to 74.3% above that.
- **Loan grade:** default rates rise from 10.0% (grade A) to 98.1% (grade G), with the biggest jump between C and D.
- **Renters** default far more often (31.7%) than homeowners (7.4%).
- **Risk bands work:** the Low band (62% of applicants) defaulted 3.0% of the time; the Very High band defaulted 98.9% of the time.

## 6. Business Recommendations

1. Fast-track Low-risk applicants, review Medium and High, and decline or escalate Very High.
2. Offer smaller or higher-priced loans to Medium and High risk applicants and cap loans at about 30% of income.
3. Use a decision threshold of **0.3** instead of 0.5. Assuming a missed default costs five times a false alarm, total cost on the test set falls from 1,874 to 1,620 (about 14%): 71 more defaulters caught, 101 more good customers sent to manual review. Precision stays near 90%.
4. Monitor Medium and High risk borrowers early and keep a human in the loop for borderline cases.

## 7. Limitations

- About 26% of defaulters are still missed at the default threshold.
- `loan_grade` and `loan_int_rate` come from the lender's own assessment and may not exist for new applicants.
- The model finds patterns, not causes, and was tested with a random (not time-based) split on one public dataset.
- Missing interest rates were filled with a single overall median; filling by loan grade would be more precise.
- A real deployment would need a fairness and regulatory review.

## 8. How to Run

1. Install Python 3.9 or newer.
2. Install the libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
   (matplotlib 3.7 or newer is needed for the chart labels.)
3. Keep `credit_risk_dataset.csv` in the same folder as the notebook.
4. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook
   ```
5. Run **Kernel, Restart & Run All**. A fixed random seed (`RANDOM_STATE = 42`) makes results reproducible; the hyperparameter search takes a few minutes.

## 9. Repository Contents

```
├── Loan_Default_Prediction_Using_Predictive_Analytics.ipynb   # full analysis
├── credit_risk_dataset.csv                                    # dataset (from Kaggle)
├── Loan_Default_Prediction_Using_Predictive_Analytics.html    # exported report
└── README.md
```

## 10. Data Credit

Dataset: *Credit Risk Dataset* on Kaggle (https://www.kaggle.com/datasets/laotse/credit-risk-dataset). Please see the Kaggle page for its license terms.
