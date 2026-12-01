# Customer Churn Prediction

**Intern:** [Your Name]  |  **Institute:** TechnoSignia Software Training Institute  |  **Project 2, Days 36 to 50**

## 1. Project Title
Customer Churn Prediction: identifying at-risk telecom customers with machine learning.

## 2. Project Overview
An end-to-end data science project: problem definition, data understanding and cleaning, exploratory and statistical analysis, feature engineering, leakage-safe preprocessing, three classification models (Logistic Regression, Decision Tree, Random Forest), evaluation, hyperparameter tuning, interpretation, and business recommendations. A final model pipeline is saved in `models/final_model.joblib`.

## 3. Business Problem
A telecom company loses customers and wants to identify those likely to leave so it can take retention action. 18.0% of the 8,000 customers in the data churned.

## 4. Objectives
1. Understand historical churn and customer behaviour. 2. Examine factors associated with churn. 3. Build a machine learning classifier. 4. Evaluate and compare multiple models. 5. Identify important predictive features. 6. Suggest data-driven retention strategies.

## 5. Dataset Description
`data/raw/customer_churn.csv` (Customer_Churn_Prediction_8000_Records.csv): 8,000 customers, 27 columns, one row per customer. Columns cover demographics, services, contract and billing, usage and support, plus the target `Churn` (Yes/No). See `reports/Data_Dictionary.xlsx`. The classes are imbalanced (18.0% churn). `CustomerID` is an identifier and is never used as a feature.

## 6. Tools and Technologies
Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, Git and GitHub.

## 7. Project Structure
```
Customer_Churn_Prediction/
├── data/raw/customer_churn.csv              original data (unchanged)
├── data/processed/                          cleaned and feature-engineered data
├── notebooks/01 ... 13_*.ipynb              executed notebooks, in order
├── src/clean_data.py                        cleaning rules
├── src/preprocessing.py                     feature engineering, pipeline, split
├── src/modeling.py                          models, tuning, selection, evaluation
├── src/train_model.py                       end-to-end training script
├── src/predict_churn.py                     score new customers with the saved model
├── src/validate_model.py                    final-model validation checks
├── models/final_model.joblib                full pipeline (preprocessing + model)
├── models/model_metadata.json               threshold, tiers, parameters
├── reports/                                 Final_Report.pdf, Model_Comparison.csv, figures, logs
├── presentation/Customer_Churn_Presentation.pptx
├── README.md
└── requirements.txt
```

## 8. Data Cleaning Process
No rows were removed (0 duplicate rows, 0 repeated IDs, no missing target). Missing values in `SatisfactionScore` (202), `AvgMonthlyDataUsageGB` (101), `DaysSinceLastContact` (99) and `OnlineBackup` (62) are documented in `reports/Data_Cleaning_Log.csv`; 7 `OnlineBackup` gaps for customers without internet were set to "No internet service" and the rest are imputed (median / most frequent) inside the modelling pipeline using training data only. Outliers were reviewed and kept as valid. `TotalCharges` is dropped because it is almost exactly tenure x monthly charges.

## 9. Exploratory Data Analysis
- Month-to-month customers churn at 27.8% vs 7.4% (one year) and 3.7% (two year).
- Churn falls with tenure: 27.1% (0-12 months), 18.3% (13-36), 11.3% (37+).
- Satisfaction score 1 churns at 61.5%, score 5 at 4.0%; customers who complained churn at 49.4% vs 15.8%.
- Electronic-check payers (22.1%) and fiber optic customers (21.9%) churn more; gender shows no meaningful difference.
Statistical tests (chi-square, Welch's t-test) and effect sizes are in notebook 04 and the report appendix.

## 10. Feature Engineering
Six features, created without using the target and fitted on training data only: `Tenure_Group`, `Spending_Category`, `Num_Addon_Services`, `Engagement_Score`, `Contact_Gap_Flag`, `Calls_per_Tenure` (see `reports/Feature_Dictionary.xlsx`).

## 11. Machine Learning Workflow
Clean -> engineer features -> stratified 80/20 split (6,400 train, 1,600 test, random_state 42) -> pipeline (impute, scale for Logistic Regression, one-hot encode) -> train 3 models -> tune with stratified 5-fold CV on training data (F1) -> select final model by CV only -> choose threshold from out-of-fold training predictions -> evaluate once on the test set.

## 12. Model Comparison
Test set, threshold 0.5.

| Model (baseline) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.860 | 0.739 | 0.344 | 0.469 | 0.856 |
| Decision Tree | 0.783 | 0.386 | 0.347 | 0.366 | 0.613 |
| Random Forest | 0.844 | 0.582 | 0.479 | 0.526 | 0.822 |

| Model (tuned) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.770 | 0.422 | 0.753 | 0.541 | 0.855 |
| Decision Tree | 0.728 | 0.372 | 0.747 | 0.497 | 0.804 |
| Random Forest | 0.821 | 0.503 | 0.597 | 0.546 | 0.837 |

| Model | CV F1 before | CV F1 after | CV ROC-AUC after | Best parameters |
|---|---|---|---|---|
| Logistic Regression | 0.460 | 0.528 | 0.838 | `{"C": 100, "class_weight": "balanced"}` |
| Decision Tree | 0.358 | 0.499 | 0.793 | `{"class_weight": "balanced", "criterion": "entropy", "max_depth": 5, "min_samples_leaf": 10, "min_samples_split": 50}` |
| Random Forest | 0.503 | 0.536 | 0.824 | `{"n_estimators": 200, "min_samples_leaf": 10, "max_features": "sqrt", "max_depth": null, "class_weight": "balanced_subsample"}` |

The full table is in `reports/Model_Comparison.csv`.

## 13. Evaluation Metrics
Accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices. Accuracy alone is misleading: predicting "retained" for everyone scores 82.0% while finding no churners.

## 14. Final Model
**Tuned Logistic Regression** (C = 100, class_weight = balanced). Selected using cross-validation only: among models within 0.01 of the best CV F1, the one with the highest CV ROC-AUC. Decision threshold 0.6 (F1-optimal on out-of-fold training predictions). Test results at this threshold: accuracy 0.831, precision 0.523, recall 0.667, F1 0.586, ROC-AUC 0.855. Validation checks are in `reports/model_validation.txt`.

## 15. Important Features
Random Forest importance (top): ContractType_Month-to-month (0.14), SatisfactionScore (0.106), ContractType_Two year (0.064), TenureMonths (0.063), Calls_per_Tenure (0.057), ContractType_One year (0.047). In the final Logistic Regression, month-to-month contract (+1.29), complaint raised (+0.69) and support calls (+0.35) raise churn risk; two-year contract (-0.97), satisfaction (-0.7) and tenure (-0.52) lower it.

## 16. Results and Business Interpretation
Risk tiers on the test set: High-risk customers (367) churned at 52.3%, Medium (464) at 15.9%, Low (769) at 2.9%. The High tier holds 192 of 288 churners. Recommended actions: contact High-risk customers first; move month-to-month customers to longer terms; strengthen the first 12 months; act on low satisfaction and complaints; pilot offers with a control group.

## 17. Limitations
Findings are associations, not causation. About half of customers flagged at the threshold do not churn (precision 0.52). `SatisfactionScore` is a strong predictor; confirm it is recorded before customers decide to leave. The data is a single snapshot; offer cost and customer lifetime value were not available, so the threshold should be revisited with business costs.

## 18. How to Run the Project
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/clean_data.py                               # raw -> cleaned data + cleaning log
python src/train_model.py                              # trains, tunes, selects, saves the final model
python src/validate_model.py                           # final-model validation checks
python src/predict_churn.py --input data/processed/cleaned_customer_churn.csv --output reports/new_predictions.csv
jupyter notebook                                       # run notebooks/01 to 13 in order (run train_model.py before notebook 13)
```
Run all commands from the project root. Results are reproducible (random_state = 42). The saved model was created with scikit-learn 1.9.1; if loading it fails on a different version, re-run `python src/train_model.py` to rebuild it.

## 19. Future Scope
Gradient boosting and probability calibration, cost-based threshold selection, usage-trend features, a controlled retention pilot, and monitoring with periodic retraining.
# project2
