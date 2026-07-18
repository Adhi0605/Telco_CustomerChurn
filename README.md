# Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-EB0028?style=flat&logo=xgboost&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Processing-150458?style=flat&logo=pandas&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?style=flat&logo=powerbi&logoColor=black)

Predicts which telco customers are likely to churn, so retention teams can identify at-risk customers and intervene before they leave.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset, via Kaggle) — 7,043 customers and 21 features covering demographics (gender, senior citizen status, partner/dependents), account information (tenure, contract type, payment method, monthly/total charges), and subscribed services (phone, internet, streaming, tech support, etc.), with a binary `Churn` label.

## Approach

**EDA** — Checked data types and structure, confirmed no explicit nulls, and found that 11 new customers (0 tenure) had blank `TotalCharges` values rather than nulls; these were filled with `0.0` and cast to float. Examined the distribution and spread of `tenure`, `MonthlyCharges`, and `TotalCharges` via histograms and box plots, and checked their correlation. Confirmed a clear class imbalance in the target: **5,174 non-churners vs. 1,869 churners (~73% / 27%)**.

**Feature engineering** — Dropped `customerID` (identifier, no predictive value). Label-encoded all categorical columns (including `SeniorCitizen`), saving the fitted encoders (`encoder.pkl`) so the same transformation can be applied to new/incoming data at inference time. Split into train/test (80/20), then applied **SMOTE** to the training set to correct the class imbalance before model training.

**Models tried** — Compared three classifiers with 5-fold cross-validation on the SMOTE-balanced training data:

| Model | CV Accuracy |
|---|---|
| Decision Tree | 0.78 |
| Random Forest | 0.84 |
| XGBoost | 0.83 |

Random Forest was then tuned two ways via `GridSearchCV` (optimizing for **recall**, since missing an actual churner is costlier than a false alarm):
1. On SMOTE-balanced data
2. On the original imbalanced data using `class_weight='balanced'` (cost-sensitive learning, no synthetic sampling)

The cost-sensitive approach generalized better to the untouched test set. A precision-recall trade-off analysis was then run on its predicted probabilities to pick an operating threshold that balances catching churners against raising too many false alarms.

**Best model** — Random Forest (`class_weight='balanced'`, `max_depth=5`, `min_samples_leaf=10`, `min_samples_split=10`, `n_estimators=300`) with a custom decision threshold of **0.65**, evaluated on the held-out test set:

| Metric | Class 0 (No Churn) | Class 1 (Churn) |
|---|---|---|
| Precision | 0.87 | 0.65 |
| Recall | 0.88 | 0.63 |
| F1-score | 0.87 | 0.64 |

Overall accuracy: **0.81**. Accuracy alone is a weak metric here given the class imbalance — recall and F1 on the churn class are the numbers that matter for a retention use case, since they reflect how many at-risk customers the model actually catches vs. how many false alarms it raises.

## Key insight

The dataset is meaningfully imbalanced (only ~27% of customers churn), which meant a default classifier trained on raw accuracy would learn to under-predict churn. Optimizing for recall via `GridSearchCV`, using cost-sensitive class weighting instead of synthetic oversampling, and manually tuning the classification threshold (0.65) produced a much better trade-off between catching real churners and avoiding excessive false positives than any default model configuration.

## Repo structure

```
telco-churn-prediction/
├── README.md
├── notebooks/
│   └── CustChurn.ipynb
├── models/
│   ├── customer_churn_model_tuned.pkl   # trained model + feature names + optimal threshold
│   └── encoder.pkl                      # fitted LabelEncoders for categorical columns
├── data/                                 # WA_Fn-UseC_-Telco-Customer-Churn.csv (download from Kaggle link above)
├── dashboard/
│   └── churn_dashboard.pbix
├── images/
│   └── dashboard_screenshot.png
└── requirements.txt
```

## How to run

```bash
# clone the repo
git clone https://github.com/<your-username>/telco-churn-prediction.git
cd telco-churn-prediction

# install dependencies
pip install -r requirements.txt

# download the dataset from Kaggle and place it in data/
# then run the notebook
jupyter notebook notebooks/CustChurn.ipynb
```

To use the trained model directly instead of retraining:

```python
import pickle
import pandas as pd

with open("models/customer_churn_model_tuned.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
feature_names = model_data["features_names"]
threshold = model_data["optimal_threshold"]  # 0.65

with open("models/encoder.pkl", "rb") as f:
    encoders = pickle.load(f)

# preprocess a new customer record the same way as training data,
# then: churn_probability = model.predict_proba(X_new)[0, 1]
# and:  will_churn = churn_probability >= threshold
```

`requirements.txt` should pin at minimum: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`.

## Power BI Dashboard

A companion Power BI dashboard (`dashboard/churn_dashboard.pbix`) visualizes churn rate by contract type, tenure, and payment method, and surfaces the model's predicted risk scores for a filterable, prioritized view of at-risk customers.

![Dashboard Screenshot](images/dashboard_screenshot.png)
