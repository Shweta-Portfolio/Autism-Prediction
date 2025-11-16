ASD Screening 

## Overview
This project explores and models an Autism Spectrum Disorder (ASD) screening dataset to predict the target label `Class/ASD`. The workflow includes exploratory data analysis (EDA), data cleaning, feature engineering, encoding/scaling, handling class imbalance, model training, and evaluation.

## Dataset
- File: `train.csv` (800 rows x 22 columns)
- Target: `Class/ASD` (binary: 0/1)
- Key feature groups:
  - Screening scores: `A1_Score` … `A10_Score` (binary 0/1)
  - Demographics/metadata: `age`, `gender`, `ethnicity`, `relation`, `contry_of_res`, `age_desc`
  - Additional binaries: `jaundice`, `austim`, `used_app_before`
  - Derived features (engineered): `sum_score` (sum of A1–A10), `ind` (composite indicator), `ageGroup`

No missing values were present; some categorical noise tokens (`?`, `others`) were harmonized.

## Results (ROC AUC)
- LogisticRegression
  - Train: 0.8665
  - Validation: 0.7823
- XGBClassifier
  - Train: 1.0000
  - Validation: 0.7370
- SVC (RBF)
  - Train: 0.9415
  - Validation: 0.8181

Observations:
- XGBoost overfits on training (AUC=1.0) with lower validation AUC.
- SVC achieves the strongest validation AUC (~0.818), with moderate train AUC.
- Logistic Regression is competitive and more stable than XGBoost here.

## Why melt (long-form) for plotting?
To compare distributions of many binary score features (`A1_Score`–`A10_Score`) across `Class/ASD`, the dataset is reshaped with `pd.melt`, producing a tidy format:
- Identifier columns stay (`ID`, `Class/ASD`)
- The selected score columns collapse into two columns: `col` (feature name) and `value` (0/1)
This enables a compact loop to draw consistent `countplot`s with `hue='Class/ASD'` per feature.


## Repository structure
```
.
├── new.ipynb        # Full EDA → FE → modeling pipeline
├── train.csv        # Source dataset
└── README.md        # You are here
```

## Next steps / ideas
- Hyperparameter tuning (GridSearchCV/Optuna) for SVC and XGBoost
- Cross-validation with stratification to better estimate generalization
- Feature importance/SHAP analysis for interpretability
- Calibrated probabilities and threshold tuning for business use-cases
- Alternative imbalance strategies (SMOTE, class weights)


