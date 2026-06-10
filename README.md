# Titanic Survival Prediction using Machine Learning

## Overview

This project builds a complete machine learning workflow for the Kaggle Titanic survival prediction problem.

The goal is to predict whether a passenger survived based on features such as passenger class, sex, age, fare, family size, cabin information, ticket information, and engineered features.

The notebook includes exploratory data analysis, feature engineering, preprocessing pipelines, model comparison, hyperparameter tuning, final model selection, and Kaggle submission generation.

## Dataset

The project uses the Titanic dataset from Kaggle:

- `train.csv`: passenger data with the target column `Survived`
- `test.csv`: passenger data used for final predictions
- `gender_submission.csv`: sample submission format

Target variable:

- `0`: Did not survive
- `1`: Survived

## Exploratory Data Analysis

The notebook analyzes important survival patterns, including:

- Overall survival rate
- Survival rate by sex
- Survival rate by passenger class
- Survival rate by embarkation port
- Age distribution
- Fare distribution

Main observations:

- Overall survival rate in the training data was approximately **38.38%**.
- Female passengers had a much higher survival rate than male passengers.
- First-class passengers had a higher survival rate than second- and third-class passengers.
- Passenger class, sex, age, fare, and family-related features were important predictors.

## Feature Engineering

Several features were created to improve model performance:

- `Title`: extracted from passenger names, such as Mr, Mrs, Miss, Master, and Rare
- `FamilySize`: total number of family members onboard
- `IsAlone`: whether the passenger travelled alone
- `Deck`: extracted from cabin information
- `TicketPrefix`: extracted from ticket values
- `FarePerPerson`: fare divided by family size
- `AgeBin`: grouped age categories
- `FareBin`: grouped fare categories

## Preprocessing

The project uses a Scikit-learn `ColumnTransformer` with separate preprocessing for numeric and categorical features.

Numeric features:

- Missing values filled using median imputation
- Standard scaling applied

Categorical features:

- Missing values filled using most frequent value
- One-hot encoding applied with unknown-category handling

## Models Compared

The following models were compared using 5-fold stratified cross-validation:

| Model | Mean CV Accuracy | Standard Deviation |
|---|---:|---:|
| Gradient Boosting | 0.8417 | 0.0067 |
| SVM | 0.8316 | 0.0120 |
| Logistic Regression | 0.8215 | 0.0155 |
| KNN | 0.8204 | 0.0270 |
| Random Forest | 0.8181 | 0.0297 |
| Extra Trees | 0.8080 | 0.0185 |
| Decision Tree | 0.7834 | 0.0139 |

## Hyperparameter Tuning

Two strong models were tuned using GridSearchCV:

### Random Forest

Best cross-validation accuracy:

```text
0.8440
```

Best parameters:

```text
max_depth: 7
max_features: sqrt
min_samples_leaf: 2
min_samples_split: 6
n_estimators: 200
```

### Gradient Boosting

Best cross-validation accuracy:

```text
0.8440
```

Best parameters:

```text
learning_rate: 0.1
max_depth: 3
min_samples_leaf: 2
min_samples_split: 2
n_estimators: 300
```

## Final Model

The selected final model was:

```text
Random Forest
```

Final best cross-validation accuracy:

```text
0.8440
```

Training accuracy after fitting on the full training dataset:

```text
0.8676
```

## Final Model Evaluation on Training Data

Confusion matrix:

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 512 | 37 |
| Actual 1 | 81 | 261 |

Classification report summary:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0 | 0.86 | 0.93 | 0.90 |
| 1 | 0.88 | 0.76 | 0.82 |

Overall training accuracy:

```text
0.87
```

## Submission

The final submission file was generated as:

```text
submission.csv
```

Submission shape:

```text
(418, 2)
```

Prediction distribution:

| Prediction | Proportion |
|---|---:|
| 0 | 64.83% |
| 1 | 35.17% |

## Visualizations

The notebook includes several visualizations:

- Survival count
- Survival rate by sex
- Survival rate by passenger class
- Age distribution
- Fare distribution
- Model comparison
- Feature importance

Extracted visualization images are available in the `images/` folder.

## Key Skills Demonstrated

- Python
- Pandas and NumPy
- Data cleaning
- Exploratory data analysis
- Feature engineering
- Scikit-learn pipelines
- ColumnTransformer preprocessing
- Cross-validation
- Hyperparameter tuning with GridSearchCV
- Model comparison
- Random Forest and Gradient Boosting
- Kaggle submission generation

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook titanic_ml_prediction.ipynb
```

Or run it on Kaggle using the Titanic competition dataset.

## Project Files

```text
titanic-ml-prediction/
│
├── README.md
├── titanic_ml_prediction.ipynb
├── requirements.txt
├── .gitignore
└── images/
    └── extracted notebook visualizations
```

## Future Improvements

- Add a separate validation split in addition to cross-validation.
- Add SHAP explanations for model interpretability.
- Try XGBoost, LightGBM, or CatBoost.
- Reduce GridSearchCV runtime using RandomizedSearchCV.
- Add a cleaner final inference section for Kaggle submission.

## Author

Mohamed Ben Hassen
