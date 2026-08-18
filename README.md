# Titanic Survival Prediction

A beginner machine learning classification project that predicts whether a passenger survived the Titanic disaster, based on features like age, sex, ticket class, and fare.

## Overview

This project uses the classic [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic) to build and evaluate two classification models — Logistic Regression and Random Forest — that predict passenger survival.

## Dataset

The dataset (`Titanic-Dataset.csv`) contains 891 passenger records with the following key columns:

| Column | Description |
|--------|-------------|
| PassengerId | Unique ID for each passenger |
| Survived | Target variable (0 = No, 1 = Yes) |
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Name | Passenger name |
| Sex | Gender |
| Age | Age in years |
| SibSp | # of siblings/spouses aboard |
| Parch | # of parents/children aboard |
| Ticket | Ticket number |
| Fare | Passenger fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation (C, Q, S) |

## Tech Stack

- Python 3
- pandas, numpy
- scikit-learn
- matplotlib / seaborn (for EDA)

## How to Run

1. Clone this repository or download the files.
2. Make sure `Titanic-Dataset.csv` is in the same folder as the script.
3. Install dependencies:
```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
```
4. Run the script:
```bash
   python titanic_survival_prediction.py
```

## 🔍 Approach

1. **Data Cleaning**
   - Filled missing `Age` values using median age grouped by `Pclass` and `Sex`
   - Filled missing `Embarked` values with the mode
   - Dropped `Cabin` (77% missing)

2. **Feature Engineering**
   - Extracted `Title` (Mr, Mrs, Miss, Master, Rare) from passenger names
   - Created `FamilySize` from `SibSp` + `Parch`
   - Created `IsAlone` flag for solo travelers
   - One-hot encoded categorical features (`Sex`, `Embarked`, `Title`)

3. **Modeling**
   - Trained a Logistic Regression baseline
   - Trained a Random Forest Classifier
   - Evaluated using accuracy, confusion matrix, and classification report

## Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~81.6% |
| Random Forest | ~82.1% |

**Top predictive features:** Sex, Title (Mr), Fare, Pclass, Age

## Future Improvements

- Add age binning (child/teen/adult/senior)
- Use cross-validation for more robust accuracy estimates
- Try Gradient Boosting / XGBoost
- Submit predictions to Kaggle leaderboard using `test.csv`

## License

This project is for educational purposes.