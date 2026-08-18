"""
Titanic Survival Prediction
----------------------------
Beginner ML classification project: predict whether a passenger survived
using Logistic Regression and Random Forest.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------- 1. Load data ----------
df = pd.read_csv('Titanic-Dataset.csv')
print("Shape:", df.shape)
print(df.isnull().sum())

# ---------- 2. Clean data ----------
# Fill missing Age with median age grouped by Pclass + Sex (smarter than a flat median)
df['Age'] = df['Age'].fillna(df.groupby(['Pclass', 'Sex'])['Age'].transform('median'))
# Fill missing Embarked with the most common port
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
# Cabin is ~77% missing -> drop it
df.drop('Cabin', axis=1, inplace=True)

# ---------- 3. Feature engineering ----------
# Extract title from name (Mr, Mrs, Miss, Master, etc.) - a strong survival signal
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df['Title'] = df['Title'].replace(
    ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major',
     'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare'
)
df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
df['Title'] = df['Title'].replace('Mme', 'Mrs')

# Combine SibSp + Parch into family size, and flag solo travelers
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# One-hot encode categorical columns
df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title'], drop_first=True)

# ---------- 4. Select features & split ----------
feature_cols = ['Pclass', 'Age', 'Fare', 'FamilySize', 'IsAlone'] + \
    [c for c in df.columns if c.startswith(('Sex_', 'Embarked_', 'Title_'))]

X = df[feature_cols]
y = df['Survived']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 5. Train models ----------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_val)
print("\nLogistic Regression accuracy:", round(accuracy_score(y_val, lr_preds), 4))

rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_val)
print("Random Forest accuracy:", round(accuracy_score(y_val, rf_preds), 4))

# ---------- 6. Evaluate ----------
print("\n--- Random Forest classification report ---")
print(classification_report(y_val, rf_preds))

print("--- Confusion Matrix (Random Forest) ---")
print(confusion_matrix(y_val, rf_preds))

print("\n--- Feature importance ---")
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print(importances)