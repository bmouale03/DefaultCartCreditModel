# train_model.py

import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/Credit_Card_default.csv"

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

TARGET = "default.payment.next.month"

DROP_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

# --------------------------------------------------
# CHARGEMENT DES DONNÉES
# --------------------------------------------------

print("=" * 60)
print("Chargement des données")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("Shape :", df.shape)

# --------------------------------------------------
# PREPARATION
# --------------------------------------------------

data = df.copy()

for col in DROP_COLUMNS:
    if col in data.columns:
        data.drop(col, axis=1, inplace=True)

X = data.drop(TARGET, axis=1)
y = data[TARGET]

feature_names = list(X.columns)

# --------------------------------------------------
# SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train :", X_train.shape)
print("Test :", X_test.shape)

# --------------------------------------------------
# MODELES
# --------------------------------------------------

models = {

    "Logistic Regression":

        LogisticRegression(
            max_iter=500
        ),

    "Random Forest":

        RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":

        GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42
        ),

    "XGBoost":

        XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )
}

# --------------------------------------------------
# ENTRAINEMENT
# --------------------------------------------------

results = []

best_model = None
best_score = 0

print("\n")
print("=" * 60)
print("Comparaison des modèles")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining : {name}")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, pred)

    precision = precision_score(y_test, pred)

    recall = recall_score(y_test, pred)

    f1 = f1_score(y_test, pred)

    auc = roc_auc_score(y_test, prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": auc
    })

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")

    if auc > best_score:

        best_score = auc
        best_model = model

# --------------------------------------------------
# RESULTATS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

print("\n")
print("=" * 60)
print("Classement des modèles")
print("=" * 60)

print(results_df)

# --------------------------------------------------
# SAUVEGARDE
# --------------------------------------------------

print("\n")
print("=" * 60)
print("Sauvegarde")
print("=" * 60)

joblib.dump(
    best_model,
    f"{MODEL_DIR}/credit_risk_model.pkl"
)

joblib.dump(
    feature_names,
    f"{MODEL_DIR}/feature_names.pkl"
)

results_df.to_csv(
    f"{MODEL_DIR}/model_comparison.csv",
    index=False
)

print("Meilleur modèle sauvegardé")

print(
    "ROC AUC =",
    round(best_score, 4)
)

print(
    "Fichier : models/credit_risk_model.pkl"
)

print(
    "Features : models/feature_names.pkl"
)

print(
    "Comparaison : models/model_comparison.csv"
)

print("\nTerminé")