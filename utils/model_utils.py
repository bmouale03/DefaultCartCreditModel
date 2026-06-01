# utils/model_utils.py

import joblib
import pandas as pd
import numpy as np

from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_DIR = Path("models")

MODEL_PATH = MODEL_DIR / "credit_risk_model.pkl"
FEATURE_PATH = MODEL_DIR / "feature_names.pkl"

# =====================================================
# CHARGEMENT
# =====================================================

def load_model():
    """
    Charge le modèle entraîné.
    """

    return joblib.load(MODEL_PATH)


def load_features():
    """
    Charge la liste des variables utilisées.
    """

    return joblib.load(FEATURE_PATH)


# =====================================================
# PREPARATION DES DONNEES
# =====================================================

def prepare_dataframe(df):
    """
    Prépare un dataframe pour la prédiction.
    """

    features = load_features()

    df = df.copy()

    for col in features:

        if col not in df.columns:

            df[col] = 0

    df = df[features]

    return df


# =====================================================
# SCORE BANCAIRE
# =====================================================

def probability_to_score(probability):
    """
    Convertit une probabilité de défaut
    en score bancaire.
    """

    score = int((1 - probability) * 1000)

    score = max(0, score)
    score = min(1000, score)

    return score


def score_category(score):

    if score >= 850:
        return "Excellent"

    elif score >= 700:
        return "Bon"

    elif score >= 550:
        return "Moyen"

    else:
        return "Risqué"


# =====================================================
# RISQUE
# =====================================================

def risk_level(probability):

    if probability < 0.30:
        return "Faible"

    elif probability < 0.60:
        return "Modéré"

    else:
        return "Élevé"


def risk_color(level):

    mapping = {

        "Faible": "green",
        "Modéré": "orange",
        "Élevé": "red"
    }

    return mapping.get(level, "gray")


# =====================================================
# INTERPRETATION METIER
# =====================================================

def business_interpretation(probability):

    level = risk_level(probability)

    if level == "Faible":

        return """
        Le client présente un faible risque de défaut.
        Les indicateurs de remboursement sont compatibles
        avec une acceptation du crédit.
        """

    elif level == "Modéré":

        return """
        Le client présente un risque modéré.
        Une vérification complémentaire est recommandée
        avant toute décision.
        """

    else:

        return """
        Le client présente un risque élevé de défaut.
        Une revue manuelle approfondie est fortement
        recommandée avant approbation.
        """


# =====================================================
# PREDICTION INDIVIDUELLE
# =====================================================

def predict_client(client_df):

    model = load_model()

    client_df = prepare_dataframe(client_df)

    probability = float(
        model.predict_proba(client_df)[0][1]
    )

    prediction = int(
        probability >= 0.5
    )

    score = probability_to_score(
        probability
    )

    result = {

        "prediction": prediction,

        "probability": probability,

        "score": score,

        "score_category":
            score_category(score),

        "risk_level":
            risk_level(probability),

        "interpretation":
            business_interpretation(
                probability
            )
    }

    return result


# =====================================================
# PREDICTION BATCH
# =====================================================

def predict_batch(df):

    model = load_model()

    X = prepare_dataframe(df)

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    scores = [
        probability_to_score(p)
        for p in probabilities
    ]

    categories = [
        score_category(s)
        for s in scores
    ]

    risks = [
        risk_level(p)
        for p in probabilities
    ]

    results = df.copy()

    results["Probability_Default"] = (
        probabilities
    )

    results["Prediction"] = (
        predictions
    )

    results["Credit_Score"] = (
        scores
    )

    results["Score_Category"] = (
        categories
    )

    results["Risk_Level"] = (
        risks
    )

    return results


# =====================================================
# IMPORTANCE DES VARIABLES
# =====================================================

def feature_importance():

    model = load_model()

    features = load_features()

    if not hasattr(
        model,
        "feature_importances_"
    ):
        return pd.DataFrame()

    importance = pd.DataFrame({

        "Feature":
            features,

        "Importance":
            model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    return importance


# =====================================================
# KPI PORTEFEUILLE
# =====================================================

def portfolio_statistics(df):

    stats = {

        "clients":
            len(df),

        "credit_moyen":
            float(
                df["LIMIT_BAL"].mean()
            )
            if "LIMIT_BAL" in df.columns
            else 0,

        "age_moyen":
            float(
                df["AGE"].mean()
            )
            if "AGE" in df.columns
            else 0,

        "encours_total":
            float(
                df["LIMIT_BAL"].sum()
            )
            if "LIMIT_BAL" in df.columns
            else 0
    }

    return stats


# =====================================================
# SHAP
# =====================================================

def build_shap_explainer():

    import shap

    model = load_model()

    explainer = shap.TreeExplainer(
        model
    )

    return explainer


def compute_shap_values(X):

    explainer = build_shap_explainer()

    values = explainer.shap_values(X)

    return explainer, values