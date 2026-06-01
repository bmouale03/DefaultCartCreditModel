# app.py

import streamlit as st
import pandas as pd
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Credit Risk Intelligence Platform",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PATHS
# =====================================================

DATA_PATH = Path(
    "data/Credit_Card_default.csv"
)

MODEL_PATH = Path(
    "models/credit_risk_model.pkl"
)

# =====================================================
# STYLE
# =====================================================

st.markdown(
    """
    <style>

    .main-title{
        font-size:40px;
        font-weight:bold;
        color:#0A3D62;
    }

    .sub-title{
        font-size:20px;
        color:#3C6382;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/2489/2489756.png",
        width=120
    )

    st.title("Credit Risk AI")

    st.markdown("---")

    st.success(
        """
        Application de scoring du risque
        de crédit basée sur le Machine Learning.
        """
    )

    st.markdown("---")

    st.info(
        """
        Utilisez le menu Pages de Streamlit
        pour accéder aux différents modules.
        """
    )

# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<p class="main-title">'
    '💳 Credit Risk Intelligence Platform'
    '</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">'
    'Prédiction du défaut de paiement des cartes de crédit'
    '</p>',
    unsafe_allow_html=True
)

st.markdown("---")

# =====================================================
# VERIFICATION MODELE
# =====================================================

col1, col2 = st.columns(2)

with col1:

    if MODEL_PATH.exists():

        st.success(
            "✅ Modèle chargé"
        )

    else:

        st.error(
            "❌ Modèle non trouvé"
        )

with col2:

    if DATA_PATH.exists():

        st.success(
            "✅ Dataset disponible"
        )

    else:

        st.error(
            "❌ Dataset non trouvé"
        )

# =====================================================
# CHARGEMENT DATASET
# =====================================================

if DATA_PATH.exists():

    df = pd.read_csv(DATA_PATH)

    n_clients = len(df)

    default_rate = (
        df["default.payment.next.month"]
        .mean()
        * 100
    )

    avg_credit = (
        df["LIMIT_BAL"]
        .mean()
    )

    exposure = (
        df["LIMIT_BAL"]
        .sum()
    )

    avg_age = (
        df["AGE"]
        .mean()
    )

else:

    n_clients = 0
    default_rate = 0
    avg_credit = 0
    exposure = 0
    avg_age = 0

# =====================================================
# KPI
# =====================================================

st.subheader(
    "📊 Indicateurs Clés"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Clients",
    f"{n_clients:,}"
)

col2.metric(
    "Taux Défaut",
    f"{default_rate:.2f}%"
)

col3.metric(
    "Crédit Moyen",
    f"{avg_credit:,.0f}"
)

col4.metric(
    "Exposition",
    f"{exposure:,.0f}"
)

# =====================================================
# DESCRIPTION
# =====================================================

st.markdown("---")

st.subheader(
    "🎯 Objectif du Projet"
)

st.write(
    """
    Cette plateforme permet d'évaluer le risque
    de défaut de paiement d'un client à partir
    de ses informations financières.

    Le système repose sur plusieurs modèles
    de Machine Learning et fournit :

    - Analyse Exploratoire (EDA)
    - Comparaison de modèles
    - Explainable AI (SHAP)
    - Scoring bancaire
    - Prédiction individuelle
    - Prédiction Batch
    - Génération de rapports PDF
    """
)

# =====================================================
# FONCTIONNALITES
# =====================================================

st.subheader(
    "🚀 Modules Disponibles"
)

features = pd.DataFrame({

    "Module":[

        "Dashboard",

        "Analyse Exploratoire",

        "Comparaison Modèles",

        "Explainability SHAP",

        "Prédiction Individuelle",

        "Prédiction Batch",

        "Rapport PDF"
    ],

    "Description":[

        "Vue globale du portefeuille",

        "Exploration du dataset",

        "Benchmark ML",

        "Interprétation des décisions",

        "Scoring d'un client",

        "Scoring d'un portefeuille",

        "Rapport téléchargeable"
    ]
})

st.dataframe(
    features,
    use_container_width=True
)

# =====================================================
# PROCESSUS
# =====================================================

st.markdown("---")

st.subheader(
    "⚙️ Pipeline de Machine Learning"
)

st.markdown(
    """
    1. Chargement des données

    2. Prétraitement

    3. Entraînement des modèles

    4. Évaluation

    5. Sélection du meilleur modèle

    6. Explainable AI (SHAP)

    7. Déploiement Streamlit

    8. Génération de rapports
    """
)

# =====================================================
# MODELES
# =====================================================

st.subheader(
    "🤖 Modèles Comparés"
)

models = pd.DataFrame({

    "Modèle":[

        "Logistic Regression",

        "Random Forest",

        "Gradient Boosting",

        "XGBoost"
    ],

    "Usage":[

        "Baseline",

        "Bagging",

        "Boosting",

        "Modèle Final"
    ]
})

st.dataframe(
    models,
    use_container_width=True
)

# =====================================================
# SOUTENANCE
# =====================================================

st.markdown("---")

st.subheader(
    "🎓 Valeur Académique"
)

st.success(
    """
    Cette application couvre :

    ✔ Data Analysis

    ✔ Machine Learning

    ✔ Explainable AI

    ✔ Risk Scoring

    ✔ Data Visualization

    ✔ Streamlit Deployment

    ✔ Reporting PDF

    ✔ Aide à la Décision
    """
)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | "
    "Machine Learning for Credit Default Prediction"
)