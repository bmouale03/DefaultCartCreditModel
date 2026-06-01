# pages/04_Explainability_SHAP.py

import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from utils.model_utils import (
    load_model,
    build_shap_explainer,
    compute_shap_values
)

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Explainable AI - SHAP",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Explainable AI (SHAP)")

st.markdown("""
Cette page explique les décisions du modèle
de Machine Learning grâce à SHAP
(SHapley Additive exPlanations).

L'objectif est de comprendre :

- Pourquoi un client est considéré risqué
- Quelles variables influencent la décision
- Comment interpréter les prédictions
""")

# =====================================================
# DATASET
# =====================================================

DATA_PATH = Path(
    "data/Credit_Card_default.csv"
)

if not DATA_PATH.exists():

    st.error(
        "Dataset introuvable."
    )

    st.stop()

df = pd.read_csv(DATA_PATH)

TARGET = "default.payment.next.month"

DROP_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

for col in DROP_COLUMNS:

    if col in df.columns:

        df.drop(
            col,
            axis=1,
            inplace=True
        )

X = df.drop(
    TARGET,
    axis=1
)

y = df[TARGET]

# =====================================================
# SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# =====================================================
# MODELE
# =====================================================

try:

    model = load_model()

except Exception:

    st.error(
        """
        Modèle introuvable.

        Lancez :
        python train_model.py
        """
    )

    st.stop()

# =====================================================
# SHAP EXPLAINER
# =====================================================

with st.spinner(
    "Calcul des explications SHAP..."
):

    explainer = build_shap_explainer()

    shap_values = explainer.shap_values(
        X_test
    )

# =====================================================
# INTRODUCTION
# =====================================================

st.success(
    """
    SHAP mesure l'influence de chaque variable
    sur la prédiction du modèle.

    Valeur positive :
    augmente le risque de défaut.

    Valeur négative :
    réduit le risque de défaut.
    """
)

# =====================================================
# IMPORTANCE GLOBALE
# =====================================================

st.divider()

st.subheader(
    "Importance Globale des Variables"
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

st.pyplot(fig)

# =====================================================
# BAR PLOT
# =====================================================

st.divider()

st.subheader(
    "Classement des Variables"
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar",
    show=False
)

st.pyplot(fig)

# =====================================================
# IMPORTANCE NUMERIQUE
# =====================================================

st.divider()

st.subheader(
    "Importance Numérique"
)

importance = np.abs(
    shap_values
).mean(axis=0)

importance_df = pd.DataFrame({

    "Variable":
        X_test.columns,

    "Importance":
        importance

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.dataframe(
    importance_df,
    use_container_width=True
)

# =====================================================
# TOP VARIABLES
# =====================================================

st.divider()

st.subheader(
    "Top 10 Variables Influentes"
)

top10 = importance_df.head(10)

st.bar_chart(
    top10.set_index(
        "Variable"
    )
)

# =====================================================
# ANALYSE INDIVIDUELLE
# =====================================================

st.divider()

st.subheader(
    "Analyse Individuelle d'un Client"
)

client_index = st.slider(
    "Choisir un client",
    0,
    len(X_test) - 1,
    0
)

client = X_test.iloc[
    [client_index]
]

probability = model.predict_proba(
    client
)[0][1]

prediction = model.predict(
    client
)[0]

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Probabilité de Défaut",
        f"{probability:.2%}"
    )

with col2:

    st.metric(
        "Classe Prédite",
        prediction
    )

# =====================================================
# WATERFALL PLOT
# =====================================================

st.divider()

st.subheader(
    "Waterfall Plot"
)

try:

    explanation = shap.Explanation(

        values=shap_values[
            client_index
        ],

        base_values=
            explainer.expected_value,

        data=client.iloc[0],

        feature_names=
            X_test.columns
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    shap.plots.waterfall(
        explanation,
        show=False
    )

    st.pyplot(fig)

except Exception:

    st.info(
        """
        Waterfall Plot non disponible
        avec ce modèle.
        """
    )

# =====================================================
# TOP FACTEURS DU CLIENT
# =====================================================

st.divider()

st.subheader(
    "Variables les Plus Influentes pour ce Client"
)

client_shap = pd.DataFrame({

    "Variable":
        X_test.columns,

    "Impact":
        shap_values[
            client_index
        ]
})

client_shap["AbsImpact"] = (
    client_shap["Impact"]
    .abs()
)

client_shap = client_shap.sort_values(
    by="AbsImpact",
    ascending=False
)

st.dataframe(
    client_shap.head(15),
    use_container_width=True
)

# =====================================================
# INTERPRETATION METIER
# =====================================================

st.divider()

st.subheader(
    "Interprétation Métier"
)

top_factors = (
    client_shap
    .head(5)
    ["Variable"]
    .tolist()
)

if probability < 0.30:

    st.success(
        f"""
        Client à faible risque.

        Les facteurs principaux :

        {', '.join(top_factors)}

        indiquent un profil
        compatible avec l'octroi
        du crédit.
        """
    )

elif probability < 0.60:

    st.warning(
        f"""
        Client à risque modéré.

        Les variables :

        {', '.join(top_factors)}

        nécessitent une revue
        complémentaire.
        """
    )

else:

    st.error(
        f"""
        Client à risque élevé.

        Les variables :

        {', '.join(top_factors)}

        contribuent fortement
        à la probabilité de défaut.

        Une analyse manuelle
        est recommandée.
        """
    )

# =====================================================
# DONNEES CLIENT
# =====================================================

st.divider()

st.subheader(
    "Profil du Client"
)

st.dataframe(
    client.T,
    use_container_width=True
)

# =====================================================
# EXPORT
# =====================================================

st.divider()

csv = importance_df.to_csv(
    index=False
).encode()

st.download_button(
    "📥 Télécharger les Importances SHAP",
    csv,
    "shap_importance.csv",
    "text/csv"
)

# =====================================================
# CONCLUSION
# =====================================================

st.divider()

st.subheader(
    "Résumé"
)

st.info(
    """
    SHAP apporte la transparence
    nécessaire aux modèles IA
    utilisés dans le secteur bancaire.

    Les décisions deviennent :

    ✔ Explicables

    ✔ Auditables

    ✔ Conformes aux exigences
      réglementaires

    ✔ Compréhensibles par les analystes
      risque et les décideurs
    """
)

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | SHAP Explainability"
)