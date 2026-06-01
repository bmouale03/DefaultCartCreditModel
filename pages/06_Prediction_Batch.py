# pages/06_Prediction_Batch.py

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.model_utils import (
    predict_batch,
    portfolio_statistics
)

# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Scoring Batch",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Scoring Batch - Portefeuille Clients")

st.markdown("""
Téléchargez un fichier CSV contenant plusieurs clients
pour obtenir une évaluation globale du risque de crédit.
""")

# =====================================================
# UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Uploader un fichier CSV",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Veuillez importer un fichier CSV pour commencer."
    )

    st.stop()

df = pd.read_csv(uploaded_file)

st.subheader("Aperçu des données")

st.dataframe(
    df.head(),
    use_container_width=True
)

# =====================================================
# PREDICTION
# =====================================================

st.subheader("Analyse du portefeuille")

with st.spinner("Calcul des scores..."):

    results = predict_batch(df)

# =====================================================
# KPI PORTFOLIO
# =====================================================

stats = portfolio_statistics(df)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Clients",
    len(results)
)

col2.metric(
    "Crédit Moyen",
    f"{stats.get('credit_moyen', 0):,.0f}"
)

col3.metric(
    "Exposition Totale",
    f"{stats.get('encours_total', 0):,.0f}"
)

col4.metric(
    "Âge Moyen",
    f"{stats.get('age_moyen', 0):.1f}"
)

# =====================================================
# DISTRIBUTION DU RISQUE
# =====================================================

st.divider()

st.subheader("Répartition du Risque")

risk_counts = (
    results["Risk_Level"]
    .value_counts()
    .reset_index()
)

risk_counts.columns = ["Risk", "Count"]

fig = px.pie(
    risk_counts,
    names="Risk",
    values="Count",
    hole=0.4,
    title="Distribution du risque"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# SCORE DISTRIBUTION
# =====================================================

st.subheader("Distribution des Scores")

fig = px.histogram(
    results,
    x="Credit_Score",
    nbins=30,
    color="Risk_Level",
    title="Scores bancaires"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# TOP RISQUES
# =====================================================

st.subheader("Top Clients à Risque")

top_risk = results.sort_values(
    "Probability_Default",
    ascending=False
).head(20)

st.dataframe(
    top_risk,
    use_container_width=True
)

# =====================================================
# SEGMENTATION
# =====================================================

st.subheader("Segmentation du Portefeuille")

segmentation = results.groupby(
    "Score_Category"
).size().reset_index(name="Count")

fig = px.bar(
    segmentation,
    x="Score_Category",
    y="Count",
    color="Score_Category",
    title="Répartition des catégories de crédit"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# RISQUE VS SCORE
# =====================================================

st.subheader("Relation Score / Risque")

fig = px.scatter(
    results,
    x="Credit_Score",
    y="Probability_Default",
    color="Risk_Level",
    title="Score vs Probabilité de défaut",
    opacity=0.6
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# EXPORT
# =====================================================

st.divider()

st.subheader("Export des Résultats")

csv = results.to_csv(index=False).encode()

st.download_button(
    "📥 Télécharger les résultats complets",
    csv,
    "batch_scoring_results.csv",
    "text/csv"
)

# =====================================================
# INSIGHTS METIER
# =====================================================

st.divider()

st.subheader("Insights Portefeuille")

high_risk = len(
    results[
        results["Risk_Level"] == "Élevé"
    ]
)

moderate_risk = len(
    results[
        results["Risk_Level"] == "Modéré"
    ]
)

low_risk = len(
    results[
        results["Risk_Level"] == "Faible"
    ]
)

st.info(
    f"""
    Analyse globale du portefeuille :

    • Clients à risque élevé : {high_risk}
    • Clients à risque modéré : {moderate_risk}
    • Clients à faible risque : {low_risk}

    Taux de risque global :
    {high_risk / len(results) * 100:.2f}%
    """
)

# =====================================================
# ALERTES BANCAIRES
# =====================================================

st.subheader("Alertes Automatiques")

if high_risk / len(results) > 0.3:

    st.error(
        """
        ⚠️ Portefeuille à haut risque

        Une action de réduction d'exposition
        est recommandée.
        """
    )

elif high_risk / len(results) > 0.15:

    st.warning(
        """
        Risque modéré détecté

        Surveillance recommandée.
        """
    )

else:

    st.success(
        """
        Portefeuille sain

        Risque global maîtrisé.
        """
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | Batch Scoring"
)