# pages/01_Dashboard.py

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from utils.model_utils import (
    portfolio_statistics,
    feature_importance,
    predict_batch
)

# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dashboard Exécutif")

st.markdown("""
Vue consolidée du portefeuille clients et des indicateurs
de risque de crédit.
""")

# =====================================================
# DATA
# =====================================================

DATA_PATH = Path("data/Credit_Card_default.csv")

if not DATA_PATH.exists():

    st.error(
        "Dataset introuvable : data/Credit_Card_default.csv"
    )

    st.stop()

df = pd.read_csv(DATA_PATH)

# =====================================================
# KPI
# =====================================================

stats = portfolio_statistics(df)

default_rate = (
    df["default.payment.next.month"]
    .mean()
    * 100
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Clients",
    f"{stats['clients']:,}"
)

col2.metric(
    "Défaut (%)",
    f"{default_rate:.2f}%"
)

col3.metric(
    "Crédit Moyen",
    f"{stats['credit_moyen']:,.0f}"
)

col4.metric(
    "Âge Moyen",
    f"{stats['age_moyen']:.1f}"
)

col5.metric(
    "Exposition",
    f"{stats['encours_total']:,.0f}"
)

st.divider()

# =====================================================
# REPARTITION DEFAUT
# =====================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Défaut de paiement")

    fig = px.pie(
        df,
        names="default.payment.next.month",
        hole=0.4,
        title="Répartition des clients"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    st.subheader("Distribution des crédits")

    fig = px.histogram(
        df,
        x="LIMIT_BAL",
        nbins=50,
        title="Montants accordés"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# AGE
# =====================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Distribution des âges")

    fig = px.histogram(
        df,
        x="AGE",
        nbins=30
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    st.subheader("Défaut selon l'âge")

    age_default = (
        df.groupby("AGE")
        ["default.payment.next.month"]
        .mean()
        .reset_index()
    )

    fig = px.line(
        age_default,
        x="AGE",
        y="default.payment.next.month",
        title="Taux de défaut"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# HEATMAP
# =====================================================

st.divider()

st.subheader("Corrélations")

corr = df.select_dtypes(
    include="number"
).corr()

fig = px.imshow(
    corr,
    aspect="auto",
    color_continuous_scale="RdBu_r"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# IMPORTANCE VARIABLES
# =====================================================

st.divider()

st.subheader(
    "Importance des Variables"
)

try:

    importance = feature_importance()

    if not importance.empty:

        top_imp = importance.head(15)

        fig = px.bar(
            top_imp,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 variables"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

except Exception as e:

    st.warning(
        f"Importance indisponible : {e}"
    )

# =====================================================
# ANALYSE PORTEFEUILLE
# =====================================================

st.divider()

st.subheader(
    "Analyse du Portefeuille"
)

try:

    results = predict_batch(df)

    risk_dist = (
        results["Risk_Level"]
        .value_counts()
        .reset_index()
    )

    risk_dist.columns = [
        "Risk",
        "Count"
    ]

    fig = px.bar(
        risk_dist,
        x="Risk",
        y="Count",
        title="Répartition du Risque"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

except Exception:

    st.info(
        """
        Entraînez d'abord le modèle :

        python train_model.py
        """
    )

# =====================================================
# TABLEAU SYNTHETIQUE
# =====================================================

st.divider()

st.subheader(
    "Résumé du Dataset"
)

summary = pd.DataFrame({

    "Indicateur":[

        "Nombre de Clients",

        "Taux de Défaut",

        "Âge Moyen",

        "Crédit Moyen",

        "Exposition Totale"
    ],

    "Valeur":[

        stats["clients"],

        f"{default_rate:.2f}%",

        round(
            stats["age_moyen"],
            2
        ),

        round(
            stats["credit_moyen"],
            2
        ),

        round(
            stats["encours_total"],
            2
        )
    ]
})

st.dataframe(
    summary,
    use_container_width=True
)

# =====================================================
# ALERTES METIER
# =====================================================

st.divider()

st.subheader(
    "Alertes Risque"
)

if default_rate > 25:

    st.error(
        """
        Niveau de défaut élevé.
        Surveillance renforcée recommandée.
        """
    )

elif default_rate > 15:

    st.warning(
        """
        Niveau de défaut modéré.
        Revue périodique recommandée.
        """
    )

else:

    st.success(
        """
        Niveau de risque global acceptable.
        """
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | Dashboard"
)