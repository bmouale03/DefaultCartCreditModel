# pages/02_EDA.py

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Analyse Exploratoire",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Analyse Exploratoire des Données (EDA)")

st.markdown("""
Cette section permet d'explorer le dataset,
d'identifier les tendances, les anomalies
et les facteurs associés au défaut de paiement.
""")

# =====================================================
# CHARGEMENT DATASET
# =====================================================

DATA_PATH = Path("data/Credit_Card_default.csv")

if not DATA_PATH.exists():

    st.error(
        "Dataset introuvable : data/Credit_Card_default.csv"
    )

    st.stop()

df = pd.read_csv(DATA_PATH)

# =====================================================
# APERCU
# =====================================================

st.subheader("Aperçu du Dataset")

st.dataframe(
    df.head(),
    use_container_width=True
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Lignes",
    f"{df.shape[0]:,}"
)

col2.metric(
    "Colonnes",
    df.shape[1]
)

col3.metric(
    "Variables Numériques",
    len(
        df.select_dtypes(
            include="number"
        ).columns
    )
)

# =====================================================
# TYPES DE DONNEES
# =====================================================

st.divider()

st.subheader("Types de Variables")

types_df = pd.DataFrame({

    "Variable": df.columns,
    "Type": df.dtypes.astype(str)

})

st.dataframe(
    types_df,
    use_container_width=True
)

# =====================================================
# VALEURS MANQUANTES
# =====================================================

st.divider()

st.subheader("Valeurs Manquantes")

missing = pd.DataFrame({

    "Variable": df.columns,

    "Valeurs Manquantes":
        df.isnull().sum(),

    "%":
        (
            df.isnull().sum()
            / len(df)
            * 100
        ).round(2)
})

st.dataframe(
    missing,
    use_container_width=True
)

fig = px.bar(
    missing,
    x="Variable",
    y="Valeurs Manquantes",
    title="Valeurs manquantes"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# STATISTIQUES DESCRIPTIVES
# =====================================================

st.divider()

st.subheader("Statistiques Descriptives")

st.dataframe(
    df.describe(),
    use_container_width=True
)

# =====================================================
# VARIABLE CIBLE
# =====================================================

st.divider()

st.subheader("Variable Cible")

target_col = "default.payment.next.month"

target_dist = (
    df[target_col]
    .value_counts()
    .reset_index()
)

target_dist.columns = [
    "Classe",
    "Nombre"
]

fig = px.pie(
    target_dist,
    names="Classe",
    values="Nombre",
    hole=0.4,
    title="Répartition du défaut"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

default_rate = (
    df[target_col]
    .mean()
    * 100
)

st.metric(
    "Taux de Défaut",
    f"{default_rate:.2f}%"
)

# =====================================================
# SELECTION VARIABLE
# =====================================================

st.divider()

numeric_cols = list(
    df.select_dtypes(
        include="number"
    ).columns
)

selected_col = st.selectbox(
    "Choisir une variable",
    numeric_cols
)

# =====================================================
# HISTOGRAMME
# =====================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader(
        f"Distribution : {selected_col}"
    )

    fig = px.histogram(
        df,
        x=selected_col,
        nbins=40
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    st.subheader(
        f"Boxplot : {selected_col}"
    )

    fig = px.box(
        df,
        y=selected_col
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# ANALYSE DEFAUT PAR VARIABLE
# =====================================================

st.divider()

st.subheader(
    "Analyse du Défaut selon la Variable"
)

try:

    temp = df.copy()

    temp["bin"] = pd.qcut(
        temp[selected_col],
        q=10,
        duplicates="drop"
    )

    analysis = (
        temp.groupby("bin")
        [target_col]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        analysis,
        x="bin",
        y=target_col,
        title=f"Impact de {selected_col}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

except Exception:

    st.info(
        "Analyse indisponible pour cette variable."
    )

# =====================================================
# CORRELATIONS
# =====================================================

st.divider()

st.subheader("Matrice de Corrélation")

corr = (
    df.select_dtypes(
        include="number"
    )
    .corr()
)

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
# TOP CORRELATIONS AVEC LA CIBLE
# =====================================================

st.divider()

st.subheader(
    "Variables les Plus Corrélées au Défaut"
)

target_corr = (

    corr[target_col]
    .drop(target_col)
    .sort_values(
        ascending=False
    )
)

corr_df = pd.DataFrame({

    "Variable":
        target_corr.index,

    "Corrélation":
        target_corr.values
})

fig = px.bar(
    corr_df.head(15),
    x="Corrélation",
    y="Variable",
    orientation="h"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# DISTRIBUTIONS IMPORTANTES
# =====================================================

st.divider()

st.subheader(
    "Variables Stratégiques"
)

important_vars = [

    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3"
]

available_vars = [

    col
    for col in important_vars
    if col in df.columns
]

for var in available_vars:

    fig = px.histogram(
        df,
        x=var,
        color=target_col,
        barmode="overlay",
        title=f"{var} vs Défaut"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# EXPORT
# =====================================================

st.divider()

st.subheader("Export")

csv = df.describe().to_csv().encode()

st.download_button(
    label="📥 Télécharger les Statistiques",
    data=csv,
    file_name="eda_statistics.csv",
    mime="text/csv"
)

# =====================================================
# CONCLUSION
# =====================================================

st.divider()

st.subheader(
    "Conclusion Analytique"
)

st.success(
    f"""
    • Nombre de clients analysés : {len(df):,}

    • Taux de défaut observé : {default_rate:.2f}%

    • Variables à surveiller :
      LIMIT_BAL, PAY_0, PAY_2, PAY_3, AGE

    • Le dataset est prêt pour les étapes
      de modélisation et d'explicabilité.
    """
)

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | EDA"
)