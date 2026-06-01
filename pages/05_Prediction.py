# pages/05_Prediction.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils.model_utils import (
    predict_client,
    load_features,
    compute_shap_values,
    load_model
)

from utils.pdf_generator import (
    generate_credit_report
)

# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Prédiction Client",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Prédiction Individuelle")

st.markdown("""
Évaluez le risque de défaut d'un client,
obtenez un score bancaire et une explication
détaillée de la décision du modèle.
""")

# =====================================================
# FEATURES
# =====================================================

try:

    features = load_features()

except Exception:

    st.error(
        """
        Modèle non entraîné.

        Lancez :

        python train_model.py
        """
    )

    st.stop()

# =====================================================
# FORMULAIRE
# =====================================================

st.subheader("Informations Client")

with st.form("credit_form"):

    cols = st.columns(3)

    values = {}

    for i, feature in enumerate(features):

        with cols[i % 3]:

            values[feature] = st.number_input(
                feature,
                value=0.0,
                step=1.0
            )

    submit = st.form_submit_button(
        "🔍 Analyser le Client"
    )

# =====================================================
# PREDICTION
# =====================================================

if submit:

    client_df = pd.DataFrame(
        [values]
    )

    result = predict_client(
        client_df
    )

    probability = result[
        "probability"
    ]

    score = result[
        "score"
    ]

    risk_level = result[
        "risk_level"
    ]

    category = result[
        "score_category"
    ]

    # =============================================
    # KPI
    # =============================================

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Score Crédit",
        score
    )

    col2.metric(
        "Probabilité Défaut",
        f"{probability:.2%}"
    )

    col3.metric(
        "Risque",
        risk_level
    )

    col4.metric(
        "Catégorie",
        category
    )

    # =============================================
    # JAUGE
    # =============================================

    st.subheader(
        "Score Bancaire"
    )

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=score,

            title={
                "text":
                "Credit Score"
            },

            gauge={

                "axis": {
                    "range":
                    [0, 1000]
                },

                "steps": [

                    {
                        "range":
                        [0, 550],

                        "color":
                        "#ff4b4b"
                    },

                    {
                        "range":
                        [550, 700],

                        "color":
                        "#ffa726"
                    },

                    {
                        "range":
                        [700, 850],

                        "color":
                        "#66bb6a"
                    },

                    {
                        "range":
                        [850, 1000],

                        "color":
                        "#2e7d32"
                    }
                ]
            }
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # =============================================
    # DECISION
    # =============================================

    st.subheader(
        "Décision Recommandée"
    )

    if probability < 0.30:

        st.success(
            """
            ✅ APPROBATION RECOMMANDÉE

            Le risque de défaut est faible.
            """
        )

    elif probability < 0.60:

        st.warning(
            """
            ⚠️ ANALYSE COMPLÉMENTAIRE

            Une revue manuelle est conseillée.
            """
        )

    else:

        st.error(
            """
            ❌ RISQUE ÉLEVÉ

            Revue manuelle obligatoire.
            """
        )

    # =============================================
    # INTERPRETATION METIER
    # =============================================

    st.subheader(
        "Interprétation Métier"
    )

    st.info(
        result["interpretation"]
    )

    # =============================================
    # SHAP CLIENT
    # =============================================

    st.divider()

    st.subheader(
        "Explication SHAP"
    )

    try:

        model = load_model()

        explainer, shap_values = (
            compute_shap_values(
                client_df
            )
        )

        if isinstance(
            shap_values,
            list
        ):
            shap_row = shap_values[1][0]
        else:
            shap_row = shap_values[0]

        shap_df = pd.DataFrame({

            "Variable":
                client_df.columns,

            "Impact":
                shap_row

        })

        shap_df["AbsImpact"] = (
            shap_df["Impact"]
            .abs()
        )

        shap_df = shap_df.sort_values(
            by="AbsImpact",
            ascending=False
        )

        st.dataframe(
            shap_df.head(15),
            use_container_width=True
        )

        top_features = list(

            zip(
                shap_df.head(10)
                ["Variable"],

                shap_df.head(10)
                ["Impact"]
            )
        )

    except Exception as e:

        st.warning(
            f"SHAP indisponible : {e}"
        )

        top_features = []

    # =============================================
    # DETAILS CLIENT
    # =============================================

    st.divider()

    st.subheader(
        "Profil Client"
    )

    st.dataframe(
        client_df.T,
        use_container_width=True
    )

    # =============================================
    # RAPPORT PDF
    # =============================================

    st.divider()

    st.subheader(
        "Rapport PDF"
    )

    client_report = {

        k: round(v, 2)

        if isinstance(
            v,
            float
        )

        else v

        for k, v in values.items()
    }

    pdf = generate_credit_report(

        client_data=client_report,

        prediction_result=result,

        shap_features=top_features
    )

    st.download_button(

        label="📄 Télécharger le Rapport PDF",

        data=pdf,

        file_name="credit_risk_report.pdf",

        mime="application/pdf"
    )

# =====================================================
# GUIDE
# =====================================================

if not submit:

    st.info(
        """
        Saisissez les informations du client
        puis cliquez sur
        'Analyser le Client'.
        """
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | Individual Prediction"
)