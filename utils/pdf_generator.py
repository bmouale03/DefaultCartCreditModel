# utils/pdf_generator.py

from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


# =====================================================
# STYLE
# =====================================================

styles = getSampleStyleSheet()

TITLE_STYLE = styles["Title"]
HEADING_STYLE = styles["Heading2"]
BODY_STYLE = styles["BodyText"]


# =====================================================
# COULEUR RISQUE
# =====================================================

def risk_color(level):

    if level == "Faible":
        return colors.green

    elif level == "Modéré":
        return colors.orange

    return colors.red


# =====================================================
# TABLEAU
# =====================================================

def build_information_table(data):

    rows = []

    for key, value in data.items():

        rows.append([
            str(key),
            str(value)
        ])

    table = Table(
        rows,
        colWidths=[7 * cm, 8 * cm]
    )

    table.setStyle(

        TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0),
             colors.lightgrey),

            ("GRID", (0, 0), (-1, -1),
             1, colors.black),

            ("FONTNAME", (0, 0), (-1, -1),
             "Helvetica"),

            ("FONTSIZE", (0, 0), (-1, -1),
             10)
        ])
    )

    return table


# =====================================================
# TOP VARIABLES SHAP
# =====================================================

def build_shap_table(shap_features):

    rows = [["Variable", "Impact"]]

    for variable, impact in shap_features:

        rows.append([
            variable,
            f"{impact:.4f}"
        ])

    table = Table(rows)

    table.setStyle(

        TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0),
             colors.lightblue),

            ("GRID", (0, 0), (-1, -1),
             1, colors.black),

            ("FONTNAME", (0, 0), (-1, 0),
             "Helvetica-Bold")
        ])
    )

    return table


# =====================================================
# DECISION
# =====================================================

def recommended_decision(probability):

    if probability < 0.30:

        return (
            "APPROBATION RECOMMANDEE"
        )

    elif probability < 0.60:

        return (
            "ANALYSE COMPLEMENTAIRE"
        )

    return (
        "REVUE MANUELLE OBLIGATOIRE"
    )


# =====================================================
# GENERATION PDF
# =====================================================

def generate_credit_report(
    client_data,
    prediction_result,
    shap_features=None
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    elements = []

    # -------------------------------------------------
    # TITRE
    # -------------------------------------------------

    elements.append(

        Paragraph(
            "CREDIT RISK INTELLIGENCE PLATFORM",
            TITLE_STYLE
        )
    )

    elements.append(
        Spacer(1, 15)
    )

    elements.append(

        Paragraph(
            "Rapport d'Évaluation du Risque de Crédit",
            HEADING_STYLE
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    generation_date = datetime.now().strftime(
        "%d/%m/%Y %H:%M"
    )

    elements.append(

        Paragraph(
            f"Date de génération : {generation_date}",
            BODY_STYLE
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # -------------------------------------------------
    # CLIENT
    # -------------------------------------------------

    elements.append(
        Paragraph(
            "Informations Client",
            HEADING_STYLE
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    client_table = build_information_table(
        client_data
    )

    elements.append(client_table)

    elements.append(
        Spacer(1, 20)
    )

    # -------------------------------------------------
    # RESULTAT
    # -------------------------------------------------

    elements.append(

        Paragraph(
            "Résultat du Scoring",
            HEADING_STYLE
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    probability = (
        prediction_result["probability"]
    )

    score = (
        prediction_result["score"]
    )

    risk_level = (
        prediction_result["risk_level"]
    )

    result_rows = [

        ["Indicateur", "Valeur"],

        [
            "Probabilité de défaut",
            f"{probability:.2%}"
        ],

        [
            "Score Crédit",
            score
        ],

        [
            "Niveau de Risque",
            risk_level
        ],

        [
            "Catégorie",
            prediction_result[
                "score_category"
            ]
        ]
    ]

    result_table = Table(result_rows)

    result_table.setStyle(

        TableStyle([

            ("BACKGROUND",
             (0, 0),
             (-1, 0),
             colors.lightgrey),

            ("GRID",
             (0, 0),
             (-1, -1),
             1,
             colors.black),

            ("BACKGROUND",
             (0, 3),
             (1, 3),
             risk_color(
                 risk_level
             ))
        ])
    )

    elements.append(
        result_table
    )

    elements.append(
        Spacer(1, 20)
    )

    # -------------------------------------------------
    # DECISION
    # -------------------------------------------------

    decision = recommended_decision(
        probability
    )

    elements.append(
        Paragraph(
            "Décision Recommandée",
            HEADING_STYLE
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    elements.append(
        Paragraph(
            decision,
            BODY_STYLE
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # -------------------------------------------------
    # INTERPRETATION
    # -------------------------------------------------

    elements.append(
        Paragraph(
            "Interprétation Métier",
            HEADING_STYLE
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    elements.append(

        Paragraph(
            prediction_result[
                "interpretation"
            ],
            BODY_STYLE
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # -------------------------------------------------
    # SHAP
    # -------------------------------------------------

    if shap_features:

        elements.append(
            PageBreak()
        )

        elements.append(
            Paragraph(
                "Variables Explicatives Principales",
                HEADING_STYLE
            )
        )

        elements.append(
            Spacer(1, 10)
        )

        elements.append(

            Paragraph(
                """
                Les variables ci-dessous
                expliquent la décision
                du modèle de Machine Learning.
                """,
                BODY_STYLE
            )
        )

        elements.append(
            Spacer(1, 15)
        )

        shap_table = build_shap_table(
            shap_features
        )

        elements.append(
            shap_table
        )

    # -------------------------------------------------
    # BUILD
    # -------------------------------------------------

    doc.build(elements)

    pdf = buffer.getvalue()

    buffer.close()

    return pdf