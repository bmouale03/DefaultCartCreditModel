# pages/03_Modeles.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Comparaison des Modèles",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Comparaison des Modèles")

st.markdown("""
Cette section compare plusieurs algorithmes
de Machine Learning afin d'identifier
le meilleur modèle de scoring crédit.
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
# MODELES
# =====================================================

models = {

    "Logistic Regression":

        LogisticRegression(
            max_iter=500
        ),

    "Random Forest":

        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":

        GradientBoostingClassifier(
            random_state=42
        ),

    "XGBoost":

        XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            eval_metric="logloss",
            random_state=42
        )
}

# =====================================================
# TRAINING
# =====================================================

st.subheader(
    "Entraînement des Modèles"
)

results = []

roc_data = {}

predictions = {}

for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    pred = model.predict(
        X_test
    )

    prob = model.predict_proba(
        X_test
    )[:, 1]

    predictions[name] = pred

    roc_data[name] = prob

    results.append({

        "Modèle":
            name,

        "Accuracy":
            accuracy_score(
                y_test,
                pred
            ),

        "Precision":
            precision_score(
                y_test,
                pred
            ),

        "Recall":
            recall_score(
                y_test,
                pred
            ),

        "F1":
            f1_score(
                y_test,
                pred
            ),

        "ROC_AUC":
            roc_auc_score(
                y_test,
                prob
            )
    })

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

# =====================================================
# TABLEAU RESULTATS
# =====================================================

st.dataframe(
    results_df,
    use_container_width=True
)

# =====================================================
# KPI
# =====================================================

best_model = (
    results_df.iloc[0]
)

st.success(
    f"""
    Meilleur Modèle :
    {best_model['Modèle']}
    
    ROC AUC :
    {best_model['ROC_AUC']:.4f}
    """
)

# =====================================================
# COMPARAISON
# =====================================================

st.divider()

st.subheader(
    "Comparaison des Performances"
)

metrics = [

    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC"
]

selected_metric = st.selectbox(
    "Choisir une métrique",
    metrics
)

fig = px.bar(
    results_df,
    x="Modèle",
    y=selected_metric,
    color="Modèle",
    title=f"{selected_metric}"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# RADAR CHART
# =====================================================

st.divider()

st.subheader(
    "Radar des Performances"
)

fig = go.Figure()

for _, row in results_df.iterrows():

    fig.add_trace(

        go.Scatterpolar(

            r=[
                row["Accuracy"],
                row["Precision"],
                row["Recall"],
                row["F1"],
                row["ROC_AUC"]
            ],

            theta=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC_AUC"
            ],

            fill="toself",

            name=row["Modèle"]
        )
    )

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# MATRICE DE CONFUSION
# =====================================================

st.divider()

st.subheader(
    "Matrices de Confusion"
)

selected_model = st.selectbox(
    "Modèle",
    list(models.keys())
)

cm = confusion_matrix(
    y_test,
    predictions[selected_model]
)

fig = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Blues",
    title=f"Confusion Matrix - {selected_model}"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# COURBES ROC
# =====================================================

st.divider()

st.subheader(
    "Courbes ROC"
)

roc_fig = go.Figure()

for model_name, prob in roc_data.items():

    fpr, tpr, _ = roc_curve(
        y_test,
        prob
    )

    auc = roc_auc_score(
        y_test,
        prob
    )

    roc_fig.add_trace(

        go.Scatter(

            x=fpr,
            y=tpr,

            mode="lines",

            name=f"{model_name} (AUC={auc:.3f})"
        )
    )

roc_fig.add_trace(

    go.Scatter(

        x=[0, 1],
        y=[0, 1],

        mode="lines",

        name="Aléatoire"
    )
)

roc_fig.update_layout(

    title="ROC Curves",

    xaxis_title="False Positive Rate",

    yaxis_title="True Positive Rate"
)

st.plotly_chart(
    roc_fig,
    use_container_width=True
)

# =====================================================
# CLASSEMENT
# =====================================================

st.divider()

st.subheader(
    "Classement des Modèles"
)

ranking = results_df.copy()

ranking["Rang"] = np.arange(
    1,
    len(ranking) + 1
)

st.dataframe(
    ranking,
    use_container_width=True
)

# =====================================================
# INTERPRETATION
# =====================================================

st.divider()

st.subheader(
    "Interprétation Métier"
)

winner = results_df.iloc[0]

st.success(
    f"""
    Le modèle recommandé est :
    {winner['Modèle']}

    ROC-AUC : {winner['ROC_AUC']:.4f}

    Ce modèle offre le meilleur compromis
    entre détection des défauts de paiement
    et limitation des faux positifs.
    """
)

st.info(
    """
    En contexte bancaire :

    • Accuracy seule n'est pas suffisante.

    • Recall est critique car il mesure
      la capacité à détecter les clients
      risqués.

    • ROC-AUC est l'indicateur principal
      pour sélectionner le modèle final.
    """
)

# =====================================================
# EXPORT
# =====================================================

st.divider()

csv = results_df.to_csv(
    index=False
).encode()

st.download_button(
    "📥 Télécharger les Résultats",
    csv,
    "model_comparison.csv",
    "text/csv"
)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Credit Risk Intelligence Platform | Model Comparison"
)