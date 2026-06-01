# 💳 Credit Risk Intelligence Platform

## 📌 Présentation du Projet

La **Credit Risk Intelligence Platform** est une application web développée avec Streamlit permettant d'évaluer le risque de défaut de paiement des clients détenteurs de cartes de crédit grâce aux techniques de Machine Learning et d'Explainable AI (XAI).

L'objectif est d'aider les institutions financières à :

* Réduire les pertes liées aux impayés
* Améliorer la qualité des décisions d'octroi de crédit
* Comprendre les facteurs influençant le risque
* Automatiser le processus de scoring
* Fournir des rapports décisionnels exploitables

---

# 🎯 Objectifs

Cette application permet :

✅ L'analyse exploratoire des données

✅ La comparaison de plusieurs algorithmes de Machine Learning

✅ La prédiction du risque de défaut

✅ L'explication des décisions grâce à SHAP

✅ Le scoring individuel et massif de clients

✅ La génération automatique de rapports PDF

---

# 📊 Dataset

Le projet utilise le dataset :

**Default of Credit Card Clients Dataset**

Variables principales :

* LIMIT_BAL
* AGE
* PAY_0 à PAY_6
* BILL_AMT1 à BILL_AMT6
* PAY_AMT1 à PAY_AMT6

Variable cible :

```text
default.payment.next.month
```

Valeurs :

* 0 = Pas de défaut
* 1 = Défaut de paiement
* 1 = Défaut de paiement

---

# 🤖 Modèles Implémentés

Les modèles comparés sont :

| Modèle              | Description                    |
| ------------------- | ------------------------------ |
| Logistic Regression | Modèle de référence            |
| Random Forest       | Méthode d'ensemble par bagging |
| Gradient Boosting   | Modèle boosting                |
| XGBoost             | Modèle final recommandé        |

Critères d'évaluation :

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

# 🔍 Explainable AI

Le projet intègre SHAP (SHapley Additive Explanations) afin de :

* Comprendre les décisions du modèle
* Identifier les variables influentes
* Justifier les prédictions
* Faciliter l'audit du système

Visualisations disponibles :

* SHAP Summary Plot
* SHAP Feature Importance
* SHAP Waterfall Plot
* Analyse individuelle

---

# 🖥️ Fonctionnalités de l'Application

## Dashboard Exécutif

* KPI portefeuille
* Taux de défaut
* Exposition totale
* Répartition des risques

## Analyse Exploratoire (EDA)

* Statistiques descriptives
* Valeurs manquantes
* Corrélations
* Distributions

## Comparaison des Modèles

* Benchmark des algorithmes
* Courbes ROC
* Matrices de confusion

## Explainability SHAP

* Importance globale
* Explication locale

## Prédiction Individuelle

* Saisie manuelle
* Score bancaire
* Interprétation métier
* Rapport PDF

## Prédiction Batch

* Import CSV
* Scoring massif
* Segmentation du portefeuille
* Export des résultats

---

# 📁 Structure du Projet

```text
Credit-Risk-App/
│
├── app.py
│
├── data/
│   └── Credit_Card_default.csv
│
├── models/
│   ├── credit_risk_model.pkl
│   ├── feature_names.pkl
│   └── model_comparison.csv
│
├── pages/
│   ├── 01_Dashboard.py
│   ├── 02_EDA.py
│   ├── 03_Modeles.py
│   ├── 04_Explainability_SHAP.py
│   ├── 05_Prediction.py
│   └── 06_Prediction_Batch.py
│
├── utils/
│   ├── model_utils.py
│   └── pdf_generator.py
│
├── train_model.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1. Cloner le projet

```bash
git clone https://github.com/votre-compte/credit-risk-app.git
cd credit-risk-app
```

## 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

## 3. Entraîner le modèle

```bash
python train_model.py
```

## 4. Lancer l'application

```bash
streamlit run app.py
```

---

# ☁️ Déploiement Streamlit Cloud

1. Publier le projet sur GitHub
2. Connecter le dépôt à Streamlit Cloud
3. Sélectionner :

```text
Main file:
app.py
```

4. Déployer

L'application sera accessible via une URL publique.

---

# 📈 Résultats Attendus

Le système permet :

* L'identification des clients à risque
* La réduction des défauts de paiement
* Une meilleure gestion du portefeuille
* Une prise de décision assistée par IA

---

# 🏦 Interprétation Métier

Le score bancaire est compris entre :

| Score    | Niveau    |
| -------- | --------- |
| 850-1000 | Excellent |
| 700-849  | Bon       |
| 550-699  | Moyen     |
| <550     | Risqué    |

Décisions recommandées :

* Faible risque → Approbation
* Risque modéré → Analyse complémentaire
* Risque élevé → Revue manuelle

---

# 🎓 Cadre Académique

Ce projet couvre plusieurs domaines :

* Data Science
* Machine Learning
* Explainable AI
* Business Intelligence
* Développement Web
* Analyse du Risque Bancaire

Il constitue une application complète de niveau mémoire ou projet de fin d'études.

---

# 👨‍💻 Auteur

Projet réalisé dans le cadre d'un mémoire de Data Science et Intelligence Artificielle appliquées au risque de crédit.

---

# 📜 Licence

Projet académique et pédagogique.
