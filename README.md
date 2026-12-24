<div align="center">

# 🏦 Prédiction de souscription à un dépôt à terme

**Cibler les bons clients pour optimiser une campagne de télémarketing bancaire**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![Projet Streamlit](https://img.shields.io/badge/Streamlit-voir_le_projet-FF4B4B?logo=streamlit&logoColor=red)](https://github.com/Taxtel-Data-IA/marketing-depot-terme-streamlit)
[![Streamlit](https://img.shields.io/badge/Streamlit-voir_le_site-FF4B4B?logo=streamlit&logoColor=white)](https://marketing-depot-terme-app-taxtel-liora-promo-2023.streamlit.app/))

</div>

> 🎓 Projet réalisé dans le cadre de la formation Data Analyst de [Liora](https://liora.io/) (ex-DataScientest), promotion d’octobre 2023. Au-delà de la modélisation, il nous a permis de développer nos propres fonctions de traitement, réunies dans [`src/`](src/).

> <img src="https://cdn.simpleicons.org/streamlit" width="18" alt="Streamlit"> **Application interactive :** découvrez la [présentation Streamlit de ce projet](https://github.com/Taxtel-Data-IA/marketing-depot-terme-streamlit), axée sur le data storytelling. Le présent dépôt est consacré à la modélisation sous Python.

> 📑 **[Consulter le rapport complet (PDF)](docs/Rapport_Projet_Marketing.pdf)**

## 📚 Sommaire
[Contexte](#-contexte-et-objectif) · [Démarche](#-démarche) · [Résultats](#-résultats) · [Recommandations](#-recommandations) · [Arborescence](#-arborescence) · [Fonctions](#-fonctions-développées) · [Installation](#%EF%B8%8F-installation) · [Équipe](#-team-projet-marketing)

## 🎯 Contexte et objectif
Une banque souhaite identifier les clients susceptibles de souscrire à un **dépôt à terme**, afin d’orienter ses efforts de prospection. Nous développons un modèle de classification, en privilégiant le **recall** : repérer le plus possible de souscripteurs.

📊 **Données :** `Input/bank.csv`, en libre accès, 11 162 lignes et 17 variables (10 634 lignes et 15 variables après nettoyage). Variable cible : `deposit`.

<p align="center"><img src="docs/images/repartition_cible.png" width="450" alt="Répartition de la variable cible deposit"></p>

## 🔍 Démarche

📥 Données → 🔎 EDA et tests → 🧹 Nettoyage → ⚙️ Préprocessing → 🤖 Modèles → 🎛️ GridSearchCV → 💡 SHAP

- Tests statistiques (ANOVA, Chi²) entre chaque variable et la cible
- Suppression de `contact` et `poutcome`, traitement des valeurs `unknown`
- Encodage et standardisation, puis découpage entraînement / test (8 507 / 2 127)
- Comparaison de 7 modèles, puis optimisation de SVM, Random Forest et Gradient Boosting

## 🏆 Résultats

**Modèles avec les paramètres par défaut (test)**

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 🌲 Random Forest | 83,6 % | 80,4 % | 86,1 % | 83,2 % |
| SVM | 83,9 % | 81,1 % | 85,8 % | 83,4 % |
| Gradient Boosting | 83,5 % | 81,1 % | 84,7 % | 82,9 % |
| AdaBoost | 81,0 % | 80,3 % | 79,0 % | 79,6 % |
| Régression logistique | 80,1 % | 80,2 % | 76,7 % | 78,4 % |
| KNN | 80,5 % | 81,6 % | 75,6 % | 78,5 % |
| Arbre de décision | 76,6 % | 75,5 % | 74,3 % | 74,9 % |

**Après optimisation (test)**

| Modèle | Accuracy | Precision | Recall | F1 | Écart recall train/test |
|---|---|---|---|---|---|
| ✅ **Random Forest** (retenu) | 83,5 % | 80,1 % | 86,4 % | 83,1 % | 7,6 pts |
| Gradient Boosting | 84,0 % | 82,2 % | 84,2 % | 83,2 % | 7,6 pts |
| SVM | 70,2 % | 63,2 % | 87,7 % | 73,5 % | 10,7 pts |
| SVM (seuil ajusté) | 68,3 % | 60,7 % | 92,4 % | 73,2 % | 6,0 pts |

Random Forest offre un bon compromis entre recall et précision.

### ⚠️ L’effet de la variable `duration`
La durée d’un appel n’est connue **qu’après** l’appel : elle ne peut pas servir à cibler les clients en amont.

| Random Forest | Accuracy | Precision | Recall |
|---|---|---|---|
| Avec `duration` | 83,5 % | 80,1 % | 86,4 % |
| Sans `duration` | 71,0 % | 75,5 % | 56,9 % |

| Importance avec `duration` | Importance sans `duration` |
|---|---|
| ![SHAP avec duration](docs/images/shap_avec_duration.png) | ![SHAP sans duration](docs/images/shap_sans_duration.png) |

## 💼 Recommandations
- ⏱️ Viser des échanges d’au moins 4 minutes (association observée, pas un lien de cause à effet démontré)
- 👤 Cibler en priorité : moins de 30 ans ou plus de 60 ans, étudiants et retraités, célibataires, études supérieures
- 💰 Privilégier les soldes élevés et les clients sans prêt immobilier
- 📅 Mars, septembre, octobre et décembre ressortent favorablement

## 🗂 Arborescence
```
📦 marketing-depot-terme
├── 📓 Projet_Marketing.ipynb     # notebook principal
├── 📂 src/
│   └── 🐍 Functions_v0.py        # fonctions de traitement
├── 📂 Input/                     # données source et intermédiaires
├── 📂 Data/                      # métriques des modèles optimisés
├── 📂 Model/                     # modèles entraînés (.joblib)
├── 📂 Grid/                      # résultats GridSearchCV (.joblib)
├── 📂 docs/
│   ├── 📕 Rapport_Projet_Marketing.pdf
│   └── 🖼️ images/                # graphiques du README
├── 📄 requirements.txt
├── 🚫 .gitignore
└── 📘 README.md
```

## 🧰 Fonctions développées

| Thème | Fonction | Rôle |
|---|---|---|
| 🔎 EDA | `first_infos` | Dimensions, types, doublons, valeurs manquantes |
| 🔎 EDA | `summarizing` | Résumé des variables |
| 🔎 EDA | `infos_num_var` | Description et corrélations des variables numériques |
| 🔎 EDA | `infos_cat_var` | Description des variables catégorielles |
| 🔎 EDA | `sampling` | Échantillon de lignes |
| 📊 Visualisation | `plot_variable_cible` | Répartition de la cible |
| 📊 Visualisation | `interactive_visualization` | Exploration interactive des variables |
| 📊 Visualisation | `graph_analysis_cat` | Distribution d’une variable selon la cible |
| 🧮 Statistiques | `test_stat` | Tests de liaison avec la cible |
| 🧮 Statistiques | `create_stats_colonne` | Statistiques sur une colonne |
| 📏 Évaluation | `calculate_metrics` | Métriques d’un modèle |
| 📏 Évaluation | `calculate_metrics_w_seuil_proba` | Métriques avec un seuil de probabilité |
| 📏 Évaluation | `synthese_metric` | Comparaison des modèles |
| ⏲️ Outil | `display_execution_time` | Temps d’exécution |

## ⚙️ Installation
```bash
git clone <URL-du-dépôt>
cd marketing-depot-terme
python3.11 -m venv .venv          # ou : uv venv --seed --python 3.11 .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Projet_Marketing.ipynb
```
Lancer le notebook depuis la racine (chemins relatifs). Les modèles fournis sont préentraînés ; le code d’optimisation GridSearch est conservé en commentaire.

## 👥 Team Projet Marketing
Une équipe internationale :

- 🤝 4 collègues (Maroc 🇲🇦, Cameroun 🇨🇲 et Guinée Conakry 🇬🇳)
- 👤 Rivoniaina Tantely RABEMANANJARA (Madagascar 🇲🇬)
