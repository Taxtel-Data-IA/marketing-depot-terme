############################# ESSAI EXPLORATION PROJET MARKETING ########################################  
# Libraries utilisées
import os
import numpy as np
np.set_printoptions(suppress=True)
import pandas as pd
pd.set_option('display.float_format', lambda x: '%.4f' % x)
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency as ch_ctg
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme()
import plotly.express as px
import ipywidgets as widgets
from IPython.display import display

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib, shap, time

# Ignorer tous les avertissements
import warnings
warnings.filterwarnings("ignore")


# Déclaration types de variables
NUMERIC_DTYPES = ['int64', 'float64', 'int32']
CATEGORICAL_DTYPE = ['object', 'string', 'category']

# Fonctions utilisées

def display_execution_time(start_time, end_time, Time_name="Time"):
    # Calcul du temps d'exécution en secondes
    execution_time = end_time - start_time
    
    # Conversion du temps d'exécution en heures, minutes et secondes
    hours = execution_time // 3600
    minutes = int((execution_time % 3600) // 60)
    seconds = int(execution_time % 60)
    
    # Affichage du temps d'exécution
    if hours > 0:
        print(f"{Time_name} : {hours}h {minutes}m {seconds}s")
    elif minutes > 0:
        print(f"{Time_name} : {minutes}m {seconds}s")
    else:
        # print(f"{Time_name} : {seconds:.2f}s")
        print(f"{Time_name} : {seconds}s")

def first_infos(df):
    """
    Affiche les premières informations essentielles sur le jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    return print("\033[1m Premiers détails du jeu de données : \033[0m \n",
                 "\n - Nb lignes :", len(df),
                 "\n - Nb variables :", len(df.columns),
                 "\n - Nb variables catégorielles :", len(df.select_dtypes(include=['object', 'string', 'category']).columns),
                 "\n - Nb variables numériques :", len(df.select_dtypes(include=["int64","float64"]).columns),                 
                 "\n - Nb doublons :", df.duplicated().sum(),
                 "\n - Nb de NaN :", df.isna().sum().sum(),
                 "\n")

def first_infos_df(df):
    """
    Affiche les premières informations essentielles sur le jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    result = {
        "Premiers détails": [
            "Nb lignes",
            "Nb variables",
            "Nb variables catégorielles",
            "Nb variables numériques",
            "Nb doublons",
            "Nb de NaN"
        ],
        "Volumétrie": [
            len(df),
            len(df.columns),
            len(df.select_dtypes(include=['object', 'string', 'category']).columns),
            len(df.select_dtypes(include=["int64","float64"]).columns),
            df.duplicated().sum(),
            df.isna().sum().sum()
        ]
    }
    result = pd.DataFrame(result).T
    result.columns = result.iloc[0]
    result = result.drop(result.index[0])
    result = result.astype(str)
    return result

def summarizing(df):
    """
    Résume les informations essentielles sur chaque variable du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des variables.
    """
    table = pd.DataFrame(
        index=df.columns,
        columns=['type_info', 'nb_unique_values', 'list_unique_values', '%_NA',"mean_or_mode", "flag"])
    table['type_info'] = df.dtypes.values
    table['%_NA'] = df.isna().sum().values / len(df)
    table['nb_unique_values'] = df.nunique().values
    
    get_list_unique_values = lambda col: np.sort(col.unique()) if col.nunique() < 6 else "Too many categories..." if col.dtypes in ["O",'Categorical'] else "Too many values..."
    
    get_mean_mode = lambda col: col.mode()[0] if col.dtypes in ["O",'category'] else round(col.mean(), 2)

    def alerts(colonne, thresh_na=0.25, thresh_balance=0.8):
        if (colonne.isna().sum() / len(df)) > thresh_na:
            return "Too many missing values ! "
        elif colonne.value_counts(normalize=True).values[0] > thresh_balance:
            return "It's imbalanced !"
        else:
            return "Nothing to report"
    
    table['list_unique_values'] = df.apply(get_list_unique_values)
    table['mean_or_mode'] = df.apply(get_mean_mode)
    table['flag'] = df.apply(alerts)
    print("\033[1mRésumé des variables\033[0m")
    return table

def infos_num_var(df):
    """
    Affiche un résumé des variables numériques du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    """
    print("\033[1m Résumé des variables numériques\033[0m")
    print("\n \033[1m      1- Déscription\033[0m")
    display(df.describe().astype(int))
    print("\n \033[1m      2- Corrélation (%)\033[0m")
    # display(round(df.select_dtypes(include=["int64","float64"]).corr()*100,1))
    fig, ax = plt.subplots(figsize = (5,5))
    sns.heatmap(df.select_dtypes(include=NUMERIC_DTYPES).corr().round(2), annot = True, ax = ax, cmap = "Reds")
    plt.show()

def infos_cat_var(df):
    """
    Affiche un résumé des variables catégorielles du jeu de données.

    :param df: DataFrame, le jeu de données à analyser.
    :return: DataFrame, un résumé des statistiques descriptives pour les variables catégorielles.
    """
    print(" \033[1m Résumé des variables catégorielles\033[0m\n")
    return df.describe(exclude=np.number)

def test_stat(df, var_cible ,alpha):
    """
    Effectue des tests statistiques sur les toutes les variables par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param var_cible: str, le nom de la variable cible.
    :param alpha: float, le niveau de signification.
    :return: DataFrame, un tableau contenant les résultats des tests statistiques.
    """
    print(f"\033[1m Tests statistiques de liaison entre chaque variable et la variable cible {var_cible}\033[0m")
    df_other = df.drop(var_cible, axis=1)
    
    table = pd.DataFrame(index=df_other.columns, columns=['type_var', 'type_test', 'alpha','p_value', f'Liaison_avec_{var_cible}'])
    
    for col in df_other.columns:
        dt = None
        type_var = None  
        type_test = None
        p_value = 0 
        conclusion = None

        if df_other[col].dtype in NUMERIC_DTYPES:
            dt = df_other[col].dtype
            type_var = "num"
            type_test = 'anova'
            formula = f'{col} ~ {var_cible}'
            result = smf.ols(formula, data=df).fit()
            test = sm.stats.anova_lm(result)
            p_value = test.loc[var_cible, 'PR(>F)']
            conclusion = "yes" if p_value < alpha else "no"

        elif df_other[col].dtype in CATEGORICAL_DTYPE:
            dt = df_other[col].dtype
            type_var = "cat"
            type_test = 'chi2'
            ct = pd.crosstab(df[col], df[var_cible])
            test = ch_ctg(ct)
            p_value = test[1]
            conclusion = "yes" if p_value < alpha else "no"
        
        # table.loc[col, 'dt'] = dt
        table.loc[col, 'type_var'] = type_var
        table.loc[col, 'type_test'] = type_test
        table.loc[col, 'alpha'] = alpha
        table.loc[col, 'p_value'] = '{:0.2e}'.format(p_value)
        table.loc[col, f'Liaison_avec_{var_cible}'] = conclusion
        
    return table

def sampling(df, nb):
     """
    Effectue un échantillonnage aléatoire du DataFrame.

    :param df: DataFrame, le jeu de données initial.
    :param nb: int, le nombre d'échantillons à sélectionner.
    :return: DataFrame, un échantillon aléatoire du DataFrame initial.
    """
     print(f"\033[1mData initiale (random {nb})\033[0m")
     return df.sample(nb)

def plot_variable_cible(df, var_cible):
    """Cette fonction crée un graphique de distribution de la variable cible

    Args:
        df (dataframe): le jeu de données
        var_cible (var): la variable cible
    """
    print("\n \033[1m Etat de la variable cible\033[0m\n")
    fig = plt.figure(figsize=(6, 4))
    ax = sns.countplot(x=var_cible, data=df, hue=var_cible)
    total = float(len(df[var_cible]))
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2.,
                height / 2,
                f'{height / total * 100:.2f}%',
                ha="center", va="center", fontsize=10, weight='bold', color='white')
    ax.set_ylabel('Effectif')
    plt.title(f'Répartition de la variable cible "{var_cible}"')
    plt.show()

def pct_count(x):
    return str(round((x.count() / len(x) * 100), 1)) + '%'

def calc_lim_iqr_inf(x):
    lim_iqr_inf = x.quantile(0.25) - 1.5 * (x.quantile(0.75) - x.quantile(0.25))
    if lim_iqr_inf < x.min():
        return x.min()
    else:
        return lim_iqr_inf
    
def calc_lim_iqr_sup(x):
    lim_iqr_max = x.quantile(0.75) + 1.5 * (x.quantile(0.75) - x.quantile(0.25))
    if lim_iqr_max > x.max():
        return x.max()
    else:
        return lim_iqr_max

def graph_analysis_num(df, selected_column, var_cible):
    """
    Effectue des analyses graphiques des variables numériques par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible
    :return: dataframe et graphiques.
    """
    print('\n Analyses graphiques de variable numérique')

    df_num = df.select_dtypes(include=['int64','float64'])
    result_dfs = []
    bins_ = 0
    for i, col_name in enumerate([selected_column]) :
        print(f"\n  {i+1}.a- Résumé des valeurs de la variable {col_name}")
        result = df.groupby([var_cible]).agg({col_name:[
            ("count", "count"), 
            ("%", pct_count),
            ("min", "min"),
            ("lim_iqr_inf", calc_lim_iqr_inf),
            ("Q1", lambda x: x.quantile(0.25)),
            ("mean", "mean"),
            ("std", "std"),
            ("median", "median"),
            ("Q3", lambda x: x.quantile(0.75)),
            ("lim_iqr_sup", calc_lim_iqr_sup),
            ("max", "max")]})
        result.columns = ['Count', '%' ,'Min' ,'lim_iqr_inf', 'Q1','Mean', 'Ecart-type','Median', 'Q3', 'lim_iqr_sup',  'Max']
        
        # Calcul des statistiques descriptives pour la colonne sélectionnée
        desc_result = pd.DataFrame({
            'Count': df[col_name].count(),
            '%': '100%',
            'Min': df[col_name].min(),
            'lim_iqr_inf': calc_lim_iqr_inf(df[col_name]),
            'Q1': df[col_name].quantile(0.25),
            'Mean': df[col_name].mean(),
            'Ecart-type': df[col_name].std(),
            'Median': df[col_name].median(),
            'Q3': df[col_name].quantile(0.75),
            'lim_iqr_sup': calc_lim_iqr_sup(df[col_name]),
            'Max': df[col_name].max()
        }, index=[0])

        # Réorganiser les colonnes dans l'ordre de result
        desc_result = desc_result[result.columns]

        # Concaténer les résultats et afficher le tableau
        result_final = pd.concat([result, desc_result], axis=0)
        display(result_final)

        result_dfs.append(result_final)
        # Concaténation des DataFrames de chaque variable numérique
        result_df = pd.concat(result_dfs, axis=0)
          
        print(f"\n  {i+1}.b- Distribution de la variable {col_name}")
        
        bins_ = df[col_name].nunique() if df[col_name].nunique() <= 31 else 20
        fig, axes = plt.subplots(2, 3, figsize=(25, 12))
        # Sous-graphiques pour la première ligne
        ax1 = axes[0, 0]
        ax2 = axes[0, 1]
        ax3 = axes[0, 2]
        # Sous-graphiques pour la seconde ligne
        ax4 = axes[1, 0]
        ax5 = axes[1, 1]

        # Supprimer le dernier sous-graphique s'il n'est pas nécessaire
        plt.delaxes(axes[1, 2])
        sns.histplot(df[col_name], bins=bins_, ax=ax1)
        ax1.set_title(f'Distribution "{col_name}"')
        ax1.tick_params(axis='both', labelsize=16) 
        ax1.title.set_fontsize(20)  
        ax1.xaxis.label.set_fontsize(18)  
        ax1.yaxis.label.set_fontsize(18)

        sns.kdeplot(df[col_name], fill=True, cut=0, ax=ax2)
        ax2.set_title(f'Courbe d\'estimation de la densité "{col_name}"')
        ax2.tick_params(axis='both', labelsize=16) 
        ax2.title.set_fontsize(20)  
        ax2.xaxis.label.set_fontsize(18)  
        ax2.yaxis.label.set_fontsize(18)

        sns.histplot(df[col_name], bins=20, stat='density', cumulative=True, color='green', ax=ax3)
        ax3.set_title(f'Fonction de répartitions empiriques cumulées "{col_name}"')
        ax3.tick_params(axis='both', labelsize=16) 
        ax3.title.set_fontsize(20)  
        ax3.xaxis.label.set_fontsize(18)  
        ax3.yaxis.label.set_fontsize(18)

        sns.boxplot(y = col_name, data = df,  ax=ax4)
        ax4.set_title(f'Boxplot "{col_name}"')
        ax4.tick_params(axis='both', labelsize=16) 
        ax4.title.set_fontsize(20)  
        ax4.xaxis.label.set_fontsize(18)  
        ax4.yaxis.label.set_fontsize(18)

        sns.boxplot(x = var_cible, y = col_name, hue = var_cible, data = df, palette="Set2", legend=False, ax=ax5)
        ax5.set_title(f'Boxplot "{col_name}" vs "{var_cible}"')
        ax5.tick_params(axis='both', labelsize=16) 
        ax5.title.set_fontsize(20)  
        ax5.xaxis.label.set_fontsize(18)  
        ax5.yaxis.label
        plt.show()

def graph_analysis_cat(df, selected_column, var_cible):
    """
    Effectue des analyses graphiques des variables catégorielles par rapport à une variable cible.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible.
    """
    print('\n Analyses graphiques de variable catégorielle')

    # Utilisation de la colonne sélectionnée
    var_cat = df[selected_column]

    for i, col_name in enumerate([selected_column]) :
        print(f"\n  {i+1}.a- Résumé des valeurs de la variable {col_name} + vs variable cible {var_cible}")

        result_category = pd.crosstab(var_cat, df[var_cible], margins=True).reset_index()

        # % Colonne
        result_cat_percentage = pd.crosstab(var_cat, df[var_cible], normalize='columns', margins=True).reset_index()
        result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] = (result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] * 100).round(1).astype(str) + '%'
        result_cat_percentage.columns = ['%_col_' + col_name if i > 0 else col_name for i, col_name in enumerate(result_cat_percentage.columns)]
        result_category = pd.merge(result_category, result_cat_percentage, on=col_name)

        # % ligne
        result_cat_percentage = pd.crosstab(var_cat, df[var_cible], normalize='index', margins=True).reset_index()
        result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] = (result_cat_percentage.loc[:, result_cat_percentage.dtypes == 'float64'] * 100).round(1).astype(str) + '%'
        result_cat_percentage.columns = ['%_row_' + col_name if i > 0 else col_name for i, col_name in enumerate(result_cat_percentage.columns)]
        result_category = pd.merge(result_category, result_cat_percentage, on=col_name)

        # result_category = result_category.sort_values(by='All', ascending=False)
        display(result_category)

        print(f"\n  {i+1}.b- Distribution de la variable {col_name}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4))

        order = sorted(df[selected_column].unique())
        sorted_df = df.sort_values(by=selected_column, key=lambda x: x.map({val: i for i, val in enumerate(order)}))

        if var_cat.nunique() >= 4 :
            sns.histplot(y=selected_column, data=sorted_df, ax=ax1)
            ax1.set_title(f'Distribution {col_name}')
        else :
            var_cat.value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax1)
            ax1.legend().set_visible(False)
            ax1.set_title(f'Distribution {col_name}')

        sns.histplot(y=selected_column, hue=var_cible, data=sorted_df, ax=ax2, stat='density',legend=True)
        ax2.set_title(f'Distribution {col_name} by {var_cible}')
        plt.show()

def determine_column_type(df, selected_column):
    """
    Détermine le type de la colonne sélectionnée.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :return: str, le type de la colonne ('catégorique' ou 'numérique').
    """
    if df[selected_column].dtype in ['object','category']:
        return 'catégorique'
    else:
        return 'numérique'

def interactive_graph_analysis(df, selected_column, var_cible):
    """
    Fonction interactive pour l'analyse graphique en fonction du type de colonne sélectionnée.

    :param df: DataFrame, le jeu de données.
    :param selected_column: str, le nom de la colonne sélectionnée.
    :param var_cible: str, le nom de la variable cible.
    """
    column_type = determine_column_type(df, selected_column)
    if column_type == 'catégorique':
        graph_analysis_cat(df, selected_column, var_cible)
    elif column_type == 'numérique':
        graph_analysis_num(df, selected_column, var_cible)

def interactive_visualization(df, var_cible):
    print("\n\033[1m Visualisations graphiques des variables\033[0m\n")
    column_widget = widgets.Dropdown(options=df.columns, description='VARIABLES')
    widgets.interact(interactive_graph_analysis, df=widgets.fixed(df), selected_column=column_widget, var_cible=widgets.fixed(var_cible))

def create_stats_colonne(data, column_name):
    min_value = data[column_name].min().astype(int)
    q1_value = data[column_name].quantile(0.25).astype(int)
    median_value = data[column_name].median().astype(int)
    mean_value = data[column_name].mean().astype(int)
    q3_value = data[column_name].quantile(0.75).astype(int)
    max_value = data[column_name].max().astype(int)
    iqr_ = q3_value - q1_value
    limite_iqr = int(q3_value + 1.5 * iqr_)

    return min_value, q1_value, median_value, mean_value, q3_value, max_value, iqr_, limite_iqr
        
month_dict = {
        'jan': 'a_jan',
        'feb': 'b_feb',
        'mar': 'c_mar',
        'apr': 'd_apr',
        'may': 'e_may',
        'jun': 'f_jun',
        'jul': 'g_jul',
        'aug': 'h_aug',
        'sep': 'i_sep',
        'oct': 'j_oct',
        'nov': 'k_nov',
        'dec': 'l_dec'
    }

def calculate_metrics(X_train, X_test, y_train, y_test, grid, name_model):
    model_best_estimator = grid.best_estimator_
    model_best_parameter = grid.best_params_

    # Calcul des metrics
    train_accuracy = accuracy_score(y_true=y_train, y_pred=model_best_estimator.predict(X_train))
    test_accuracy = accuracy_score(y_true=y_test, y_pred=model_best_estimator.predict(X_test))

    train_precision_1 = precision_score(y_true=y_train, y_pred=model_best_estimator.predict(X_train), pos_label=1)
    test_precision_1 = precision_score(y_true=y_test, y_pred=model_best_estimator.predict(X_test), pos_label=1)

    train_recall_1 = recall_score(y_true=y_train, y_pred=model_best_estimator.predict(X_train), pos_label=1)
    test_recall_1 = recall_score(y_true=y_test, y_pred=model_best_estimator.predict(X_test), pos_label=1)

    train_f1_1 = f1_score(y_true=y_train, y_pred=model_best_estimator.predict(X_train), pos_label=1)
    test_f1_1 = f1_score(y_true=y_test, y_pred=model_best_estimator.predict(X_test), pos_label=1)

    rate_fit = (100 * (train_recall_1 - test_recall_1)).round(2)

    # Création du DataFrame de sortie
    data = {
        'Metric': ['Model', 'Best Parameters',
                   'Training Accuracy', 'Test Accuracy',
                   'Training Precision Classe 1', 'Test Precision Classe 1',
                   'Training Recall classe 1', 'Test Recall classe 1', 'Diff Rate Fit Recall',
                   'Training F1 classe 1', 'Test F1 classe 1'],
        'Value': [name_model, str(model_best_parameter),
                  100 * train_accuracy, 100 * test_accuracy,
                  100 * train_precision_1, 100 * test_precision_1,
                  100 * train_recall_1, 100 * test_recall_1, rate_fit,
                  100 * train_f1_1, 100 * test_f1_1]
    }

    summary_metric = pd.DataFrame(data)
    summary_metric.columns = summary_metric.iloc[0]
    summary_metric = summary_metric[1:]
    
    # Exportation du DataFrame en CSV
    summary_metric.to_csv(f"./data/{name_model}.csv", sep=";", index=False)
    
    # Affichage du DataFrame
    display(summary_metric)

def calculate_metrics_w_seuil_proba(X_train, y_train, X_test, y_test, grid, name_model, seuil=0.5):
    # Obtenez les probabilités prédites pour la classe positive (1)
    model_best_estimator = grid.best_estimator_
    model_best_parameter = grid.best_params_
    y_prob = model_best_estimator.predict_proba(X_test)[:, 1]

    # Prédictions avec un seuil personnalisé
    y_pred = (y_prob >= seuil).astype(int)

    # Évaluez les performances du modèle sur les données de test
    test_acc = accuracy_score(y_true=y_test, y_pred=y_pred)
    test_precision_1 = precision_score(y_true=y_test, y_pred=y_pred, pos_label=1)
    test_recall_1 = recall_score(y_true=y_test, y_pred=y_pred, pos_label=1)
    test_f1_1 = f1_score(y_true=y_test, y_pred=y_pred, pos_label=1)

    # Évaluez les performances du modèle sur les données d'entraînement
    y_train_pred = model_best_estimator.predict(X_train)
    train_acc = accuracy_score(y_true=y_train, y_pred=y_train_pred)
    train_precision_1 = precision_score(y_true=y_train, y_pred=y_train_pred, pos_label=1)
    train_recall_1 = recall_score(y_true=y_train, y_pred=y_train_pred, pos_label=1)
    train_f1_1 = f1_score(y_true=y_train, y_pred=y_train_pred, pos_label=1)

    # Calcul du différentiel de rappel
    rate_fit = 100 * (train_recall_1 - test_recall_1)

    # Création du DataFrame
    data = {
        'Metric': ['Model', 'Best Parameters',
                   'Training Accuracy', 'Test Accuracy',
                   'Training Precision Classe 1', 'Test Precision Classe 1',
                   'Training Recall classe 1', 'Test Recall classe 1', 'Diff Rate Fit Recall',
                   'Training F1 classe 1', 'Test F1 classe 1'],
        'Value': [name_model, str(model_best_parameter),
                  100 * train_acc, 100 * test_acc,
                  100 * train_precision_1, 100 * test_precision_1,
                  100 * train_recall_1, 100 * test_recall_1, rate_fit,
                  100 * train_f1_1, 100 * test_f1_1]
    }

    summary_metric = pd.DataFrame(data)
    summary_metric.columns = summary_metric.iloc[0]
    summary_metric = summary_metric[1:]
    
    # Exportation du DataFrame en CSV
    summary_metric.to_csv(f"./data/{name_model}.csv", sep=";", index=False)
    
    # Affichage du DataFrame
    display(summary_metric)

    # Afficher la différence de recall
    print(f"→ Différence de recall train et test sur {name_model} : ", rate_fit)
    
    return summary_metric

def round_numeric_values(x):
    try:
        return round(float(x), 4)
    except ValueError:
        return x
    
def synthese_metric(directory='./data/'):
    # List all CSV files in the directory
    csv_files = [file for file in os.listdir(directory) if file.endswith('.csv')]
    
    # Initialize an empty DataFrame for merging
    merged_df = pd.DataFrame()
    
    # Merge DataFrames one by one
    for file in csv_files:
        filepath = os.path.join(directory, file)
        df = pd.read_csv(filepath, sep=";")
        
        # Rename columns except for the first DataFrame
        if merged_df.empty:
            merged_df = df
        else:
            # Perform merge on 'Metric' column
            merged_df = pd.merge(merged_df, df, on='Model')
                                #  suffixes=('', f'_{file.split(".")[0]}'))
    
    # Remplacer les noms des colonnes par la première occurrence de chaque colonne
    # merged_df.columns = merged_df.iloc[0]

    # # Supprimer la première ligne car elle est maintenant redondante
    # merged_df = merged_df[1:].reset_index(drop=True)

    for col in merged_df.columns[1:]:
        merged_df[col] = merged_df[col].apply(round_numeric_values)

    # Exporter la synthese du model dans Input
    merged_df.to_csv("./Input/Synthese_Model.csv",sep=";",index=False, decimal=",")
    
    return merged_df

    