"""
EXPLORATION.PY - Premiere analyse du dataset train.csv

Les 3 observations les plus importantes :
1. Le dataset contient un grand nombre de lignes avec des valeurs manquantes
   sur plusieurs colonnes (notamment Credit_History_Age, Monthly_Inhand_Salary).
2. Plusieurs colonnes censees etre numeriques (Annual_Income, Outstanding_Debt...)
   sont stockees en texte a cause de caracteres parasites comme le underscore "_".
3. La variable cible Credit_Score est desequilibree : la categorie Standard
   est largement majoritaire par rapport a Good et Poor.
"""

import pandas as pd
import matplotlib.pyplot as plt


# On charge le fichier original
df = pd.read_csv("train.csv", low_memory=False)


# ===========================================================
# 1 Shape, dtypes, 5 premieres lignes
# ===========================================================

print("\nShape du dataset :", df.shape)

print("\nTypes de chaque colonne (dtypes) :")
print(df.dtypes)

print("\n5 premieres lignes :")
print(df.head())


# ===========================================================
# 2 Statistiques descriptives sur les colonnes numeriques
# ===========================================================

print("\nStatistiques descriptives (colonnes numeriques) :")
print(df.describe())


# ===========================================================
# 3 Valeurs manquantes par colonne, triees par ordre decroissant
# ===========================================================

valeurs_manquantes = df.isnull().sum()
valeurs_manquantes_triees = valeurs_manquantes.sort_values(ascending=False)

print("\nValeurs manquantes par colonne (ordre decroissant) :")
print(valeurs_manquantes_triees)


# ===========================================================
# 4 Compter les doublons
# ===========================================================

nombre_doublons = df.duplicated().sum()
print("\nNombre de lignes dupliquees :", nombre_doublons)


# ===========================================================
# 5 Analyser la variable cible Credit_Score
# ===========================================================

repartition_credit_score = df['Credit_Score'].value_counts()
print("\nRepartition de Credit_Score :")
print(repartition_credit_score)

# On trace un graphique en barres de cette repartition
plt.figure(figsize=(8, 6))
repartition_credit_score.plot(kind='bar', color=['orange', 'green', 'red'])
plt.title("Repartition de la variable Credit_Score")
plt.xlabel("Credit Score")
plt.ylabel("Nombre de clients")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/repartition_credit_score.png")
plt.close()

print("\nGraphique sauvegarde dans figures/repartition_credit_score.png")
