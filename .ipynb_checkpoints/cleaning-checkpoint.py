import pandas as pd
import re


# On charge le fichier original
df = pd.read_csv("train.csv", low_memory=False)

print("Shape avant nettoyage :", df.shape)


# ===========================================================
# 1  Supprimer les lignes dupliquees
# ===========================================================

df = df.drop_duplicates()
print("\nDoublons supprimes")
print("Shape apres suppression des doublons :", df.shape)


# ===========================================================
# 2  Nettoyer les colonnes avec caracteres parasites
# On enleve les "_" et on convertit en float
# ===========================================================

df['Annual_Income'] = df['Annual_Income'].astype(str).str.replace('_', '', regex=False)
df['Annual_Income'] = pd.to_numeric(df['Annual_Income'], errors='coerce')

df['Outstanding_Debt'] = df['Outstanding_Debt'].astype(str).str.replace('_', '', regex=False)
df['Outstanding_Debt'] = pd.to_numeric(df['Outstanding_Debt'], errors='coerce')

df['Amount_invested_monthly'] = df['Amount_invested_monthly'].astype(str).str.replace('_', '', regex=False)
df['Amount_invested_monthly'] = pd.to_numeric(df['Amount_invested_monthly'], errors='coerce')

df['Monthly_Balance'] = df['Monthly_Balance'].astype(str).str.replace('_', '', regex=False)
df['Monthly_Balance'] = pd.to_numeric(df['Monthly_Balance'], errors='coerce')

df['Num_of_Loan'] = df['Num_of_Loan'].astype(str).str.replace('_', '', regex=False)
df['Num_of_Loan'] = pd.to_numeric(df['Num_of_Loan'], errors='coerce')

print("\ncolonnes nettoyees et converties en float")
print(df[['Annual_Income', 'Outstanding_Debt', 'Amount_invested_monthly',
          'Monthly_Balance', 'Num_of_Loan']].dtypes)


# ===========================================================
# 3 Corriger les valeurs aberrantes
# ===========================================================

# Age : on garde seulement les valeurs entre 18 et 100
# D'abord on nettoie les "_" eventuels dans Age aussi
df['Age'] = df['Age'].astype(str).str.replace('_', '', regex=False)
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')

# On remplace par NaN tout ce qui n'est pas entre 18 et 100
df['Age'] = df['Age'].where((df['Age'] >= 18) & (df['Age'] <= 100))

print("\nEtape 13a terminee : Age corrige (entre 18 et 100)")
print("Min Age :", df['Age'].min(), "| Max Age :", df['Age'].max())

# Num_Bank_Accounts : les valeurs negatives n'ont pas de sens, on les met en NaN
df['Num_Bank_Accounts'] = df['Num_Bank_Accounts'].where(df['Num_Bank_Accounts'] >= 0)

print("\nEtape 13b terminee : valeurs negatives de Num_Bank_Accounts remplacees par NaN")
print("Min Num_Bank_Accounts :", df['Num_Bank_Accounts'].min())


# ===========================================================
# 4  Imputer les valeurs manquantes
#
# Justification :
# - On utilise la MEDIANE pour les colonnes numeriques car elle est
#   peu sensible aux valeurs extremes (contrairement a la moyenne).
# - On utilise le MODE (valeur la plus frequente) pour les colonnes
#   categorielles car la mediane n'a pas de sens sur du texte.
# ===========================================================

# Colonnes numeriques : on remplace les NaN par la mediane
for colonne in df.select_dtypes(include='number').columns:
    df[colonne] = df[colonne].fillna(df[colonne].median())

# Colonnes categorielles (texte) : on remplace les NaN par le mode
for colonne in df.select_dtypes(include='object').columns:
    df[colonne] = df[colonne].fillna(df[colonne].mode()[0])

print("\nValeurs manquantes imputees")
print("Valeurs manquantes restantes :", df.isnull().sum().sum())


# ===========================================================
# 5 Extraire un nombre de mois depuis Credit_History_Age
# ===========================================================

def convertir_en_mois(valeur):
    if pd.isnull(valeur):
        return None

    # On cherche le nombre d'annees dans le texte
    annees_trouvees = re.search(r'(\d+)\s*Years?', str(valeur))
    if annees_trouvees:
        annees = int(annees_trouvees.group(1))
    else:
        annees = 0

    # On cherche le nombre de mois dans le texte
    mois_trouves = re.search(r'(\d+)\s*Months?', str(valeur))
    if mois_trouves:
        mois = int(mois_trouves.group(1))
    else:
        mois = 0

    total_mois = annees * 12 + mois
    return total_mois


df['Credit_History_Age'] = df['Credit_History_Age'].apply(convertir_en_mois)

print("\nCredit_History_Age converti en mois")
print(df['Credit_History_Age'].head(10))


# ===========================================================
# EXPORT FINAL
# ===========================================================

df.to_csv("data/train_clean.csv", index=False)
print("\nFichier exporte avec succes dans data/train_clean.csv")
print("Shape final :", df.shape)
