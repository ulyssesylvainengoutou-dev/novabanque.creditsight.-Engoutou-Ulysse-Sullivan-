import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ===========================================================
# 1 Recharger le modèle déjà entraîné
# ===========================================================

modele = joblib.load("models/credit_model.pkl")
print("Modèle rechargé")


# ===========================================================
# 2 Charger les données et refaire le même nettoyage
# que dans modelling.py
# ===========================================================

df = pd.read_csv("data/train_clean.csv")

# On sépare X et y comme avant
X = df.drop(columns=['Credit_Score'])
y = df['Credit_Score']

# On encode y de la même façon
encodeur_y = LabelEncoder()
y_encode = encodeur_y.fit_transform(y)

# On enlève les mêmes colonnes inutiles
X = X.drop(columns=['Name', 'SSN'], errors='ignore')

# On convertit les mêmes colonnes mal typées
X['Age'] = pd.to_numeric(X['Age'], errors='coerce')
X['Age'] = X['Age'].fillna(X['Age'].median())

X['Num_of_Delayed_Payment'] = pd.to_numeric(X['Num_of_Delayed_Payment'], errors='coerce')
X['Num_of_Delayed_Payment'] = X['Num_of_Delayed_Payment'].fillna(X['Num_of_Delayed_Payment'].median())

X['Changed_Credit_Limit'] = pd.to_numeric(X['Changed_Credit_Limit'], errors='coerce')
X['Changed_Credit_Limit'] = X['Changed_Credit_Limit'].fillna(X['Changed_Credit_Limit'].median())

# On encode les colonnes texte restantes
X = pd.get_dummies(X)

# On refait exactement la même séparation train/test (même random_state)
# pour retomber sur le même X_test que dans modelling.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encode, test_size=0.2, random_state=42
)

# On refait la même normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("preprocessing refait à l'identique")


# ===========================================================
# 3 Sélectionner les 5 premières lignes de X_test
# ===========================================================

X_5_lignes = X_test[:5]
y_5_lignes_reel = y_test[:5]

print("\n5 premières lignes sélectionnées")


# ===========================================================
# 4 Afficher valeur réelle, valeur prédite et probabilités
# ===========================================================

y_5_lignes_predit = modele.predict(X_5_lignes)
probabilites = modele.predict_proba(X_5_lignes)

print("\nERésultats pour les 5 premières lignes :\n")

for i in range(5):
    valeur_reelle = encodeur_y.classes_[y_5_lignes_reel[i]]
    valeur_predite = encodeur_y.classes_[y_5_lignes_predit[i]]

    proba_good = probabilites[i][0]
    proba_poor = probabilites[i][1]
    proba_standard = probabilites[i][2]

    print("Ligne", i)
    print("  Valeur réelle  :", valeur_reelle)
    print("  Valeur prédite :", valeur_predite)
    print("  Probabilité Good     :", round(proba_good, 4))
    print("  Probabilité Poor     :", round(proba_poor, 4))
    print("  Probabilité Standard :", round(proba_standard, 4))
    print("")
