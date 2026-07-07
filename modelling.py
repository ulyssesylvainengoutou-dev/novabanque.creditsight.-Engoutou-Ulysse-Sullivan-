import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# On charge le fichier nettoyé
df = pd.read_csv("data/train_clean.csv")
print("Dataset chargé. Shape :", df.shape)


# ===========================================================
# 1 Séparer les features (X) et la cible (y)
# ===========================================================

X = df.drop(columns=['Credit_Score'])   # toutes les colonnes sauf Credit_Score
y = df['Credit_Score']                  # uniquement la colonne Credit_Score

print("X shape :", X.shape)
print("y shape :", y.shape)


# ===========================================================
# 2: Encoder y avec LabelEncoder
# ===========================================================

# LabelEncoder transforme le texte (Good/Standard/Poor) en chiffres (0/1/2)
encodeur_y = LabelEncoder()
y_encode = encodeur_y.fit_transform(y)

print("Classes trouvées :", encodeur_y.classes_)


# ===========================================================
# 3 Encoder les variables catégorielles de X
# ===========================================================

# On enlève les colonnes Name et SSN car elles ont trop de valeurs différentes
# (elles ne sont pas utiles pour la prédiction)
X = X.drop(columns=['Name', 'SSN'], errors='ignore')

# Certaines colonnes sont stockées comme du texte alors qu'elles sont numériques
# On les convertit en nombre
X['Age'] = pd.to_numeric(X['Age'], errors='coerce')
X['Age'] = X['Age'].fillna(X['Age'].median())

X['Num_of_Delayed_Payment'] = pd.to_numeric(X['Num_of_Delayed_Payment'], errors='coerce')
X['Num_of_Delayed_Payment'] = X['Num_of_Delayed_Payment'].fillna(X['Num_of_Delayed_Payment'].median())

X['Changed_Credit_Limit'] = pd.to_numeric(X['Changed_Credit_Limit'], errors='coerce')
X['Changed_Credit_Limit'] = X['Changed_Credit_Limit'].fillna(X['Changed_Credit_Limit'].median())

# get_dummies transforme les colonnes texte restantes en colonnes 0/1
X = pd.get_dummies(X)

print("X shape après encodage :", X.shape)


# ===========================================================
# 4 Séparer en train et test (80% / 20%)
# ===========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encode, test_size=0.2, random_state=42
)

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)


# ===========================================================
# 5 : Normaliser avec StandardScaler
# ===========================================================

scaler = StandardScaler()

# On apprend la normalisation seulement sur X_train (fit_transform)
X_train = scaler.fit_transform(X_train)

# On applique la même normalisation sur X_test (transform seulement)
X_test = scaler.transform(X_test)

print("\nNormalisation appliquée")


# ===========================================================
# 6 Entraîner le modèle LogisticRegression
# ===========================================================

modele = LogisticRegression(max_iter=1000, random_state=42)
modele.fit(X_train, y_train)

print("\nModèle entraîné")


# ===========================================================
# 7 Évaluer le modèle
# ===========================================================

y_predit = modele.predict(X_test)

precision = accuracy_score(y_test, y_predit)
print("\nEtape 30 terminée")
print("Accuracy :", precision)

print("\nRapport complet :")
print(classification_report(y_test, y_predit, target_names=encodeur_y.classes_))


# ===========================================================
# 8 : Matrice de confusion
# ===========================================================

matrice = confusion_matrix(y_test, y_predit)

plt.figure(figsize=(8, 6))
sns.heatmap(matrice, annot=True, fmt='d', cmap='Blues',
            xticklabels=encodeur_y.classes_,
            yticklabels=encodeur_y.classes_)
plt.title("Matrice de confusion")
plt.xlabel("Prédiction")
plt.ylabel("Réalité")
plt.savefig("figures/confusion_matrix.png")
plt.close()

print("\nMatrice de confusion sauvegardée")


# ===========================================================
# 9 Sauvegarder le modèle
# ===========================================================

joblib.dump(modele, "models/credit_model.pkl")

print("\nModèle sauvegardé dans models/credit_model.pkl")
