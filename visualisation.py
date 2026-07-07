import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

# On charge le fichier nettoyé
df = pd.read_csv("data/train_clean.csv")

# On définit une couleur pour chaque catégorie de score
couleur_good = "green"
couleur_standard = "orange"
couleur_poor = "red"


# ===========================================================
# 1 : Histogramme + KDE du revenu annuel (sur deux graphes séparés)
# ===========================================================
# On sépare le revenu annuel selon chaque catégorie
revenu_good = df[df['Credit_Score'] == 'Good']['Annual_Income']
revenu_standard = df[df['Credit_Score'] == 'Standard']['Annual_Income']
revenu_poor = df[df['Credit_Score'] == 'Poor']['Annual_Income']

fig, axes = plt.subplots(2, 1, figsize=(10, 10))

# --- Graphe 1 : Histogrammes ---
axes[0].hist(revenu_good, bins=40, alpha=0.6, color=couleur_good, density=True, label="Good")
axes[0].hist(revenu_standard, bins=40, alpha=0.6, color=couleur_standard, density=True, label="Standard")
axes[0].hist(revenu_poor, bins=40, alpha=0.6, color=couleur_poor, density=True, label="Poor")
axes[0].set_title("Histogramme du revenu annuel selon le Credit Score")
axes[0].set_xlabel("Revenu annuel")
axes[0].set_ylabel("Densité")
axes[0].legend()

# --- Graphe 2 : Courbes KDE ---
revenu_good.plot.kde(ax=axes[1], color=couleur_good, label="Good")
revenu_standard.plot.kde(ax=axes[1], color=couleur_standard, label="Standard")
revenu_poor.plot.kde(ax=axes[1], color=couleur_poor, label="Poor")
axes[1].set_title("Densité (KDE) du revenu annuel selon le Credit Score")
axes[1].set_xlabel("Revenu annuel")
axes[1].set_ylabel("Densité")
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/hist_kde_annual_income.png")
plt.show()



# ===========================================================
# 2 Boxplot Delay_from_due_date et Outstanding_Debt
# ===========================================================

plt.figure(figsize=(14, 6))

# Premier graphique : Delay_from_due_date
plt.subplot(1, 2, 1)
sns.boxplot(data=df, x='Credit_Score', y='Delay_from_due_date',
            order=["Good", "Standard", "Poor"])
plt.title("Retard de paiement par Credit Score")
plt.xlabel("Credit Score")
plt.ylabel("Jours de retard")

# Deuxième graphique : Outstanding_Debt
plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='Credit_Score', y='Outstanding_Debt',
            order=["Good", "Standard", "Poor"])
plt.title("Dette en cours par Credit Score")
plt.xlabel("Credit Score")
plt.ylabel("Dette")

plt.tight_layout()
plt.savefig("figures/boxplot_delay_debt.png")
plt.close()



# ===========================================================
# 3 Heatmap de corrélation
# ===========================================================

# On garde seulement les colonnes numériques
colonnes_numeriques = df.select_dtypes(include='number')

# On calcule la corrélation entre toutes ces colonnes
correlation = colonnes_numeriques.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Corrélation entre les variables numériques")
plt.savefig("figures/heatmap_correlation.png")
plt.close()


# Pour trouver les 3 plus fortes corrélations, on transforme le tableau en liste
correlation_liste = correlation.unstack()
correlation_liste = correlation_liste.sort_values(ascending=False)

# On enlève les corrélations d'une variable avec elle-même (qui valent toujours 1.0)
correlation_liste = correlation_liste[correlation_liste < 0.999]

print("\nLes 3 plus fortes corrélations :")
print(correlation_liste.head(3))


# ===========================================================
# 4 Scatter plot Revenu vs Dette
# ===========================================================

plt.figure(figsize=(10, 6))

plt.scatter(revenu_good, df[df['Credit_Score'] == 'Good']['Outstanding_Debt'],
            color=couleur_good, alpha=0.4, label="Good", s=10)
plt.scatter(revenu_standard, df[df['Credit_Score'] == 'Standard']['Outstanding_Debt'],
            color=couleur_standard, alpha=0.4, label="Standard", s=10)
plt.scatter(revenu_poor, df[df['Credit_Score'] == 'Poor']['Outstanding_Debt'],
            color=couleur_poor, alpha=0.4, label="Poor", s=10)

plt.title("Revenu annuel vs Dette en cours")
plt.xlabel("Revenu annuel")
plt.ylabel("Dette en cours")
plt.legend()
plt.savefig("figures/scatter_income_debt.png")
plt.close()



# ===========================================================
# 5 Barplot Payment_Behaviour vs Credit_Score
# ===========================================================

# On compte combien de Good/Standard/Poor pour chaque comportement de paiement
tableau_croise = pd.crosstab(df['Payment_Behaviour'], df['Credit_Score'])
tableau_croise = tableau_croise[["Good", "Standard", "Poor"]]

tableau_croise.plot(kind='bar', figsize=(12, 6),
                     color=[couleur_good, couleur_standard, couleur_poor])
plt.title("Répartition du Credit Score selon le comportement de paiement")
plt.xlabel("Comportement de paiement")
plt.ylabel("Nombre de clients")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("figures/barplot_credit_payment.png")




# ===========================================================
# 6 Chi2 entre Payment_of_Min_Amount et Credit_Score
# ===========================================================

# On crée un tableau croisé des deux variables
tableau_chi2 = pd.crosstab(df['Payment_of_Min_Amount'], df['Credit_Score'])

# On lance le test du chi2
chi2, p_value, ddl, valeurs_attendues = chi2_contingency(tableau_chi2)

print("\nTest du Chi2 :")
print("Chi2 =", chi2)
print("p-value =", p_value)

# On compare la p-value au seuil de 0.05
if p_value < 0.05:
    print("Conclusion : il y a un lien significatif entre les deux variables (p < 0.05)")
else:
    print("Conclusion : pas de lien significatif (p >= 0.05)")
