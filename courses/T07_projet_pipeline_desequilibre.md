# PROJET ML : PIPELINE DE CLASSIFICATION SUR DONNÉES DÉSÉQUILIBRÉES — F1 & AUC À LA MAIN (CALCULS DÉTAILLÉS)

**Notebook T07 · Applications en science des données** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : construire et valider de bout en bout un pipeline de classification sur des données déséquilibrées, en recalculant chaque métrique à la main puis en la confrontant à scikit-learn. Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

---

## Étape 1 : Le pipeline régressif de référence (P1)

Mise en bouche régressive (pipeline complet sur des loyers simulés) : prix = 20 000·surface − 1 500·âge + 8 000·pièces + N(0, 30 000), n = 500, split 70/30 (seed 5), StandardScaler ajusté **sur le train seul**, régression linéaire.

**Résultats sur le test :**

- RMSE = **31 396** — cohérent : le plan d'expérience contient un bruit irréductible σ ≈ 30 000, aucune méthode ne fera mieux.
- R² = **0,9987** — la variance expliquée est proche du plafond fixé par le bruit.

**R² recalculé à la main** (définition, sans sklearn) :

- R² = 1 − SSE/SST = 1 − Σ(yᵢ−ŷᵢ)² / Σ(yᵢ−ȳ)² = **0,9987** ✓ (identique à `r2_score` à 1e-12 près)

---

## Étape 2 : Validation 5-fold — l'estimation honnête (P2)

Cible non linéaire : y = sin(6πx) + N(0, 0,1) sur x ~ U(0,1), n = 300 (seed 101). Régression linéaire en **5-fold cross-validation** : chaque pli sert une fois au test, les 4 autres à l'entraînement, puis on moyenne les R².

- R² (5 plis) = **0,097 ± 0,057** → le modèle **sous-apprend** : aucune droite ne suit un sinus. Diagnostic de biais pur (les deux courbes train/valid sont basses et proches).
- Contre-épreuve du notebook : une forêt aléatoire sur les mêmes données atteint R² = 0,970 ± 0,005 — c'est la **capacité du modèle** qui manquait, pas les données.

---

## Étape 3 : Fabriquer le sur-apprentissage (P3)

Cible : y = cos(x) + N(0, 0,1), x ~ U(−3, 3), n = 100, split 70/30 (seed 102). Polynômes de degré 1, 3, 8, 20 :

| Degré | R² train | R² test | Lecture |
|---|---|---|---|
| 1 | 0,018 | −0,064 | trop rigide : **biais** |
| 3 | 0,935 | 0,926 | bon ajustement |
| 8 | 0,977 | 0,978 | optimal |
| 20 | 0,837 | **−2,300** | épouse le bruit : **variance** |

**Lecture du degré 20 :** R² test = −2,3 signifie SSE > SST — le modèle est **pire que prédire la moyenne** sur le test, tout en restant bon sur le train. L'écart train−test (0,837 − (−2,300) = 3,14) est le signal d'alarme du sur-apprentissage.

---

## Étape 4 : La matrice de confusion, entièrement à la main (P4)

12 cas, 4 réellement positifs :

- y = (1,1,1,1, 0,0,0,0,0,0,0,0) ; prédit = (1,1,0,1, 0,0,1,0,0,0,0,0)

**Comptage des quatre cellules :**

- TP = 3 (les 3 premiers positifs bien déclarés)
- FP = 1 (le 7ᵉ cas, négatif, déclaré positif)
- FN = 1 (le 3ᵉ positif manqué)
- TN = 7

**Métriques :**

- Accuracy = (TP+TN)/12 = 10/12 = **0,8333**
- Précision = TP/(TP+FP) = 3/4 = **0,75** — « 75 % de mes alertes étaient justes »
- Rappel = TP/(TP+FN) = 3/4 = **0,75** — « j'ai rattrapé 75 % des positifs »

---

## Étape 5 : Audit d'équité du décideur (P5)

Le classifieur est « précis en global » — mais par groupe ?

- Groupe 0 : décisions favorables = (1,1,1,1) → taux = **1,00**
- Groupe 1 : décisions favorables = (1,1,0,0) → taux = **0,50**

Écart = **0,50** : le décideur favorise systématiquement le groupe 0. Une accuracy globale élevée ne détecte **pas** ce biais — d'où l'audit par groupe avant déploiement (parité démographique, égalité des faux positifs).

---

## Étape 6 : Choisir le bon modèle — Occam statistique (P6)

Vraie relation **linéaire** : y = 3x + 2 + N(0, 0,05), n = 200 (seed 103), split 70/30.

- Régression linéaire : R² test = **0,9960**
- Arbre de décision : R² test = **0,9899**

À performances proches, le modèle simple gagne : moins de variance, interprétable, moins de risque de sur-apprendre hors domaine. Le tableau « situation → méthode » (P6 du notebook) guide ce choix.

---

## Étape 7 : L'exemple intégrateur — F1 et AUC à la main sur données déséquilibrées (P7)

### 7a — Métriques hors pipeline, calculées sur papier

Confusion : TP = 80, FP = 10, FN = 5, TN = 105.

- Précision = 80/(80+10) = 80/90 = **8/9 = 0,889**
- Rappel = 80/(80+5) = 80/85 = **16/17 = 0,941**
- F1 = 2PR/(P+R) = (2 × 8/9 × 16/17)/(8/9 + 16/17) = (256/153)/(280/153) = 256/280 = **0,914**
- Identité de contrôle : F1 = 2TP/(2TP+FP+FN) = 160/(160+10+5) = 160/175 = **0,914** ✓

**AUC au sens « qualité du classement »** : étiquettes y = (1,0,1,0,1,0,1,0), scores s = (0,9, 0,2, 0,8, 0,1, 0,7, 0,3, 0,4, 0,5). Positifs : {0,9 ; 0,8 ; 0,7 ; 0,4} ; négatifs : {0,2 ; 0,1 ; 0,3 ; 0,5} — 16 couples.

- 0,9 gagne ses 4 duels ; 0,8 gagne ses 4 ; 0,7 gagne ses 4
- 0,4 gagne contre 0,2 ; 0,1 ; 0,3 mais perd contre 0,5 → 3
- AUC = (gagnées + 0,5·ex-aequo)/(4×4) = 15/16 = **0,9375**

Contrôle scikit-learn : `roc_auc_score(y, s)` = **0,9375** ✓ (aucun ex-aequo ici).

### 7b — Le pipeline complet sur données déséquilibrées (seed 707)

Données : classe minoritaire 25 % (100 vs 300 ; deux nuages gaussiens N(0,1) vs N(2,4,1)), split 70/30 **stratifié**.

1. **Arbre non contrainte** : accuracy train = **1,000** → il mémorise (sur-apprentissage en embuscade, cf. Étape 3).
2. **Logistique** — métriques recalculées à la main sur le test puis comparées à sklearn (asserts `np.isclose` passés) :
   - Accuracy = **0,950** ; F1 manuel = F1 sklearn = **0,967** ; AUC manuel (pairs wins sur `decision_function`) = AUC sklearn = **0,995**
3. **Garde d'équilibre** : classifieur « majorité » (`DummyClassifier`) → accuracy = **0,750** = le plancher à battre.

**Conclusion du projet :** 0,950 > 0,750 + 0,05 — la logistique bat la majorité, et F1 = 0,967 / AUC = 0,995 confirment sans se fier à l'accuracy. Pipeline complet : P1 (fuites évitées) → P2 (CV honnête) → P3 (sur-apprentissage repéré) → P4 (métriques à la main) → P5 (audit d'équité) → P6 (choix du modèle) → P7 (décision sur données déséquilibrées).
