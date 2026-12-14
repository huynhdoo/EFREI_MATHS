# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Applications en science des données (T07)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 7 (Applications en science des données), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

---

## P1 · Pipeline de modélisation régressive (end-to-end)

### 1. À quoi ça sert ?

Assembler T01–T06 dans un vrai pipeline : **1.** données (chargement, exploration) → **2.** séparation train/test → **3.** prétraitement (fit SUR LE TRAIN SEUL) → **4.** entraînement → **5.** évaluation test (une seule fois) → **6.** déploiement.

### 2. Calcul manuel

- RMSE = √(mean((y − ŷ)²)) ; R² = 1 − SSE/SST = 1 − Σ(yᵢ−ŷᵢ)²/Σ(yᵢ−ȳ)²
- Piège n°1 — **data leakage** : StandardScaler `fit` sur le test → le modèle « voit » la moyenne du test → évaluation trop optimiste.
- Référence vérifiée (loyers simulés : prix = 20000·surface − 1500·age + 8000·pièces + N(0, 30000), n = 500, split 70/30) : RMSE = **31 396** (cohérent avec le bruit σ ≈ 30 000), R² = **0,9987**. Le calcul manuel de R² coïncide avec `r2_score` à 1e-12 près.

### 3. Code Python

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=5)
scaler = StandardScaler().fit(X_tr)              # fit SUR LE TRAIN
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
model = LinearRegression().fit(X_tr_s, y_tr)
r2_man = 1 - np.sum((y_te - model.predict(X_te_s))**2) \
           / np.sum((y_te - y_te.mean())**2)     # = r2_score(y_te, pred)
```

---

## P2 · Validation k-fold & biais-variance

### 1. À quoi ça sert ?

Le train/test split dépend de la chance de la coupe. Le **k-fold** : on coupe en k parts, on entraîne k fois (test sur la part restante), on moyenne les scores — estimation plus honnête, et le CV est lui-même un estimateur (biais-variance).

Lecture des courbes d'apprentissage : écart train/valid grand → **sur-apprentissage** ; deux courbes basses → **sous-apprentissage** ; convergence en haut → bon modèle.

### 2. Calcul manuel

Référence vérifiée : y = sin(6πx) + N(0, 0,1), n = 300, régression linéaire, 5 plis → R² = **0,097 ± 0,057** → sous-apprentissage (le modèle est trop rigide pour un sinus ; une forêt aléatoire atteint 0,970).

### 3. Code Python

```python
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(101)
X = rng.uniform(0, 1, (300, 1))
y = np.sin(6*np.pi*X[:, 0]) + rng.normal(0, 0.1, 300)
scores = cross_val_score(LinearRegression(), X, y, cv=5, scoring='r2')
# scores.mean() = 0.097 +/- 0.057  -> sous-apprend
```

---

## P3 · Sur-apprentissage explicite (biais-variance)

### 1. À quoi ça sert ?

Visualiser le **trade-off** : plus le modèle est flexible, moins de biais mais plus de variance. MSE = biais² + variance + bruit.

### 2. Calcul manuel

Polynôme de degré croissant sur y = cos(x) + N(0, 0,1), x ~ U(−3, 3), n = 100, split 70/30 (références vérifiées) :

| Degré | R² train | R² test | Diagnostic |
|---|---|---|---|
| 1 | 0,018 | −0,064 | sous-apprend (biais) |
| 3 | 0,935 | 0,926 | juste |
| 8 | 0,977 | 0,978 | optimal |
| 20 | 0,837 | **−2,300** | **sur-apprend** (variance) |

À degré 20 le modèle épouse le bruit : R² négatif = pire que prédire la moyenne. Remèdes : régulariser, simplifier, plus de données.

### 3. Code Python

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
for deg in [1, 3, 8, 20]:
    poly = PolynomialFeatures(deg)
    m = LinearRegression().fit(poly.fit_transform(Xtr), ytr)
    print(deg, m.score(poly.transform(Xtr), ytr),
              m.score(poly.transform(Xte), yte))
```

---

## P4 · Classification : métriques

### 1. À quoi ça sert ?

L'**accuracy est trompeuse** sur données déséquilibrées : si 90 % des cas sont négatifs, « toujours négatif » donne accuracy = 0,9. On utilise précision (qualité des alertes), rappel (couverture des positifs), F1 (moyenne harmonique), AUC-ROC (qualité du classement, invariant au seuil).

### 2. Calcul manuel

Référence vérifiée — matrice de confusion manuelle (12 cas, 4 positifs) : TP = **3**, FP = **1**, FN = **1**, TN = **7**.

- Accuracy = (3+7)/12 = **0,8333**
- Précision = TP/(TP+FP) = 3/4 = **0,75**
- Rappel = TP/(TP+FN) = 3/4 = **0,75**
- F1 = 2PR/(P+R) ; identité utile : F1 = 2TP/(2TP+FP+FN)

Vérification chiffrée sur l'exemple P7 : TP=80, FP=10, FN=5 → P = 8/9 = 0,889 ; R = 16/17 = 0,941 ; F1 = **0,914**.

### 3. Code Python

```python
import numpy as np
y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
yp = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
TP = ((y == 1) & (yp == 1)).sum(); FP = ((y == 0) & (yp == 1)).sum()
FN = ((y == 1) & (yp == 0)).sum(); TN = ((y == 0) & (yp == 0)).sum()
acc, prec, rec = (TP+TN)/len(y), TP/(TP+FP), TP/(TP+FN)   # 0.8333, 0.75, 0.75
```

---

## P5 · Biais & considérations éthiques

### 1. À quoi ça sert ?

Un modèle n'est bon que par ses données. Trois biais classiques : **sélection** (échantillon non représentatif), **historique** (les données encodent des discriminations passées), **mesure** (variable cible mal définie). Vérifications avant déploiement : couverture des groupes dans le test, équité (parité démographique, égalité des faux positifs par groupe), sensibilité aux extrêmes.

### 2. Calcul manuel

Références vérifiées :

- Biais de sélection : modèle entraîné sur x > 0 seulement (vrai = sin(x)) → RMSE sur la région non vue (x < 0) = **2,415** — biais systématique invisible sur le train.
- Biais d'un décideur : taux de décision favorable = **1,00** (groupe 0) vs **0,50** (groupe 1) → écart de **0,50** : décideur biaisé même si « précis » en global.

### 3. Code Python

```python
import numpy as np
gr = np.array([0, 0, 0, 0, 1, 1, 1, 1])
dec = np.array([1, 1, 1, 1, 1, 1, 0, 0])
m0, m1 = dec[:4].mean(), dec[4:].mean()          # 1.00 vs 0.50 -> biais 0.50
```

---

## P6 · Tableau récapitulatif — choisir la bonne méthode

### 1. À quoi ça sert ?

Aiguille décisionnelle « situation → méthode », synthèse transversale de T01–T07.

### 2. Le tableau

| Situation | Méthode |
|---|---|
| n grand, x ~ normale | tests paramétriques (z, t) |
| n petit / non normal | tests non paramétriques |
| 3+ groupes (moyennes) | ANOVA + Tukey |
| indépendance (catégories) | chi-deux |
| prédiction continue | régression (linéaire, arbres, forêt) |
| prédiction binaire | régression logistique / arbres |
| données déséquilibrées | F1, AUC (pas l'accuracy) |
| sur-apprentissage | régularisation, plus de données |
| biais d'échantillonnage | stratification, vérif couverture |

### 3. Référence vérifiée

Relation linéaire + bruit faible (y = 3x + 2 + N(0, 0,05), n = 200) : R² test **linéaire = 0,9960** > arbre = 0,9899 — quand la vraie forme est linéaire, le modèle simple généralise mieux (Occam statistique).

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Pipeline régressif** | nettoyage → features → modèle → évaluation, dans cet ordre ; jamais de leakage |
| **2 · Validation k-fold** | estimation honnête de la perf ; le CV est lui-même un estimateur |
| **3 · Sur-apprentissage** | train ↑ pendant que test ↓ = overfit ; régulariser ou simplifier |
| **4 · Métriques de classification** | matrice de confusion → précision, rappel, F1 ; AUC = qualité du ranking |
| **5 · Biais & éthique** | biais d'échantillonnage ≠ biais statistique ; vérifier la couverture des groupes |
| **6 · Choisir la méthode** | le tableau de décision (situation → méthode) |

**Réflexe examen :** sur données déséquilibrées, l'accuracy est un leurre — toujours la comparer à un classifieur « majorité » et regarder F1/AUC. Voir `T07_projet_pipeline_desequilibre.md` pour le cas d'étude complet calculé pas à pas.
