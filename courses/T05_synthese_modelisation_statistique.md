# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Modélisation statistique (T05)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 5 (Modélisation statistique), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

---

## P1 · Distribution d'échantillonnage

### 1. À quoi ça sert ?

Comprendre que la statistique elle-même a une loi. Si `X ~ (μ, σ²)` et que `X₁…Xₙ` sont i.i.d., la moyenne d'échantillon X̄ = (1/n) ΣXᵢ est une variable aléatoire : c'est ce qui fonde toute l'inférence (T06) et les intervalles de confiance (P4).

### 2. Calcul manuel

- E[X̄] = μ
- Var(X̄) = σ²/n, donc erreur standard SE = σ/√n
- Conséquence clé : l'erreur diminue en **1/√n** — diviser l'erreur par 2 exige **4×** plus de données.
- Référence vérifiée : pour X ~ N(5, 2²), n = 100 → Var(X̄) = 4/100 = **0,04**.

### 3. Code Python

```python
import numpy as np
mu, sigma, n = 10.0, 3.0, 25
rng = np.random.default_rng(0)
means = np.array([rng.normal(mu, sigma, n).mean() for _ in range(2000)])
# moyenne des X̄ ≈ mu ; SD des X̄ ≈ sigma/√n = 0.6
```

---

## P2 · Théorème de la Limite Centrale (TCL)

### 1. À quoi ça sert ?

Le théorème le plus important de la statistique : la moyenne d'échantillons devient **normale** quelle que soit la loi de départ (v.a. i.i.d., variance finie). Justifie les IC (P4), les tests z (T06) et le bruit gaussien des réseaux de neurones.

### 2. Calcul manuel

Z_n = (X̄ − μ)/(σ/√n) → N(0,1) quand n → ∞, avec une vitesse de convergence en O(1/√n).

Référence vérifiée : population N(100, 15), n = 9 → X̄ ~ N(100, 5²) ;
P(X̄ > 105) = 1 − Φ((105−100)/5) = 1 − Φ(1) = 1 − 0,8413 = **0,1587**.

### 3. Code Python

```python
from scipy import stats
p = 1 - stats.norm.cdf(105, loc=100, scale=15/3)   # 0.1587
# Le TCL vaut même hors normalité : moyenne de 30 U(0,1) standardisée
# -> E[Z] ≈ 0, Var[Z] ≈ 1, Shapiro-Wilk p ≈ 0.85 (compatible normalité)
```

---

## P3 · Estimation — biais & variance d'un estimateur

### 1. À quoi ça sert ?

Comparer deux règles d'estimation d'un même paramètre. Un bon estimateur est **sans biais** (E[θ̂] = θ) et **efficient** (variance minimale parmi les sans-biais).

### 2. Calcul manuel

- Biais(θ̂) = E[θ̂] − θ
- MSE(θ̂) = Biais² + Var(θ̂)
- Référence vérifiée (σ² = 1) : Var(X̄, n = 25) = 1/25 = **0,04** ; Var((X₁+X₂)/2) = (1/4)(1+1) = **0,5**. Les deux sont sans biais, mais la moyenne sur 25 est **12,5×** plus précise.

### 3. Code Python

```python
import numpy as np
mu, sigma = 10.0, 3.0
rng = np.random.default_rng(1)
vals_mean = np.array([rng.normal(mu, sigma, 25).mean() for _ in range(20000)])
vals_first = np.array([rng.normal(mu, sigma, 1)[0] for _ in range(20000)])
# bias(mean) ≈ 0, var ≈ 0.36 (= σ²/n) ; bias(first) ≈ 0, var ≈ 9.0 (= σ²)
```

---

## P4 · Intervalles de confiance (IC)

### 1. À quoi ça sert ?

Quantifier l'incertitude d'une estimation. Interprétation correcte (piège n°1 à l'examen) : si on répétait l'expérience 100 fois, **95 des intervalles** contiendraient le vrai paramètre. Le paramètre est **fixé** — c'est l'intervalle qui varie.

### 2. Calcul manuel

- Variance connue : IC = X̄ ± z₀,₉₇₅ · σ/√n avec z₀,₉₇₅ = 1,96
- Variance inconnue : IC = X̄ ± t₀,₉₇₅,df · s/√n avec df = n−1 (t plus large que z)
- Proportion : IC = p̂ ± 1,96·√(p̂(1−p̂)/n)
- Référence vérifiée : n = 100, p̂ = 0,60 → SE = √(0,6·0,4/100) = 0,0490 → IC95 = **[0,5040 ; 0,6960]**.

### 3. Code Python

```python
import numpy as np
from scipy import stats
se = np.sqrt(0.6 * 0.4 / 100)
lo, hi = 0.6 - 1.96*se, 0.6 + 1.96*se          # [0.5040, 0.6960]
t975 = stats.t.ppf(0.975, df=59)               # 2.0010 > z = 1.9600
```

---

## P5 · Régression linéaire, corrélation & R²

### 1. À quoi ça sert ?

Ajuster une relation linéaire y = β₀ + β₁x + ε par moindres carrés, mesurer la force de la liaison (r) et la fraction de variance expliquée (R²).

### 2. Calcul manuel

- β₁ = S_xy/S_xx = Σ(xᵢ−x̄)(yᵢ−ȳ) / Σ(xᵢ−x̄)² ; β₀ = ȳ − β₁x̄
- Multiple : β̂ = (XᵀX)⁻¹Xᵀy (système normal, cf. T01)
- R² = 1 − SSE/SST ; en régression simple **R² = r²**
- Références vérifiées : points (0,1), (1,3), (2,5), (3,7), (4,9) → S_xy = 20, S_xx = 10 → β₁ = **2**, β₀ = **1** (droite exacte, R² = 1). Pour x = (1,2,3,4), y = (2,1,4,3) → r = **0,6**, r² = **0,36**.
- Pièges : r ≠ causalité ; r sensible aux outliers ; r = 0 n'est **pas** l'indépendance (cf. relation en U).

### 3. Code Python

```python
import numpy as np
from sklearn import linear_model as lm
x = np.array([0., 1, 2, 3, 4]); y = np.array([1., 3, 5, 7, 9])
beta1 = ((x - x.mean())*(y - y.mean())).sum() / ((x - x.mean())**2).sum()
beta0 = y.mean() - beta1 * x.mean()             # beta1 = 2.0, beta0 = 1.0
r = np.corrcoef([1., 2, 3, 4], [2., 1, 4, 3])[0, 1]   # r = 0.6
```

---

## P6 · Régression linéaire bayésienne *(MML ch. 9.3)*

### 1. À quoi ça sert ?

Traiter les poids w comme aléatoires : le prior gaussien w ~ N(0, α⁻¹I) équivaut à une **régularisation Ridge**, le posterior donne une **incertitude prédictive** qui croît loin des données, et le MLE correspond au cas prior uniforme (α → 0).

### 2. Calcul manuel

Avec prior w ~ N(0, α⁻¹I) et bruit y = Xw + ε, ε ~ N(0, β⁻¹I) :

- S_N⁻¹ = αI + βXᵀX
- m_N = S_N(αm₀ + βXᵀy)
- Prédiction : y* | x*, D ~ N(m_Nᵀx*, 1/β + x*ᵀS_Nx*)

Références vérifiées : pour Y = X², X ~ N(0,1) (changement de variable) → E[Y] = **1**, Var[Y] = μ₄ − μ₂² = 3 − 1 = **2**. Avec un prior faible (α = 0,01) le posterior reproduit l'OLS ; avec un prior fort (α = 1000) β̂ est tiré vers 0 (Ridge extrême).

### 3. Code Python

```python
import numpy as np
def bayes_linear_reg(X, y, alpha, beta, m0=None):
    m0 = np.zeros(X.shape[1]) if m0 is None else m0
    S0_inv = alpha * np.eye(X.shape[1])
    S_N_inv = S0_inv + beta * (X.T @ X)
    S_N = np.linalg.inv(S_N_inv)
    m_N = S_N @ (S0_inv @ m0 + beta * (X.T @ y))
    return m_N, S_N
# prior faible (alpha=0.1) : beta_bayes ≈ OLS ; prior fort (alpha=1000) : tire vers 0
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Distribution d'échantillonnage** | la statistique elle-même a une loi (d'où l'incertitude) ; SE = σ/√n |
| **2 · TCL** | n grand → X̄ ≈ normale, quelle que soit la loi de départ |
| **3 · Estimation** | biais (justesse) vs variance (précision) ; MSE = biais² + variance |
| **4 · Intervalles de confiance** | 95 % = taux de couverture sur répétition, pas « proba que μ soit dedans » |
| **5 · Régression, corrélation & R²** | β̂ = (XᵀX)⁻¹Xᵀy ; en simple R² = r² ; r ≠ causalité |
| **6 · Régression bayésienne** | prior gaussien = Ridge ; posterior N(m_N, S_N) ; incertitude prédictive |

**Réflexe examen :** régression simple → R² = corr², et le prior faible du modèle bayésien reproduit l'OLS. Voir `T05_projet_droite_trois_regards.md` pour le cas d'étude complet calculé pas à pas.
