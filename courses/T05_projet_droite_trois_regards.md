# PROJET ML : ESTIMATION D'UNE DROITE — « UNE DROITE, TROIS REGARDS » (CALCULS DÉTAILLÉS)

**Notebook T05 · Modélisation statistique** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : on observe un nuage de points généré par le modèle y = 2x + 1 + ε et on l'estime par trois lectures successives — fréquentiste (distribution d'échantillonnage, IC), corrélation (R²) et bayésienne (prior Ridge). Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

**Données de l'étude (P7 du notebook, générateur ensemencé seed 705) :** n = 120, x ~ U(0, 5), y = 2x + 1 + N(0, 1).

---

## Étape 1 : La moyenne a sa propre loi (P1)

On travaille d'abord sur un cas simple : X ~ N(5, 2²), échantillons de taille n = 100.

**Paramètres de la distribution d'échantillonnage de X̄ :**

- E[X̄] = μ = 5
- Var(X̄) = σ²/n = 4/100 = **0,04**, soit SE = √0,04 = **0,2**

Lecture : répéter le tirage de 100 observations donne des moyennes qui « tournent » autour de 5 avec un écart-type de 0,2 — jamais la moyenne exacte. C'est cette dispersion qui rend l'incertitude (P4) nécessaire.

---

## Étape 2 : Le TCL transforme tout en normale (P2)

Population N(100, 15), échantillon de taille n = 9. Question : quelle est la probabilité que la moyenne d'échantillon dépasse 105 ?

**Standardisation :**

- SE = σ/√n = 15/√9 = 15/3 = 5
- z = (105 − 100)/5 = 5/5 = **1**

**Lecture de la table normale :**

- P(X̄ > 105) = 1 − Φ(1) = 1 − 0,8413 = **0,1587**

Vérification numérique : `1 - stats.norm.cdf(105, 100, 5)` = 0,15866. Le TCL garantit la même procédure même si la population de départ n'est pas normale (démontré dans le notebook avec 30 uniformes : E[Z] ≈ 0, Var[Z] ≈ 1, Shapiro-Wilk p ≈ 0,85).

---

## Étape 3 : Deux estimateurs, une élimination (P3)

Pour estimer μ (σ² = 1), on hésite entre la moyenne complète X̄ (n = 25) et la moyenne partielle T = (X₁+X₂)/2.

**Sans-biais des deux :** E[X̄] = μ et E[T] = (μ+μ)/2 = μ. Égalité au premier critère.

**Variances :**

- Var(X̄) = σ²/n = 1/25 = **0,04**
- Var(T) = (1/4)(Var(X₁) + Var(X₂)) = (1/4)(1+1) = **0,5**

**Efficacité relative :** 0,5 / 0,04 = **12,5** — l'estimateur partiel est 12,5 fois moins précis. À biais égal, on garde l'estimateur de plus faible variance (MVUE). Le MSE confirme : MSE = biais² + variance, le terme variance écrase tout.

---

## Étape 4 : Encadrer une proportion (P4)

Sondage : n = 100 répondants, p̂ = 0,60. Construire l'IC95 de la proportion vraie p.

**Erreur standard de la proportion :**

- SE = √(p̂(1−p̂)/n) = √(0,6 × 0,4/100) = √(0,0024) = **0,0490**

**Marge et intervalle :**

- 1,96 × 0,0490 = **0,0960**
- IC95 = [0,60 − 0,0960 ; 0,60 + 0,0960] = **[0,5040 ; 0,6960]**

Vérification : `assert np.isclose(lo, 0.504) and np.isclose(hi, 0.696)` passe. Attention à l'interprétation : le paramètre p est fixé, c'est l'intervalle qui est aléatoire — « 95 % des intervalles construits ainsi couvriraient p », pas « p a 95 % de chances d'être ici ».

---

## Étape 5 : Ajuster la droite à la main (P5)

### 5a — Régression sur 5 points alignés

Données : (0,1), (1,3), (2,5), (3,7), (4,9). x̄ = 2, ȳ = 5.

**Sommes de carrés (tableau des écarts) :**

| xᵢ | yᵢ | xᵢ−x̄ | yᵢ−ȳ | (xᵢ−x̄)(yᵢ−ȳ) | (xᵢ−x̄)² |
|---|---|---|---|---|---|
| 0 | 1 | −2 | −4 | 8 | 4 |
| 1 | 3 | −1 | −2 | 2 | 1 |
| 2 | 5 | 0 | 0 | 0 | 0 |
| 3 | 7 | 1 | 2 | 2 | 1 |
| 4 | 9 | 2 | 4 | 8 | 4 |

- S_xy = 8 + 2 + 0 + 2 + 8 = **20** ; S_xx = 4 + 1 + 0 + 1 + 4 = **10**
- β₁ = S_xy/S_xx = 20/10 = **2**
- β₀ = ȳ − β₁x̄ = 5 − 2×2 = **1**

Les points sont exactement alignés : SSE = 0, donc R² = 1 − SSE/SST = **1**.

### 5b — Coefficient de corrélation

Données : x = (1,2,3,4), y = (2,1,4,3). x̄ = 2,5 ; ȳ = 2,5.

- Écarts x : (−1,5 ; −0,5 ; 0,5 ; 1,5) ; écarts y : (−0,5 ; −1,5 ; 1,5 ; 0,5)
- S_xy = (−1,5)(−0,5) + (−0,5)(−1,5) + (0,5)(1,5) + (1,5)(0,5) = 0,75 + 0,75 + 0,75 + 0,75 = **3,0**
- S_xx = 2,25 + 0,25 + 0,25 + 2,25 = **5,0** ; S_yy = 5,0
- r = S_xy/√(S_xx·S_yy) = 3,0/√25 = **0,6** ; r² = **0,36**

Vérification : `np.corrcoef(x, y)[0,1]` = 0,6000. Le pont régression/corrélation : en simple, R² = r².

---

## Étape 6 : Le regard bayésien (P6)

### 6a — Moment d'une transformation (échauffement)

Pour Y = X², X ~ N(0,1) : E[Y] = E[X²] = μ₂ = **1** ; Var(Y) = μ₄ − μ₂² = 3 − 1 = **2** (quatrième moment de la loi normale standard : μ₄ = 3).

### 6b — Posterior sur les données du projet

Modèle : prior w ~ N(0, α⁻¹I), bruit β = 1/σ̂² avec σ̂² estimé sur les résidus. Formules :

- S_N⁻¹ = αI + βXᵀX
- m_N = S_N(αm₀ + βXᵀy)

**Résultats sur le nuage seed 705 (β₀ vrai = 1, β₁ vrai = 2) :**

| Lecture | Estimation |
|---|---|
| OLS (moindres carrés) | β̂ = [1,037 ; 1,956] |
| IC95 fréquentiste sur β₁ | **[1,822 ; 2,091]** — couvre le vrai β₁ = 2 |
| R² | **0,8735** = r² = 0,8735 (pont P5) |
| Bayésien prior faible (α = 0,01) | m_N = [1,037 ; 1,956] ≈ OLS |

Les trois lectures concordent : la fréquence donne l'IC, la corrélation donne R² = r², le bayésien à prior faible **reproduit l'OLS** (le MLE est le cas limite prior uniforme). Avec un prior fort (α = 1000, sd = 0,03), le posterior tire β̂ vers 0 (0,476 ± 0,026) : c'est exactement l'effet Ridge du T07.

**Vérification finale** (asserts passés dans le notebook et le script) :

- `assert ic_lo < 2.0 < ic_hi` — l'IC couvre la vérité
- `assert np.isclose(r2, r**2, atol=1e-10)` — R² = r² en simple
- `assert np.allclose(m_N, ols, atol=0.02)` — prior faible → OLS
