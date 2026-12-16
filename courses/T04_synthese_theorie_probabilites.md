# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Théorie des probabilités (T04)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 4 (Théorie des probabilités), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

---

## P1 · Espace probabiliste & axiomes de Kolmogorov

### 1. À quoi ça sert ?

Fonder rigoureusement tout calcul de probabilité : un espace Ω, une famille d'événements, une mesure P qui respecte trois axiomes. Toute la suite (lois, Bayes, simulation) s'y accroche.

### 2. Calcul manuel

Axiomes : (1) P(A) ≥ 0 ; (2) P(Ω) = 1 ; (3) additivité sur événements disjoints. Conséquences : P(Ā) = 1 − P(A) ; P(A∪B) = P(A) + P(B) − P(A∩B).

Référence vérifiée : dé équilibré, P({1,3,5}) = 1/6 + 1/6 + 1/6 = **0,5** (additivité) ; dé et pièce indépendants : P(pair et pile) = (3/6)·(1/2) = **0,25**.

### 3. Code Python

```python
import numpy as np
sample_space = {i: 1/6 for i in range(1, 7)}
assert np.isclose(sum(sample_space.values()), 1.0)     # Axiom 2 : P(Omega) = 1
P_impair = sum(sample_space[i] for i in [1, 3, 5])     # 0.5
```

---

## P2 · Variables aléatoires (discrètes et continues)

### 1. À quoi ça sert ?

Transformer une expérience en nombre muni d'une loi : PMF (discrète) ou PDF (continue), puis résumer par espérance E[X] (centre) et variance Var(X) (dispersion).

### 2. Calcul manuel

- E[X] = Σ x·P(X=x) ; Var(X) = E[X²] − (E[X])²
- Binomiale(n, p) : E = np, Var = np(1−p)

Références vérifiées : X ~ Binom(4, ½) → PMF = (1, 4, 6, 4, 1)/16 = **(0,0625 ; 0,25 ; 0,375 ; 0,25 ; 0,0625)** (les coefficients binomiaux C(4,k)), E = 4·0,5 = **2**, Var = 4·0,5·0,5 = **1**. Pour X ~ {0,1,2} de probs (0,2 ; 0,5 ; 0,3) : E[X] = 0 + 0,5 + 0,6 = **1,1** ; E[X²] = 0 + 0,5 + 1,2 = **1,7** ; Var = 1,7 − 1,21 = **0,49**.

### 3. Code Python

```python
import numpy as np
from scipy import stats
pmf = stats.binom.pmf(np.arange(5), 4, 0.5)   # [0.0625 0.25 0.375 0.25 0.0625]
xx = np.array([0., 1, 2]); pp = np.array([.2, .5, .3])
E = (xx*pp).sum()                             # 1.1
Var = (xx**2*pp).sum() - E**2                 # 0.49
```

---

## P3 · Lois usuelles en science des données

### 1. À quoi ça sert ?

Reconnaître la bonne loi pour le bon phénomène : Bernoulli (un essai), Binomiale (comptage de succès), Poisson (événements rares par intervalle), Normale (bruit, erreurs), Exponentielle (temps d'attente), Bêta (proportions, priors).

### 2. Calcul manuel

- Poisson(λ) : P(X=k) = e^(−λ)λᵏ/k! ; E = Var = λ
- Exponentielle(λ) : F(y) = 1 − e^(−λy)
- Bêta(α, β) : E = α/(α+β) ; Var = αβ/[(α+β)²(α+β+1)]
- Normale centrée réduite : P(|Z| < 1) = **0,6827**, P(|Z| < 2) = **0,9545**, P(|Z| < 3) = **0,9973** (règle 68-95-99,7)

Références vérifiées : Poisson(3) → P(X=5) = e⁻³·3⁵/120 = **0,1008** ; Binom(20 ; 0,3) → P(X=5) = **0,1789** ; Exp(2) → P(X < 0,5) = 1 − e⁻¹ = **0,6321** ; Bêta(2,5) → E = 2/7 = **0,2857**, Var = 10/(49·8) = **0,0255** ; Bernoulli(0,7) → Var = 0,7·0,3 = **0,21**.

### 3. Code Python

```python
from scipy import stats
stats.poisson.pmf(5, 3)        # 0.1008
stats.binom.pmf(5, 20, 0.3)    # 0.1789
stats.expon.cdf(0.5, scale=0.5)   # 0.6321 = 1 - e^-1
stats.norm.cdf(1) - stats.norm.cdf(-1)   # 0.6827 (68-95-99.7 rule)
```

---

## P4 · Bayes & test d'hypothèse

### 1. À quoi ça sert ?

Mettre à jour une croyance (prior → posterior) après observation ; tester si des données contredisent une hypothèse nulle (p-value). Attention au piège n°1 : le paradoxe du taux de base.

### 2. Calcul manuel

- P(A|B) = P(B|A)·P(A)/P(B), avec P(B) par la loi des probabilités totales
- Test z sur proportion : z = (k − np₀)/√(np₀(1−p₀))

Références vérifiées : test à 99 % de sensibilité, 5 % de faux positifs, prévalence 1 % → P(+) = 0,99·0,01 + 0,05·0,99 = **0,0594** et P(M|+) = 0,0099/0,0594 = **1/6 ≈ 0,1667** — un positif n'implique malade qu'à 16,67 %, pas 99 % ! Bêta-Binomiale : prior Bêta(1,1) + 3 succès/100 → posterior Bêta(4, 98), E = 4/102 = **0,0392**. Test : 60 piles/100 → z = **2,0**, p-value = **0,0455** < 0,05 → rejet de la pièce équilibrée.

### 3. Code Python

```python
import numpy as np
from scipy import stats
P_malade, sens, fpr = 0.01, 0.99, 0.05
P_pos = sens*P_malade + fpr*(1 - P_malade)      # 0.0594
P_malade_pos = sens*P_malade / P_pos            # 0.1667  (base rate fallacy)
z = (60 - 100*0.5) / np.sqrt(100*0.5*0.5)       # 2.0
p_value = 2*(1 - stats.norm.cdf(abs(z)))        # 0.0455
```

---

## P5 · Monte-Carlo & familles exponentielles *(MML ch. 6.6)*

### 1. À quoi ça sert ?

Estimer par simulation ce qu'on ne calcule plus à la main (pertes financières, réseaux) — erreur en O(1/√N) ; et unifier Bernoulli/Gaussienne/Poisson/Gamma sous une même forme (paramètre naturel η, statistique suffisante T), dont la conjugaison donne des posteriors analytiques.

### 2. Calcul manuel

- MC : P ≈ (nombre de simulations favorables)/N
- Conjugaison Poisson-Gamma : λ ~ Gamma(α, β), xᵢ ~ Poisson(λ) → λ|x ~ Gamma(α + Σxᵢ, β + n), E[λ|x] = (α + Σxᵢ)/(β + n)

Références vérifiées : X ~ LogNormale(μ=4,5, σ=0,5), N = 200 000 (seed 7) → P(X > 100) = **0,4168** en MC contre **0,4167** à l'exacte (via z = (ln 100 − 4,5)/0,5 = **0,2103**) ; VaR 95 % = **204,67** (exacte : e^(4,5+0,5·1,645) = 204,88). Poisson-Gamma (seed 1) : x = (7, 3, 4, 4, 8, 5), Σx = 31, prior Gamma(2, 1) → posterior Gamma(33, 7), E[λ|x] = 33/7 = **4,714** (MLE brut : 5,167) — à n = 600, E[λ|x] = **5,01** ≈ MLE.

### 3. Code Python

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(7)
X = rng.lognormal(4.5, 0.5, 200_000)
p_mc = np.mean(X > 100)                          # 0.4168
p_exact = 1 - stats.lognorm.cdf(100, s=0.5, scale=np.exp(4.5))   # 0.4167
var95 = np.percentile(X, 95)                     # 204.67
# Poisson-Gamma conjugacy : alpha_post = alpha + sum(x) ; beta_post = beta + n
```

---

## P6 · Changement de variable & échantillonnage inverse *(MML ch. 6.7)*

### 1. À quoi ça sert ?

Déduire la loi d'une transformée Y = g(X) (terme jacobien |dg⁻¹/dy|) et surtout **générer n'importe quelle loi à partir de U(0,1)** : Y = F_Y⁻¹(U) — le moteur de tout échantillonneur (rng, MCMC, normalizing flows).

### 2. Calcul manuel

Si X ~ U(0,1), pour tirer Y ~ Exp(λ) : poser U = 1 − e^(−λY) → Y = −ln(1−U)/λ, et 1−U ayant la même loi que U : **Y = −ln(U)/λ**.

Références vérifiées : Y = −ln(U) (200 000 draws, seed 7) → P(Y < 1) = **0,6329** contre 1 − e⁻¹ = **0,6321** à l'exacte ✓ ; λ = 2, 20 000 draws (seed 704) : moyenne = **0,4978** (théorie 1/λ = 0,5), variance = **0,2479** (théorie 1/λ² = 0,25) ✓. Multivarié : passage en polaire, |J| = r → si (x,y) ~ N(0, I) alors r suit la loi de Rayleigh (densité r·e^(−r²/2)).

### 3. Code Python

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(704)
u = rng.uniform(0, 1, 20000)
lam = 2.0
y = -np.log(u) / lam            # y ~ Exponential(lam) : mean 0.4978, var 0.2479
z = stats.norm.ppf(rng.uniform(0, 1, 100000))   # N(0,1) by inverse CDF
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Axiomes** | P ≥ 0, P(Ω) = 1, additivité — tout le reste s'en déduit |
| **2 · Variables aléatoires** | PMF/PDF ; E[X], Var(X) = E[X²] − E[X]² |
| **3 · Lois usuelles** | Poisson = comptage rare ; Exp = attente ; Bêta = proportion ; 68-95-99,7 |
| **4 · Bayes** | posterior ∝ vraisemblance × prior ; le prior (taux de base) domine souvent |
| **5 · Monte-Carlo & fam. exp.** | erreur en O(1/√N) ; conjugaison = posterior analytique |
| **6 · Changement de variable** | densité transformée = densité d'origine × dérivée inverse ; Y = F⁻¹(U) échantillonne toute loi |

**Réflexe examen :** un test « à 99 % de sensibilité » avec un taux de base de 1 % donne un posterior de **16,67 %** — toujours multiplier par le prior avant de conclure. Voir `T04_projet_simulation_risques.md` pour le cas d'étude complet calculé pas à pas.
