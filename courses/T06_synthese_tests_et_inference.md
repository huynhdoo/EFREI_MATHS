# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Inférence statistique & tests (T06)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 6 (Inférence statistique & tests), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

---

## P1 · Tests paramétriques

### 1. À quoi ça sert ?

Décider « rejeter H0 ou non ? » quand les données suivent une loi connue (normale, binomiale…). Plus puissants que les tests non paramétriques **si** l'hypothèse distributionnelle est vraie.

### 2. Calcul manuel

| Test | Question | Statistique |
|---|---|---|
| z (1 moyenne) | μ = μ₀ ? | z = (X̄−μ₀)/(σ/√n) |
| t (1 échantillon) | μ = μ₀ ? (σ inconnu) | t = (X̄−μ₀)/(s/√n) |
| t (2 échantillons) | μ₁ = μ₂ ? | t = (X̄₁−X̄₂)/SE |
| binomial | p = p₀ ? | P(X ≥ k) |

Le **p-value est une probabilité conditionnelle** : p = P(statistique aussi extrême | H0 vraie) — jamais P(H0 vraie | données).

Référence vérifiée : n = 16, X̄ = 103, s = 4, H₀: μ = 100 → t = 3/(4/4) = **3,0** ; df = 15 → p = **0,0090** < 0,05 → rejeter H₀.

### 3. Code Python

```python
import numpy as np
from scipy import stats
n, xb, s = 16, 103, 4
t = (xb - 100) / (s / np.sqrt(n))               # t = 3.0
p = 2 * (1 - stats.t.cdf(abs(t), df=n-1))       # p = 0.0090
```

---

## P2 · Tests non paramétriques

### 1. À quoi ça sert ?

Tester sans hypothèse de distribution : robustes aux outliers, valables sur des échelles ordinales (Likert) et les petits échantillons. Moins puissants que le test paramétrique équivalent quand celui-ci est applicable.

Équivalences : t-test 1 échantillon → **Wilcoxon signé** ; t-test 2 échantillons → **Mann-Whitney U** ; ANOVA → **Kruskal-Wallis** ; contrôle du prérequis normalité → **Shapiro-Wilk**.

### 2. Calcul manuel

Mann-Whitney : sur les **rangs** de l'échantillon combiné, U_a = R_a − n_a(n_a+1)/2.

Référence vérifiée : a = (1…10), b = (6…15). Dans le combiné, les paires ex-aequo (6,6)…(10,10) occupent les rangs 6-7, 8-9, …, 14-15 → rangs moyens 6,5 ; 8,5 ; 10,5 ; 12,5 ; 14,5.
R_a = (1+2+3+4+5) + 52,5 = **67,5** → U = 67,5 − 55 = **12,5** ; p bilatéral = **0,00508** → différence significative.

### 3. Code Python

```python
import numpy as np
from scipy import stats
a = np.arange(1., 11.); b = np.arange(6., 16.)
u, p = stats.mannwhitneyu(a, b, alternative='two-sided')   # U=12.5, p=0.00508
# équivalents : stats.wilcoxon(before, after), stats.kruskal(g1, g2, g3),
#               stats.shapiro(sample) pour le prérequis normalité
```

---

## P3 · ANOVA (Analyse de variance)

### 1. À quoi ça sert ?

Comparer **3 groupes ou plus** sans multiplier les t-tests (qui gonfleraient α). H₀ : toutes les moyennes sont égales.

### 2. Calcul manuel

Décomposition de la variance : F = (SSB/df_between) / (SSW/df_within), avec SSB = variabilité **entre** groupes (traitement), SSW = variabilité **dans** les groupes (bruit). F grand → les différences entre groupes dominent le bruit.

Référence vérifiée : 3 groupes de même moyenne (n = 30 chacun) → F = **1,374**, p = **0,258** > 0,05 → on ne rejette **pas** H₀ (comportement correct du test sous H₀).

Post-hoc : si ANOVA significative, **Tukey HSD** pour identifier les paires (|Δmoyenne| > HSD = q·√(MSE/n)).

### 3. Code Python

```python
import numpy as np
from scipy import stats
rng_ = np.random.default_rng(0)
g1 = rng_.normal(0, 1, 30); g2 = rng_.normal(0, 1, 30); g3 = rng_.normal(0, 1, 30)
F, p = stats.f_oneway(g1, g2, g3)               # F = 1.374, p = 0.258
```

---

## P4 · Test du chi-deux

### 1. À quoi ça sert ?

Vérifier l'**indépendance** de deux variables catégorielles (tableau de contingence) ou la **conformité** d'une distribution observée à une distribution attendue.

### 2. Calcul manuel

- χ² = Σ (obs−att)²/att ; df = (nb_lignes−1)(nb_col−1) [indépendance] ou nb_cat−1 [conformité]
- Condition d'usage : effectifs attendus ≥ 5 (sinon test exact de Fisher)
- Référence vérifiée (conformité, dé à 6 faces, 300 lancers) : obs = (50,54,48,52,46,50), att = 50 ; écarts² = (0,16,4,4,16,0) → χ² = 40/50 = **0,800**, df = 5 → p = **0,977** → le dé semble équilibré.

### 3. Code Python

```python
import numpy as np
from scipy import stats
obs = np.array([50, 54, 48, 52, 46, 50]); att = np.full(6, 50.0)
chi2 = ((obs - att)**2 / att).sum()              # 0.800
p = stats.chi2.sf(chi2, df=5)                    # 0.977
# indépendance : stats.chi2_contingency(tableau_2d)
```

---

## P5 · Statistique bayésienne (Bêta-Binomiale)

### 1. À quoi ça sert ?

Traiter le paramètre p comme **aléatoire** (une distribution) et le mettre à jour avec les données. Le Bêta est le conjugué naturel de la binomiale : posterior direct, sans test.

### 2. Calcul manuel

- Prior p ~ Bêta(α, β) (uniforme si α = β = 1)
- Vraisemblance : k succès sur n essais
- **Posterior** : p | données ~ Bêta(α+k, β+n−k) — conjugaison
- Référence vérifiée : 8/10 avec prior Bêta(1,1) → posterior **Bêta(9,3)** ; E[p] = 9/12 = **0,750** ; P(p > 0,5) = **0,96729**.

### 3. Code Python

```python
from scipy import stats
ap, bp = 1 + 8, 1 + 2                            # Beta(9, 3)
E_post = ap / (ap + bp)                           # 0.750
P_gt = 1 - stats.beta.cdf(0.5, ap, bp)            # 0.96729
```

---

## P6 · Théorie de la décision (coûts)

### 1. À quoi ça sert ?

Quand les erreurs sont **asymétriques** (un faux négatif coûte plus qu'un faux positif), « p < 0,05 » ne suffit plus : la p-value ≠ la décision. On tranche au **coût attendu** — fondement de la décision en médecine, finance et seuils de classification ML.

### 2. Calcul manuel

Matrice de coûts C[réel, décision] ; coût attendu d'une décision = Σ P(réel) × coût.

Référence vérifiée : C = [[0, 100], [20, 0]] (lignes = Réel malade/sain, colonnes = décidé malade/sain), p_malade = 0,5 :

- coût décidé « malade » = 0,5×0 + 0,5×20 = **10**
- coût décidé « sain » = 0,5×100 + 0,5×0 = **50**

→ décider « malade » (minimise le coût attendu), même à probabilité 50/50.

### 3. Code Python

```python
import numpy as np
C = np.array([[0, 100], [20, 0]])
p_mal = 0.5
cm = p_mal*C[0, 0] + (1-p_mal)*C[1, 0]            # 10.0
cs = p_mal*C[0, 1] + (1-p_mal)*C[1, 1]            # 50.0  -> decider "malade"
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Tests paramétriques** | z / t : exigent des hypothèses sur la distribution (normalité, n) |
| **2 · Tests non paramétriques** | Mann-Whitney, Wilcoxon : sur les rangs, robustes aux outliers |
| **3 · ANOVA** | ≥ 3 groupes : F = variance inter-groupes / intra-groupes ; Tukey en post-hoc |
| **4 · Chi-deux** | tableaux de contingence : indépendance de deux catégories |
| **5 · Bêta-Binomiale** | conjugué naturel d'une proportion : posterior direct, sans test |
| **6 · Théorie de la décision** | p-value ≠ décision : coûts des erreurs type I / II tranchent |

**Réflexe examen :** une p-value se *lit* (« H0 improbable à ce point ? »), elle ne se *transforme* pas en vérité. Référence chiffrée : z = 1,8 en deux queues → p = **0,0719** → à α = 0,05, on ne rejette pas H₀. Voir `T06_projet_ab_testing.md` pour le cas d'étude complet calculé pas à pas.
