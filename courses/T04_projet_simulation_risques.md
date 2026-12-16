# PROJET ML : SIMULATION DE RISQUES & MODÉLISATION D'INCERTITUDES (CALCULS DÉTAILLÉS)

**Notebook T04 · Théorie des probabilités** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : quantifier un risque (défaillance, fraude, sinistre) là où l'incertitude règne — mise à jour bayésienne d'un diagnostic, conjugaison d'un prior avec des données de comptage, estimation par Monte-Carlo d'une probabilité de dépassement et d'une VaR, et générateur de nombres aléatoires par transformation inverse. Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

---

## Étape 1 : Poser l'espace probabiliste (P1)

Avant tout modèle de risque, les trois axiomes de Kolmogorov : P(A) ≥ 0, P(Ω) = 1, additivité sur événements disjoints.

**Contrôle de cohérence (dé + pièce) :**

- Dé équilibré : chaque face a pour probabilité 1/6 et Σ = 6 × 1/6 = **1** ✓ (axiome 2)
- P(impair) = P({1}) + P({3}) + P({5}) = 3/6 = **0,5** (additivité sur 3 événements disjoints)
- Dé et pièce indépendants : P(pair **et** pile) = P(pair)·P(pile) = (3/6)·(1/2) = **0,25**
- Complément : P(Ā) = 1 − P(A) — un événement « sinistre » et son complément doivent sommer à 1

Ces garde-fous attrapent la plupart des bugs de modèles de risque (masses de probabilité qui ne somment pas à 1).

---

## Étape 2 : Moments d'une perte discrète (P2)

**Comptage de défauts — Binomiale.** X = nombre de piles sur 4 lancers (modèle jouet d'un comptage de succès), X ~ Binom(4, ½) :

| k | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| P(X=k) | 1/16 = 0,0625 | 4/16 = 0,25 | 6/16 = 0,375 | 4/16 = 0,25 | 1/16 = 0,0625 |

- Somme = (1+4+6+4+1)/16 = 16/16 = **1** ✓ ; E[X] = np = 4·0,5 = **2** ; Var = np(1−p) = 4·0,25 = **1**

**Perte financière discrète.** X (perte en k€) ~ {0, 1, 2} avec P = (0,2 ; 0,5 ; 0,3) :

- E[X] = 0·0,2 + 1·0,5 + 2·0,3 = 0 + 0,5 + 0,6 = **1,1** (perte moyenne : 1 100 €)
- E[X²] = 0·0,2 + 1·0,5 + 4·0,3 = 0 + 0,5 + 1,2 = **1,7**
- Var(X) = E[X²] − (E[X])² = 1,7 − 1,21 = **0,49** ; σ = √0,49 = **0,7** k€

---

## Étape 3 : Comptage rare et temps d'attente (P3)

**Pannes rares — Poisson.** Un serveur tombe en panne en moyenne λ = 3 fois par mois. P(X = 5 pannes le mois prochain) :

- P(X=5) = e^(−3)·3⁵/5! = 0,049787 · 243/120 = 0,049787 × 2,025 = **0,1008**
- E = Var = λ = **3** — en Poisson, la variance se lit dans la moyenne

Pour comparer : Binom(20 ; 0,3) → P(X=5) = **0,1789** ; attente exponentielle Exp(λ=2) → P(X < 0,5) = 1 − e^(−2·0,5) = 1 − e⁻¹ = **0,6321**. Et la règle 68-95-99,7 de la normale : P(|Z| < 2) = **0,9545**.

---

## Étape 4 : Le test positif qui ne dit pas « malade » — Bayes (P4)

**Théorème de Bayes et paradoxe du taux de base (base rate fallacy).** Un test de dépistage a 99 % de sensibilité et 5 % de faux positifs ; la maladie touche 1 % de la population. Un patient est positif : est-il malade ?

**Données :** P(M) = 0,01 (prévalence), donc P(Sain) = 0,99 ; sensibilité P(+|M) = 0,99 ; faux positifs P(+|Sain) = 0,05.

**Évidence P(+) par la loi des probabilités totales :**

- P(+) = P(+|M)·P(M) + P(+|Sain)·P(Sain)
- P(+) = 0,99 × 0,01 + 0,05 × 0,99 = 0,0099 + 0,0495 = **0,0594**

**Posterior par la formule de Bayes :**

- P(M|+) = [P(+|M)·P(M)] / P(+) = 0,0099 / 0,0594 = **1/6 ≈ 0,1667** (soit **16,67 %**)

Lecture : malgré un test « à 99 % fiable », un patient positif n'a que 16,67 % de chances d'être malade — les 99 % de faux positifs sur les 99 % de bien-portants écrasent les vrais positifs. C'est LE piège d'examen et le premier réflexe d'un modèle de fraude/sinistre.

**Mise à jour proportion — Bêta-Binomiale.** Prior uniforme Bêta(1,1) sur un taux de défaut p ; on observe 3 défauts sur 100 cartes :

- Posterior Bêta(1+3, 1+100−3) = Bêta(**4, 98**)
- E[p|données] = 4/102 = **0,0392** ; Var = 4·98/(102²·103) = **0,000366**

**Test de la pièce fausse.** 60 piles sur 100 lancers : z = (60 − 50)/√(100·0,5·0,5) = 10/5 = **2,0** → p-value = 2(1 − Φ(2)) = **0,0455** < 0,05 → on rejette « pièce équilibrée ».

---

## Étape 5 : Monte-Carlo du risque de dépassement (P5)

Le portefeuille X suit une loi log-normale (μ = 4,5, σ = 0,5) ; on veut P(X > 100) et la VaR 95 %.

**Voie exacte (référence) :** X > 100 ⟺ ln X > ln 100 = 4,6052, et ln X ~ N(4,5 ; 0,5²) :

- z = (4,6052 − 4,5)/0,5 = 0,1052/0,5 = **0,2103**
- P(X > 100) = 1 − Φ(0,2103) = **0,4167**

**Voie Monte-Carlo (seed 7, N = 200 000) :** tirer X et compter —

- P̂(X > 100) = **0,4168** — écart à l'exacte : 0,0001 (l'erreur MC décroît en O(1/√N))
- **VaR 95 % = 204,67** (5 % des scénarios dépassent) — la VaR exacte au quantile 95 est e^(4,5+0,5·1,6449) = **204,88** ; la simulation la retrouve à 0,1 % près
- En pratique : quand la perte n'a plus de forme fermée (portefeuilles corrélés, options), Monte-Carlo reste la seule voie

**Conjugaison Poisson-Gamma (mise à jour d'un taux de sinistres).** Prior λ ~ Gamma(α = 2, β = 1) (E[λ] = 2 sinistres/an) ; on observe n = 6 années : x = (7, 3, 4, 4, 8, 5), soit Σxᵢ = **31** :

- Posterior : λ|x ~ Gamma(α + Σxᵢ, β + n) = Gamma(2 + 31, 1 + 6) = Gamma(**33, 7**)
- E[λ|x] = 33/7 = **4,714** sinistres/an — le MLE brut (31/6 = **5,167**) est tiré vers le prior à petit échantillon
- À n = 600 (même simulateur) : E[λ|x] = **5,01** ≈ MLE 5,02 — avec assez de données, les données parlent plus fort que le prior.

---

## Étape 6 : Générer l'incertitude — échantillonnage inverse (P6)

**Objectif :** produire des tirages d'une loi quelconque à partir de U ~ U(0,1) — le moteur de tout simulateur de risque.

**Dérivation pour la loi exponentielle de paramètre λ :**

- CDF : F(y) = 1 − e^(−λy) pour y ≥ 0
- On pose U = F(Y) = 1 − e^(−λY) → 1 − U = e^(−λY)
- Logarithme : ln(1 − U) = −λY → Y = −ln(1 − U)/λ
- Comme U et 1 − U suivent **la même loi** U(0,1), on simplifie : **Y = −ln(U)/λ**

**Contrôle par simulation (seed 704, λ = 2, n = 20 000) :**

- Moyenne simulée = **0,4978** (théorie 1/λ = 0,5) ; variance = **0,2479** (théorie 1/λ² = 0,25) ✓
- Y = −ln U (λ = 1, seed 7, 200 000 tirages) : P(Y < 1) = **0,6329** contre 1 − e⁻¹ = **0,6321** à l'exacte ✓
- Normale : Z = Φ⁻¹(U) redonne E[Z] ≈ 0, Écart-type ≈ 1 — c'est ce que fait `rng.normal` en interne (Box-Muller/ziggurat)

**Changement de variable multivarié (échauffement flows) :** passage en coordonnées polaires, jacobien |J| = r ; si (x, y) ~ N(0, I), le rayon r suit la loi de Rayleigh (densité r·e^(−r²/2)) — vérifié à la densité empirique dans le notebook (écart max < 0,03).

**Vérification finale** (asserts passés dans le script de vérification) :

- `assert np.isclose(P_pos, 0.0594)` et `assert np.isclose(P_malade_pos, 1/6)` — paradoxe du taux de base
- `assert np.isclose(ex, 1.1)` et `assert np.isclose(var, 0.49)` — moments de la perte discrète
- `assert abs(p_mc - p_exact) < 0.01` — Monte-Carlo vs exacte : 0,4168 contre 0,4167
- `assert np.isclose((alpha + x.sum())/(beta + n), 33/7)` — conjugaison Poisson-Gamma exacte
- `assert abs(emp - (1 - np.exp(-1))) < 0.01` — échantillonnage inverse exponential

**Conclusion du projet :** le risque se traite en quatre temps — axiomatiser (P1), résumer par moments (P2), choisir la loi adaptée au phénomène (P3), puis combiner prior et données par Bayes (P4), estimer ce qui n'a pas de forme fermée par Monte-Carlo (P5) et simuler soi-même ses scénarios par transformation inverse (P6). Le chiffre qui doit rester en tête : **16,67 %**, pas 99 %.
