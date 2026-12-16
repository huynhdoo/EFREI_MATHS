# PROJET ML : ENTRAÎNEMENT DE RÉSEAUX DE NEURONES — GD, NEWTON & BACKPROP (CALCULS DÉTAILLÉS)

**Notebook T03 · Calcul différentiel & optimisation** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : entraîner un modèle par descente de gradient en recalculant chaque dérivée à la main, puis comparer GD, Newton et les contraintes sur des fonctions de référence. Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

**Fonctions de l'étude :** f(x) = (x−3)² + (x+1)² (convexe 1D) ; g(x,y) = x² + y² − 2x − 4y + 10 (convexe 2D) ; perte logistique ; f(x,y) = x²y (sonde de backpropagation) ; φ(t) = t⁴ − 2t² (arbitrage GD vs Newton).

---

## Étape 1 : Dériver à la main avant d'entraîner (P1)

**Dérivée analytique contre numérique.** f(x) = x³ → f′(x) = 3x² → f′(2) = 3·4 = **12** ; la différence centrée (f(2+h) − f(2−h))/2h avec h = 10⁻⁵ donne 12,0000 — l'implémentation est contrôlée par ce test (gradient check).

**Règle de la chaîne.** g(x) = sin(x²) : décomposition externe/interne → g′(x) = cos(x²) · (x²)′ = cos(x²)·2x.

- g′(0,7) = cos(0,49) × 1,4 = 0,8823 × 1,4 = **1,2353** (numérique : 1,2353 ✓)

**Gradient 2D.** f(x,y) = x² + 3xy + y² : dérivées partielles terme à terme :

- ∂f/∂x = 2x + 3y ; ∂f/∂y = 3x + 2y
- ∇f(1, 2) = (2·1 + 3·2, 3·1 + 2·2) = (**8, 7**) — vérifié par différences finies à 10⁻⁵ près

---

## Étape 2 : Descendre la perte à la main (P2)

**La fonction.** f(x) = (x−3)² + (x+1)² = 2x² − 4x + 10 ; f′(x) = 4x − 4 = 0 → **x* = 1**, f(1) = 4 + 4 = **8** (et f(−5) = 64 + 16 = **80** au départ).

**Descente de gradient, lr = 0,1, x₀ = −5 — chaque pas calculé :**

- x₁ = −5 − 0,1·(4·(−5) − 4) = −5 − 0,1·(−24) = −5 + 2,4 = **−2,6**
- x₂ = −2,6 − 0,1·(−14,4) = −2,6 + 1,44 = **−1,16**
- x₃ = −1,16 − 0,1·(−8,64) = **−0,296**
- x₄ = −0,296 − 0,1·(−5,184) = **0,2224**
- x₅ = 0,2224 − 0,1·(−3,1104) = **0,53344**

**Forme fermée de la récurrence.** xₖ₊₁ − 1 = (1 − 0,1·4)(xₖ − 1) = 0,6·(xₖ − 1) → xₖ − 1 = 0,6ᵏ·(−6). Contrôle : x₅ = 1 − 6·0,6⁵ = 1 − 0,46656 = **0,53344** ✓ — convergence **linéaire** (rapport constant 0,6).

**Convexité.** Pour g(x,y) = x² + y² − 2x − 4y + 10 : ∇g = (2x−2, 2y−4) = 0 → (1, 2) ; H = [[2,0],[0,2]] = 2I, valeurs propres **2 et 2** toutes deux > 0 → strictement convexe → minimum **global** en (1, 2), valeur g(1,2) = 1 + 4 − 2 − 8 + 10 = **5** (scipy `minimize` confirme : x = [1, 2], fun = 5,0).

---

## Étape 3 : Régression linéaire — la GD rattrape la formule fermée (P3)

**Cas 1 — moindres carrés à la main (5 points).** x = (0,1,2,3,4), y = (1,3,4,5,7) ; x̄ = 2, ȳ = 4.

| xᵢ | yᵢ | xᵢ−x̄ | yᵢ−ȳ | (xᵢ−x̄)(yᵢ−ȳ) | (xᵢ−x̄)² |
|---|---|---|---|---|---|
| 0 | 1 | −2 | −3 | 6 | 4 |
| 1 | 3 | −1 | −1 | 1 | 1 |
| 2 | 4 | 0 | 0 | 0 | 0 |
| 3 | 5 | 1 | 1 | 1 | 1 |
| 4 | 7 | 2 | 3 | 6 | 4 |

- S_xy = 6+1+0+1+6 = **14** ; S_xx = 4+1+0+1+4 = **10**
- β₁ = S_xy/S_xx = 14/10 = **1,4** ; β₀ = ȳ − β₁x̄ = 4 − 2,8 = **1,2**

**Cas 2 — GD sur le nuage seed 42** (n = 200, x ~ U(−5,5), y = 2,5x + 1 + N(0, 0,5²), lr = 0,01, 2000 pas) :

- Gradientes ∇_θ = (2/n)Σxᵢêᵢ, ∇_b = (2/n)Σêᵢ avec êᵢ = θxᵢ + b − yᵢ
- Résultat : θ̂ = **2,533** (vrai 2,5), b̂ = **1,010** (vrai 1,0), MSE = **0,2490**
- Contrôle croisé : `np.linalg.lstsq` sur les mêmes données renvoie (2,533 ; 1,010) — la GD itérative converge vers la **même** solution que la formule fermée (assert `np.allclose` passé).

---

## Étape 4 : Jacobien & backpropagation — le cœur de l'entraînement (P4)

**Sonde élémentaire (l'exercice historique du projet).** f(x,y) = x²y au point (2, 3) :

- ∂f/∂x = 2xy = 2·2·3 = **12**
- ∂f/∂y = x² = 2² = **4**
- ∇f(2,3) = (**12, 4**) — gradient check numérique (h = 10⁻⁶) : (12,0000 ; 4,0000) ✓

**Jacobien d'une fonction vectorielle.** f(x,y) = (x²y, sin(xy), x + y³) en (0,7, −0,4), ligne par ligne :

- ligne 1 : (2xy, x²) = (2·0,7·(−0,4), 0,49) = (**−0,56 ; 0,49**)
- ligne 2 : (y·cos(xy), x·cos(xy)) avec cos(−0,28) = 0,9611 → (**−0,3844 ; 0,6727**)
- ligne 3 : (1, 3y²) = (**1 ; 0,48**)

**Perte logistique.** σ(z) = 1/(1+e⁻ᶻ) ; ∇_w = (1/n)·Xᵀ(σ(Xw+b) − y) — même schéma « (prédiction − cible) × entrée ». Sur le nuage seed 42 (2 classes, vrais poids (1,5, −2,0)) après 2000 pas (lr = 0,1) depuis w = 0 :

- ŵ = (**1,372 ; −1,831**) — bons signes et bonnes directions, amplitudes sous-estimées (pas de ridge, LR finie)
- Accuracy = **0,785** — la GD a bien appris un séparateur utile.

**Lecture réseau :** la backpropagation d'un MLP multiplie les Jacobiens couche par couche en remontant ; le test de cette étape (analytique = numérique à 10⁻⁶) est exactement le « gradient check » des entraînements réels.

---

## Étape 5 : Newton vs GD — l'ordre 2 change la vitesse (P5)

**Arbitrage sur φ(t) = t⁴ − 2t²** (deux minima symétriques) : φ′ = 4t³ − 4t = 4t(t−1)(t+1) → points critiques **−1, 0, +1** ; φ″ = 12t² − 4.

- Classification : φ″(±1) = **+8** > 0 → minima (φ(±1) = 1 − 2 = **−1**) ; φ″(0) = **−4** < 0 → maximum local (φ(0) = 0)
- Depuis t₀ = 1,8 : **GD (lr = 0,05, 300 pas) → t* = 1,0000** ; **Newton (20 itérations) → t* = 1,000000** — les deux convergent vers le minimum +1, Newton avec une précision machine en 20 pas.

**Newton sur x² − 4 depuis x₀ = 3** (x ← x − (x²−4)/2x = (x + 4/x)/2) :

- x₁ = (3 + 4/3)/2 = **13/6 ≈ 2,166667** (erreur 0,1667)
- x₂ = (13/6 + 24/13)/2 = **313/156 ≈ 2,006410** (erreur 0,0064 — divisée par ~26 ; quadratique)

**Taylor/Newton sur une quadratique exacte** : f(v) = ½vᵀAv − bᵀv, A = [[3,1],[1,2]], b = (1,−1), x₀ = (0,3, −0,2), v = (0,5, 0,4) :

- f(x₀+v) = **0,56** ; Taylor 1 = **−0,175** (erreur 0,735) ; Taylor 2 = **0,56** — exact, car le reste d'ordre 3 d'une quadratique est nul
- Un seul pas de Newton : x₀ − A⁻¹∇f(x₀) = **(0,6 ; −0,8)** = A⁻¹b = argmin — Newton « voit » une quadratique en un pas.

**Point selle.** f = x⁴/4 − x² + xy + y⁴/4 en (1, −0,5) : H = [[3x²−2, 1],[1, 3y²]] = [[1, 1],[1, 0,75]] ; valeurs propres **(−0,1328 ; 1,8828)** — un signe négatif parmi les deux → **selle**, aucun minimum (attention : piège classique des points-plats en pratique, cf. GANs).

---

## Étape 6 : Optimiser sous contrainte — Lagrange & KKT (P6)

**Égalité — le régulariseur comme contrainte.** min x² + y² sous x + y = 2 :

- ∇f = λ∇g : (2x, 2y) = λ(1, 1) → 2x = λ et 2y = λ → **x = y**
- Contrainte : x + y = 2 → **x* = y* = 1**, f* = 1 + 1 = **2**, λ* = 2·1 = **2**
- SLSQP confirme : x = [1, 1], fun = 2,0 ✓

**Inégalité — complémentarité.** min (x−3)² + (y−4)² sous x² + y² ≤ 1 :

- L'optimum libre (3, 4) viole la contrainte (9 + 16 = 25 > 1) → la contrainte **serre** : optimum sur le cercle, au point le plus proche de (3, 4)
- Direction radiale : (3, 4)/‖(3, 4)‖ = (3, 4)/5 = **(0,6 ; 0,8)**
- f* = (3 − 0,6)² + (4 − 0,8)² = 2,4² + 3,2² = 5,76 + 10,24 = **16** (SLSQP : [0,6, 0,8], fun = 16,0 ✓)
- Colinéarité vérifiée : ∇f(0,6;0,8) = 2·(−2,4, −3,2) est colinéaire à ∇g = 2·(0,6, 0,8) — condition KKT active, λ > 0.

**Vérification finale** (asserts passés dans le script de vérification) :

- `assert np.isclose(g_prime, derive_numerique(...))` — chaîne : g′(0,7) = 1,2353
- `assert np.isclose(its[4], 1 - 6*0.6**5)` — GD : contraction 0,6 par pas, forme fermée
- `assert abs(theta - 2.5) < 0.1 and abs(b - 1.0) < 0.1` — GD ≈ OLS (2,533 ; 1,010)
- `assert np.allclose(J, J_num, atol=1e-5)` — Jacobien analytique = numérique
- `assert np.isclose(x_, 313/156)` — Newton : x₂ = 313/156, quadratique
- `assert np.linalg.eigvalsh(H)[0] < 0 < np.linalg.eigvalsh(H)[1]` — selle détectée
- `assert np.allclose(res2.x, [0.6, 0.8]) and np.isclose(res2.fun, 16.0)` — KKT

**Conclusion du projet :** entraîner un réseau, c'est l'étape 4 (Jacobiens en chaîne) pilotée par l'étape 2 (GD) — avec l'étape 5 comme accélérateur quand la courbure compte et l'étape 6 dès qu'une contrainte (régularisation, marge, budget) apparaît. GD converge lentement mais sûrement (ratio 0,6 ici) ; Newton arrive en un pas sur le quadratique ; la selle trahit ceux qui n'ont regardé que le gradient.
