# PROJET ML : RÉDUCTION DE BRUIT & EIGENFACES (CALCULS DÉTAILLÉS)

**Notebook T01 · Algèbre linéaire** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet en Machine Learning : l'analyse de visages simplifiés de 2×2 pixels, représentés comme des vecteurs de ℝ⁴. Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

**Données de l'étude :** chaque visage 2×2 est aplati en colonne ; trois visages empilés forment la matrice M (4×3). Le premier quadrant du visage subit la distorsion A = [[3, 1], [2, 4]].

---

## Étape 1 : Nettoyage et inversion d'une distorsion (P1)

Soit la matrice de distorsion subie par le premier quadrant du visage : A = [[3, 1], [2, 4]].

**Calcul du déterminant :**

- det(A) = a·d − b·c = (3 × 4) − (1 × 2) = 12 − 2 = **10**
- Comme det(A) = 10 ≠ 0, la transformation est parfaitement inversible (le système Ax = b a une solution unique quel que soit b).

**Calcul de l'inverse A⁻¹ :**

- Formule : A⁻¹ = (1/det) · [[d, −b], [−c, a]]
- Substitution : A⁻¹ = (1/10) · [[4, −1], [−2, 3]]
- Résultat développé : A⁻¹ = **[[0,4 ; −0,1], [−0,2 ; 0,3]]**

Contrôle : A · A⁻¹ = I (vérifié par `np.allclose(A @ np.linalg.inv(A), np.eye(2))`). Appliquer A⁻¹ aux pixels distordus restaure exactement le visage original : c'est la « dédistorsion ».

---

## Étape 2 : Diversité du dataset par échelonnement (P2)

On empile trois visages (vecteurs de ℝ⁴) en colonnes pour former la matrice M (4×3). Objectif : trouver le rang par pivot de Gauss — un rang faible signifie des visages redondants.

**Matrice initiale M (lignes) :** L₁ = [3, 1, 4], L₂ = [1, 3, 4], L₃ = [2, 4, 6], L₄ = [4, 2, 6].

**Élimination sous le premier pivot (m₁₁ = 3) :**

- L₂ ← 3·L₂ − L₁ = [3, 9, 12] − [3, 1, 4] = **[0, 8, 8]**
- L₃ ← 3·L₃ − 2·L₁ = [6, 12, 18] − [6, 2, 8] = **[0, 10, 10]**
- L₄ ← 3·L₄ − 4·L₁ = [12, 6, 18] − [12, 4, 16] = **[0, 2, 2]**

**Élimination sous le second pivot (m₂₂ = 8) :**

- L₃ ← 8·L₃ − 10·L₂ = [0, 80, 80] − [0, 80, 80] = **[0, 0, 0]**
- L₄ ← 8·L₄ − 2·L₂ = [0, 16, 16] − [0, 16, 16] = **[0, 0, 0]**

**Matrice finale échelonnée :** seules 2 lignes gardent un pivot non nul → **Rang(M) = 2** (confirmé par `np.linalg.matrix_rank(M)`). Lecture : le dataset contient une redondance stricte — en colonnes, le troisième visage est exactement la somme des deux premiers : **c₃ = c₁ + c₂**, soit [4, 4, 6, 6] = [3, 1, 2, 4] + [1, 3, 4, 2]. Deux visages sur trois suffisent à engendrer tout le dataset.

---

## Étape 3 : Recherche des axes d'échelle (P3)

Recherche des valeurs propres et vecteurs propres de la matrice de distorsion A = [[3, 1], [2, 4]] : ce sont les directions que A ne fait que dilater.

**Équation caractéristique det(A − λI) = 0 :**

- det([[3−λ, 1], [2, 4−λ]]) = (3−λ)(4−λ) − 2 = 0
- λ² − 7λ + 12 − 2 = λ² − 7λ + 10 = 0
- Factorisation : (λ − 2)(λ − 5) = 0 → λ₁ = **2**, λ₂ = **5**
- Contrôles : λ₁ + λ₂ = 7 = trace(A) ; λ₁ · λ₂ = 10 = det(A) ✓

**Vecteur propre associé à λ₂ = 5 :**

- (A − 5I)v = 0 → [[−2, 1], [2, −1]] · [x, y]ᵀ = [0, 0]ᵀ
- Première ligne : −2x + y = 0 → y = 2x
- En posant x = 1 : v₂ = [1, 2]ᵀ, normalisé **v₂ = (0,4472 ; 0,8944)** = (1, 2)/√5

**Vecteur propre associé à λ₁ = 2 :** (A − 2I)v = 0 → x + y = 0 → v₁ ∝ (1, −1), normalisé (0,7071 ; −0,7071).

Lecture : tout pixel aligné avec v₂ est multiplié par 5 (axe d'échelle dominant) ; le long de v₁, il n'est multiplié que par 2.

---

## Étape 4 : Décomposition en valeurs singulières — SVD (P4)

**Calcul de AᵀA :**

- AᵀA = [[3, 2], [1, 4]] · [[3, 1], [2, 4]] = [[9+4, 3+8], [3+8, 1+16]] = **[[13, 11], [11, 17]]**

**Valeurs propres de AᵀA :**

- det([[13−α, 11], [11, 17−α]]) = α² − 30α + 100 = 0
- Discriminant Δ = (−30)² − 4·1·100 = 900 − 400 = 500
- α₁ = (30 + √500)/2 = (30 + 22,3607)/2 = **26,1803** ; α₂ = (30 − 22,3607)/2 = 3,8197
- Forme exacte : α = 15 ± 5√5

**Valeurs singulières :** σ₁ = √26,1803 = **5,1167** et σ₂ = √3,8197 = **1,9544** (exactement ce que renvoie `np.linalg.svd(A)`).

**Conséquence réduction de bruit (Eckart-Young) :** la meilleure approximation de A par une matrice de rang 1 est A₁ = σ₁ u₁v₁ᵀ, et l'erreur résiduelle vaut exactement la valeur singulière éliminée : ‖A − A₁‖_F = σ₂ = **1,9544**. On garde l'essentiel — ‖A₁‖_F/‖A‖_F = σ₁/√(σ₁² + σ₂²) = 5,1167/5,4772 ≈ **93 %** de l'énergie — et on jette le reste (le « bruit »).

---

## Étape 5 : Décomposition de Cholesky (P5)

Soit la matrice de précision C = [[4, 2], [2, 10]] (symétrique, définie positive : pivots 4 > 0 et 10 − 2²/4 = 9 > 0). On cherche L triangulaire inférieure telle que L Lᵀ = C.

**Identification des coefficients :**

- l₁₁² = 4 → l₁₁ = **2**
- l₁₁ · l₂₁ = 2 → 2 · l₂₁ = 2 → l₂₁ = **1**
- l₂₁² + l₂₂² = 10 → 1 + l₂₂² = 10 → l₂₂² = 9 → l₂₂ = **3**

Résultat : **L = [[2, 0], [1, 3]]**, et la recontrôle L Lᵀ = [[4+0, 2+0], [2+0, 1+9]] = C passe exactement (`np.linalg.cholesky(C)` donne le même L).

Lecture data science : tirer z ~ N(0, I) puis Lz donne un échantillon de N(0, C) — Cholesky est le moteur de l'échantillonnage gaussien ; c'est aussi le solveur rapide des systèmes normaux des moindres carrés.

---

## Étape 6 : Extraction de l'axe PCA — l'eigenface (P6)

Soit la matrice de corrélation entre les deux premiers pixels du visage : R = [[1, 0,8], [0,8, 1]].

**Valeurs propres de R :**

- det(R − λI) = (1−λ)² − 0,8² = 0 → (1−λ)² = 0,64
- 1 − λ = ±0,8 → λ₁ = **1,8** et λ₂ = 0,2
- Part de variance du premier axe : 1,8/(1,8 + 0,2) = **90 %** — un seul facteur caché explique 90 % de la corrélation entre pixels (interprétation « variable latente »).

**Axe unitaire (eigenface) :**

- (R − 1,8I)v = 0 → [[−0,8, 0,8], [0,8, −0,8]] · [x, y]ᵀ = [0, 0]ᵀ → y = x
- Normalisation : x² + y² = 1 → 2x² = 1 → x = 1/√2
- Axe final unitaire : **v₁ = (0,7071 ; 0,7071)ᵀ**

Contrôle : R · v₁ = 1,8 · v₁ ✓ (`np.allclose` passé).

**Vérification finale** (asserts passés dans le script de vérification) :

- `assert np.isclose(np.linalg.det(A), 10)` et `assert np.allclose(np.linalg.inv(A), [[0.4,-0.1],[-0.2,0.3]])` — distorsion inversible
- `assert np.linalg.matrix_rank(M) == 2` et `assert np.allclose(M[:,0] + M[:,1], M[:,2])` — redondance des visages
- `assert np.allclose(A @ v5, 5 * v5)` avec v₅ = (1,2)/√5 — axe d'échelle
- `assert np.isclose(erreur_rang1, Sigma[1])` — Eckart-Young : erreur = σ₂ = 1,9544
- `assert np.allclose(L @ L.T, C)` — Cholesky exacte
- `assert np.allclose(Rc @ v1, 1.8 * v1)` — eigenface de variance 1,8
