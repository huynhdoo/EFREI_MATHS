# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Algèbre linéaire (T01)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 1 (Algèbre linéaire), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

---

## P1 · Systèmes linéaires & transformations

### 1. À quoi ça sert ?

Déterminer si un système Ax = b admet une solution unique (det ≠ 0). L'inverse A⁻¹ permet de résoudre le système et d'inverser une distorsion ; la matrice de rotation modifie l'orientation spatiale des coordonnées sans déformer les normes.

### 2. Calcul manuel

Pour A = [[a, b], [c, d]] :

- det(A) = ad − bc
- A⁻¹ = (1/det) · [[d, −b], [−c, a]]
- R_θ = [[cos θ, −sin θ], [sin θ, cos θ]]

Référence vérifiée : pour A = [[3, 1], [2, 4]] → det(A) = 3·4 − 1·2 = 12 − 2 = **10**, donc A⁻¹ = (1/10)[[4, −1], [−2, 3]] = **[[0,4 ; −0,1], [−0,2 ; 0,3]]**. La rotation de 90° envoie (1, 0) sur **(0, 1)** et conserve les normes (R Rᵀ = I).

### 3. Code Python

```python
import numpy as np
A = np.array([[3, 1], [2, 4]])
det = np.linalg.det(A)                      # 10.0
inv = np.linalg.inv(A)                      # [[0.4, -0.1], [-0.2, 0.3]]
theta = np.radians(90)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
# assert np.isclose(det, 10) ; assert np.allclose(inv, [[0.4,-0.1],[-0.2,0.3]])
```

---

## P2 · Rang, bases & sous-espaces

### 1. À quoi ça sert ?

Détecter la redondance dans un jeu de données (colonnes colinéaires), réduire la dimensionnalité sans perte d'information, vérifier la couverture complète d'un espace (famille génératrice).

### 2. Calcul manuel

Échelonner la matrice par lignes (pivot de Gauss) :

- le rang est le **nombre de pivots non nuls** à la fin de l'échelonnement ;
- si le rang d'une famille de n vecteurs de ℝⁿ vaut n, la famille forme une **base**.

Référence vérifiée : pour la matrice M = [[3,1,4],[1,3,4],[2,4,6],[4,2,6]] (trois visages 2×2 empilés en colonnes) → Rang(M) = **2** < 3 : la troisième colonne est la somme des deux premières (c₃ = c₁ + c₂) — redondance stricte.

### 3. Code Python

```python
import numpy as np
M = np.array([[3, 1, 4], [1, 3, 4], [2, 4, 6], [4, 2, 6]])
rang = np.linalg.matrix_rank(M)             # 2
est_une_base = not np.isclose(np.linalg.det(M[:3, :3]), 0)
```

---

## P3 · Valeurs propres & vecteurs propres

### 1. À quoi ça sert ?

Identifier les directions de transformation principale d'une matrice (dilatation pure), analyser la stabilité des systèmes dynamiques et modéliser des algorithmes de centralité (PageRank).

### 2. Calcul manuel

1. Résoudre l'équation caractéristique det(A − λI) = 0 pour trouver les valeurs propres λ.
2. Pour chaque λ, résoudre (A − λI)v = 0 pour extraire le vecteur propre v.

Référence vérifiée : pour A = [[3, 1], [2, 4]] → λ² − 7λ + 10 = 0 → (λ−2)(λ−5) = 0 → λ₁ = **2**, λ₂ = **5**, avec v₂ ∝ (1, 2). Contrôles : λ₁ + λ₂ = 7 = trace(A) et λ₁λ₂ = 10 = det(A).

### 3. Code Python

```python
import numpy as np
A = np.array([[3, 1], [2, 4]])
valeurs, vecteurs = np.linalg.eig(A)        # valeurs : [2, 5]
# verification : assert np.allclose(A @ vecteurs, vecteurs * valeurs)
```

---

## P4 · SVD (décomposition en valeurs singulières)

### 1. À quoi ça sert ?

Compresser des matrices ou filtrer le bruit en extrayant la meilleure approximation de rang faible (théorème d'Eckart-Young). Applicable à toute matrice, même non carrée — c'est le socle numérique du PCA.

### 2. Calcul manuel

1. Calculer AᵀA et ses valeurs propres αᵢ ; les valeurs singulières sont σᵢ = √αᵢ.
2. Les vecteurs propres de AᵀA forment V, ceux de AAᵀ forment U.

Référence vérifiée : pour A = [[3, 1], [2, 4]] → AᵀA = [[13, 11], [11, 17]] ; α² − 30α + 100 = 0 (Δ = 500) → α₁ = 15 + 5√5 = **26,1803**, α₂ = 15 − 5√5 = 3,8197 → σ₁ = **5,1167**, σ₂ = **1,9544**. L'erreur de la meilleure approximation de rang 1 vaut exactement σ₂ = 1,9544 (norme de Frobenius) — c'est Eckart-Young.

### 3. Code Python

```python
import numpy as np
A = np.array([[3, 1], [2, 4]])
U, Sigma, Vt = np.linalg.svd(A)             # Sigma = [5.1167, 1.9544]
A_rang1 = U[:, :1] @ np.diag(Sigma[:1]) @ Vt[:1, :]
erreur = np.linalg.norm(A - A_rang1, 'fro') # = Sigma[1] = 1.9544 (Eckart-Young)
```

---

## P5 · Diagonalisation & décomposition de Cholesky *(MML ch. 4.3-4.4)*

### 1. À quoi ça sert ?

Diagonalisation : calculer efficacement Aᵏ = P Dᵏ P⁻¹ (puissances de matrice, chaînes de Markov). Cholesky : factoriser une matrice symétrique définie positive en L Lᵀ pour accélérer les moindres carrés ou échantillonner des Gaussianes.

### 2. Calcul manuel

- Diagonalisation : A = P D P⁻¹ avec P = vecteurs propres, D = diag(valeurs propres).
- Cholesky : identifier les coefficients de L Lᵀ = C, L triangulaire inférieure.

Référence vérifiée : pour C = [[4, 2], [2, 10]] → l₁₁² = 4 → l₁₁ = 2 ; l₁₁l₂₁ = 2 → l₂₁ = 1 ; l₂₁² + l₂₂² = 10 → l₂₂ = √9 = 3 → **L = [[2, 0], [1, 3]]** et L Lᵀ = C exactement.

### 3. Code Python

```python
import numpy as np
A = np.array([[3, 1], [2, 4]])
D_vals, P = np.linalg.eig(A)                # A = P diag(D_vals) P^-1
C = np.array([[4, 2], [2, 10]])
L = np.linalg.cholesky(C)                   # [[2, 0], [1, 3]] ; L @ L.T == C
```

---

## P6 · PCA — perspective variable latente *(MML ch. 10.7)*

### 1. À quoi ça sert ?

Projeter des données de haute dimension sur des axes orthogonaux maximisant la variance. Perspective variable latente : expliquer les corrélations observées entre variables par un petit nombre de facteurs cachés (une « eigenface » commune aux pixels corrélés).

### 2. Calcul manuel

1. Centrer les données (soustraire la moyenne colonne par colonne).
2. Calculer la matrice de covariance ou de corrélation C = (1/n) XᵀX.
3. Extraire valeurs et vecteurs propres de C ; le vecteur propre associé à la plus grande valeur propre est le premier axe.

Référence vérifiée : pour la matrice de corrélation R = [[1, 0,8], [0,8, 1]] → (1−λ)² = 0,64 → λ₁ = **1,8**, λ₂ = 0,2. Axe principal (eigenface) : y = x normalisé → v₁ = **(0,7071 ; 0,7071)** ; part de variance expliquée = 1,8/(1,8+0,2) = **90 %** avec un seul axe.

### 3. Code Python

```python
import numpy as np
corr = np.array([[1.0, 0.8], [0.8, 1.0]])
valeurs, vecteurs = np.linalg.eig(corr)     # valeurs : 0.2 et 1.8
# PC1 (SVD sur data centree, nuage etire seed 0) : part de variance = 0.9066
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Systèmes & transformations** | det ≠ 0 ⇔ inversible ; x = A⁻¹b ; les rotations préservent les normes |
| **2 · Rang, bases** | échelonner par Gauss ; rang = nombre de pivots ; rang < n ⇔ redondance |
| **3 · Valeurs propres** | det(A−λI) = 0 ; Σλ = trace, Πλ = det ; directions de dilatation pure |
| **4 · SVD** | σᵢ = √(eig de AᵀA) ; meilleure approximation de rang k : erreur = σ_{k+1} |
| **5 · Cholesky** | C = L Lᵀ (SPD) ; moindres carrés accélérés, échantillonnage gaussien |
| **6 · PCA** | centrer → covariance → vecteur propre de la plus grande valeur propre = 1er axe |

**Réflexe examen :** somme des valeurs propres = trace, produit = det — le contrôle le moins cher de l'examen ; et l'erreur de rang 1 d'une SVD vaut exactement σ₂. Voir `T01_projet_calculs_de_bruit.md` pour le cas d'étude complet calculé pas à pas.
