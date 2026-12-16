# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Calcul différentiel & optimisation (T03)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 3 (Calcul différentiel & optimisation), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

---

## P1 · Dérivées & gradient (analytique et numérique)

### 1. À quoi ça sert ?

La dérivée mesure la sensibilité d'une sortie à une entrée ; le gradient ∇f est le vecteur des dérivées partielles — la direction de la plus forte pente. Tout l'apprentissage automatique repose sur son calcul (règles de dérivation, puis rétropropagation).

### 2. Calcul manuel

- f(x) = x³ → f′(x) = 3x² (donc f′(2) = 12)
- Règle de la chaîne : g(x) = sin(x²) → g′(x) = cos(x²) · 2x
- f(x, y) = x² + 3xy + y² → ∇f = (2x + 3y, 3x + 2y)

Référence vérifiée : g′(0,7) = cos(0,49) × 1,4 = **1,2353** (la dérivée numérique centrée donne le même chiffre) ; ∇f(1, 2) = (2+6, 3+4) = **(8, 7)**.

### 3. Code Python

```python
import numpy as np
def derive_numerique(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)          # central difference, O(h^2)
g_prime = np.cos(0.7 ** 2) * 2 * 0.7                # 1.2353
grad = np.array([2*1 + 3*2, 3*1 + 2*2])             # [8, 7]
```

---

## P2 · Descente de gradient, convexité & Hessian

### 1. À quoi ça sert ?

Minimiser une fonction de perte en descendant le gradient ; la convexité (Hessian définie positive) garantit que tout minimum local est global — la descente converge.

### 2. Calcul manuel

Pour f(x) = (x−3)² + (x+1)², f′(x) = 4x − 4 = 0 → x* = **1**, f(1) = 4 + 4 = **8**. Avec x₀ = −5 et α = 0,1, la récurrence x ← x − 0,1(4x−4) se résout : xₖ − 1 = 0,6ᵏ·(x₀ − 1) — contraction géométrique de ratio **0,6** par itération (x₁ = −2,6 ; x₂ = −1,16 ; x₃ = −0,296...).

Référence vérifiée : g(x,y) = x² + y² − 2x − 4y + 10 a pour Hessian H = 2I (valeurs propres **2 et 2** > 0 → strictement convexe) et pour minimum **(1, 2)** de valeur g(1,2) = 1+4−2−8+10 = **5**.

### 3. Code Python

```python
import numpy as np
from scipy import optimize
df1 = lambda x: 4*x - 4
x = -5.0
for _ in range(200):                 # gradient descent, lr = 0.1
    g = df1(x)
    if abs(g) < 1e-8: break
    x -= 0.1 * g                     # x -> 1.0 (ratio 0.6 per step)
res = optimize.minimize(lambda v: v[0]**2 + v[1]**2 - 2*v[0] - 4*v[1] + 10,
                        x0=[0., 0.], jac=lambda v: [2*v[0]-2, 2*v[1]-4])
# res.x = [1, 2] ; res.fun = 5.0 ; eigvalsh([[2,0],[0,2]]) = [2, 2]
```

---

## P3 · Régression linéaire par descente de gradient

### 1. À quoi ça sert ?

Le jouet canonique de l'apprentissage : minimiser la MSE par GD et vérifier que l'algorithme itératif retrouve la solution fermée des moindres carrés.

### 2. Calcul manuel

β₁ = S_xy/S_xx, β₀ = ȳ − β₁x̄. Référence vérifiée sur x = (0,1,2,3,4), y = (1,3,4,5,7) : x̄ = 2, ȳ = 4 ; S_xy = 6+1+0+1+6 = **14** ; S_xx = 4+1+0+1+4 = **10** → β₁ = 14/10 = **1,4**, β₀ = 4 − 1,4×2 = **1,2**.

Sur le nuage du notebook (seed 42, n = 200, y = 2,5x + 1 + N(0, 0,5²)), après 2000 pas (lr = 0,01) : θ̂ = **2,533**, b̂ = **1,010**, MSE = **0,2490** — à 10⁻³ près la solution fermée `np.linalg.lstsq` (2,533 ; 1,010).

### 3. Code Python

```python
import numpy as np
x = np.array([0., 1, 2, 3, 4]); y = np.array([1., 3, 4, 5, 7])
beta1 = ((x - x.mean())*(y - y.mean())).sum() / ((x - x.mean())**2).sum()  # 1.4
beta0 = y.mean() - beta1 * x.mean()                 # 1.2
# GD on the seed-42 cloud : theta = 2.533, b = 1.010 == closed-form OLS
```

---

## P4 · Logistique, Jacobien & backpropagation *(MML ch. 5.3-5.6)*

### 1. À quoi ça sert ?

Le Jacobien J_ij = ∂fᵢ/∂xⱼ généralise la dérivée aux fonctions vectorielles ; la backpropagation n'est que la règle de la chaîne organisée sur le Jacobien du réseau. Le gradient de la log-loss est (p − y)·x — le même schéma « erreur × entrée » que la régression.

### 2. Calcul manuel

- f(x, y) = x²y en (2, 3) : ∂f/∂x = 2xy = **12** ; ∂f/∂y = x² = **4** ; ∇f = (12, 4)
- f = (x²y, sin(xy), x + y³) en (0,7, −0,4) : J = [[2xy, x²], [y·cos(xy), x·cos(xy)], [1, 3y²]] = [[−0,56, 0,49], [−0,3844, 0,6727], [1, 0,48]]
- Log-loss : ∇_w = (1/n)·Xᵀ(σ(Xw+b) − y)

Référence vérifiée : sur le nuage seed 42 (vrais poids w = (1,5, −2,0)), la GD sur la log-loss donne ŵ = **(1,372 ; −1,831)** et une accuracy de **0,785**.

### 3. Code Python

```python
import numpy as np
def J_f(x, y):
    return np.array([[2*x*y,          x**2],
                     [y*np.cos(x*y),  x*np.cos(x*y)],
                     [1.,             3*y**2]])
J = J_f(0.7, -0.4)                  # [[-0.56, 0.49], [-0.3844, 0.6727], [1, 0.48]]
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def log_loss_grad(w, b, X, y):
    err = sigmoid(X @ w + b) - y
    return (1/len(y)) * (X.T @ err), (1/len(y)) * np.sum(err)
```

---

## P5 · Hessian, Taylor & Newton *(MML ch. 5.7-5.8)*

### 1. À quoi ça sert ?

L'ordre 2 (Hessian) corrige la pente : Newton x ← x − H⁻¹∇f converge quadratiquement (double les chiffres exacts à chaque pas) là où la GD converge linéairement ; la signature du Hessian classe les points critiques (min / max / selle).

### 2. Calcul manuel

- Taylor 2 pour une quadratique f(v) = ½vᵀAv − bᵀv est **exact** : A = [[3,1],[1,2]], b = (1,−1), x₀ = (0,3, −0,2), v = (0,5, 0,4) → f(x₀+v) = **0,56** = T₂ (T₁ = −0,175 : l'ordre 1 se trompe de 0,735)
- Un pas de Newton sur une quadratique atterrit au minimum exact : x₀ − A⁻¹∇f(x₀) = **(0,6 ; −0,8)** = A⁻¹b
- Newton sur x² − 4 depuis x₀ = 3 : x₁ = **13/6 ≈ 2,1667**, x₂ = **313/156 ≈ 2,0064** — erreurs ÷24 puis ÷650 : quadratique
- Selle : f = x⁴/4 − x² + xy + y⁴/4 en (1, −0,5) : H = [[1, 1], [1, 0,75]], valeurs propres **(−0,1328 ; 1,8828)** — signes opposés → point selle

### 3. Code Python

```python
import numpy as np
Aq = np.array([[3., 1.], [1., 2.]]); bq = np.array([1., -1.])
fq = lambda v: 0.5 * v @ Aq @ v - bq @ v
x0 = np.array([0.3, -0.2]); v = np.array([0.5, 0.4])
grad = Aq @ x0 - bq
T2 = fq(x0) + grad @ v + 0.5 * v @ Aq @ v          # == fq(x0 + v) = 0.56 (exact)
x_newton = x0 - np.linalg.solve(Aq, grad)          # [0.6, -0.8] = argmin exact
# Newton on x^2-4 :  x = (x + 4/x) / 2  ->  13/6, 313/156 (quadratic convergence)
```

---

## P6 · Optimisation contrainte — Lagrange/KKT *(MML ch. 7.2)*

### 1. À quoi ça sert ?

Régularisation (L2 = contrainte sur la norme), SVM (marges = contraintes), descente de gradient projetée — tout problème « minimiser sous contrainte » se résout par les conditions de Karush-Kuhn-Tucker.

### 2. Calcul manuel

Égalité : min x² + y² sous x + y = 2 → ∇f = λ∇g donne (2x, 2y) = λ(1, 1) → x = y ; la contrainte impose **x* = y* = 1**, f* = **2**, λ* = **2**.

Inégalité (complémentarité) : min (x−3)² + (y−4)² sous x² + y² ≤ 1 — l'optimum libre (3,4) est hors du disque → la contrainte est active, optimum sur le bord, au point du cercle le plus proche : (3,4)/‖(3,4)‖ = **(0,6 ; 0,8)**, f* = 2,4² + 3,2² = 5,76 + 10,24 = **16**. Le multiplicateur « s'allume » exactement quand la contrainte serre (λ > 0, sinon λ = 0).

### 3. Code Python

```python
import numpy as np
from scipy.optimize import minimize
r = minimize(lambda v: v[0]**2 + v[1]**2, x0=[5., 0.],
             constraints={'type': 'eq', 'fun': lambda v: v[0] + v[1] - 2},
             method='SLSQP')                       # x* = [1, 1], f* = 2
r2 = minimize(lambda v: (v[0]-3)**2 + (v[1]-4)**2, x0=[0.9, 0.1],
              constraints=[{'type': 'ineq',
                            'fun': lambda v: 1 - v[0]**2 - v[1]**2}],
              method='SLSQP')                     # x* = [0.6, 0.8], f* = 16
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Dérivées & gradient** | ∇f = direction de plus forte pente ; règle de la chaîne = moteur de tout |
| **2 · GD & convexité** | x ← x − α∇f ; H > 0 ⇒ convexe ⇒ convergence vers l'unique minimum |
| **3 · Régression par GD** | la GD itérative = la solution fermée des moindres carrés (à 10⁻³) |
| **4 · Jacobien & backprop** | backprop = règle de chaîne sur le Jacobien ; grad log-loss = Xᵀ(p−y)/n |
| **5 · Hessian & Newton** | ordre 2 : convergence quadratique ; signe des eig de H ⇒ min/max/selle |
| **6 · Lagrange/KKT** | ∇f = λ∇g à l'optimum ; λ = prix de la contrainte (0 si inactive) |

**Réflexe examen :** Hessian définie positive ⇒ minimum global garanti (convexe) ; au point selle, une valeur propre est négative. Référence chiffrée : H = [[1,1],[1,0,75]] → eig (−0,13 ; 1,88) → selle, pas de minimum. Voir `T03_projet_entrainement_reseaux.md` pour le cas d'étude complet calculé pas à pas.
