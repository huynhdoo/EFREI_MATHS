# GUIDE SYNTHÉTIQUE : OUTILS MATHÉMATIQUES POUR LA DATA SCIENCE

**Synthèse — Géométrie analytique (T02)** · ADIF72, Mathematics for Data Scientists (EFREI)

Ce document rassemble les fiches de synthèse des 6 premiers points méthodologiques du Notebook 2 (Géométrie analytique), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python. Toutes les valeurs numériques citées ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

---

## P1 · Normes d'un vecteur

### 1. À quoi ça sert ?

Mesurer la longueur/magnitude d'un vecteur. Utilisé en régression (Lasso L1 pour la parcimonie, Ridge L2 pour la régularisation) et pour initialiser des algorithmes de clustering (K-Means).

### 2. Calcul manuel

Pour v = (x₁, x₂, x₃) :

- ‖v‖₁ = |x₁| + |x₂| + |x₃| (Manhattan)
- ‖v‖₂ = √(x₁² + x₂² + x₃²) (euclidienne)
- ‖v‖∞ = max(|x₁|, |x₂|, |x₃|) (du maximum)

Référence vérifiée : pour a = (5, −1, 2) → ‖a‖₁ = 5+1+2 = **8** ; ‖a‖₂ = √(25+1+4) = √30 = **5,477** ; ‖a‖∞ = **5**.

### 3. Code Python

```python
import numpy as np
a = np.array([5.0, -1, 2])
np.linalg.norm(a, ord=1)        # 8.0
np.linalg.norm(a, ord=2)        # 5.4772 = sqrt(30)
np.linalg.norm(a, ord=np.inf)   # 5.0
```

---

## P2 · Produit scalaire & angle

### 1. À quoi ça sert ?

Mesurer l'alignement directionnel entre deux vecteurs, détecter l'orthogonalité (u·v = 0) et calculer des angles entre features ou embeddings.

### 2. Calcul manuel

- u·v = x₁y₁ + x₂y₂ + x₃y₃
- cos θ = (u·v) / (‖u‖₂ · ‖v‖₂) ; θ = arccos(cos θ)

Référence vérifiée : pour u = (1, 2, 3) et v = (4, −1, 2) → u·v = 4 − 2 + 6 = **8** ; ‖u‖ = √14, ‖v‖ = √21 → cos θ = 8/√294 = **0,4666** → θ ≈ **62,2°**. Et pour p = (1,0,0), q = (0,1,0) : p·q = **0** → θ = **90°** (orthogonaux).

### 3. Code Python

```python
import numpy as np
u = np.array([1.0, 2, 3]); v = np.array([4.0, -1, 2])
dot_product = u @ v                                  # 8.0
cos_t = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))   # 0.4666
angle = np.degrees(np.arccos(cos_t))                 # 62.19 degres
```

---

## P3 · Projection orthogonale

### 1. À quoi ça sert ?

Décomposer un vecteur en une composante colinéaire à un axe et un résidu orthogonal. Base théorique des moindres carrés en régression linéaire.

### 2. Calcul manuel

- proj_v(u) = [(u·v)/(v·v)] · v
- résidu = u − proj_v(u) ; vérification : résidu · v = 0

Référence vérifiée : projeter m = (3, 4) sur n = (1, 2) → coef = (3+8)/(1+4) = 11/5 = **2,2** → proj = **2,2 × (1, 2) = (2,2 ; 4,4)** ; résidu = **(0,8 ; −0,4)** et résidu · n = 0,8 − 0,8 = **0** ✓.

### 3. Code Python

```python
import numpy as np
m = np.array([3.0, 4]); n = np.array([1.0, 2])
coef = (m @ n) / (n @ n)                 # 2.2
projection = coef * n                    # [2.2, 4.4]
residu = m - projection                  # [0.8, -0.4]
# assert np.isclose(residu @ n, 0)
```

---

## P4 · Distances géométriques

### 1. À quoi ça sert ?

Mesurer l'écart ou la dissimilarité absolue entre deux points de données. Cœur des algorithmes KNN, K-Means et SVM.

### 2. Calcul manuel

- d_L1(a,b) = Σ|aᵢ − bᵢ| ; d_L2(a,b) = √Σ(aᵢ − bᵢ)² ; d_L∞(a,b) = max|aᵢ − bᵢ|

Référence vérifiée : entre a = (1, 2, 3) et b = (4, 6, 3) → écarts (−3, −4, 0) → d_L1 = 3+4+0 = **7** ; d_L2 = √(9+16+0) = **5** ; d_L∞ = **4**.

### 3. Code Python

```python
import numpy as np
a = np.array([1.0, 2, 3]); b = np.array([4.0, 6, 3])
np.linalg.norm(a - b, ord=1)        # 7.0
np.linalg.norm(a - b, ord=2)        # 5.0
np.linalg.norm(a - b, ord=np.inf)   # 4.0
```

---

## P5 · Gram-Schmidt (orthonormalisation)

### 1. À quoi ça sert ?

Transformer une famille de vecteurs libres en une base orthonormale (norme 1, deux à deux orthogonaux). Utilisé pour la décomposition QR, socle de la SVD et du PCA.

### 2. Calcul manuel

1. u₁ = v₁ ; e₁ = u₁/‖u₁‖
2. u₂ = v₂ − (v₂·e₁)·e₁ ; e₂ = u₂/‖u₂‖
3. uₖ = vₖ − Σⱼ<ₖ (vₖ·eⱼ)·eⱼ ; eₖ = uₖ/‖uₖ‖

Référence vérifiée : sur v₁ = (1,1), v₂ = (1,0) → e₁ = **(0,7071 ; 0,7071)** ; u₂ = (1,0) − (1/√2)·e₁ = (0,5 ; −0,5) → e₂ = **(0,7071 ; −0,7071)**. La matrice Q = [e₁ | e₂] vérifie QᵀQ = I.

### 3. Code Python

```python
import numpy as np
V = np.array([[1.0, 1.0], [1.0, 0.0]])
Q, R = np.linalg.qr(V)        # Q orthonormale : Q.T @ Q = I
# assert np.allclose(Q.T @ Q, np.eye(2))
```

---

## P6 · Similarité cosinus

### 1. À quoi ça sert ?

Comparer la direction de deux vecteurs de caractéristiques en s'affranchissant complètement de leur échelle/longueur — l'outil de base de la recherche vectorielle (textes, embeddings, RAG).

### 2. Calcul manuel

- Sim(u, v) = cos θ = (u·v) / (‖u‖₂ · ‖v‖₂), comprise entre −1 (opposés), 0 (orthogonaux) et 1 (alignés)
- Distance cosinus associée : d = 1 − Sim

Référence vérifiée : pour w₂ = 2·w₁ (documents proportionnels, w₁ = (2,1,0), w₂ = (4,2,0)) → cos = 10/(√5 · 2√5) = 10/10 = **1,0** — invariance absolue à l'échelle. Sur documents TF : sim(doc1, doc2) = 13/14 = **0,9286** > sim(doc1, doc3) = 10/√574 = **0,4174**.

### 3. Code Python

```python
import numpy as np
def cosine_sim(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
sim = cosine_sim(np.array([3, 1, 2, 0]), np.array([2, 1, 3, 0]))   # 0.9286
dist_cos = 1 - sim
```

---

## Récapitulatif des 6 points

| Point | L'essentiel |
|---|---|
| **1 · Normes** | L1 = parcimonie (Lasso), L2 = régularisation (Ridge), L∞ = max |
| **2 · Produit scalaire** | u·v = ‖u‖‖v‖cos θ ; u·v = 0 ⇔ orthogonalité |
| **3 · Projection** | proj_v(u) = [(u·v)/(v·v)]·v ; résidu ⊥ v — fondement des moindres carrés |
| **4 · Distances** | KNN/K-Means vivent dans la métrique choisie (L1, L2, L∞) |
| **5 · Gram-Schmidt** | famille libre → base orthonormale ; QR, socle de SVD/PCA |
| **6 · Similarité cosinus** | direction seule, échelle ignorée ; d_cos = 1 − cos |

**Réflexe examen :** avant tout calcul d'angle, vérifier que les normes sont non nulles ; et sur documents, privilégier le cosinus — un document deux fois plus long reste à distance cosinus **0** (cos = 1). Voir `T02_projet_embeddings_similarite.md` pour le cas d'étude complet calculé pas à pas.
