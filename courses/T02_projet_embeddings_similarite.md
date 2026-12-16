# PROJET ML : RECHERCHE SÉMANTIQUE & EMBEDDINGS — TROIS DOCUMENTS, SIX OUTILS (CALCULS DÉTAILLÉS)

**Notebook T02 · Géométrie analytique** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : dans un système de recherche documentaire et de filtrage d'embeddings textuels (RAG), on compare trois documents représentés par la fréquence d'apparition de 3 mots clés (vecteurs « term frequency »). Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_01_04.py`).

**Données de l'étude :** document A : a = (5, −1, 2) (représentation brute avant normalisation) ; document B : b = (1, 2, 0) ; document C : c = (1, 1, 0).

---

## Étape 1 : Les longueurs du document A (P1)

Quelle est la « taille » de a = (5, −1, 2) ? Trois réponses, trois usages.

**Norme L1 (Manhattan) :**

- ‖a‖₁ = |5| + |−1| + |2| = 5 + 1 + 2 = **8,0** — la norme du Lasso (parcimonie)

**Norme L2 (euclidienne) :**

- ‖a‖₂ = √(5² + (−1)² + 2²) = √(25 + 1 + 4) = √30 = **5,477** — la norme du Ridge

**Norme L∞ (maximum) :**

- ‖a‖∞ = max(|5|, |−1|, |2|) = **5,0** — sensible au pic d'un seul mot

Contrôle : ‖a‖∞ ≤ ‖a‖₂ ≤ ‖a‖₁ (5 ≤ 5,477 ≤ 8) — inégalité générale des normes, vérifiée ici au dixième.

---

## Étape 2 : Deux mots clés sans recouvrement (P2)

Les mots « chat » et « voiture » n'apparaissent jamais ensemble : leurs axes sont p = (1, 0, 0) et q = (0, 1, 0).

**Produit scalaire :**

- p · q = (1×0) + (0×1) + (0×0) = 0 + 0 + 0 = **0**

**Cosinus :**

- ‖p‖₂ = √(1²+0²+0²) = 1 ; ‖q‖₂ = √(0²+1²+0²) = 1
- cos θ = (p·q)/(‖p‖₂·‖q‖₂) = 0/(1×1) = **0**

**Angle :** θ = arccos(0) = **90,0°** — les vecteurs sont parfaitement orthogonaux : connaissance indépendante.

---

## Étape 3 : Projeter une requête sur un axe sémantique (P3)

La requête m = (3, 4) doit être décomposée le long de l'axe n = (1, 2) (le thème dominant du corpus) ; le reste sera le « hors-sujet ».

**Produit scalaire m · n :**

- m · n = (3×1) + (4×2) = 3 + 8 = **11**

**Norme carrée ‖n‖₂² :**

- n · n = 1² + 2² = 1 + 4 = **5**

**Coefficient de projection :**

- coef = (m·n)/(n·n) = 11/5 = **2,2**

**Vecteur de projection et résidu :**

- proj_n(m) = 2,2 × (1, 2) = **(2,2 ; 4,4)** — la part « dans le sujet »
- résidu = m − proj_n(m) = (3 − 2,2 ; 4 − 4,4) = **(0,8 ; −0,4)** — le hors-sujet

**Vérification d'orthogonalité :** résidu · n = (0,8×1) + (−0,4×2) = 0,8 − 0,8 = **0** ✓ — le résidu est bien perpendiculaire à l'axe ; c'est exactement la géométrie des moindres carrés.

---

## Étape 4 : Distance et similarité entre deux embeddings (P4)

Soient u = (1, 2, 3) et v = (4, 5, 6) deux phrases encodées.

**Distance euclidienne ‖u − v‖₂ :**

- u − v = (1−4, 2−5, 3−6) = (−3, −3, −3)
- ‖u − v‖₂ = √(9 + 9 + 9) = √27 = 3√3 = **5,196**

**Similarité cosinus entre u et v :**

- u · v = (1×4) + (2×5) + (3×6) = 4 + 10 + 18 = **32**
- ‖u‖₂ = √(1+4+9) = √14 ; ‖v‖₂ = √(16+25+36) = √77
- cos θ = 32/(√14 × √77) = 32/√1078 = **0,9746**

Lecture : distance euclidienne « absolue » ≠ 0 (les vecteurs ne sont pas confondus), mais alignement quasi parfait (cos ≈ 0,97) : u et v pointent dans presque la même direction alors que leurs normes sont respectivement √14 ≈ 3,7 et √77 ≈ 8,8. En recherche vectorielle, on rangera par 1 − cos = **0,0254**, pas par la L2 brute.

---

## Étape 5 : Orthonormaliser l'espace sémantique — Gram-Schmidt (P5)

Les deux axes de la base V = [[1,1],[1,0]] (colonnes v₁ = (1,1), v₂ = (1,0)) ne sont pas orthogonaux — on veut une base Q propre pour projeter sans double-compter.

**Premier vecteur orthonormé e₁ :**

- u₁ = v₁ = (1, 1) ; ‖u₁‖₂ = √(1+1) = √2
- e₁ = u₁/‖u₁‖₂ = (1/√2, 1/√2) ≈ **(0,707 ; 0,707)**

**Second vecteur orthonormé e₂ — on retire la composante sur e₁ :**

- v₂ · e₁ = 1·(1/√2) + 0·(1/√2) = 1/√2
- u₂ = v₂ − (v₂·e₁)·e₁ = (1, 0) − (1/√2)·(1/√2, 1/√2) = (1, 0) − (1/2, 1/2) = **(0,5 ; −0,5)**
- ‖u₂‖₂ = √(0,25 + 0,25) = √0,5 = 1/√2
- e₂ = u₂/‖u₂‖₂ = (0,5·√2, −0,5·√2) ≈ **(0,707 ; −0,707)**

**Base orthonormale finale :** Q = [e₁ | e₂] = [[0,707, 0,707], [0,707, −0,707]] avec QᵀQ = I (contrôle `np.allclose` passé) — c'est la factorisation QR de V.

---

## Étape 6 : L'invariance à l'échelle qui fait marcher le RAG (P6)

Deux documents de même thème, l'un deux fois plus long : w₁ = (2, 1, 0) et w₂ = (4, 2, 0) = 2·w₁ (vecteurs proportionnels).

**Calcul de la similarité cosinus :**

- w₁ · w₂ = (2×4) + (1×2) + (0×0) = 8 + 2 + 0 = **10**
- ‖w₁‖₂ = √(4+1+0) = √5 ; ‖w₂‖₂ = √(16+4+0) = √20 = 2√5
- cos θ = 10/(√5 × 2√5) = 10/10 = **1,0**

Le cosinus vaut exactement **1,0** : multiplier un document par un scalaire ne change rien à sa direction. C'est ce qui rend le cosinus supérieur à la distance euclidienne pour comparer des documents de longueurs différentes (`assert np.isclose(cos, 1.0, atol=1e-12)` passé).

**Vérification finale** (asserts passés dans le script de vérification) :

- `assert np.linalg.norm(a, 1) == 8` et `np.isclose(np.linalg.norm(a, 2), np.sqrt(30))` — normes de A
- `assert np.isclose(coef, 11/5)` et `assert np.allclose(projection, [2.2, 4.4])` et `assert np.isclose(residu @ n, 0)` — projection propre
- `assert np.isclose(np.linalg.norm(u3 - v3), 3*np.sqrt(3))` et cos(u₃,v₃) = 32/√1078 = 0,9746 — distances
- `assert np.allclose(Q.T @ Q, np.eye(2))` — Gram-Schmidt orthonormal
- `assert np.isclose(cosine_sim(w1, w2), 1.0)` — invariance à l'échelle

**Conclusion du projet :** les six outils se composent — normes pour mesurer, produit scalaire pour aligner, projection pour décomposer (moindres carrés), distances pour rapprocher, Gram-Schmidt pour nettoyer la base, cosinus pour comparer malgré l'échelle. Un pipeline RAG elementaire est exactement cette suite.
