# PROJET ML : TEST A/B — TROIS LECTURES D'UNE MÊME EXPÉRIENCE (CALCULS DÉTAILLÉS)

**Notebook T06 · Inférence statistique & tests** — ADIF72, Mathematics for Data Scientists (EFREI)

Ce document présente un cas d'étude complet : une entreprise compare deux versions d'une page (A vs B) et doit décider. Le problème est résolu par les six outils du notebook — test t, Mann-Whitney, ANOVA, chi-deux, Bêta-Binomiale, théorie de la décision — puis conclu par l'exemple intégrateur « un A/B test, trois lectures ». Chaque étape mathématique est détaillée de manière exhaustive, sans aucun saut de calcul. Toutes les valeurs ont été recalculées et assertées (`code/_verify_courses_05_07.py`).

---

## Étape 1 : Le test t sur une mesure continue (P1)

Avant de tester les conversions, on vérifie une mesure continue : n = 16 paniers, X̄ = 103 €, s = 4 €. H₀: μ = 100 ; H₁: μ ≠ 100.

**Statistique t (σ inconnu → loi de Student) :**

- SE = s/√n = 4/√16 = 4/4 = 1
- t = (103 − 100)/1 = **3,0**

**p-value bilatérale, df = n−1 = 15 :**

- p = 2·P(T₁₅ > 3) = **0,0090** < 0,05 → **rejeter H₀** : le panier moyen diffère de 100 €.

---

## Étape 2 : Mann-Whitney sans hypothèse de normalité (P2)

Les scores d'un questionnaire (échelle ordinale) ne sont pas normaux : deux groupes de 10, décalés de 5 points : a = (1…10), b = (6…15).

**Combinaison et mise en rangs (20 valeurs) :** les valeurs 1…5 (exclusives à a) portent les rangs 1…5 ; les paires ex-aequo (6,6), (7,7), (8,8), (9,9), (10,10) occupent les paires de rangs 6-7, 8-9, 10-11, 12-13, 14-15 → **rangs moyens 6,5 ; 8,5 ; 10,5 ; 12,5 ; 14,5** ; les valeurs 11…15 (exclusives à b) portent les rangs 16…20.

**Somme des rangs de a :**

- R_a = (1+2+3+4+5) + (6,5+8,5+10,5+12,5+14,5) = 15 + 52,5 = **67,5**
- U_a = R_a − n_a(n_a+1)/2 = 67,5 − 55 = **12,5**

**Contre-vérification par la définition « paires gagnantes »** (U = #gagnées + 0,5·#ex-aequo sur les 100 couples) : a=6 fait match nul avec b=6 (0,5) ; a=7 gagne 6 (1) + nul avec 7 (0,5) = 1,5 ; puis 2,5 ; 3,5 ; 4,5 → total 0,5 + 1,5 + 2,5 + 3,5 + 4,5 = **12,5** ✓.

**p-value bilatérale = 0,00508** < 0,01 → différence significative, sans aucune hypothèse de normalité.

---

## Étape 3 : ANOVA — le test ne doit PAS trouver une différence inexistante (P3)

Contrôle qualité du test lui-même : 3 groupes de 30 tirés de la **même** loi N(0,1) (seed 0). H₀ : les trois moyennes sont égales — H₀ est vraie ici, un bon test ne doit donc pas la rejeter.

**Décomposition :** F = (SSB/df_between)/(SSW/df_within), avec ici SSB ≈ SSW (pas d'effet groupe).

- Résultat vérifié : F = **1,374**, p = **0,258** > 0,05 → **on ne rejette pas H₀** ✓

Rappel de l'usage normal (démontré dans le notebook avec un effet réel) : F = 36,35, p ≈ 0, puis **Tukey HSD** = 1,289 isole les paires : g0-g1 n/d ; g0-g2 et g1-g2 SIGNIFICATIFS.

---

## Étape 4 : Chi-deux de conformité — le dé est-il truqué ? (P4)

300 lancers d'un dé à 6 faces : obs = (50, 54, 48, 52, 46, 50). H₀ : dé équilibré (attente 50 par face).

**Écarts et contributions :**

| Face | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| obs − att | 0 | +4 | −2 | +2 | −4 | 0 |
| (obs−att)²/att | 0 | 16/50 | 4/50 | 4/50 | 16/50 | 0 |

- χ² = (0 + 16 + 4 + 4 + 16 + 0)/50 = 40/50 = **0,800**
- df = 6 − 1 = **5** → p = P(χ²₅ > 0,800) = **0,977** > 0,05

Conclusion : aucune preuve de truquage — le dé semble équilibré.

---

## Étape 5 : Mise à jour bayésienne d'une proportion (P5)

Un premier mini-test A/B sur 10 visiteurs donne 8 conversions côté B. Prior neutre : p ~ Bêta(1,1) (uniforme).

**Conjugaison Bêta-Binomiale :**

- Posterior : Bêta(1+8, 1+10−8) = **Bêta(9, 3)**
- Espérance a posteriori : E[p | données] = 9/(9+3) = **0,750**
- Probabilité directe : P(p > 0,5 | données) = 1 − F_Bêta(0,5 ; 9,3) = **0,96729**

Avantage sur le test : une réponse probabiliste immédiate (« 96,7 % que le taux dépasse 50 % »), sans p-value ni α à choisir.

---

## Étape 6 : Décider sous coûts asymétriques (P6)

Le service marketing hésite : publier B coûte une migration (si B est en fait moins bon). Matrice des coûts C = [[0, 100], [20, 0]] — rester à A quand B est meilleur coûte 100 (passer à côté du gain) ; migrer quand B est pire coûte 20 (migration perdue). Croyance actuelle : P(B meilleur) = 0,5.

**Coûts attendus :**

- E[cost | publier B] = 0,5×20 + 0,5×0 = **10**
- E[cost | rester à A] = 0,5×0 + 0,5×100 = **50**

→ publier B (minimise le coût attendu). À 50/50 déjà, l'asymétrie des coûts tranche avant même de regarder les données.

---

## Étape 7 : L'exemple intégrateur — un A/B test, trois lectures (P7)

Données (seed 706) : n_A = n_B = 800 visiteurs ; conversions observées **74/800** (A) et **121/800** (B).

### Lecture 1 — fréquentiste : test z des proportions

- p̂_A = 74/800 = 0,0925 ; p̂_B = 121/800 = 0,15125
- Proportion poolée (sous H₀: p_A = p_B) : p̄ = (74+121)/1600 = **195/1600 = 0,121875**
- SE = √(p̄(1−p̄)(1/800 + 1/800)) = √(0,121875 × 0,878125 × 0,0025) ≈ 0,01636
- z = (0,15125 − 0,0925)/SE = **3,59**
- p-value bilatérale = **0,0003** < 0,05 → **rejeter H₀** : les taux diffèrent.

### Lecture 2 — bayésienne : Bêta-Binomiale + Monte-Carlo

Postérieurs (prior Bêta(1,1) de part et d'autre) : p_A | D ~ Bêta(75, 727) ; p_B | D ~ Bêta(122, 680). Tirages Monte-Carlo (50 000) :

- **P(p_B > p_A | données) = 1,000**

### Lecture 3 — décision : le gain attendu

- Δconversion = 0,15125 − 0,0925 = 0,05875
- Gain si on publie B sur 100 000 visiteurs = 0,05875 × 100 000 = **5 875 conversions**

**Conclusion du projet :** les trois lectures convergent (z significatif, posterior quasi-certain, gain positif) → publier B. Le test z seul aurait dit « significatif » ; le bayésien dit « à quel point » ; la décision dit « combien ça rapporte ».

**Réflexe examen annexé (P7 du notebook) :** z = 1,8 en deux queues → p = 2(1 − Φ(1,8)) = **0,0719** > 0,05 → ne pas rejeter H₀. « Proche du seuil » n'est pas « significatif ».
