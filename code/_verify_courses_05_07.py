"""Verification of every numeric value quoted in the T05-T07 course files
(courses/T05_*, T06_*, T07_* .md/.pdf).

Each value is recomputed independently (deterministic reseeding of the
notebook generators) and asserted. Run:
    python3 code/_verify_courses_05_07.py
Success marker: "ALL COURSE VALUES VERIFIED" printed at the end.
"""
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.dummy import DummyClassifier

np.set_printoptions(precision=4, suppress=True, linewidth=100)
checks = []


def check(name, got, want, atol=1e-3):
    ok = np.allclose(np.asarray(got, dtype=float),
                     np.asarray(want, dtype=float), atol=atol)
    checks.append((name, ok, got, want))
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: got {got}, expected {want}")
    assert ok, name


def bayes_linear_reg(X, y, alpha, beta, m0=None):
    """Posterior of Bayesian linear regression, N(m0, alpha^-1 I) prior."""
    m0 = np.zeros(X.shape[1]) if m0 is None else m0
    S0_inv = alpha * np.eye(X.shape[1])
    S_N_inv = S0_inv + beta * (X.T @ X)
    S_N = np.linalg.inv(S_N_inv)
    m_N = S_N @ (S0_inv @ m0 + beta * (X.T @ y))
    return m_N, S_N


print("=" * 30, "T05 — Modélisation statistique", "=" * 30)
# P1 : X ~ N(5, 2^2), n = 100  ->  Var(Xbar) = sigma^2 / n
check("T05.P1.var_xbar", 4 / 100, 0.04)
# P2 : Xbar ~ N(100, (15/sqrt(9))^2) = N(100, 5^2); P(Xbar > 105) = 1 - Phi(1)
z_p2 = (105 - 100) / (15 / 3)
check("T05.P2.z", z_p2, 1.0)
check("T05.P2.p", 1 - stats.norm.cdf(105, 100, 5), 0.1587)
check("T05.P2.Phi(1)", stats.norm.cdf(1), 0.8413)
# P3 : Var(Xbar, n=25) = 1/25 ; Var((X1+X2)/2) = (1/4)(1+1)
check("T05.P3", [1 / 25, 0.25 * (1 + 1)], [0.04, 0.5])
check("T05.P3.efficiency", 0.5 / 0.04, 12.5)   # (X1+X2)/2 12.5x moins précis
# P4 : IC95 proportion, n=100, phat=0.60
se_p4 = np.sqrt(0.6 * 0.4 / 100)
check("T05.P4.se", se_p4, 0.0490, atol=1e-4)
check("T05.P4.IC", [0.6 - 1.96 * se_p4, 0.6 + 1.96 * se_p4], [0.5040, 0.6960])
# P5a : hand regression on (0,1),(1,3),(2,5),(3,7),(4,9)
xr = np.array([0., 1, 2, 3, 4]); yr = np.array([1., 3, 5, 7, 9])
Sxy = ((xr - xr.mean()) * (yr - yr.mean())).sum()
Sxx = ((xr - xr.mean()) ** 2).sum()
b5 = Sxy / Sxx; a5 = yr.mean() - b5 * xr.mean()
check("T05.P5a.Sxy_Sxx", [Sxy, Sxx], [20.0, 10.0])
check("T05.P5a.ab", [b5, a5], [2.0, 1.0])
# P5b : r on x=(1,2,3,4), y=(2,1,4,3)
xm = np.array([1., 2, 3, 4]); ym = np.array([2., 1, 4, 3])
check("T05.P5b.r", np.corrcoef(xm, ym)[0, 1], 0.6)
check("T05.P5b.r2", 0.6 ** 2, 0.36)
# P6 : Y = X^2, X ~ N(0,1) -> E[Y]=1 (mu4=3, Var=3-1)
E6 = stats.norm(0, 1).moment(2); V6 = stats.norm(0, 1).moment(4) - E6 ** 2
check("T05.P6.EV", [E6, V6], [1.0, 2.0])
# Integrator (seed 705, n=120, y = 2x + 1 + N(0,1), x ~ U(0,5))
rng7 = np.random.default_rng(705); n7 = 120
x7 = rng7.uniform(0, 5, n7); y7 = 2.0 * x7 + 1.0 + rng7.normal(0, 1.0, n7)
X7 = np.column_stack([np.ones(n7), x7])
beta_hat = np.linalg.lstsq(X7, y7, rcond=None)[0]
resid7 = y7 - X7 @ beta_hat
s2_7 = resid7 @ resid7 / (n7 - 2)
se_7 = np.sqrt(s2_7 * np.linalg.inv(X7.T @ X7)[1, 1])
check("T05.int.beta1", beta_hat[1], 1.956, atol=5e-4)
check("T05.int.IC", [beta_hat[1] - 1.96 * se_7, beta_hat[1] + 1.96 * se_7],
      [1.822, 2.091], atol=5e-4)
reg7 = LinearRegression().fit(x7.reshape(-1, 1), y7)
r2_7 = reg7.score(x7.reshape(-1, 1), y7)
r7 = np.corrcoef(x7, y7)[0, 1]
check("T05.int.R2_eq_r2", [r2_7, r7 ** 2], [0.8735, 0.8735])
mN7, SN7 = bayes_linear_reg(X7, y7, 0.01, 1.0 / resid7.var())
check("T05.int.bayes_vs_ols", mN7, [reg7.intercept_, reg7.coef_[0]], atol=0.02)

print("=" * 30, "T06 — Inférence & tests", "=" * 30)
# P1 : t-test 1 sample, n=16, Xbar=103, s=4, H0: mu=100
t_p1 = (103 - 100) / (4 / np.sqrt(16))
check("T06.P1.t", t_p1, 3.0)
check("T06.P1.p", 2 * (1 - stats.t.cdf(3.0, df=15)), 0.0090, atol=1e-4)
# P2 : Mann-Whitney on 1..10 vs 6..15 (hand rank sum + scipy)
a = np.array([1., 2, 3, 4, 5, 6, 7, 8, 9, 10])
b = np.array([6., 7, 8, 9, 10, 11, 12, 13, 14, 15])
u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
# hand: pooled ranks -> 1..5 (ranks 1-5), ties 6,6 | 7,7 | 8,8 | 9,9 | 10,10
# occupy rank pairs 6-7 | 8-9 | 10-11 | 12-13 | 14-15 -> mean ranks 6.5..14.5
R_a = 1 + 2 + 3 + 4 + 5 + (6.5 + 8.5 + 10.5 + 12.5 + 14.5)
u_hand = R_a - 10 * 11 / 2
check("T06.P2.U_hand", [R_a, u_hand], [67.5, 12.5])
# cross-check: U = #wins + 0.5*#ties over the 100 pairs (a_i vs b_j)
wins_ties = sum((1 if ai > bj else 0.5 if ai == bj else 0)
                for ai in a for bj in b)
check("T06.P2.U_pairs", wins_ties, 12.5)
check("T06.P2.U_scipy", [u, p_u], [12.5, 0.00508], atol=1e-5)
# P3 : ANOVA, 3 groups same mean, n=30 (seed 0)
rng_ = np.random.default_rng(0)
g1 = rng_.normal(0, 1, 30); g2 = rng_.normal(0, 1, 30); g3 = rng_.normal(0, 1, 30)
F_p3, p_p3 = stats.f_oneway(g1, g2, g3)
check("T06.P3.Fp", [F_p3, p_p3], [1.374, 0.258], atol=5e-3)
# P4 : chi2 goodness-of-fit, 6 faces, 300 throws
obs = np.array([50, 54, 48, 52, 46, 50]); att = np.full(6, 50.0)
chi2_p4 = ((obs - att) ** 2 / att).sum()
check("T06.P4.chi2_hand", [chi2_p4, (0 + 16 + 4 + 4 + 16 + 0) / 50], [0.8, 0.8])
check("T06.P4.p", stats.chi2.sf(chi2_p4, df=5), 0.977, atol=1e-3)
# P5 : Beta-Binomiale, 8/10, prior Beta(1,1)
ap, bp = 9, 3
check("T06.P5.E", ap / (ap + bp), 0.75)
check("T06.P5.P", 1 - stats.beta.cdf(0.5, ap, bp), 0.96729, atol=1e-4)
# P6 : decision costs, C=[[0,100],[20,0]], p_malade=0.5
C = np.array([[0, 100], [20, 0]])
cm = 0.5 * C[0, 0] + 0.5 * C[1, 0]; cs = 0.5 * C[0, 1] + 0.5 * C[1, 1]
check("T06.P6.costs", [cm, cs], [10.0, 50.0])
# P7 : p-value of z = 1.8 (two-sided)
check("T06.P7.p", 2 * (1 - stats.norm.cdf(1.8)), 0.0719, atol=1e-4)
# Integrator : A/B test (seed 706, nA=nB=800)
rng6 = np.random.default_rng(706)
nA, nB = 800, 800
cA = int(rng6.binomial(nA, 0.10)); cB = int(rng6.binomial(nB, 0.14))
check("T06.int.counts", [cA, cB], [74, 121])
pA, pB = cA / nA, cB / nB
p_pool = (cA + cB) / (nA + nB)
z6 = (pB - pA) / np.sqrt(p_pool * (1 - p_pool) * (1 / nA + 1 / nB))
check("T06.int.ppool", p_pool, 195 / 1600)
check("T06.int.z", z6, 3.59, atol=5e-3)
check("T06.int.p", 2 * (1 - stats.norm.cdf(abs(z6))), 0.0003, atol=1e-4)
sb = np.random.default_rng(106)
sA = sb.beta(cA + 1, nA - cA + 1, 50000)
sB = sb.beta(cB + 1, nB - cB + 1, 50000)
check("T06.int.P_B_gt_A", float((sB > sA).mean()), 1.000, atol=1e-3)
check("T06.int.gain", (pB - pA) * 100_000, 5875.0)

print("=" * 30, "T07 — Applications data science", "=" * 30)
# Pipeline (fresh seed 5, same draw order as notebook cell 1 + cell 3)
rng5 = np.random.default_rng(5)
n = 500
superficie = rng5.uniform(50, 200, n)
age = rng5.integers(0, 50, n)
nb_pieces = rng5.integers(2, 7, n)
prix = (20000 * superficie - 1500 * age + 8000 * nb_pieces
        + rng5.normal(0, 30000, n))
X_tr, X_te, y_tr, y_te = train_test_split(
    __import__("pandas").DataFrame({"superficie": superficie, "age": age,
                                   "nb_pieces": nb_pieces}),
    __import__("pandas").Series(prix), test_size=0.3, random_state=5)
scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr); X_te_s = scaler.transform(X_te)
model = LinearRegression().fit(X_tr_s, y_tr)
pred = model.predict(X_te_s)
rmse1 = np.sqrt(mean_squared_error(y_te, pred))
r2_1 = r2_score(y_te, pred)
check("T07.P1.rmse_r2", [rmse1, r2_1], [31396, 0.9987], atol=0.5)
r2_man = 1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
check("T07.P1.manual_vs_sklearn", r2_man, r2_1, atol=1e-12)
# P2 : k-fold 5 plis sur sin (seed 101)
ex_rng = np.random.default_rng(101)
Xnl = ex_rng.uniform(0, 1, (300, 1))
ynl = np.sin(6 * np.pi * Xnl[:, 0]) + ex_rng.normal(0, 0.1, 300)
sc5 = cross_val_score(LinearRegression(), Xnl, ynl, cv=5, scoring="r2")
check("T07.P2.cv", [sc5.mean(), sc5.std()], [0.097, 0.057], atol=5e-3)
# P3 : overfitting curve (seed 102)
ex_rng = np.random.default_rng(102)
x_ = ex_rng.uniform(-3, 3, 100)
y_ = np.cos(x_) + ex_rng.normal(0, 0.1, 100)
Xp_ = x_.reshape(-1, 1)
Xtr_, Xte_, ytr_, yte_ = train_test_split(Xp_, y_, test_size=0.3, random_state=5)
want3 = {1: (0.018, -0.064), 3: (0.935, 0.926), 8: (0.977, 0.978), 20: (0.837, -2.300)}
for deg, w in want3.items():
    poly = PolynomialFeatures(deg)
    m = LinearRegression().fit(poly.fit_transform(Xtr_), ytr_)
    got = (m.score(poly.transform(Xtr_), ytr_), m.score(poly.transform(Xte_), yte_))
    check(f"T07.P3.deg{deg}", got, w, atol=5e-3)
# P4 : confusion matrix (12 cases, 4 positives)
y4 = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
y4p = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
TP = int(((y4 == 1) & (y4p == 1)).sum()); FP = int(((y4 == 0) & (y4p == 1)).sum())
FN = int(((y4 == 1) & (y4p == 0)).sum()); TN = int(((y4 == 0) & (y4p == 0)).sum())
check("T07.P4.cells", [TP, FP, FN, TN], [3, 1, 1, 7])
check("T07.P4.metrics", [(TP + TN) / 12, TP / (TP + FP), TP / (TP + FN)],
      [0.8333, 0.75, 0.75], atol=1e-4)
# P5 : group decision rates
dec = np.array([1, 1, 1, 1, 1, 1, 0, 0])
check("T07.P5.rates", [dec[:4].mean(), dec[4:].mean()], [1.00, 0.50])
# P6 : linear vs tree on y = 3x + 2 (seed 103)
ex_rng = np.random.default_rng(103)
X6 = ex_rng.uniform(0, 1, (200, 1))
y6 = 3 * X6[:, 0] + 2 + ex_rng.normal(0, 0.05, 200)
Xtr6, Xte6, ytr6, yte6 = train_test_split(X6, y6, test_size=0.3, random_state=1)
rl = LinearRegression().fit(Xtr6, ytr6).score(Xte6, yte6)
rt = DecisionTreeRegressor().fit(Xtr6, ytr6).score(Xte6, yte6)
check("T07.P6.r2", [rl, rt], [0.9960, 0.9899], atol=5e-4)
# P7 : F1 + AUC by hand
TP7, FP7, FN7 = 80, 10, 5
P7 = TP7 / (TP7 + FP7); R7 = TP7 / (TP7 + FN7); F17 = 2 * P7 * R7 / (P7 + R7)
check("T07.P7.F1", [P7, R7, F17], [0.889, 0.941, 0.914], atol=1e-3)
check("T07.P7.F1_identity", [P7, R7, F17, 160 / 175],
      [8 / 9, 16 / 17, 256 / 280, 160 / 175], atol=1e-9)
y_7 = np.array([1, 0, 1, 0, 1, 0, 1, 0])
s_7 = np.array([0.9, 0.2, 0.8, 0.1, 0.7, 0.3, 0.4, 0.5])
pos = s_7[y_7 == 1]; neg = s_7[y_7 == 0]
wins = sum(1 for aa in pos for bb in neg if aa > bb)
auc_hand = wins / (len(pos) * len(neg))
check("T07.P7.AUC", [wins, auc_hand, roc_auc_score(y_7, s_7)], [15, 0.9375, 0.9375])
# Integrator (seed 707, 100 vs 300, stratified split)
rng707 = np.random.default_rng(707)
Xa = rng707.normal(0.0, 1.0, (100, 2)); Xb = rng707.normal(2.4, 1.0, (300, 2))
X7b = np.vstack([Xa, Xb]); y7b = np.array([0] * 100 + [1] * 300)
Xtr7, Xte7, ytr7, yte7 = train_test_split(X7b, y7b, test_size=0.3,
                                          random_state=7, stratify=y7b)
lg7 = LogisticRegression().fit(Xtr7, ytr7)
dt7 = DecisionTreeClassifier(random_state=0).fit(Xtr7, ytr7)
check("T07.int.tree_train_acc", dt7.score(Xtr7, ytr7), 1.0)
pred7 = lg7.predict(Xte7)
TPc = int(((pred7 == 1) & (yte7 == 1)).sum())
FPc = int(((pred7 == 1) & (yte7 == 0)).sum())
FNc = int(((pred7 == 0) & (yte7 == 1)).sum())
prec7 = TPc / (TPc + FPc); rec7 = TPc / (TPc + FNc)
f1_7 = 2 * prec7 * rec7 / (prec7 + rec7)
check("T07.int.f1_vs_sklearn", f1_7, f1_score(yte7, pred7), atol=1e-12)
score7 = lg7.decision_function(Xte7)
pos7, neg7 = score7[yte7 == 1], score7[yte7 == 0]
auc7 = sum(1 for aa in pos7 for bb in neg7 if aa > bb) / (len(pos7) * len(neg7))
check("T07.int.metrics", [accuracy_score(yte7, pred7), f1_7, auc7],
      [0.950, 0.967, 0.995], atol=5e-4)
base7 = DummyClassifier(strategy="most_frequent").fit(Xtr7, ytr7)
check("T07.int.dummy", accuracy_score(yte7, base7.predict(Xte7)), 0.750)

n_ok = sum(1 for _, ok, *_ in checks if ok)
print(f"\n{n_ok}/{len(checks)} checks passed.")
if n_ok == len(checks):
    print("ALL COURSE VALUES VERIFIED")
