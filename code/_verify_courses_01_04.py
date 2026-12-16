"""Verification of every numeric value quoted in the T01-T04 course files
(courses/T01_*, T02_*, T03_*, T04_* .md/.pdf).

Each value is recomputed independently (deterministic reseeding of the
notebook generators) and asserted. Run:
    python3 code/_verify_courses_01_04.py
Success marker: "ALL COURSE VALUES VERIFIED" printed at the end.
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize

np.set_printoptions(precision=4, suppress=True, linewidth=100)
checks = []


def check(name, got, want, atol=1e-3):
    ok = np.allclose(np.asarray(got, dtype=float),
                     np.asarray(want, dtype=float), atol=atol)
    checks.append((name, ok, got, want))
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: got {got}, expected {want}")
    assert ok, name


print("=" * 30, "T01 — Algèbre linéaire", "=" * 30)
A = np.array([[3., 1], [2, 4]])
# P1 : determinant + inverse of A = [[3,1],[2,4]]
check("T01.P1.det", np.linalg.det(A), 10)
check("T01.P1.inv", np.linalg.inv(A), [[0.4, -0.1], [-0.2, 0.3]])
th = np.radians(90)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
check("T01.P1.rot90", R @ np.array([1., 0.]), [0., 1.])
check("T01.P1.orthogonal", R @ R.T, np.eye(2))
# P2 : rank of the 4x3 eigenface matrix (faces are the columns)
M = np.array([[3., 1, 4], [1, 3, 4], [2, 4, 6], [4, 2, 6]])
check("T01.P2.rank", np.linalg.matrix_rank(M), 2)
check("T01.P2.redundancy", M[:, 0] + M[:, 1], M[:, 2])  # visage 3 = visage 1 + visage 2
# P3 : eigen-decomposition of A
check("T01.P3.eigvals", np.sort(np.linalg.eigvals(A).real), [2., 5.])
v5 = np.array([1., 2.]) / np.sqrt(5)
check("T01.P3.eigvec5", A @ v5, 5 * v5)
v2 = np.array([1., -1.]) / np.sqrt(2)
check("T01.P3.eigvec2", A @ v2, 2 * v2)
check("T01.P3.trace_det", [2 + 5, 2 * 5], [np.trace(A), np.linalg.det(A)])
# P4 : SVD — eigenvalues of A^T A = [[13,11],[11,17]]
AtA = A.T @ A
check("T01.P4.AtA", AtA, [[13., 11], [11, 17]])
check("T01.P4.eig_AtA", np.sort(np.linalg.eigvalsh(AtA))[::-1],
      [26.1803, 3.8197], atol=1e-3)
check("T01.P4.exact_roots", [15 + 5 * np.sqrt(5), 15 - 5 * np.sqrt(5)],
      [26.1803, 3.8197], atol=1e-3)
check("T01.P4.sigmas", np.sort(np.linalg.svd(A, compute_uv=False))[::-1],
      [5.1167, 1.9544], atol=1e-3)
U, S, Vt = np.linalg.svd(A)
A1 = U[:, :1] @ np.diag(S[:1]) @ Vt[:1, :]
check("T01.P4.eckart_young", np.linalg.norm(A - A1, 'fro'), S[1])  # = sigma2
# P5 : Cholesky C = [[4,2],[2,10]] -> L = [[2,0],[1,3]]
C = np.array([[4., 2], [2, 10]])
L = np.array([[2., 0], [1, 3]])
check("T01.P5.cholesky", np.linalg.cholesky(C), L)
check("T01.P5.reconstruct", L @ L.T, C)
# P6 : PCA — correlation matrix R = [[1,0.8],[0.8,1]]
Rc = np.array([[1., .8], [.8, 1]])
ev = np.linalg.eigvalsh(Rc)
check("T01.P6.eigvals", np.sort(ev)[::-1], [1.8, 0.2])
v1 = np.array([1., 1.]) / np.sqrt(2)
check("T01.P6.eigenface", Rc @ v1, 1.8 * v1)
check("T01.P6.unit", [*v1, np.linalg.norm(v1)],
      [0.7071067811865475, 0.7071067811865475, 1.], atol=1e-9)
check("T01.P6.var_share", 1.8 / (1.8 + 0.2), 0.9)
# PCA on the notebook seed-0 elongated cloud (SVD manual PCA)
rng = np.random.default_rng(0)
pts = rng.normal(0, 1, (100, 2)) * np.array([3, 1])
Xc = pts - pts.mean(0)
_, Ss, Vts = np.linalg.svd(Xc, full_matrices=False)
check("T01.P6.svd_share", Ss[0] ** 2 / np.sum(Ss ** 2), 0.9066)

print("=" * 30, "T02 — Géométrie analytique", "=" * 30)
# P1 : norms of a = (5,-1,2)
a = np.array([5., -1, 2])
check("T02.P1.norms", [np.linalg.norm(a, 1), np.linalg.norm(a, 2),
                       np.linalg.norm(a, np.inf)], [8., np.sqrt(30), 5.])
check("T02.P1.sqrt30", np.linalg.norm(a, 2), 5.477, atol=1e-3)
# P2 : dot product & angle (u=(1,2,3), v=(4,-1,2)) and orthogonal basis vectors
u, v = np.array([1., 2, 3]), np.array([4., -1, 2])
cos_uv = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
check("T02.P2.dot", u @ v, 8.)
check("T02.P2.cos", cos_uv, 0.4666)
check("T02.P2.angle", np.degrees(np.arccos(cos_uv)), 62.19, atol=0.01)
p, q = np.array([1., 0, 0]), np.array([0., 1, 0])
check("T02.P2.orthogonal", [p @ q, np.degrees(np.arccos(p @ q))], [0., 90.])
# P3 : projection of m=(3,4) on n=(1,2)
m, n = np.array([3., 4]), np.array([1., 2])
coef = (m @ n) / (n @ n)
proj = coef * n
resid = m - proj
check("T02.P3", [coef, *proj, *resid], [2.2, 2.2, 4.4, 0.8, -0.4])
check("T02.P3.orthogonal", resid @ n, 0., atol=1e-12)
# P4 : distances a=(1,2,3) vs b=(4,6,3)
aa, bb = np.array([1., 2, 3]), np.array([4., 6, 3])
check("T02.P4", [np.linalg.norm(aa - bb), np.abs(aa - bb).sum(),
                 np.max(np.abs(aa - bb))], [5., 7., 4.])
u3, v3 = np.array([1., 2, 3]), np.array([4., 5, 6])
check("T02.P4.d_sqrt27", np.linalg.norm(u3 - v3), 3 * np.sqrt(3))
check("T02.P4.cos", u3 @ v3 / (np.linalg.norm(u3) * np.linalg.norm(v3)),
      32 / np.sqrt(1078), atol=1e-12)
check("T02.P4.cos_num", u3 @ v3 / (np.linalg.norm(u3) * np.linalg.norm(v3)),
      0.9746)
# P5 : Gram-Schmidt on V = [[1,1],[1,0]] (columns v1=(1,1), v2=(1,0))
v1_, v2_ = np.array([1., 1]), np.array([1., 0])
e1 = v1_ / np.linalg.norm(v1_)
u2 = v2_ - (v2_ @ e1) * e1
e2 = u2 / np.linalg.norm(u2)
check("T02.P5.e1", e1, [0.7071067811865475, 0.7071067811865475], atol=1e-9)
check("T02.P5.u2", u2, [0.5, -0.5])
check("T02.P5.e2", e2, [0.7071067811865475, -0.7071067811865474], atol=1e-9)
Q = np.stack([e1, e2], axis=1)
check("T02.P5.Q_orthonormal", Q.T @ Q, np.eye(2), atol=1e-10)
# P6 : cosine similarity — scale invariance & document ranking
w1, w2 = np.array([2., 1, 0]), np.array([4., 2, 0])
check("T02.P6.scale_inv", w1 @ w2 / (np.linalg.norm(w1) * np.linalg.norm(w2)),
      1., atol=1e-12)
d1, d2, d3 = (np.array([3, 1, 2, 0], float), np.array([2, 1, 3, 0], float),
              np.array([0, 0, 5, 4], float))
cs = lambda x, y: x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
check("T02.P6.docs", [cs(d1, d2), cs(d1, d3)], [0.9286, 0.4174])

print("=" * 30, "T03 — Calcul différentiel & optimisation", "=" * 30)
# P1 : chain rule g(x)=sin(x^2) at 0.7 ; gradient of f=x^2+3xy+y^2 at (1,2)
check("T03.P1.chain", np.cos(0.7 ** 2) * 2 * 0.7, 1.2353)
check("T03.P1.grad", [2 * 1 + 3 * 2, 3 * 1 + 2 * 2], [8., 7.])
# P2 : GD on f(x)=(x-3)^2+(x+1)^2 from x0=-5, lr=0.1 (contraction 0.6)
f1 = lambda x: (x - 3) ** 2 + (x + 1) ** 2
x = -5.0
its = []
for k in range(6):
    x = x - 0.1 * (4 * x - 4)
    its.append(x)
check("T03.P2.iters", its, [-2.6, -1.16, -0.296, 0.2224, 0.53344, 0.720064],
      atol=1e-5)
check("T03.P2.closed_form", its[4], 1 - 6 * 0.6 ** 5, atol=1e-12)
check("T03.P2.optimum", [f1(-5.0), f1(1.0)], [80., 8.])
res_ = minimize(lambda vv: vv[0] ** 2 + vv[1] ** 2 - 2 * vv[0] - 4 * vv[1] + 10,
                x0=[0., 0.], jac=lambda vv: [2 * vv[0] - 2, 2 * vv[1] - 4])
check("T03.P2.scipy_min", [*res_.x, res_.fun], [1., 2., 5.])
check("T03.P2.hessian_eig", np.linalg.eigvalsh(2 * np.eye(2)), [2., 2.])
# P3 : GD linear regression (seed 42) + closed-form OLS agreement
rng = np.random.default_rng(42)
n = 200
X = rng.uniform(-5, 5, n)
y = 2.5 * X + 1.0 + rng.normal(0, 0.5, n)
theta, b = 0.0, 0.0
for it in range(2000):
    err = theta * X + b - y
    theta -= 0.01 * (2 / n) * np.sum(X * err)
    b -= 0.01 * (2 / n) * np.sum(err)
check("T03.P3.gd", [theta, b], [2.533, 1.010])
check("T03.P3.gd_loss", np.mean((theta * X + b - y) ** 2), 0.2490)
bhat = np.linalg.lstsq(np.column_stack([X, np.ones(n)]), y, rcond=None)[0]
check("T03.P3.ols_vs_gd", [bhat[0], bhat[1]], [theta, b], atol=1e-3)
xr = np.array([0., 1, 2, 3, 4])
yr = np.array([1., 3, 4, 5, 7])
Sxy = ((xr - xr.mean()) * (yr - yr.mean())).sum()
Sxx = ((xr - xr.mean()) ** 2).sum()
check("T03.P3.manual_ols", [Sxy, Sxx, Sxy / Sxx, yr.mean() - (Sxy / Sxx) * xr.mean()],
      [14., 10., 1.4, 1.2])
# P4 : logistic GD (rng continues, seed 42) + Jacobian + backprop
X2 = rng.normal(0, 1, (n, 2))
p_log = 1 / (1 + np.exp(-(X2 @ np.array([1.5, -2.0]) + 0.5)))
y2 = (rng.uniform(size=n) < p_log).astype(int)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
w = np.zeros(2)
b2_ = 0.0
for it in range(2000):
    err = sig(X2 @ w + b2_) - y2
    w -= 0.1 * (1 / n) * (X2.T @ err)
    b2_ -= 0.1 * (1 / n) * np.sum(err)
acc = np.mean((sig(X2 @ w + b2_) >= 0.5).astype(int) == y2)
check("T03.P4.logistic", [*w, acc], [1.372, -1.831, 0.785])
xq, yq = 0.7, -0.4
J = np.array([[2 * xq * yq, xq ** 2],
              [yq * np.cos(xq * yq), xq * np.cos(xq * yq)],
              [1., 3 * yq ** 2]])
check("T03.P4.jacobian", J, [[-0.56, 0.49], [-0.3844, 0.6727], [1., 0.48]])
check("T03.P4.backprop", [2 * 2 * 3, 2 ** 2], [12., 4.])  # grad x^2*y at (2,3)
# P5 : Taylor/Newton on quadratic + Newton x^2-4 + saddle point
Aq = np.array([[3., 1], [1, 2]])
bq = np.array([1., -1])
fq = lambda vv: 0.5 * vv @ Aq @ vv - bq @ vv
x0 = np.array([0.3, -0.2])
vv_ = np.array([0.5, 0.4])
grad = Aq @ x0 - bq
check("T03.P5.taylor", [fq(x0 + vv_), fq(x0) + grad @ vv_,
                        fq(x0) + grad @ vv_ + 0.5 * vv_ @ Aq @ vv_],
      [0.56, -0.175, 0.56])
check("T03.P5.newton1step", x0 - np.linalg.solve(Aq, grad), [0.6, -0.8])
x_ = 3.0
seq = []
for k in range(2):
    x_ = (x_ + 4 / x_) / 2
    seq.append(x_)
check("T03.P5.newton_sqrt", seq, [13 / 6, 313 / 156], atol=1e-4)
Hs = np.array([[1., 1], [1, 0.75]])  # H of x^4/4-x^2+xy+y^4/4 at (1,-0.5)
check("T03.P5.saddle_eig", np.linalg.eigvalsh(Hs), [-0.1328, 1.8828])
# P6 : Lagrange equality + KKT inequality + integrator GD/Newton on t^4-2t^2
r1 = minimize(lambda vv: vv[0] ** 2 + vv[1] ** 2, x0=[5., 0.],
              constraints={'type': 'eq', 'fun': lambda vv: vv[0] + vv[1] - 2},
              method='SLSQP')
check("T03.P6.lagrange", [*r1.x, r1.fun], [1., 1., 2.])
check("T03.P6.lambda", 2 * 1.0, 2.0)  # (2x,2y)=lambda(1,1)
r2 = minimize(lambda vv: (vv[0] - 3) ** 2 + (vv[1] - 4) ** 2, x0=[0.9, 0.1],
              constraints=[{'type': 'ineq', 'fun': lambda vv: 1 - vv[0] ** 2 - vv[1] ** 2}],
              method='SLSQP')
check("T03.P6.kkt", [*r2.x, r2.fun], [0.6, 0.8, 16.0], atol=1e-4)
check("T03.P6.dist16", 2.4 ** 2 + 3.2 ** 2, 16.)
f_ = lambda t: t ** 4 - 2 * t ** 2
g_ = lambda t: 4 * t ** 3 - 4 * t
h_ = lambda t: 12 * t ** 2 - 4
xgd = 1.8
for _ in range(300):
    xgd -= 0.05 * g_(xgd)
xnt = 1.8
for _ in range(20):
    xnt -= g_(xnt) / h_(xnt)
check("T03.P6.integrator", [xgd, xnt], [1., 1.], atol=1e-6)
check("T03.P6.classif", [f_(1.), f_(-1.), f_(0.), h_(1.), h_(0.)],
      [-1., -1., 0., 8., -4.])

print("=" * 30, "T04 — Théorie des probabilités", "=" * 30)
# P1 : Kolmogorov axioms — die & coin
check("T04.P1.die", 3 / 6, 0.5)
check("T04.P1.coin", (3 / 6) * (1 / 2), 0.25)
# P2 : discrete RV — Binom(4,1/2) pmf and moments of X={0,1,2} p=(.2,.5,.3)
k4 = np.arange(5)
check("T04.P2.pmf", stats.binom.pmf(k4, 4, 0.5),
      [0.0625, 0.25, 0.375, 0.25, 0.0625])
check("T04.P2.moments", [4 * 0.5, 4 * 0.5 * 0.5], [2., 1.])
xx = np.array([0., 1, 2])
ppx = np.array([.2, .5, .3])
ex = (xx * ppx).sum()
check("T04.P2.rv", [ex, (xx ** 2 * ppx).sum(), (xx ** 2 * ppx).sum() - ex ** 2],
      [1.1, 1.7, 0.49])
# P3 : usual laws
check("T04.P3.poisson5", stats.poisson.pmf(5, 3), np.exp(-3) * 3 ** 5 / 120,
      atol=1e-12)
check("T04.P3.poisson5_num", stats.poisson.pmf(5, 3), 0.1008)
check("T04.P3.binom5", stats.binom.pmf(5, 20, 0.3), 0.1789)
check("T04.P3.expo", stats.expon.cdf(0.5, scale=0.5), 1 - np.exp(-1), atol=1e-12)
check("T04.P3.beta", [2 / 7, 2 * 5 / (7 ** 2 * 8)], [0.2857, 0.02551])
check("T04.P3.bernoulli", 0.7 * 0.3, 0.21)
# P4 : Bayes (base rate fallacy), Beta-binomial, hypothesis test
P_pos = 0.99 * 0.01 + 0.05 * 0.99
check("T04.P4.bayes", [P_pos, 0.0099 / P_pos], [0.0594, 1 / 6], atol=1e-4)
check("T04.P4.pct", 100 * 0.0099 / P_pos, 16.67, atol=0.01)
a_post, b_post = 4, 98
check("T04.P4.betabin", [a_post / (a_post + b_post),
                         a_post * b_post / ((a_post + b_post) ** 2 * (a_post + b_post + 1))],
      [0.03922, 0.000366], atol=1e-5)
z = (60 - 100 * 0.5) / np.sqrt(100 * 0.5 * 0.5)
check("T04.P4.test", [z, 2 * (1 - stats.norm.cdf(abs(z)))], [2., 0.0455])
# Normal N(2, 1.5^2) : P(0<X<3) and percentiles
check("T04.P3.normal", stats.norm.cdf(3, 2, 1.5) - stats.norm.cdf(0, 2, 1.5),
      0.6563)
check("T04.P3.normal_phi", [stats.norm.cdf(1 / 1.5), stats.norm.cdf(-2 / 1.5)],
      [0.7475, 0.0912])
check("T04.P3.pctile", [stats.norm.ppf(0.05, 2, 1.5), stats.norm.ppf(0.95, 2, 1.5)],
      [-0.4673, 4.4673])
check("T04.P3.sixtyeight", [2 * stats.norm.cdf(k_) - 1 for k_ in (1, 2, 3)],
      [0.6827, 0.9545, 0.9973])
# P5 : Monte-Carlo lognormal (seed 7), Poisson-Gamma conjugacy (seed 1)
rng = np.random.default_rng(7)
Xl = rng.lognormal(4.5, 0.5, 200_000)
p_mc = np.mean(Xl > 100)
p_exact = 1 - stats.lognorm.cdf(100, s=0.5, scale=np.exp(4.5))
check("T04.P5.mc", [p_mc, p_exact], [0.4168, 0.4167])
check("T04.P5.z", (np.log(100) - 4.5) / 0.5, 0.2103, atol=1e-3)
check("T04.P5.var95", np.percentile(Xl, 95), 204.67, atol=0.05)
check("T04.P5.var95_exact", np.exp(4.5 + 0.5 * stats.norm.ppf(0.95)), 204.88)
rngg = np.random.default_rng(1)
x_obs = rngg.poisson(5.0, 6)
check("T04.P5.poisgam", [*x_obs, x_obs.sum()], [7, 3, 4, 4, 8, 5, 31])
check("T04.P5.post", (2.0 + 31) / (1.0 + 6), 33 / 7, atol=1e-12)
check("T04.P5.post_num", (2.0 + 31) / (1.0 + 6), 4.714)
check("T04.P5.mle", x_obs.mean(), 5.1667, atol=1e-3)
# P6 : inverse transform sampling (seeds 7 and 704 as in the notebook)
rng7 = np.random.default_rng(7)
Y = -np.log(rng7.uniform(0, 1, 200000))
check("T04.P6.inverse", np.mean(Y < 1), 1 - np.exp(-1), atol=0.01)
rng704 = np.random.default_rng(704)
u7 = rng704.uniform(0, 1, 20000)
xe = -np.log(u7) / 2.0
check("T04.P6.exp2", [xe.mean(), xe.var()], [0.4978, 0.2479])
check("T04.P6.exp2_theory", [1 / 2, 1 / 4], [0.5, 0.25])

n_ok = sum(1 for _, ok, *_ in checks if ok)
print(f"\n{n_ok}/{len(checks)} checks passed.")
if n_ok == len(checks):
    print("ALL COURSE VALUES VERIFIED")
