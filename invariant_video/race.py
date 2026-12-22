"""Many-fold vs many-point: recover the characteristic polynomial of a black-box linear f.

The function f is only available through measurements: give it a vector x, it
returns f(x), optionally with relative noise. Three recipes turn n measurements
into the characteristic polynomial

    lambda^n + p_1 lambda^(n-1) + ... + p_n          (np.poly convention)

* many-fold (Cayley-Hamilton, Krylov): one point x, measured over and over,
  x, f(x), f(f(x)), ...; the n-th iterate is a combination of the earlier ones.
* many-point (characteristic multivectors): n random points a_i, each measured
  once; p_r = (-1)^r <C_r>, where <C_r> sums, over every r-subset S, the
  reciprocal r-blade paired with f(a_S) = wedge of the images.
* many-point, orthonormal: the same, with the n points made orthonormal first.
* Arnoldi: many-fold, but every new iterate is orthonormalised against the
  earlier ones before it is measured, so it ends up measuring n
  orthonormal points one after another.

Plain numpy, so the sweeps run fast. The wedge/reciprocal-blade form of each
recipe is checked against kingdon in many_point.ipynb.
"""
from itertools import combinations

import numpy as np


# --------------------------------------------------------------- test functions
def make_f(n, spread=4.0, n_pairs=None, rng=None, max_cond_v=100.0, return_subspaces=False):
    """A random non-symmetric linear map with chosen eigenvalues.

    Eigenvalue magnitudes are log-spaced in [1/sqrt(spread), sqrt(spread)], so
    max|lambda| / min|lambda| = spread. n_pairs of them are complex pairs, i.e.
    rotation-scaling blocks: invariant planes without real eigenvectors.
    Returns (M, eigenvalues), plus with return_subspaces the list of smallest
    invariant subspaces [{"eig": eigenvalue (Im >= 0), "basis": n x k}], one
    line per real eigenvalue and one plane per complex pair.
    """
    rng = np.random.default_rng(rng)
    if n_pairs is None:
        n_pairs = n // 4
    n_real = n - 2 * n_pairs
    mags = np.geomspace(1 / np.sqrt(spread), np.sqrt(spread), n_pairs + n_real)
    rng.shuffle(mags)
    D = np.zeros((n, n))
    eigs = []
    for k in range(n_pairs):
        r, th = mags[k], rng.uniform(0.2, np.pi - 0.2)
        c, s = r * np.cos(th), r * np.sin(th)
        D[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[c, -s], [s, c]]
        eigs += [complex(c, s), complex(c, -s)]
    for k in range(n_real):
        lam = mags[n_pairs + k] * rng.choice([-1, 1])
        D[2 * n_pairs + k, 2 * n_pairs + k] = lam
        eigs.append(complex(lam))
    while True:
        V = rng.standard_normal((n, n))
        if np.linalg.cond(V) < max_cond_v:
            break
    M = V @ D @ np.linalg.inv(V)
    if not return_subspaces:
        return M, np.array(eigs)
    subs = [{"eig": eigs[2 * k], "basis": V[:, 2 * k:2 * k + 2]} for k in range(n_pairs)]
    subs += [{"eig": eigs[2 * n_pairs + k], "basis": V[:, 2 * n_pairs + k:2 * n_pairs + k + 1]}
             for k in range(n_real)]
    return M, np.array(eigs), subs


def true_coefs(eigs):
    """p_1..p_n of prod (lambda - lambda_i)."""
    return np.real(np.poly(eigs))[1:]


def measure(M, x, sigma, rng):
    """One measurement f(x), with relative Gaussian noise of size sigma."""
    y = M @ x
    if sigma:
        y = y + sigma * np.linalg.norm(y) / np.sqrt(len(y)) * rng.standard_normal(len(y))
    return y


# ------------------------------------------------------------------ the recipes
def coefs_from_frame_matrix(G):
    """p_r = (-1)^r * sum of principal r x r minors of G.

    With G = R F (R: reciprocal frame as rows, F: images of the frame as
    columns), the minor det G[S, S] is the reciprocal r-blade of the subset S
    paired with the wedge of the images f(a_S): one term of <C_r>.
    """
    n = len(G)
    return np.array([(-1) ** r * sum(np.linalg.det(G[np.ix_(S, S)])
                                     for S in combinations(range(n), r))
                     for r in range(1, n + 1)])


def many_point(M, sigma=0.0, rng=None, points=None, info=None):
    """n random points, each measured once. Returns (p, frame A).

    Pass a dict as info to get the measurements back: points A, images F.
    """
    rng = np.random.default_rng(rng)
    n = len(M)
    A = rng.standard_normal((n, n)) if points is None else points
    F = np.column_stack([measure(M, A[:, i], sigma, rng) for i in range(n)])
    R = np.linalg.inv(A)              # rows: reciprocal frame a^i
    if info is not None:
        info.update(A=A, F=F)
    return coefs_from_frame_matrix(R @ F), A


def many_point_orth(M, sigma=0.0, rng=None, info=None):
    """n random orthonormal points (QR of a Gaussian frame), each measured once."""
    rng = np.random.default_rng(rng)
    Q, _ = np.linalg.qr(rng.standard_normal((len(M), len(M))))
    return many_point(M, sigma, rng, points=Q, info=info)


def many_fold(M, sigma=0.0, rng=None, x=None, info=None):
    """One point, measured n times in a row. Returns (p, Krylov matrix K).

    info gets the unit iterates K (n+1 columns) and their log scales: the j-th
    iterate f^j(x) = exp(log_s[j]) * K[:, j].

    Iterates are rescaled to unit length (the scales are kept), otherwise they
    overflow; rescaling does not stop them from lining up.
    """
    rng = np.random.default_rng(rng)
    n = len(M)
    k = rng.standard_normal(n) if x is None else np.asarray(x, float)
    K, log_s, ls = [], [], 0.0
    for _ in range(n + 1):
        nk = np.linalg.norm(k)
        k = k / nk
        ls += np.log(nk)
        K.append(k)
        log_s.append(ls)
        k = measure(M, k, sigma, rng)
    K = np.column_stack(K)
    if info is not None:
        info.update(K=K, log_s=np.array(log_s))
    # f^n x = -sum_j c_j f^j x, with f^j x = s_j k_j and k_n = sum_j alpha_j k_j
    try:
        alpha = np.linalg.solve(K[:, :n], K[:, n])
    except np.linalg.LinAlgError:
        # x stays in a smaller invariant subspace (e.g. a repeated eigenvalue):
        # the iterates only reveal the minimal polynomial of x
        return np.full(n, np.nan), K[:, :n]
    log_s = np.array(log_s)
    c = -alpha * np.exp(log_s[n] - log_s[:n])   # c_j: coefficient of lambda^j
    return c[::-1], K[:, :n]


def arnoldi(M, sigma=0.0, rng=None, x=None, info=None):
    """Many-fold with orthonormalisation before each measurement. Returns (p, Q).

    info gets the orthonormal points Q and their images F.
    """
    rng = np.random.default_rng(rng)
    n = len(M)
    q = rng.standard_normal(n) if x is None else np.asarray(x, float)
    Q, F = [q / np.linalg.norm(q)], []
    for j in range(n):
        y = measure(M, Q[j], sigma, rng)
        F.append(y)
        if j + 1 < n:
            w = y.copy()
            for _ in range(2):        # Gram-Schmidt twice
                for qi in Q:
                    w -= (qi @ w) * qi
            Q.append(w / np.linalg.norm(w))
    Q, F = np.column_stack(Q), np.column_stack(F)
    if info is not None:
        info.update(Q=Q, F=F)
    return coefs_from_frame_matrix(Q.T @ F), Q


# Fixed order: it is also the colour order of the plots.
RECIPES = {"many-point": many_point, "many-fold": many_fold,
           "many-point, orthonormal": many_point_orth, "Arnoldi": arnoldi}


# ----------------------------------------------------------------------- errors
def coef_error(p, p_true):
    return np.linalg.norm(p - p_true) / np.linalg.norm(p_true)


def eig_error(p, eigs):
    """Largest relative eigenvalue error, roots matched one-to-one."""
    from scipy.optimize import linear_sum_assignment
    roots = np.roots(np.concatenate([[1.0], p]))
    cost = np.abs(eigs[:, None] - roots[None, :]) / np.abs(eigs)[:, None]
    i, j = linear_sum_assignment(cost)
    return cost[i, j].max()


def trial(n, spread=4.0, sigma=0.0, seed=0):
    """Run every recipe on one random f. Returns {name: (coef_err, eig_err, cond)}."""
    rng = np.random.default_rng(seed)
    M, eigs = make_f(n, spread, rng=rng)
    p_true = true_coefs(eigs)
    out = {}
    for name, recipe in RECIPES.items():
        p, basis = recipe(M, sigma, rng)
        if np.all(np.isfinite(p)):
            out[name] = (coef_error(p, p_true), eig_error(p, eigs), np.linalg.cond(basis))
        else:
            out[name] = (np.nan, np.nan, np.linalg.cond(basis))
    return out


def sweep(values, key, trials=40, **fixed):
    """Median and quartiles of each recipe's errors as one parameter varies.

    Returns {name: {"coef"|"eig"|"cond": array (len(values), 3) of q25, q50, q75}},
    plus {name: {"failed": array of failure counts}}; failed runs are left out.
    """
    res = {name: {m: [] for m in ("coef", "eig", "cond", "failed")} for name in RECIPES}
    for v in values:
        runs = [trial(**{**fixed, key: v}, seed=s) for s in range(trials)]
        for name in RECIPES:
            for m, idx in (("coef", 0), ("eig", 1), ("cond", 2)):
                x = [r[name][idx] for r in runs]
                res[name][m].append(np.nanpercentile(x, [25, 50, 75]))
            res[name]["failed"].append(sum(np.isnan(r[name][0]) for r in runs))
    return {name: {m: np.array(v) for m, v in d.items()} for name, d in res.items()}
