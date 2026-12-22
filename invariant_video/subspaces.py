"""Invariant subspaces from the same measurements as race.py.

Every real factor q of the characteristic polynomial, (lambda - mu) for a real
eigenvalue or lambda^2 - 2 Re(mu) lambda + |mu|^2 for a complex pair, gives an
invariant subspace ker q(f) of dimension deg q (for simple roots). Products of
factors give sums of these subspaces.

* many-fold: a polynomial filter on the one point x. v = (p/q)(f) x removes
  every part of x outside ker q(f); for a plane, take v and f(v). Both are
  combinations of the iterates already measured.
* many-point (and Arnoldi): the n measurements fix f everywhere by linearity,
  f(x) = sum_i (a^i . x) f(a_i). ker q(f) is the orthogonal complement of the
  image of the adjoint q(f-bar); in GA, the dual of the wedge of n-k images
  q(f-bar)(b_1) ^ ... ^ q(f-bar)(b_{n-k}). In floating point, the best such
  blade over all directions is the SVD: ker q(f) = the right singular vectors
  of q(f) with the k smallest singular values.

Each recipe uses its own estimated eigenvalues. The error of a subspace is the
sine of the largest principal angle to the true one.
"""
import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment

import race


def real_factor(mu, k):
    """np.poly-style coefficients of the real factor for root mu, degree k (1 or 2)."""
    if k == 1:
        return np.array([1.0, -mu.real])
    return np.array([1.0, -2 * mu.real, abs(mu) ** 2])


def poly_of_matrix(q, M):
    """q(M) by Horner, q in np.poly order (leading coefficient first)."""
    Q = np.zeros_like(M)
    for c in q:
        Q = Q @ M + c * np.eye(len(M))
    return Q


def kernel(Q, k):
    """Best k-dimensional kernel of Q: right singular vectors of the k smallest singular values."""
    return np.linalg.svd(Q)[2][-k:].T


def match_roots(p, subs):
    """For each true subspace, the estimated root matched to its eigenvalue."""
    roots = np.roots(np.concatenate([[1.0], p]))
    targets = np.array([s["eig"] for s in subs])
    cost = np.abs(targets[:, None] - roots[None, :])
    i, j = linear_sum_assignment(cost)
    out = np.empty(len(subs), complex)
    out[i] = roots[j]
    return out


def model_matrix(name, info):
    """The matrix of f that a frame-based recipe reconstructs from its measurements."""
    if name == "Arnoldi":
        Q, F = info["Q"], info["F"]
        return Q @ (Q.T @ F) @ Q.T
    return info["F"] @ np.linalg.inv(info["A"])


def fold_subspace(p, q, info):
    """Many-fold: v = (p/q)(f) x from the measured iterates; the plane is v, f(v)."""
    K, log_s = info["K"], info["log_s"]
    k = len(q) - 1
    d = np.polydiv(np.concatenate([[1.0], p]), q)[0]     # degree n - k, leading first
    m = len(d) - 1
    s = np.exp(log_s - log_s.max())                     # common scale drops out
    cols = []
    for shift in range(k):                              # f^shift applied to v
        cols.append(sum(d[m - j] * s[j + shift] * K[:, j + shift] for j in range(m + 1)))
    return np.column_stack(cols)


def subspace_error(true_basis, est_basis):
    return np.sin(subspace_angles(true_basis, est_basis).max())


def trial(n, spread=4.0, sigma=0.0, seed=0):
    """Every recipe on one random f. Returns {name: (worst line error, worst plane error)}."""
    rng = np.random.default_rng(seed)
    M, eigs, subs = race.make_f(n, spread, rng=rng, return_subspaces=True)
    out = {}
    for name, recipe in race.RECIPES.items():
        info = {}
        p, _ = recipe(M, sigma, rng, info=info)
        if not np.all(np.isfinite(p)):
            out[name] = (np.nan, np.nan)
            continue
        mus = match_roots(p, subs)
        errs = {1: [], 2: []}
        Mhat = None if name == "many-fold" else model_matrix(name, info)
        for sub, mu in zip(subs, mus):
            k = sub["basis"].shape[1]
            q = real_factor(mu, k)
            est = fold_subspace(p, q, info) if Mhat is None else kernel(poly_of_matrix(q, Mhat), k)
            errs[k].append(subspace_error(sub["basis"], est))
        out[name] = tuple(max(errs[k]) if errs[k] else np.nan for k in (1, 2))
    return out


def sweep(values, key, trials=40, **fixed):
    """Quartiles of the worst line and plane errors as one parameter varies.

    Returns {name: {"line"|"plane": array (len(values), 3) of q25, q50, q75}}.
    """
    res = {name: {"line": [], "plane": []} for name in race.RECIPES}
    for v in values:
        runs = [trial(**{**fixed, key: v}, seed=s) for s in range(trials)]
        for name in race.RECIPES:
            for m, idx in (("line", 0), ("plane", 1)):
                res[name][m].append(np.nanpercentile([r[name][idx] for r in runs], [25, 50, 75]))
    return {name: {m: np.array(v) for m, v in d.items()} for name, d in res.items()}
