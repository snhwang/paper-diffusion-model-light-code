"""Comparator blocks for PLAN_invariant_compare_v1.md (paper repo, sha256 89e6662a, approved by Scott 2026-12-10).

The plan asks whether the needlet kurtosis NK adds age information to two published sets of rotation invariants, and
the reverse. All three blocks describe one function, the order-6 SH fit of S/S0 at one shell, with the coefficient
order and basis of sh_needlet_core.compute_spherical_harmonics_decomposition (DIPY real_sph_harm, degrees 0, 2, 4, 6,
m from -l to l within each degree, 28 coefficients). This module holds the code the test, the cohort pass and the
comparison share.

  - Quadrature. 16 Gauss-Legendre nodes in cos(theta) times 32 uniform phi nodes, as in
    figure_scripts/schwab_eigen_fixed_spectrum.py. It integrates every polynomial of degree 31 or less exactly. The
    real basis is the paper's (DIPY real_sph_harm) evaluated at exact angles (real_basis).
  - Z block (Zucchelli, Deslauriers-Gauthier and Deriche 2020, Med Image Anal 60:101597). For a multiset of degrees
    l = (l_1, ..., l_d), I_l = integral over the sphere of f_{l_1} ... f_{l_d}, where f_l is the degree-l part of the
    fit (their Eq. 21). Candidates are (0) and every multiset of {2, 4, 6} of size 2 to 4, then size 5 as the plan's
    fallback. A product with a degree-0 factor is c_00 times a lower invariant, so it is left out. The kept set is
    chosen as they choose it. Candidates go in order of d, then in lexicographic order, and one is kept if it raises
    the generic rank of the Jacobian with respect to the 28 coefficients. The generic rank is the largest rank over
    100 random coefficient vectors (seed 0). The target is 25 = 28 - 3.
  - S block (Schwab, Cetingul, Afsari, Yassa and Vidal 2013, IPMI, LNCS 7917:705-717). The 49 eigenvalues of T_6(f),
    the matrix of their Eq. 3 in the complex basis of all degrees 0 to 6, formed as Y^H diag(w f) Y on the quadrature
    (exact, the integrand has degree 18 or less), as eigen_features in schwab_eigen_fixed_spectrum.py does. By
    linearity T_6(f) = sum_k c_k G_k with G_k = Y^H diag(w B_k) Y, so the 28 matrices G_k are formed once. Features:
    mean, variance, minimum and maximum of the eigenvalues, and their skewness and kurtosis (the same formulas as
    eigen_features). The range is left out because it is the maximum minus the minimum.
  - NK from the Section 2 identity. With beta_j = sum_l b(l / B^j) f_l, <beta_j^2> = (1/4pi) sum_l b_l^2 I_(l,l) and
    <beta_j^4> = (1/4pi) sum over multisets of four degrees of (multinomial count) prod b_l I_l. NK_j is their ratio
    <beta^4> / <beta^2>^2. nk_exact gives it from the invariants and, as a cross-check, from beta on the quadrature.
"""
import itertools
import sys
from math import factorial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import invariant_needlet as inv                                  # noqa: E402

ORDER = 6
ELLS = (0, 2, 4, 6)
NCOEF = 28
_OFF = np.cumsum([0] + [2 * l + 1 for l in ELLS])
BAND = {l: slice(int(_OFF[i]), int(_OFF[i + 1])) for i, l in enumerate(ELLS)}
S_FEATS = ["lam_mean", "lam_var", "lam_min", "lam_max", "lam_skew", "lam_kurt"]
N_TARGET = NCOEF - 3


def quadrature(nth=16, nph=32):
    """Directions (Q, 3) and weights (Q,) of the product rule. The weights sum to 4 pi."""
    x, wx = np.polynomial.legendre.leggauss(nth)
    ph = 2 * np.pi * np.arange(nph) / nph
    th = np.arccos(x)
    T, P = np.meshgrid(th, ph, indexing="ij")
    w = np.outer(wx, np.full(nph, 2 * np.pi / nph)).ravel()
    dirs = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    return dirs, w


def angles(dirs):
    """Colatitude and azimuth of unit directions. arctan2 keeps full precision near the poles, where arccos of z
    loses it."""
    d = np.asarray(dirs, np.float64)
    return np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2]), np.arctan2(d[:, 1], d[:, 0])


def real_basis(dirs):
    """The paper's real even basis (DIPY real_sph_harm, the ordering of invariant_needlet._real_sh_basis and
    sh_needlet_core), evaluated at exact angles. inv._real_sh_basis divides each direction by its norm + 1e-12 and
    takes arccos, which leaves errors near 1e-11 at the nodes next to the poles. That is harmless for a fit but would
    show as false rank and false rotation changes here. The test checks that the two agree to 1e-9."""
    from dipy.reconst.shm import real_sph_harm
    th, ph = angles(dirs)
    return np.column_stack([real_sph_harm(m, ell, th, ph) for ell in ELLS for m in range(-ell, ell + 1)])


def complex_basis(dirs, L=ORDER):
    """Complex SH of all degrees 0..L at the directions (Q, (L+1)^2), as schwab_eigen_fixed_spectrum.py."""
    from scipy.special import sph_harm_y
    th, ph = angles(dirs)
    return np.column_stack([sph_harm_y(l, m, th, ph) for l in range(L + 1) for m in range(-l, l + 1)])


class Quad:
    """The quadrature with the paper's real even basis (Bq, (Q, 28)) and the complex basis for T_6 (Y, (Q, 49))."""

    def __init__(self):
        self.dirs, self.w = quadrature()
        self.Bq = real_basis(self.dirs)
        self.Y = complex_basis(self.dirs)
        self._G = None

    @property
    def G(self):
        """G_k = Y^H diag(w B_k) Y for the 28 real coefficients, so T_6(f) = sum_k c_k G_k. Shape (28, 49, 49)."""
        if self._G is None:
            Yh = self.Y.conj().T
            self._G = np.stack([(Yh * (self.w * self.Bq[:, k])) @ self.Y for k in range(NCOEF)])
        return self._G

    def bands(self, C):
        """The degree-l parts f_l at the nodes, for coefficient rows C (n, 28). Returns {l: (n, Q)}."""
        return {l: C[:, BAND[l]] @ self.Bq[:, BAND[l]].T for l in ELLS}


def candidates(dmax=5):
    out = [(0,)]
    for d in range(2, dmax + 1):
        out += list(itertools.combinations_with_replacement((2, 4, 6), d))
    return out


def inv_name(tup):
    return "Z_" + "".join(str(l) for l in tup)


def invariant_values(C, tuples, q, chunk=4000):
    """I_l for every multiset in tuples, per coefficient row of C (n, 28). Returns (n, len(tuples))."""
    C = np.asarray(C, np.float64)
    out = np.empty((C.shape[0], len(tuples)))
    for s in range(0, C.shape[0], chunk):
        F = q.bands(C[s:s + chunk])
        for k, tup in enumerate(tuples):
            prod = np.ones_like(F[2])
            for l in tup:
                prod = prod * F[l]
            out[s:s + chunk, k] = prod @ q.w
    return out


def _jacobian_row(tup, c, q, F):
    """dI_l / dc (28,) at one coefficient vector c, with F = q.bands(c[None])."""
    row = np.zeros(NCOEF)
    for i, l in enumerate(tup):
        prod = np.ones(q.w.shape[0])
        for k, lk in enumerate(tup):
            if k != i:
                prod = prod * F[lk][0]
        row[BAND[l]] += q.Bq[:, BAND[l]].T @ (q.w * prod)
    return row


def _norm_rows(J):
    """Rows scaled to unit length. A row below 1e-9 of the largest is an identically zero invariant (for example
    I_(2,4), zero by orthogonality) whose quadrature value is round-off, and it is dropped."""
    n = np.linalg.norm(J, axis=1)
    if not len(n) or n.max() == 0:
        return J[:0]
    keep = n > 1e-9 * n.max()
    return J[keep] / n[keep, None]


RANK_TOL = 1e-8


def _rank(J):
    """Numerical rank of the row-normalized Jacobian: singular values above RANK_TOL times the largest. Round-off in
    an exactly invariant function leaves components near 1e-15 along the three rotation directions, so a looser
    default tolerance could count them. The test reports the smallest kept singular value to show the gap."""
    Jn = _norm_rows(J)
    if not len(Jn):
        return 0
    s = np.linalg.svd(Jn, compute_uv=False)
    return int((s > RANK_TOL * s[0]).sum())


def singular_values(kept, n_points=100, seed=0, q=None):
    """Singular values (n_points, len(kept)) of the kept set's row-normalized Jacobian at random points."""
    q = q or Quad()
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n_points, NCOEF))
    out = []
    for p in range(n_points):
        F = q.bands(P[p][None])
        J = np.vstack([_jacobian_row(t, P[p], q, F) for t in kept])
        out.append(np.linalg.svd(_norm_rows(J), compute_uv=False))
    return np.array(out)


def select_zucchelli(n_points=100, seed=0, dmax=4, dmax_fallback=5, target=N_TARGET, q=None):
    """Greedy selection by Jacobian rank (plan Section 1). Returns (kept tuples, log rows, fallback used)."""
    q = q or Quad()
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n_points, NCOEF))
    Fs = [q.bands(P[p][None]) for p in range(n_points)]
    kept, log, J, rank = [], [], [np.zeros((0, NCOEF)) for _ in range(n_points)], 0
    for tup in candidates(dmax_fallback):
        if rank >= target:
            break
        rows = [_jacobian_row(tup, P[p], q, Fs[p]) for p in range(n_points)]
        trial = [np.vstack([J[p], rows[p][None]]) for p in range(n_points)]
        r = max(_rank(t) for t in trial)
        took = r > rank
        if took:
            kept.append(tup)
            J = trial
            rank = r
        log.append(dict(candidate=inv_name(tup), d=len(tup), kept=took, rank_after=rank))
    fallback = any(len(t) > dmax for t in kept)
    return kept, log, fallback


def jacobian_ranks(kept, n_points=100, seed=0, q=None):
    """Rank of the kept set's Jacobian at each of n_points random coefficient vectors."""
    q = q or Quad()
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n_points, NCOEF))
    out = []
    for p in range(n_points):
        F = q.bands(P[p][None])
        J = np.vstack([_jacobian_row(t, P[p], q, F) for t in kept])
        out.append(_rank(J))
    return np.array(out)


def read_set(path):
    """The kept set from reference_outputs/zucchelli_set_v1.csv, as tuples in the stored order."""
    import pandas as pd
    t = pd.read_csv(path).sort_values("order")
    return [tuple(int(x) for x in str(s).split(",")) for s in t.degrees]


def schwab_features(C, q, chunk=2000):
    """The six eigenvalue features of T_6(f) per coefficient row of C (n, 28). Returns (n, 6) in S_FEATS order."""
    C = np.asarray(C, np.float64)
    G = q.G
    out = np.empty((C.shape[0], len(S_FEATS)))
    for s in range(0, C.shape[0], chunk):
        T = np.tensordot(C[s:s + chunk], G, axes=(1, 0))            # (n, 49, 49), Hermitian
        lam = np.linalg.eigvalsh(T)                                  # ascending
        mu = lam.mean(1)
        sd = lam.std(1)
        z = (lam - mu[:, None]) / sd[:, None]
        out[s:s + chunk] = np.column_stack([mu, sd ** 2, lam[:, 0], lam[:, -1], (z ** 3).mean(1), (z ** 4).mean(1)])
    return out


def schwab_features_direct(c, q):
    """The same features for one vector by the formula of eigen_features (T formed from f on the quadrature)."""
    fq = q.Bq @ np.asarray(c, np.float64)
    lam = np.linalg.eigvalsh((q.Y.conj().T * (q.w * fq)) @ q.Y)
    mu, sd = lam.mean(), lam.std()
    z = (lam - mu) / sd
    return np.array([mu, sd ** 2, lam[0], lam[-1], (z ** 3).mean(), (z ** 4).mean()])


def needlet_weights(B=2.5):
    """Per-degree weights b(l / B^j) of every standard-needlet scale, from the windows the paper's code uses (float32,
    as invariant_needlet_descriptors applies them). Returns [(j, {l: weight}, l2_only)]."""
    wins, info = inv.standard_needlet_windows(ORDER, B)
    out = []
    for win, d in zip(wins, info):
        w = {l: float(win[BAND[l]][0]) for l in ELLS}
        if w[0] != 0.0:
            raise SystemExit("invariant_blocks: a needlet window gives weight to l = 0, the identity needs l >= 2")
        out.append((d["j"], w, d["l2_only"]))
    return out


def nk_exact(C, q, B=2.5):
    """NK_j for every scale from the Section 2 identity (exact invariants), and from beta_j on the quadrature.
    Returns two dicts {j: (n,)}."""
    C = np.asarray(C, np.float64)
    four = list(itertools.combinations_with_replacement((2, 4, 6), 4))
    I4 = invariant_values(C, four, q)
    I2 = invariant_values(C, [(2, 2), (4, 4), (6, 6)], q)
    ident, quad = {}, {}
    for j, w, _ in needlet_weights(B):
        s2 = sum(w[l] ** 2 * I2[:, i] for i, l in enumerate((2, 4, 6)))
        s4 = np.zeros(C.shape[0])
        for k, tup in enumerate(four):
            cnt = {l: tup.count(l) for l in set(tup)}
            mult = factorial(4) // np.prod([factorial(v) for v in cnt.values()])
            s4 = s4 + mult * np.prod([w[l] for l in tup]) * I4[:, k]
        ident[j] = 4 * np.pi * s4 / s2 ** 2
        win = np.concatenate([np.full(2 * l + 1, w[l]) for l in ELLS])
        beta = (C * win) @ q.Bq.T
        e2 = (beta ** 2) @ q.w / (4 * np.pi)
        e4 = (beta ** 4) @ q.w / (4 * np.pi)
        quad[j] = e4 / e2 ** 2
    return ident, quad


def nk_grid(C, B=2.5):
    """NK_j from the paper's code: 1 / (1 - gamma_inv_scale<j>) of invariant_needlet_descriptors (2,000-point grid).
    That code rounds the coefficients to float32 first."""
    C = np.asarray(C, np.float64)
    ni = inv.invariant_needlet_descriptors(C.reshape(-1, 1, 1, NCOEF), windows="standard", B=B)
    out = {}
    j = 0
    while f"gamma_inv_scale{j}" in ni:
        out[j] = 1.0 / (1.0 - ni[f"gamma_inv_scale{j}"].ravel())
        j += 1
    return out
