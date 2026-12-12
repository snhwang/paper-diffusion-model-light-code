"""Step 1 of PLAN_kurtosis_v1.md (paper repo, sha256 908ffa32, approved by Scott 2026-12-10). Synthetic test of the
needlet kurtosis NK, made-up signals only. It reads no participant data.

The paper's code stores gamma_j = 1 - (mean beta_j^2)^2 / mean beta_j^4 per scale on a 2,000-point Fibonacci grid, and
the summary gamma = 1 - sum_j p_j (1 - gamma_j) over the scales that do not hold l = 2 alone. K mode reports
NK = 1 / (1 - gamma). This test computes NK directly and checks the conversion and three exact facts.

  (a) Per scale, NK_j computed here as mean beta_j^4 / (mean beta_j^2)^2 on the same grid equals 1 / (1 - gamma_j)
      from invariant_needlet_descriptors, relative 1e-10. The summary NK = 1 / sum_j p_j / NK_j equals
      1 / (1 - gamma_inv_excl_l2only), relative 1e-10.
  (b) A scale that holds l = 2 alone gives NK = 15/7 on an exact quadrature (16 Gauss-Legendre nodes in cos theta times
      32 uniform phi nodes, exact to degree 31), relative 1e-10. (The basis code adds 1e-12 to each
      direction's norm, which sets a floor near 1e-12.) The 2,000-point grid's value is reported.
  (c) 1 - 1/NK_j equals R_aniso of the energy density beta_j^2, the share of its SH power outside degree 0, with the SH
      coefficients of beta_j^2 (degree up to 12) found by projection on the exact quadrature, relative 1e-10
      (PROPOSAL_framing_K_v1.md, the "Degrees and directions" identity).

Signals: 200 random coefficient vectors (a large l = 0 term plus random l = 2 to 6 terms) and 60 multi-tensor signals
(1, 2 and 3 fibers, b = 1500, random orientations and fractions), fitted to order 6 on 2,000 directions.
Output: reference_outputs/needlet_kurtosis_test_v1.csv (one row per signal and scale). Exit 3 if (a), (b) or (c) fails.
Usage: python test_needlet_kurtosis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
import invariant_needlet as inv                                  # noqa: E402

REF = BASE / "reference_outputs"
OUT = REF / "needlet_kurtosis_test_v1.csv"
ORDER, B = 6, 2.5
TOL_A, TOL_B, TOL_C = 1e-10, 1e-10, 1e-10


def quadrature(nth=16, nph=32):
    x, wx = np.polynomial.legendre.leggauss(nth)
    ph = 2 * np.pi * np.arange(nph) / nph
    th = np.arccos(x)
    T, P = np.meshgrid(th, ph, indexing="ij")
    dirs = np.column_stack([(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()])
    w = np.outer(wx, np.full(nph, 2 * np.pi / nph)).ravel()     # sums to 4 pi
    return dirs, w


def signals(rng):
    dense = inv._fib(2000)
    Bd = inv._real_sh_basis(dense, ORDER)
    pinv = np.linalg.pinv(Bd)
    out, kind = [], []
    for _ in range(200):
        c = np.zeros(28)
        c[0] = 2.0 + rng.random()
        c[1:] = rng.normal(0, 0.15, 27)
        out.append(c); kind.append("random")
    for nf in (1, 2, 3):
        for _ in range(20):
            f = rng.dirichlet(np.ones(nf))
            s = np.zeros(len(dense))
            for k in range(nf):
                v = rng.normal(size=3); v /= np.linalg.norm(v)
                l1, l2 = 1.7e-3, 0.3e-3
                D = l2 * np.eye(3) + (l1 - l2) * np.outer(v, v)
                s += f[k] * np.exp(-1500 * np.einsum("ni,ij,nj->n", dense, D, dense))
            out.append(pinv @ s); kind.append(f"{nf}fiber")
    return np.array(out), kind


def main():
    rng = np.random.default_rng(0)
    C, kind = signals(rng)
    n = len(C)
    wins, info = inv.standard_needlet_windows(ORDER, B)
    l2only = [d["l2_only"] for d in info]
    if [d["j"] for d in info] != [0, 1, 2] or l2only != [True, False, False]:
        print(f"unexpected scales for B = {B}: {info}"); sys.exit(3)

    ni = inv.invariant_needlet_descriptors(C.reshape(n, 1, 1, 28), mask=None, order=ORDER, windows="standard", B=B)
    gam = {j: ni[f"gamma_inv_scale{j}"].ravel() for j in range(3)}
    gsum = ni["gamma_inv_excl_l2only"].ravel()

    grid = inv._fib(2000)
    Bg = inv._real_sh_basis(grid, ORDER)
    qd, qw = quadrature()
    Bq = inv._real_sh_basis(qd, ORDER)
    Bq12 = inv._real_sh_basis(qd, 12)                            # even degrees 0..12, 91 columns
    rows, fail = [], []
    E = np.zeros((n, 3)); NKg = np.zeros((n, 3))
    for j in range(3):
        bg = (C.astype(np.float32).astype(np.float64) * wins[j]) @ Bg.T   # as the paper code: float32 input
        e2, e4 = (bg ** 2).mean(1), (bg ** 4).mean(1)
        E[:, j] = e2
        NKg[:, j] = e4 / e2 ** 2
        bq = (C * wins[j]) @ Bq.T
        q2, q4 = (bq ** 2) @ qw / (4 * np.pi), (bq ** 4) @ qw / (4 * np.pi)
        nk_exact = q4 / q2 ** 2
        g = bq ** 2                                              # energy density, degree <= 12
        cg = (g * qw) @ Bq12                                     # SH coefficients by exact projection
        ran = (cg[:, 1:] ** 2).sum(1) / (cg ** 2).sum(1)
        from_gamma = 1.0 / (1.0 - gam[j])
        ea = np.abs(NKg[:, j] - from_gamma) / NKg[:, j]
        ec = np.abs((1 - 1 / nk_exact) - ran) / np.maximum(ran, 1e-300)
        for i in range(n):
            rows.append(dict(signal=i, kind=kind[i], scale=j, l2_only=l2only[j], NK_grid=NKg[i, j],
                             NK_from_gamma=from_gamma[i], NK_exact=nk_exact[i], rel_err_a=ea[i],
                             one_minus_inv_NK=1 - 1 / nk_exact[i], R_aniso_of_beta2=ran[i], rel_err_c=ec[i]))
        print(f"scale {j} (l2 only: {l2only[j]}): max rel |NK_grid - 1/(1-gamma_j)| = {ea.max():.2e}, "
              f"max rel |(1 - 1/NK_exact) - R_aniso(beta^2)| = {ec.max():.2e}, "
              f"NK_exact range {nk_exact.min():.6f} to {nk_exact.max():.6f}, "
              f"grid minus exact max rel {np.max(np.abs(NKg[:, j] - nk_exact) / nk_exact):.2e}")
        if ea.max() > TOL_A:
            fail.append(f"(a) scale {j}")
        if ec.max() > TOL_C:
            fail.append(f"(c) scale {j}")
        if l2only[j]:
            eb = np.max(np.abs(nk_exact - 15 / 7) / (15 / 7))
            print(f"  (b) l2-only scale: max rel |NK_exact - 15/7| = {eb:.2e}, grid NK {NKg[:, j].min():.6f} to "
                  f"{NKg[:, j].max():.6f} (15/7 = {15 / 7:.6f})")
            if eb > TOL_B:
                fail.append("(b)")
    keep = [j for j in range(3) if not l2only[j]]
    p = E[:, keep] / E[:, keep].sum(1, keepdims=True)
    nk_sum = 1.0 / (p / NKg[:, keep]).sum(1)
    es = np.abs(nk_sum - 1.0 / (1.0 - gsum)) / nk_sum
    print(f"summary: max rel |1/sum p_j/NK_j - 1/(1-gamma)| = {es.max():.2e}, NK range {nk_sum.min():.4f} to "
          f"{nk_sum.max():.4f}")
    if es.max() > TOL_A:
        fail.append("(a) summary")
    for i in range(n):
        rows.append(dict(signal=i, kind=kind[i], scale="summary", l2_only=False, NK_grid=nk_sum[i],
                         NK_from_gamma=1.0 / (1.0 - gsum[i]), rel_err_a=es[i]))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT.name}, {len(rows)} rows")
    if fail:
        print("FAIL:", ", ".join(fail)); sys.exit(3)
    print("PASS (a), (b), (c)")


if __name__ == "__main__":
    main()
