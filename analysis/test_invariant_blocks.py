"""Synthetic checks of the comparator blocks, before any scan (PLAN_invariant_compare_v1.md, sha256 89e6662a,
approved by Scott 2026-12-10, Section 3). Made-up coefficients only. No cohort data is read.

  (a) Rank. The greedy Zucchelli selection reaches 25 kept invariants, and the Jacobian of the kept set has rank 25 at
      all 100 random points of the selection (seed 0). Stop if not. The rank at 100 fresh points (seed 1) is reported.
  (b) Rotation invariance. 200 random coefficient vectors, 5 random rotations each. The rotated function
      f_R(u) = f(R u) is sampled on the quadrature and refitted by least squares (exact, it is band-limited). Z and S
      must agree with the unrotated values to a relative 1e-9 (stop if not). Relative here is to each feature's root
      mean square over the 200 vectors, because single values of a signed invariant can pass near zero. NK from the
      paper's grid code is reported, not a stop (the 2,000-point grid is near-invariant, not exact).
  (c) Identities. The basis at exact angles (invariant_blocks.real_basis) equals the paper's
      invariant_needlet._real_sh_basis to 1e-9 at the nodes. I_(l,l) equals sum_m c_lm^2 for l = 2, 4, 6 to a relative
      1e-12. The mean eigenvalue of T_6 equals the sphere mean of f, c_00 / sqrt(4 pi), to 1e-12 (relative to its root
      mean square). The batched T_6 features equal eigen_features' direct form to
      1e-10. NK_j from the Section 2 identity equals NK_j from beta_j on the quadrature to 1e-10 (stops if not). The
      largest relative difference between that exact NK_j and the grid NK_j of the paper's code is reported (it
      measures the 2,000-point grid). The vectors are rounded to float32 first, as the grid code rounds them, so the
      difference is the grid's alone. The quadrature is checked to be exact for both bases (stop if not).

Writes analysis/reference_outputs/zucchelli_set_v1.csv (the kept set, read by invariant_cohort_v1.py) and
analysis/reference_outputs/invariant_blocks_test_v1.csv (every check with its value and threshold). Exit 3 on a failed
stop condition. Usage: python test_invariant_blocks.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import invariant_blocks as ib                                   # noqa: E402

REF = BASE / "reference_outputs"
SET_OUT = REF / "zucchelli_set_v1.csv"
TEST_OUT = REF / "invariant_blocks_test_v1.csv"
N_VEC, N_ROT, SEED = 200, 5, 2026


def rel(a, b, floor):
    return np.abs(a - b) / np.maximum(np.abs(b), floor)


def main():
    t0 = time.time()
    rows = []

    def rec(check, quantity, value, threshold=None, stop=False):
        passed = True if threshold is None else bool(value <= threshold)
        rows.append(dict(check=check, quantity=quantity, value=float(value),
                         threshold=np.nan if threshold is None else threshold, stop_rule=stop, passed=passed))
        flag = "" if threshold is None else (" OK" if passed else " FAIL")
        print(f"  [{check}] {quantity}: {value:.3e}" + ("" if threshold is None else f" (limit {threshold:.0e})") + flag,
              flush=True)

    q = ib.Quad()
    print(f"quadrature {len(q.w)} nodes, weights sum {q.w.sum():.12f} (4 pi = {4 * np.pi:.12f})", flush=True)
    rec("c", "real basis: max |Bq^T W Bq - I|", np.abs((q.Bq.T * q.w) @ q.Bq - np.eye(ib.NCOEF)).max(), 1e-12, True)
    rec("c", "complex basis: max |Y^H W Y - I|", np.abs((q.Y.conj().T * q.w) @ q.Y - np.eye(q.Y.shape[1])).max(),
        1e-12, True)
    rec("c", "real basis at exact angles vs inv._real_sh_basis: max |difference|",
        np.abs(q.Bq - ib.inv._real_sh_basis(q.dirs, ib.ORDER)).max(), 1e-9, True)

    # (a) selection and rank
    kept, log, fallback = ib.select_zucchelli(q=q)
    print(f"(a) kept {len(kept)} invariants, d=5 fallback used: {fallback}", flush=True)
    print("    " + " ".join(ib.inv_name(t) for t in kept), flush=True)
    rec("a", "kept set size", len(kept))
    rec("a", "kept set size short of 25", ib.N_TARGET - len(kept), 0, True)
    r0 = ib.jacobian_ranks(kept, seed=0, q=q)
    r1 = ib.jacobian_ranks(kept, seed=1, q=q)
    rec("a", "points (seed 0) with rank below 25", int((r0 < ib.N_TARGET).sum()), 0, True)
    rec("a", "min rank at the seed 0 points", r0.min())
    rec("a", "points (seed 1, fresh) with rank below 25", int((r1 < ib.N_TARGET).sum()))
    for sd in (0, 1):
        sv = ib.singular_values(kept, seed=sd, q=q)
        rec("a", f"smallest sigma_25 / sigma_1 over the seed {sd} points (rank tolerance {ib.RANK_TOL:.0e})",
            (sv[:, -1] / sv[:, 0]).min())
    REF.mkdir(exist_ok=True)
    rank_after = {d["candidate"]: d["rank_after"] for d in log if d["kept"]}
    pd.DataFrame([dict(order=i + 1, name=ib.inv_name(t), degrees=",".join(str(l) for l in t), d=len(t),
                       rank_after=rank_after[ib.inv_name(t)]) for i, t in enumerate(kept)]).to_csv(SET_OUT, index=False)
    print(f"    wrote {SET_OUT.name}; candidates tried {len(log)}", flush=True)

    # (b) rotation invariance
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(SEED)
    C = rng.standard_normal((N_VEC, ib.NCOEF))
    Rs = Rotation.random(N_ROT, random_state=SEED).as_matrix()
    pinv = np.linalg.pinv(q.Bq)
    Crot = []
    for R in Rs:
        BR = ib.real_basis(q.dirs @ R.T)               # f_R(u) = f(R u) at the nodes
        Crot.append((C @ BR.T) @ pinv.T)
    Z0 = ib.invariant_values(C, kept, q)
    S0 = ib.schwab_features(C, q)
    zf = np.sqrt((Z0 ** 2).mean(0))                    # each feature's root mean square over the vectors
    sf = np.sqrt((S0 ** 2).mean(0))
    ez = max((np.abs(ib.invariant_values(Cr, kept, q) - Z0) / zf).max() for Cr in Crot)
    es = max((np.abs(ib.schwab_features(Cr, q) - S0) / sf).max() for Cr in Crot)
    rec("b", "Z: max relative change under rotation", ez, 1e-9, True)
    rec("b", "S: max relative change under rotation", es, 1e-9, True)
    g0 = ib.nk_grid(C)
    en = 0.0
    for Cr in Crot:
        gr = ib.nk_grid(Cr)
        en = max(en, max(rel(gr[j], g0[j], 1e-12).max() for j in g0))
    rec("b", "NK grid (paper code): max relative change under rotation", en)
    ex = 0.0
    ident_0, _ = ib.nk_exact(C, q)
    for Cr in Crot:
        ident_r, _ = ib.nk_exact(Cr, q)
        ex = max(ex, max(rel(ident_r[j], ident_0[j], 1e-12).max() for j in ident_0))
    rec("b", "NK exact (identity): max relative change under rotation", ex)

    # (c) identities
    I2 = ib.invariant_values(C, [(2, 2), (4, 4), (6, 6)], q)
    for i, l in enumerate((2, 4, 6)):
        rec("c", f"I_({l},{l}) vs sum_m c_lm^2: max relative difference",
            rel(I2[:, i], (C[:, ib.BAND[l]] ** 2).sum(1), 1e-300).max(), 1e-12, True)
    mean_f = C[:, 0] * q.Bq[0, 0]                      # f_0 = c_00 Y_00, the sphere mean of f
    rec("c", "mean eigenvalue vs sphere mean of f: max difference / root mean square",
        (np.abs(S0[:, 0] - mean_f) / np.sqrt((mean_f ** 2).mean())).max(), 1e-12, True)
    direct = np.array([ib.schwab_features_direct(c, q) for c in C[:20]])
    rec("c", "batched T_6 features vs eigen_features' form (20 vectors): max difference / root mean square",
        (np.abs(S0[:20] - direct) / sf).max(), 1e-10, True)
    C32 = C.astype(np.float32).astype(np.float64)
    ident, quad = ib.nk_exact(C32, q)
    grid = ib.nk_grid(C32)
    for j, w, l2only in ib.needlet_weights():
        rec("c", f"NK_{j}: identity vs beta on the quadrature, max relative difference",
            rel(ident[j], quad[j], 1e-300).max(), 1e-10, True)
        rec("c", f"NK_{j}: exact vs grid (paper code), max relative difference", rel(grid[j], ident[j], 1e-300).max())
        if l2only:
            rec("c", f"NK_{j} (l = 2 alone): max |NK - 15/7|", np.abs(ident[j] - 15 / 7).max(), 1e-10, True)

    t = pd.DataFrame(rows)
    t.to_csv(TEST_OUT, index=False)
    bad = t[t.stop_rule & ~t.passed]
    print(f"wrote {TEST_OUT.name}; {len(t)} rows; {time.time() - t0:.1f} s", flush=True)
    if len(bad):
        print("STOP: " + "; ".join(bad.quantity), flush=True)
        sys.exit(3)
    print("all stop conditions passed", flush=True)


if __name__ == "__main__":
    main()
