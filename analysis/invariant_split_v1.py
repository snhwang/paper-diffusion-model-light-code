"""Where does the invariants' extra age information sit, band powers or arrangement?
(PLAN_invariant_split_v2.md in the paper repo, sha256 67817463, approved by Scott 2026-12-12, choice B.)

The comparison of PLAN_invariant_compare_v1 (invariant_compare_v1.py) found that Zucchelli's 25 invariants (Z) add age
information to the needlet kurtosis NK and that NK does not add to them in SCR. This script splits Z in two:
  P (4 columns): Z_0, Z_22, Z_44, Z_66, the mean signal and the band powers of degrees 2, 4 and 6
  H (21 columns): the other 21, which integrate products of three or four degree parts
  K (2 columns): NK_1 and NK_2, as in v1
Everything else is v1's, by import from invariant_compare_v1.py: the input HCP/inv_cohort_v1.csv, the voxel-weighted
region means, the site table, covariates and base (v1_analysis.covmat plus tensor_block(s, 2)), z-scoring
(v1_analysis.ctr), linear entry, the design rank check, the cross-validation (RepeatedKFold 10 x 5, random_state 0, the
same splits for every model) and the nested F test on (q, n - p_full - 1) df.

Tests per shell (1500, 3000) and core region, each with the cross-validated R^2 gain and the nested F p value:
  1. K | base+H      2. H | base+K      3. K | base+P      4. P | base+K      5. H | base+P+K      6. Z0 | base+K
Reproduction check before any new test is read: K | base and K | base+P+H must equal v1's K | base and K | base+Z
(reference_outputs/invariant_compare_v1.csv) to a relative 1e-10 in gain, F and p in all 14 cells. Otherwise exit 3,
with nothing written. A rank-deficient design also exits 3.

Reading, fixed in the plan (section 3). Primary cells CR_all and SCR at b = 1500. A block adds when the nested F p is
below 0.0125 and the cross-validated gain is above zero in both. The sentence comes from tests 1 and 2. Tests 3 to 6
are description, with BH q values across the 14 cells of each test. A sentence about the mean signal is printed only
if test 4 meets the same rule.

Output: reference_outputs/invariant_split_v1.csv, one row per shell x region x test (the 6 tests and the 2 reproduction
rows), aggregates only. Printed output holds no participant IDs. K mode only (MODELLIGHT_MEASURE=K).
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_MEASURE=K python invariant_split_v1.py
Env INV_COHORT_CSV and INV_SITE_CSV as in invariant_compare_v1.py (made-up data for tests), INV_COMPARE_REF (the v1
output to reproduce, default reference_outputs/invariant_compare_v1.csv) and INV_SPLIT_OUT (the output).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, RepeatedKFold

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
import paper_setting as PS                                       # noqa: E402
import v1_analysis as A                                          # noqa: E402
import invariant_compare_v1 as V1                                # noqa: E402

REF = BASE / "reference_outputs"
V1_OUT = Path(os.environ.get("INV_COMPARE_REF", str(REF / "invariant_compare_v1.csv")))
OUT = Path(os.environ.get("INV_SPLIT_OUT", str(REF / "invariant_split_v1.csv")))
P_COLS = ["Z_0", "Z_22", "Z_44", "Z_66"]
TOL = 1e-10
TESTS = [("K", "base+H"), ("H", "base+K"), ("K", "base+P"), ("P", "base+K"), ("H", "base+P+K"), ("Z0", "base+K"),
         ("K", "base"), ("K", "base+P+H")]
FULL = {("K", "base+H"): "base+H+K", ("H", "base+K"): "base+H+K", ("K", "base+P"): "base+P+K",
        ("P", "base+K"): "base+P+K", ("H", "base+P+K"): "base+P+H+K", ("Z0", "base+K"): "base+Z0+K",
        ("K", "base"): "base+K", ("K", "base+P+H"): "base+P+H+K"}
REPRO = {"K | base": "K | base", "K | base+P+H": "K | base+Z"}      # this script's test : v1's test
NEW = [f"{a} | {r}" for a, r in TESTS if f"{a} | {r}" not in REPRO]


def rel(a, b):
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), np.finfo(float).tiny)


def main():
    if PS.MEASURE != "K":
        V1.stop("this plan is for NK: set MODELLIGHT_MEASURE=K")
    print(f"measure: {PS.MEASURE} ({PS.sym(tex=False)}); input {V1.INP.name}; v1 output {V1_OUT.name}; "
          f"output {OUT.name}", flush=True)
    V = pd.read_csv(V1.INP, low_memory=False)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    if (V.reg != "nonlin").any():
        V1.stop("the input holds rows of another registration than nonlin")
    zcols = [c for c in V.columns if c.startswith("Z_")]
    if len(zcols) != 25 or not set(P_COLS) <= set(zcols):
        V1.stop(f"expected 25 Z columns holding {P_COLS}, found {len(zcols)}")
    hcols = [c for c in zcols if c not in P_COLS]
    print(f"P: {P_COLS}. H: {len(hcols)} columns ({hcols[0]} to {hcols[-1]}).", flush=True)
    site = V1.load_site()
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    rows, dinfo = [], []
    for shell in V1.SHELLS:
        D = V1.region_means(V[V.shell == shell], V1.TENSOR + V1.GCOLS + zcols).merge(site, on="Subject_ID", how="left")
        D = D.dropna(subset=V1.COV + ["site"])
        D[V1.GCOLS] = PS.to_measure(D[V1.GCOLS])          # once, after the voxel-weighted region mean, as v1
        for roi in V1.CORE:
            s = D[D.ROI == roi].reset_index(drop=True)
            if s[V1.TENSOR + V1.GCOLS + zcols].isna().any().any():
                V1.stop(f"missing region values at b={shell} {roi}")
            y = s.age.to_numpy(float)
            base = np.column_stack([A.covmat(s), A.tensor_block(s, 2)])
            blk = {"K": np.column_stack([A.ctr(s[c]) for c in V1.GCOLS]),
                   "P": np.column_stack([A.ctr(s[c]) for c in P_COLS]),
                   "H": np.column_stack([A.ctr(s[c]) for c in hcols]),
                   "Z0": A.ctr(s["Z_0"])[:, None]}
            X = {"base": base,
                 "base+K": np.column_stack([base, blk["K"]]),
                 "base+H": np.column_stack([base, blk["H"]]),
                 "base+P": np.column_stack([base, blk["P"]]),
                 "base+P+H": np.column_stack([base, blk["P"], blk["H"]]),
                 "base+P+K": np.column_stack([base, blk["P"], blk["K"]]),
                 "base+H+K": np.column_stack([base, blk["H"], blk["K"]]),
                 "base+P+H+K": np.column_stack([base, blk["P"], blk["H"], blk["K"]]),
                 "base+Z0+K": np.column_stack([base, blk["Z0"], blk["K"]])}
            cvr, rss = {}, {}
            for name, Xm in X.items():
                rk, ncol, cond = V1.design_info(Xm)
                dinfo.append(dict(shell=shell, ROI=roi, model=name, n=len(y), columns=ncol, rank=rk, cond=cond))
                if rk < ncol:
                    V1.stop(f"rank-deficient design b={shell} {roi} {name}: rank {rk} of {ncol}")
                cvr[name] = cross_val_score(LinearRegression(), Xm, y, cv=cv, scoring="r2").mean()
                Xi = np.column_stack([np.ones(len(y)), Xm])
                bb, *_ = np.linalg.lstsq(Xi, y, rcond=None)
                rss[name] = float(((y - Xi @ bb) ** 2).sum())
            for add, red in TESTS:
                full = FULL[(add, red)]
                qn = blk[add].shape[1]
                dfd = len(y) - X[full].shape[1] - 1
                F = ((rss[red] - rss[full]) / qn) / (rss[full] / dfd)
                rows.append(dict(shell=shell, ROI=roi, n=len(y), test=f"{add} | {red}", added=add, reduced=red,
                                 full=full, q=qn, cvR2_reduced=cvr[red], cvR2_full=cvr[full],
                                 gain=cvr[full] - cvr[red], F=F, df_den=dfd, p=float(stats.f.sf(F, qn, dfd))))
    T = pd.DataFrame(rows)
    reproduce(T)
    T["q_bh"] = np.nan
    for test, g in T.groupby("test"):
        T.loc[g.index, "q_bh"] = multipletests(g.p, method="fdr_bh")[1]
    Dd = pd.DataFrame(dinfo)
    T = T.merge(Dd.rename(columns={"model": "full", "rank": "rank_full", "cond": "cond_full", "columns": "columns_full"})
                [["shell", "ROI", "full", "columns_full", "rank_full", "cond_full"]], on=["shell", "ROI", "full"])
    T["measure"] = PS.MEASURE
    OUT.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(T[T.test.isin(NEW)][["shell", "ROI", "n", "test", "gain", "p", "q_bh", "cond_full"]].round(4)
              .to_string(index=False))
        print(f"\nlargest condition number by model: {Dd.groupby('model').cond.max().round(1).to_dict()}")
    print(f"\nwrote {OUT}", flush=True)
    reading(T)


def reproduce(T):
    """Plan section 2: K | base and K | base+P+H against v1's K | base and K | base+Z, all 14 cells, gain, F and p."""
    R1 = pd.read_csv(V1_OUT)
    worst = {}
    for mine, theirs in REPRO.items():
        a = T[T.test == mine].set_index(["shell", "ROI"])
        b = R1[R1.test == theirs].set_index(["shell", "ROI"])
        if len(a) != 14 or set(a.index) != set(b.index):
            V1.stop(f"reproduction: {mine} has {len(a)} cells, v1's {theirs} has {len(b)}, or the cells differ")
        for col in ("gain", "F", "p"):
            r = max(rel(a.loc[c, col], b.loc[c, col]) for c in a.index)
            worst[f"{mine} {col}"] = r
    print("reproduction against v1, largest relative difference: "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    if max(worst.values()) > TOL:
        V1.stop(f"reproduction above {TOL}: nothing written, no new test read")
    print(f"reproduction OK (all within {TOL})", flush=True)


def adds(T, test):
    g = T[T.test == test].set_index(["shell", "ROI"])
    return all(g.loc[c, "p"] < V1.ALPHA and g.loc[c, "gain"] > 0 for c in V1.PRIMARY)


def reading(T):
    print(f"\nReading (plan section 3): primary cells {V1.PRIMARY}, p < {V1.ALPHA} and cvR^2 gain > 0 in both.",
          flush=True)
    k_adds, h_adds = adds(T, "K | base+H"), adds(T, "H | base+K")
    sent = {(True, False): "NK carries the age information of the 21 arrangement invariants, and more.",
            (True, True): "NK and the 21 arrangement invariants each carry age information the other does not.",
            (False, True): "The 21 arrangement invariants carry more age information than NK.",
            (False, False): "After the tensor, NK and the 21 arrangement invariants carry the same age information."
            }[(k_adds, h_adds)]
    print(f"  NK adds to H: {'yes' if k_adds else 'no'}. H adds to NK: {'yes' if h_adds else 'no'}.", flush=True)
    print(f"  Sentence: {sent}", flush=True)
    print("\nDescription, tests 3 to 6 in the primary cells (gain, p):", flush=True)
    for test in ("K | base+P", "P | base+K", "H | base+P+K", "Z0 | base+K"):
        g = T[T.test == test].set_index(["shell", "ROI"])
        cells = "; ".join(f"b={c[0]} {c[1]} gain {g.loc[c, 'gain']:.4f}, p {g.loc[c, 'p']:.2g}" for c in V1.PRIMARY)
        print(f"  {test}: {cells}", flush=True)
    if adds(T, "P | base+K"):
        print("  Test 4 meets the rule. Sentence: The mean signal and band powers add age information to NK, as "
              "expected for a measure that leaves them out.", flush=True)
    else:
        print("  Test 4 does not meet the rule, so no sentence about the mean signal.", flush=True)


if __name__ == "__main__":
    main()
