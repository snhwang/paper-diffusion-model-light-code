"""Does the needlet kurtosis add age information to Zucchelli's and Schwab's invariants, and the reverse?
(PLAN_invariant_compare_v1.md in the paper repo, sha256 89e6662a, approved by Scott 2026-12-10, Section 5.)

Reads HCP/inv_cohort_v1.csv (invariant_cohort_v1.py). Per shell (1500, 3000) and core region (CR_all, ACR, SCR, PCR,
Genu, Body, Splenium), with age as the outcome, as v1_analysis.py's incremental code:
  - covariates as in the paper (v1_analysis.covmat: sex, relative motion, outlier fraction, site), base = covariates
    plus v1_analysis.tensor_block(s, 2) (FA, AD, RD with squares and pairwise products)
  - blocks, each column z-scored (v1_analysis.ctr) and entered linearly:
      K: NK_1 and NK_2 (2 columns). The region value of scale j is the voxel-weighted region mean of gamma_j,
         converted once with paper_setting.to_measure (1 / (1 - mean gamma_j) in K mode, the harmonic mean of the
         voxel NK). In gamma mode the block is gamma_1 and gamma_2.
      Z: the 25 Zucchelli invariants (region means of the voxel invariants)
      S: the 6 Schwab eigenvalue features (region means of the voxel features)
  - models base, base + K, base + Z, base + S, base + Z + K, base + S + K, and seven tests
      K | base, Z | base, S | base, K | base + Z, Z | base + K, K | base + S, S | base + K
    each with the cross-validated R^2 gain (RepeatedKFold 10 x 5, random_state 0, the same splits for every model)
    and the nested F p value on (q, n - p_full - 1) df
  - design rank and condition number of every model. A rank-deficient design stops the script (exit 3).
Reading, fixed in the plan. Primary cells CR_all and SCR at b = 1500. A block adds when the nested F p is below 0.0125
and the cross-validated gain is above zero in both primary cells. The four sentences of the plan's table are printed
for K against Z and K against S. The other cells get BH q values across the 14 cells of each test, as description.

Output: reference_outputs/invariant_compare_v1.csv in K mode (invariant_compare_v1_gamma.csv in gamma mode), one row
per shell x region x test, aggregates only. Printed output holds no participant IDs.
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_MEASURE=K python invariant_compare_v1.py
Env INV_COHORT_CSV, INV_SITE_CSV (a Subject_ID, site table in place of the AABC release, for tests on made-up data)
and INV_COMPARE_OUT override the input, the site source and the output.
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
import robustness_motion_site as R                               # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
INP = Path(os.environ.get("INV_COHORT_CSV", str(HCP / "inv_cohort_v1.csv")))
REF = BASE / "reference_outputs"
OUT = Path(os.environ.get("INV_COMPARE_OUT", str(REF / ("invariant_compare_v1.csv" if PS.MEASURE == "K"
                                                          else "invariant_compare_v1_gamma.csv"))))
CORE = A.CORE
SHELLS = (1500, 3000)
PRIMARY = [(1500, "CR_all"), (1500, "SCR")]
ALPHA = 0.05 / 4
GCOLS = ["gamma_B2p5_s1", "gamma_B2p5_s2"]
TENSOR = ["FA", "MD", "AD", "RD"]
COV = ["age", "sexn", "motion_rel", "outlier_frac"]
TESTS = [("K", "base"), ("Z", "base"), ("S", "base"), ("K", "base+Z"), ("Z", "base+K"), ("K", "base+S"),
         ("S", "base+K")]
FULL = {("K", "base"): "base+K", ("Z", "base"): "base+Z", ("S", "base"): "base+S", ("K", "base+Z"): "base+Z+K",
        ("Z", "base+K"): "base+Z+K", ("K", "base+S"): "base+S+K", ("S", "base+K"): "base+S+K"}


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    sys.exit(3)


def region_means(V, cols):
    """Voxel-weighted means over each core region's labels, per scan (one shell). NaN-aware as v1_analysis.regions."""
    out = []
    for name, labs in CORE.items():
        s = V[V.label.isin(labs)]
        if s.empty:
            continue
        vals = s[cols]
        w = pd.DataFrame(np.repeat(s.nvox.to_numpy(float)[:, None], len(cols), 1), index=s.index,
                         columns=cols).where(vals.notna(), 0.0)
        num = (vals.fillna(0) * w).groupby(s.Subject_ID).sum()
        den = w.groupby(s.Subject_ID).sum()
        m = num / den.where(den > 0)
        first = s.groupby("Subject_ID")[COV].first()
        out.append(m.join(first).reset_index().assign(ROI=name))
    return pd.concat(out, ignore_index=True)


def load_site():
    p = os.environ.get("INV_SITE_CSV")
    t = pd.read_csv(p) if p else R.load_site()
    t = t[["Subject_ID", "site"]].copy()
    t["Subject_ID"] = t.Subject_ID.astype(str)
    return t


def design_info(X):
    Xi = np.column_stack([np.ones(len(X)), X])
    return int(np.linalg.matrix_rank(Xi)), Xi.shape[1], float(np.linalg.cond(Xi))


def main():
    print(f"measure: {PS.MEASURE} ({PS.sym(tex=False)}); input {INP.name}; output {OUT.name}", flush=True)
    V = pd.read_csv(INP, low_memory=False)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    if (V.reg != "nonlin").any():
        stop("the input holds rows of another registration than nonlin")
    zcols = [c for c in V.columns if c.startswith("Z_")]
    scols = [c for c in V.columns if c.startswith("S_")]
    if len(zcols) != 25 or len(scols) != 6:
        stop(f"expected 25 Z and 6 S columns, found {len(zcols)} and {len(scols)}")
    site = load_site()
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    rows, dinfo = [], []
    for shell in SHELLS:
        D = region_means(V[V.shell == shell], TENSOR + GCOLS + zcols + scols).merge(site, on="Subject_ID", how="left")
        D = D.dropna(subset=COV + ["site"])
        D[GCOLS] = PS.to_measure(D[GCOLS])            # once, after the voxel-weighted region mean
        for roi in CORE:
            s = D[D.ROI == roi].reset_index(drop=True)
            if s[TENSOR + GCOLS + zcols + scols].isna().any().any():
                stop(f"missing region values at b={shell} {roi}")
            y = s.age.to_numpy(float)
            base = np.column_stack([A.covmat(s), A.tensor_block(s, 2)])
            blk = {"K": np.column_stack([A.ctr(s[c]) for c in GCOLS]),
                   "Z": np.column_stack([A.ctr(s[c]) for c in zcols]),
                   "S": np.column_stack([A.ctr(s[c]) for c in scols])}
            X = {"base": base, "base+K": np.column_stack([base, blk["K"]]),
                 "base+Z": np.column_stack([base, blk["Z"]]), "base+S": np.column_stack([base, blk["S"]]),
                 "base+Z+K": np.column_stack([base, blk["Z"], blk["K"]]),
                 "base+S+K": np.column_stack([base, blk["S"], blk["K"]])}
            cvr, rss = {}, {}
            for name, Xm in X.items():
                rk, ncol, cond = design_info(Xm)
                dinfo.append(dict(shell=shell, ROI=roi, model=name, n=len(y), columns=ncol, rank=rk, cond=cond))
                if rk < ncol:
                    stop(f"rank-deficient design b={shell} {roi} {name}: rank {rk} of {ncol}")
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
    T["q_bh"] = np.nan
    for test, g in T.groupby("test"):
        T.loc[g.index, "q_bh"] = multipletests(g.p, method="fdr_bh")[1]
    Dd = pd.DataFrame(dinfo)
    T = T.merge(Dd.rename(columns={"model": "full", "rank": "rank_full", "cond": "cond_full", "columns": "columns_full"})
                [["shell", "ROI", "full", "columns_full", "rank_full", "cond_full"]], on=["shell", "ROI", "full"])
    T["measure"] = PS.MEASURE
    OUT.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(T[["shell", "ROI", "n", "test", "gain", "p", "q_bh", "cond_full"]].round(4).to_string(index=False))
        print(f"\nlargest condition number by model: {Dd.groupby('model').cond.max().round(1).to_dict()}")
    print(f"\nwrote {OUT}", flush=True)
    reading(T)


def adds(T, test):
    g = T[T.test == test].set_index(["shell", "ROI"])
    return all(g.loc[c, "p"] < ALPHA and g.loc[c, "gain"] > 0 for c in PRIMARY)


def reading(T):
    m = PS.sym(tex=False)
    print(f"\nReading (plan Section 5): primary cells {PRIMARY}, p < {ALPHA} and cvR^2 gain > 0 in both.", flush=True)
    for comp, label, whole in [("Z", "the 25 invariants", "The full invariant set"),
                               ("S", "the 6 eigenvalue features", "The eigenvalue feature set")]:
        k_adds, c_adds = adds(T, f"K | base+{comp}"), adds(T, f"{comp} | base+K")
        sent = {(True, False): f"{m}_1 and {m}_2 carry the age information of {label}, and more.",
                (True, True): f"Each carries age information the other does not. {m} does it with 2 numbers.",
                (False, True): f"{whole} carries more age information than {m}. {m}'s case is its reading and its "
                               f"compactness.",
                (False, False): f"After the tensor, {m} and {label} carry the same age information."}[(k_adds, c_adds)]
        print(f"  {m} adds to {comp}: {'yes' if k_adds else 'no'}. {comp} adds to {m}: {'yes' if c_adds else 'no'}. "
              f"Sentence: {sent}", flush=True)


if __name__ == "__main__":
    main()
