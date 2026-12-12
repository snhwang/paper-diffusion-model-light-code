"""Needlet kurtosis K against gamma, cell by cell (PLAN_kurtosis_v1.md in the paper repo, sha256 c7cf3b59, steps 4 and
check (b) and (c), run first because Scott asked on 2026-12-10: "Before we change the paper, does it work? It should
but confirm the correlations with needlet K").

Reads the aggregate outputs of v1_analysis.py in v2 mode (HCP/v2_*.csv) and in K mode (MODELLIGHT_MEASURE=K,
HCP/v2k_*.csv). K = 1/(1 - gamma) is applied to the region values, so every cell that does not involve gamma must be
identical in the two runs (check (b), exit 3 otherwise). BH q values are left out of check (b), because each family
mixes gamma and non-gamma p values. Every gamma cell is written beside its K value (check (c), reported, not a stop).

Output: analysis/reference_outputs/v2k_vs_v2_check_v1.csv (aggregate: table, key, quantity, gamma, K, diff).
Usage: MODELLIGHT_DATA=<dir holding HCP/> python k_check_v1.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
OUT = Path(__file__).resolve().parent / "reference_outputs" / "v2k_vs_v2_check_v1.csv"
GAMMA = {"gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2", "gamma_avg", "gamma_1", "gamma_2"}

# table: (keys, columns that depend on gamma in every row, or None when gamma rows are found by key)
TABLES = {
    "grid": (["shell", "ROI", "metric", "col"], None),
    "condition": (["shell", "ROI", "col"], None),
    "age_slopes": (["shell", "ROI", "metric"], None),
    "sex": (["shell", "ROI", "metric"], None),
    "bands": (["shell", "ROI"], []),
    "partition": (["shell", "ROI"], ["alone_gamma_avg", "marginal_gamma", "both", "unique_tensor", "unique_gamma",
                                     "shared"]),
    "incremental": (["shell", "ROI"], ["cvR2_org", "d", "p", "p_tensor_order2"]),
    "screen": (["tract"], ["r_gamma_inv"]),
}


def is_gamma_row(row, keys):
    return any(str(row[k]) in GAMMA for k in keys)


def main():
    rows, same_n, worst = [], 0, 0.0
    for t, (keys, gcols) in TABLES.items():
        a = pd.read_csv(HCP / f"v2_{t}.csv")
        b = pd.read_csv(HCP / f"v2k_{t}.csv")
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            print(f"{t}: columns or row count differ between v2 and v2k"); sys.exit(3)
        m = a.merge(b, on=keys, suffixes=("_g", "_k"), validate="one_to_one")
        if len(m) != len(a):
            print(f"{t}: keys do not match between v2 and v2k"); sys.exit(3)
        vals = [c for c in a.columns if c not in keys]
        for _, r in m.iterrows():
            grow = gcols is None and is_gamma_row(r, keys)
            for c in vals:
                g, k = r[f"{c}_g"], r[f"{c}_k"]
                dep = grow or (gcols is not None and c in gcols)
                if dep:
                    num = isinstance(g, (int, float, np.floating, np.integer)) and not isinstance(g, bool)
                    rows.append(dict(table=t, key="|".join(str(r[x]) for x in keys), quantity=c, gamma=g, K=k,
                                     diff=(k - g) if num else np.nan))
                elif not c.startswith("q"):
                    same_n += 1
                    if isinstance(g, (float, np.floating)) and not (np.isnan(g) and np.isnan(k)):
                        d = abs(k - g) / max(abs(g), 1e-300)
                        worst = max(worst, d)
                        if d > 1e-12:
                            print(f"check (b) failed: {t} {r[keys].tolist()} {c} {g} vs {k}"); sys.exit(3)
                    elif g != k and not (pd.isna(g) and pd.isna(k)):
                        print(f"check (b) failed: {t} {r[keys].tolist()} {c} {g} vs {k}"); sys.exit(3)
    R = pd.DataFrame(rows)
    R.to_csv(OUT, index=False)
    print(f"check (b) passed: {same_n} cells without gamma are identical (largest relative difference {worst:.1e})")

    g = R[(R.table == "grid") & (R.quantity == "r")]
    print("\nPrimaries, b = 1500, age partial r (gamma -> K):")
    for roi in ("CR_all", "SCR"):
        x = g[g.key.str.startswith(f"1500|{roi}|") & g.key.str.endswith("|gamma_inv")]
        p = R[(R.table == "grid") & (R.quantity == "p") & R.key.isin(x.key)]
        print(f"  {roi:7s} r {x.gamma.iloc[0]:+.4f} -> {x.K.iloc[0]:+.4f}   p {p.gamma.iloc[0]:.2e} -> {p.K.iloc[0]:.2e}")
    print(f"\nAge r, every gamma cell of the grid ({len(g)}): largest |change| {g['diff'].abs().max():.4f}, "
          f"median {g['diff'].abs().median():.4f}, sign changes {int((np.sign(g.gamma) != np.sign(g.K)).sum())}")
    q = R[(R.table == "grid") & (R.quantity == "q")]
    print(f"  q < 0.05: gamma {int((q.gamma < 0.05).sum())}, K {int((q.K < 0.05).sum())}, "
          f"calls that change {int(((q.gamma < 0.05) != (q.K < 0.05)).sum())}")
    for qty in ("r_cond", "r_cond_cubic", "r2_tensor", "r_vs_FA"):
        c = R[(R.table == "condition") & (R.quantity == qty)]
        print(f"condition {qty:13s} ({len(c)}): largest |change| {c['diff'].abs().max():.4f}, "
              f"median {c['diff'].abs().median():.4f}, sign changes {int((np.sign(c.gamma) != np.sign(c.K)).sum())}")
    c = R[(R.table == "condition") & (R.quantity == "r_cond")]
    print("  after the tensor, b = 1500 and 3000, summary (gamma -> K):")
    for _, r in c[c.key.str.contains(r"\|(CR_all|SCR|PCR)\|gamma_inv$")].iterrows():
        print(f"    {r.key:24s} {r.gamma:+.4f} -> {r.K:+.4f}")
    for t, qty in (("partition", "unique_gamma"), ("incremental", "d"), ("screen", "r_gamma_inv")):
        c = R[(R.table == t) & (R.quantity == qty)]
        print(f"{t} {qty} ({len(c)}): largest |change| {c['diff'].abs().max():.4f}")
    print(f"\nwrote {OUT.name}, {len(R)} rows")


if __name__ == "__main__":
    main()
