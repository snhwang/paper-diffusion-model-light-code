"""Which novel indices enter ASNR abstract 39 (SPEC_39 v2, DATA, Metrics). First-visit levels only, no rates.

Written 29 October 2026. In CR at b = 1500, over the 1,370 first visits of HCP/v1_regions_b1500.csv:
  - Spearman correlations among FA and the band-power indices (which ones rank people alike)
  - partial Spearman of each with b0 noise power 1/tSNR^2, after age, age squared and sex (noise dependence)
  - the largest deviation of E2_frac + Ege4_frac from 1 (they are complements by construction)
Writes HCP/yearly_change_index_choice.csv (aggregate). Usage: python yearly_change_index_choice.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HCP = Path(os.environ.get("MODELLIGHT_DATA", "C:/Users/Scott/Documents/Work/diffusion")) / "HCP"
COLS = ["FA", "MD", "R_aniso", "H_SH_bp", "H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "Ege4_frac"]


def resid(y, Z):
    X = np.column_stack([np.ones(len(Z))] + [(Z[:, j] - Z[:, j].mean()) / Z[:, j].std() for j in range(Z.shape[1])])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    d = pd.read_csv(HCP / "v1_regions_b1500.csv")
    d = d[d.ROI == "CR_all"]
    rho = d[COLS].corr("spearman")
    rows = [dict(kind="spearman", a=a, b=b, value=rho.loc[a, b], n=len(d)) for i, a in enumerate(COLS) for b in COLS[i + 1:]]
    Z = np.column_stack([d.age, d.age ** 2, d.sexn]).astype(float)
    nz = resid(rankdata(d.noisepow), Z)
    rows += [dict(kind="partial_spearman_noisepow_age_sex", a=c, b="noisepow",
                  value=np.corrcoef(resid(rankdata(d[c]), Z), nz)[0, 1], n=len(d)) for c in COLS]
    rows.append(dict(kind="max_abs(E2_frac + Ege4_frac - 1)", a="E2_frac", b="Ege4_frac",
                     value=float((d.E2_frac + d.Ege4_frac - 1).abs().max()), n=len(d)))
    out = pd.DataFrame(rows)
    out.to_csv(HCP / "yearly_change_index_choice.csv", index=False, float_format="%.4g")
    show = out[(out.kind != "spearman") | out.a.isin(["R_aniso", "PR_aniso_bp", "H_aniso_bp"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
