"""
Reconcile paper-diffusion-model-light revised8.tex primary/exploratory r values
against the current rebuilt-cohort full-model ROI results.
Shows: paper value vs current Pearson (r_unadj) vs sex-adjusted (r_adj).
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
d = {1500: pd.read_csv(BASE / "HCP" / "roi_age_fullmodel_b1500.csv"),
     3000: pd.read_csv(BASE / "HCP" / "roi_age_fullmodel_b3000.csv")}

# (line, label, metric, roi, shell, paper_r)
CLAIMS = [
    (815, "primary",          "R_aniso",      "CR_all",   1500, +0.206),
    (815, "primary",          "H_SH",         "CR_all",   1500, +0.115),
    (816, "primary",          "gamma_avg",    "CR_all",   1500, -0.422),
    (818, "SCR composite",    "gamma_avg",    "SCR",      1500, -0.426),
    (841, "FA SCR",           "FA",           "SCR",      1500, -0.340),
    (843, "gamma_0 SCR",      "gamma_scale0", "SCR",      1500, -0.438),
    (844, "R_aniso SCR",      "R_aniso",      "SCR",      1500, +0.254),
    (844, "H_SH SCR",         "H_SH",         "SCR",      1500, +0.209),
    (856, "gamma_1 SCR fig3", "gamma_scale1", "SCR",      1500, -0.33),
    (866, "gamma_2 genu",     "gamma_scale2", "Genu",     1500, -0.515),
    (866, "gamma_2 splenium", "gamma_scale2", "Splenium", 1500, -0.499),
    (867, "gamma_2 CR_all",   "gamma_scale2", "CR_all",   1500, -0.432),
    (870, "PR_pos CR_all",    "PR_pos_avg",   "CR_all",   1500, +0.346),
    (885, "H_W CR_all b1500", "H_W",          "CR_all",   1500, +0.167),
    (886, "H_W CR_all b3000", "H_W",          "CR_all",   3000, +0.330),
    (887, "gamma_2 CR_all b3000", "gamma_scale2", "CR_all", 3000, -0.52),
    (888, "gamma_2 genu b3000",   "gamma_scale2", "Genu",   3000, -0.53),
    (889, "PR_pos CR_all b3000",  "PR_pos_avg",   "CR_all", 3000, +0.450),
]

print(f"{'line':>4} {'label':22} {'metric':12} {'ROI':9} {'b':4} "
      f"{'paper':>7} {'r_unadj':>8} {'r_adj':>7} {"d(p->adj)":>9}  flag")
for line, label, m, roi, sh, pr in CLAIMS:
    row = d[sh][(d[sh].metric == m) & (d[sh].roi == roi)]
    if row.empty:
        print(f"{line:>4} {label:22} {m:12} {roi:9} {sh:4} {pr:+7.3f} {'n/a':>8}")
        continue
    ru, ra = row.r_unadj.iloc[0], row.r_adj.iloc[0]
    pa = row.p_adj.iloc[0]
    delta = ra - pr
    flag = "UPDATE" if abs(delta) >= 0.015 else "ok"
    print(f"{line:>4} {label:22} {m:12} {roi:9} {sh:4} {pr:+7.3f} {ru:+8.3f} "
          f"{ra:+7.3f} {pa:9.1e} {delta:+8.3f}  {flag}")
