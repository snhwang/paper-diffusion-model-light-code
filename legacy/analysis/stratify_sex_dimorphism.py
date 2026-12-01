"""
Quantify age x sex dimorphism for the model-light (SH/needlet) metrics and,
for the cells with a significant age x sex interaction, report the SEX-STRATIFIED
age correlations (Pearson r(metric, age) within males and within females).

Model:  metric ~ age_c + age2 + sex_n + age_c:sex_n   (full model, per metric x ROI)
Dimorphism = the age_c:sex_n term.  BH-FDR across the metric x ROI grid per shell.

Outputs (printed): per shell, the count of dimorphic cells (raw p<0.05 and
BH-FDR q<0.05) and a table of FDR-significant cells with male/female age r.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path

BASE = Path(__file__).resolve().parent
METRICS = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI", "H_W", "H_scale",
           "gamma_avg", "gamma_scale0", "gamma_scale1", "gamma_scale2", "PR_pos_avg"]
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(adj, 0, 1)


for bval in [1500, 3000]:
    df = pd.read_csv(BASE / "HCP" / f"cr_metrics_long_b{bval}_n1379.csv")
    df["sex_n"] = (df["Sex"].astype(str).str.upper().str[0] == "M").astype(float)
    df["age"] = pd.to_numeric(
        df["Age"].astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
    rows = []
    for m in METRICS:
        col = f"{m}_mean"
        if col not in df.columns:
            continue
        for roi in ROIS:
            sub = df[df["ROI"] == roi][["Subject_ID", "age", "sex_n", col]].dropna()
            sub = sub.drop_duplicates("Subject_ID")
            if len(sub) < 40:
                continue
            M = sub[sub.sex_n == 1]; F = sub[sub.sex_n == 0]
            rM = stats.pearsonr(M["age"], M[col])[0] if len(M) > 3 else np.nan
            rF = stats.pearsonr(F["age"], F[col])[0] if len(F) > 3 else np.nan
            d = pd.DataFrame({"y": sub[col].to_numpy(float),
                              "age_c": sub["age"].to_numpy(float) - sub["age"].mean(),
                              "sex_n": sub["sex_n"].to_numpy(float)})
            d["age2"] = d["age_c"] ** 2
            fit = smf.ols("y ~ age_c + age2 + sex_n + age_c:sex_n", data=d).fit()
            rows.append(dict(metric=m, roi=roi, nM=len(M), nF=len(F),
                             rM=round(rM, 3), rF=round(rF, 3),
                             p_axs=fit.pvalues.get("age_c:sex_n", np.nan)))
    out = pd.DataFrame(rows)
    out["q_axs"] = bh_fdr(out["p_axs"].values)
    n_raw = int((out.p_axs < 0.05).sum())
    n_fdr = int((out.q_axs < 0.05).sum())
    print(f"\n===== b={bval}  ({len(out)} metric x ROI cells) =====")
    print(f"age x sex significant: raw p<0.05 in {n_raw}/{len(out)}; "
          f"BH-FDR q<0.05 in {n_fdr}/{len(out)}")
    sig = out[out.q_axs < 0.05].sort_values("q_axs")
    if len(sig):
        print(f"{'metric':<13}{'ROI':<9}{'r_M':>7}{'r_F':>7}{'dr(M-F)':>9}{'q_axs':>9}")
        for _, r in sig.iterrows():
            print(f"{r.metric:<13}{r.roi:<9}{r.rM:>+7.3f}{r.rF:>+7.3f}"
                  f"{r.rM - r.rF:>+9.3f}{r.q_axs:>9.1e}")
    out.to_csv(BASE / "HCP" / f"sex_dimorphism_b{bval}.csv", index=False)
