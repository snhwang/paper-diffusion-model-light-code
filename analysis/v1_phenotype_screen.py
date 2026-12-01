"""Exploratory phenotype screen on the V1 cohort: is the needlet coherence worth having beyond age?

Each participant's baseline (V1) scan is matched to phenotypes from the same V1 visit (AABC records).
Covariates: age, age^2, sex, site, head motion, eddy outlier fraction, years of education. b = 1500 and
3000, the seven core regions. Gains are cross-validated R^2 over the covariates (10-fold x 5,
z-scored predictors). The comparison is symmetric, so neither family is given the shared variance:

  head-to-head   one metric alone (with its square): FA, MD, gamma_avg (integral, rotation-invariant)
  marginal       a family alone: tensor (FA, AD, RD to second order, 9 terms) or gamma (gamma_0..2 to
                 second order, 9 terms)
  unique         a family entered last, after the other family
  shared         marginal(tensor) + marginal(gamma) - both
In-sample nested F tests give p for gamma's marginal and unique gains, with BH-FDR across
outcomes x regions per shell.

Plasma markers were mostly drawn at later visits, so at V1 they exist for about 126 participants.
They get the head-to-head only and are flagged as underpowered.

Writes HCP/v1_phenotype_screen.csv (aggregate, no participant IDs).
Usage: MODELLIGHT_DATA=<dir holding HCP/> python v1_phenotype_screen.py
"""
import glob
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold, cross_val_score
from statsmodels.stats.multitest import multipletests

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Genu", "Body", "Splenium"]
OUTCOMES = {  # AABC column -> (label, log-transform, plasma)
    "tlbx_ctc_uncorrected_standard_score": ("Tlbx total", False, False),
    "tlbx_cfc_uncorrected_standard_score": ("Tlbx fluid", False, False),
    "tlbx_ccc_uncorrected_standard_score": ("Tlbx crystallized", False, False),
    "tlbx_pcps_uncorrected_standard_score": ("Tlbx processing speed", False, False),
    "tlbx_lswm_uncorrected_standard_score": ("Tlbx working memory", False, False),
    "moca_sum": ("MoCA", False, False),
    "ravlt_immediate_recall": ("RAVLT immediate", False, False),
    "trail2": ("log Trail B", True, False),
    "NfL_Conc_pg_ml": ("log NfL", True, True),
    "GFAP_Conc_pg_ml": ("log GFAP", True, True),
}
MIN_N_BLOCKS = 300
CV = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def second_order(cols):
    lin = [z(c) for c in cols]
    return np.column_stack(lin + [z(a * a) for a in lin] + [z(a * b) for a, b in itertools.combinations(lin, 2)])


def with_square(c):
    c = np.asarray(c, float)
    return np.column_stack([z(c), z((c - c.mean()) ** 2)])


def covariates(s):
    site = pd.get_dummies(s.site, drop_first=True).to_numpy(float)
    a = z(s.age)
    return np.column_stack([a, z(a ** 2), s.sexn, z(s.motion_rel), z(s.outlier_frac), z(s.moca_edu), site])


def cvr2(X, y):
    return cross_val_score(LinearRegression(), X, y, cv=CV, scoring="r2").mean()


def rss(X, y):
    Xd = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return ((y - Xd @ b) ** 2).sum(), np.linalg.matrix_rank(Xd)


def nested_p(X0, X1, y):
    r0, k0 = rss(X0, y); r1, k1 = rss(X1, y)
    df1, df2 = k1 - k0, len(y) - k1
    return stats.f.sf(((r0 - r1) / df1) / (r1 / df2), df1, df2)


def phenotypes():
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a[a.id_event.astype(str).str.endswith("_V1")].copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    cols = list(OUTCOMES) + ["moca_edu"]
    ph = a[["Subject_ID"] + cols].drop_duplicates("Subject_ID").copy()
    for c in cols:
        ph[c] = pd.to_numeric(ph[c], errors="coerce")
    for c, (_, lg, _) in OUTCOMES.items():
        if lg:
            ph[c] = np.log(ph[c].where(ph[c] > 0))
    return ph


def main():
    ph = phenotypes()
    rows = []
    for shell in (1500, 3000):
        D = pd.read_csv(HCP / f"v1_regions_b{shell}.csv").merge(ph, on="Subject_ID", how="left")
        for col, (label, _, plasma) in OUTCOMES.items():
            for roi in ROIS:
                s = D[D.ROI == roi].dropna(subset=[col, "moca_edu"]).reset_index(drop=True)
                y = s[col].to_numpy(float); n = len(y)
                C = covariates(s)
                base = cvr2(C, y)
                rec = dict(shell=shell, outcome=label, ROI=roi, n=n, plasma=plasma, cv_cov=base)
                for name, m in (("FA", s.FA), ("MD", s.MD), ("gamma_avg", s.gamma_inv)):
                    rec[f"alone_{name}"] = cvr2(np.column_stack([C, with_square(m)]), y) - base
                rec["p_alone_gamma_avg"] = nested_p(C, np.column_stack([C, with_square(s.gamma_inv)]), y)
                rec["p_alone_FA"] = nested_p(C, np.column_stack([C, with_square(s.FA)]), y)
                if n >= MIN_N_BLOCKS:
                    T = second_order([s.FA, s.AD, s.RD])
                    G = second_order([s.gamma_inv_scale0, s.gamma_inv_scale1, s.gamma_inv_scale2])
                    rt = cvr2(np.column_stack([C, T]), y); rg = cvr2(np.column_stack([C, G]), y)
                    rtg = cvr2(np.column_stack([C, T, G]), y)
                    rec.update(marginal_tensor=rt - base, marginal_gamma=rg - base, both=rtg - base,
                               unique_tensor=rtg - rg, unique_gamma=rtg - rt,
                               shared=(rt - base) + (rg - base) - (rtg - base),
                               p_marginal_gamma=nested_p(C, np.column_stack([C, G]), y),
                               p_unique_gamma=nested_p(np.column_stack([C, T]), np.column_stack([C, T, G]), y),
                               p_unique_tensor=nested_p(np.column_stack([C, G]), np.column_stack([C, T, G]), y))
                rows.append(rec)
        print(f"b={shell} done", flush=True)
    R = pd.DataFrame(rows)
    for c in ("p_unique_gamma", "p_marginal_gamma", "p_alone_gamma_avg", "p_alone_FA"):
        R["q" + c[1:]] = np.nan
        for sh in (1500, 3000):
            m = (R.shell == sh) & R[c].notna() & ~R.plasma
            R.loc[m, "q" + c[1:]] = multipletests(R.loc[m, c], method="fdr_bh")[1]
    R.to_csv(HCP / "v1_phenotype_screen.csv", index=False)
    pd.set_option("display.width", 240, "display.max_rows", 300)
    cols = ["outcome", "ROI", "n", "alone_FA", "alone_MD", "alone_gamma_avg", "marginal_tensor", "marginal_gamma",
            "unique_tensor", "unique_gamma", "q_unique_gamma"]
    print(R[R.shell == 1500][cols].round(4).to_string(index=False))
    print(f"\nwrote {HCP / 'v1_phenotype_screen.csv'}")


if __name__ == "__main__":
    main()
