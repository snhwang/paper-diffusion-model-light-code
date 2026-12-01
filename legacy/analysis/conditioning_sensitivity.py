"""Sensitivity of the beyond-spread results to (a) where the covariates come from and
(b) thermal noise, for the model-light paper revision.

The published conditioning (identity_increment.py) and incremental-R^2 (incremental_r2.py)
take the invariant needlet coherence from invariant_cohort_b{shell}.csv but take MD, the
spread descriptor H~_1, and the needlet scale descriptors H_scale / H_W from the earlier
cr_metrics pipeline. H_scale / H_W are grid-based (cubature) descriptors. This script checks
that the conclusions survive using only same-pipeline, invariant quantities, and adjusting
for a per-subject noise-power covariate (1/SNR0^2 from snr_cohort.py, if present).

Part A. partial r(gamma, age) in each ROI under nested conditioning sets:
  A0  covariates + MD + MD^2 + H~_1                    (as published)
  A1  covariates + MD + MD^2 + FA                       (spread from the same pipeline)
  A2  covariates + FA + FA^2                            (same pipeline only, no MD)
  A3  A0 + noise power 1/SNR0^2                         (if snr_cohort.csv exists)
Part B. 10-fold x 5 cvR^2 for age, organization block over the A0 base:
  B0  gamma_inv_scale1, gamma_inv_scale2, H_scale, H_W  (as published)
  B1  gamma_inv_scale1, gamma_inv_scale2                (invariant only)
  B2  B1 with noise power added to the base             (if snr_cohort.csv exists)
Part C. primary descriptors: full-covariate age partial r with and without noise power.

covariates = sex, site dummies, head motion, eddy-outlier fraction.
Reads cohort CSVs only. Writes HCP/conditioning_sensitivity_b{shell}.csv (A, C) and
HCP/incremental_r2_sensitivity_b{shell}.csv (B).
Usage: MODELLIGHT_DATA=<dir holding HCP/> python conditioning_sensitivity.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, RepeatedKFold
import robustness_motion_site as R

BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Body", "Splenium", "Genu"]
SPREAD = "H_renyi_d_a1_mean"
GAMMAS = ["gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2"]
PRIMARY = ["R_aniso", "H_SH_bp", "gamma_inv", "FA"]


def load(shell):
    ic = pd.read_csv(BASE / f"invariant_cohort_b{shell}.csv")
    ic["Subject_ID"] = ic.Subject_ID.astype(str)
    ic["age"] = pd.to_numeric(ic["age"], errors="coerce")
    ic["sex_n"] = ic["sexn"].astype(float)
    site = R.load_site()[["Subject_ID", "site"]]; site["Subject_ID"] = site.Subject_ID.astype(str)
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    mot["Subject_ID"] = mot.Subject_ID.astype(str)
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})
    out = out[["Subject_ID", "outlier_frac"]]; out["Subject_ID"] = out.Subject_ID.astype(str)
    cm = pd.read_csv(BASE / f"cr_metrics_long_b{shell}_n1379.csv")[
        ["Subject_ID", "ROI", "MD_mean", "H_scale_mean", "H_W_mean"]]
    cm["Subject_ID"] = cm.Subject_ID.astype(str)
    hs = pd.read_csv(BASE / f"cr_metrics_renyi_d_b{shell}_n1379.csv")[["Subject_ID", "ROI", SPREAD]]
    hs["Subject_ID"] = hs.Subject_ID.astype(str)
    D = (ic.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID").merge(out, "left", "Subject_ID")
           .merge(cm, "left", ["Subject_ID", "ROI"]).merge(hs, "left", ["Subject_ID", "ROI"]))
    snr_path = BASE / "snr_cohort.csv"
    has_snr = snr_path.exists()
    if has_snr:
        sn = pd.read_csv(snr_path)
        if "error" in sn.columns:
            sn = sn[sn["error"].isna()]
        sn = sn[["Subject_ID", "SNR0_wm", f"sigres_b{shell}"]].drop_duplicates("Subject_ID")
        sn["Subject_ID"] = sn.Subject_ID.astype(str)
        sn["noisepow"] = 1.0 / sn["SNR0_wm"] ** 2          # b0 temporal noise power (primary)
        sn["noisepow_res"] = sn[f"sigres_b{shell}"] ** 2    # SH-fit residual noise power (check)
        D = D.merge(sn, "left", "Subject_ID")
    return D, has_snr


def cov(s):
    site_d = pd.get_dummies(s["site"], drop_first=True).to_numpy(float)
    c = np.column_stack([s.sex_n, s.avg_rel_motion, s.outlier_frac])
    return np.column_stack([c, site_d]) if site_d.size else c


def ctr(x):
    x = np.asarray(x, float); return x - x.mean()


def sets(s, has_snr):
    C = cov(s); md = ctr(s.MD_mean); fa = ctr(s.FA)
    out = {"A0": np.column_stack([C, md, md ** 2, s[SPREAD]]),
           "A1": np.column_stack([C, md, md ** 2, fa]),
           "A2": np.column_stack([C, fa, fa ** 2])}
    if has_snr:
        out["A3"] = np.column_stack([out["A0"], s.noisepow])
    return out


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(Xc, y, rcond=None); return y - Xc @ b


def pr(y, age, X):
    return stats.pearsonr(resid(np.asarray(y, float), X), resid(np.asarray(age, float), X))


def cvr2(X, y):
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    return cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()


def nested_p(Xb, Xo, y):
    def rss(X):
        Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        return ((y - Xc @ b) ** 2).sum()
    n, pb, po = len(y), Xb.shape[1], Xo.shape[1]
    F = ((rss(Xb) - rss(Xo)) / (po - pb)) / (rss(Xo) / (n - po - 1))
    return stats.f.sf(F, po - pb, n - po - 1)


def run(shell):
    D, has_snr = load(shell)
    need = ["age", "sex_n", "site", "avg_rel_motion", "outlier_frac", "MD_mean", SPREAD, "FA",
            "H_scale_mean", "H_W_mean"] + GAMMAS + PRIMARY + (["noisepow", "noisepow_res"] if has_snr else [])
    rowsA, rowsB = [], []
    print(f"\n{'=' * 88}\nb={shell}  (noise covariate {'ON' if has_snr else 'not available yet'})")
    print("Part A: partial r(gamma, age) under conditioning sets")
    for roi in ROIS:
        s = D[D.ROI == roi].dropna(subset=need).drop_duplicates("Subject_ID")
        if len(s) < 100:
            continue
        S = sets(s, has_snr)
        for g in GAMMAS:
            rec = dict(bval=shell, ROI=roi, part="A", descriptor=g, n=len(s))
            for k, X in S.items():
                r, p = pr(s[g], s.age, X); rec[f"r_{k}"] = r; rec[f"p_{k}"] = p
            rowsA.append(rec)
        # Part C: primaries, full covariates with and without noise power
        C = cov(s)
        for m in PRIMARY:
            rec = dict(bval=shell, ROI=roi, part="C", descriptor=m, n=len(s))
            rec["r_full"], rec["p_full"] = pr(s[m], s.age, C)
            if has_snr:
                rec["r_full_noise"], rec["p_full_noise"] = pr(s[m], s.age, np.column_stack([C, s.noisepow]))
                rec["r_full_noiseres"], rec["p_full_noiseres"] = pr(s[m], s.age, np.column_stack([C, s.noisepow_res]))
                rec["r_desc_vs_noise"] = stats.pearsonr(resid(s[m].to_numpy(float), C), resid(s.noisepow.to_numpy(float), C))[0]
            rowsA.append(rec)
        if has_snr and roi == "CR_all":
            r_sa = stats.pearsonr(s.noisepow, s.age)[0]
            r_sa2 = stats.pearsonr(s.SNR0_wm, s.age)[0]
            print(f"  noise power vs age r={r_sa:+.3f}, SNR0 vs age r={r_sa2:+.3f}, "
                  f"median SNR0_wm={s.SNR0_wm.median():.1f} (IQR {s.SNR0_wm.quantile(.25):.1f}-{s.SNR0_wm.quantile(.75):.1f})")
        # Part B
        y = s.age.to_numpy(float); Xb = S["A0"]
        blocks = {"B0": [s.gamma_inv_scale1, s.gamma_inv_scale2, s.H_scale_mean, s.H_W_mean],
                  "B1": [s.gamma_inv_scale1, s.gamma_inv_scale2]}
        rb = cvr2(Xb, y)
        recB = dict(bval=shell, ROI=roi, n=len(s), cvR2_base=rb)
        for k, cols in blocks.items():
            Xo = np.column_stack([Xb] + [np.asarray(c, float) for c in cols])
            recB[f"d_{k}"] = cvr2(Xo, y) - rb; recB[f"p_{k}"] = nested_p(Xb, Xo, y)
        if has_snr:
            Xbn = np.column_stack([Xb, s.noisepow])
            Xon = np.column_stack([Xbn, s.gamma_inv_scale1, s.gamma_inv_scale2])
            rbn = cvr2(Xbn, y)
            recB["cvR2_base_noise"] = rbn; recB["d_B2"] = cvr2(Xon, y) - rbn; recB["p_B2"] = nested_p(Xbn, Xon, y)
        rowsB.append(recB)
    A = pd.DataFrame(rowsA); B = pd.DataFrame(rowsB)
    ka = [c for c in A.columns if c.startswith("r_A")]
    print(A[A.part == "A"][["ROI", "descriptor"] + ka].round(3).to_string(index=False))
    kc = [c for c in A.columns if c in ("r_full", "r_full_noise", "r_full_noiseres", "r_desc_vs_noise")]
    print("\nPart C: primaries, full covariates" + (" vs + noise power" if has_snr else ""))
    print(A[(A.part == "C") & A.ROI.isin(["CR_all", "SCR"])][["ROI", "descriptor"] + kc].round(3).to_string(index=False))
    print("\nPart B: cvR^2 increments over the A0 base")
    print(B.round(3).to_string(index=False))
    A.to_csv(BASE / f"conditioning_sensitivity_b{shell}.csv", index=False)
    B.to_csv(BASE / f"incremental_r2_sensitivity_b{shell}.csv", index=False)


if __name__ == "__main__":
    for sh in (1500, 3000):
        run(sh)
