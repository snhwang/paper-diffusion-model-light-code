"""Share of each descriptor's age association that the thermal-noise bias could produce.

Inputs: HCP/noise_injection.csv (from noise_injection.py: descriptor means in deep white matter at
added noise variance k * sigma0^2, k = 0, 0.25, 0.5, 1) and HCP/v1_cohort.csv (the V1 cohort).

1. Noise sensitivity. For each subject and shell, the least-squares slope of the descriptor on the
   normalized noise power (sigma^2 / S0^2) over k in {0, 0.25, 0.5}, the local derivative that the
   between-subject SNR range spans. Summarized by the median across subjects.
2. Age trend in noise power. Regression of the region noise power (1 / b0 temporal SNR^2) on age in
   the cohort (corona radiata, and superior corona radiata).
3. Noise-bias age slope = sensitivity x age trend. Compared with the observed age slope of the
   descriptor in the same region (full covariates: sex, site, motion, outlier fraction). The ratio
   is the share of the observed slope the noise bias could produce. 95% bootstrap interval over
   subjects (sensitivity) and cohort participants (age trends), 2000 resamples.
Each noise model in the input (column model, rician when absent) is summarized separately, over the
descriptors the input holds.
Writes HCP/noise_injection_summary.csv.
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): the cohort, the gamma columns and the default file
names come from paper_setting.py. By default (MODELLIGHT_COHORT=v2) that is HCP/v2_cohort.csv with gamma from
standard needlets at B = 2.5 (summary and scales 1 and 2), read from HCP/v2_noise_injection.csv and written to
HCP/v2_noise_injection_summary.csv. MODELLIGHT_COHORT=v1 gives the earlier files.
K mode (MODELLIGHT_MEASURE=K, PLAN_kurtosis_v1.md step 5, sha256 908ffa32, approved by Scott 2026-12-10). The input
is still the stored gamma file HCP/v2_noise_injection.csv (job 1831). Each row's gamma (a scan's mean over deep white
matter at one noise level) is converted to NK = 1/(1 - gamma) before any slope, and the cohort's region means of
gamma are converted after the voxel-weighted mean, so both are harmonic means of the voxel NK. The output is
HCP/v2k_noise_injection_summary.csv.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python noise_injection_summary.py [--in noise_injection_v2.csv
       --out noise_injection_summary_v2.csv]   (file names inside HCP/)
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402
import robustness_motion_site as R  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
DESC = ["FA", "R_aniso", "H_SH_bp"] + PS.GAMMA_COLS + [
        "H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "E2_frac", "Ege4_frac",
        "MD", "AD", "RD"]                     # tensor diffusivities, 19 Nov 2026 (PLAN_noise_tensor_adrd_v2)
REGIONS = {"CR_all": [23, 24, 25, 26, 27, 28], "SCR": [25, 26]}
RNG = np.random.default_rng(0)


def sensitivity(N, desc):
    rows = []
    for (sid, shell), g in N[N.k <= 0.5].groupby(["Subject_ID", "shell"]):
        x = g.noisepow.to_numpy()
        rec = dict(Subject_ID=sid, shell=shell)
        for d in desc:
            rec[d] = np.polyfit(x, g[d].to_numpy(), 1)[0]
        rows.append(rec)
    return pd.DataFrame(rows)


def region(V, labs, shell):
    s = V[(V.reg == "nonlin") & (V.shell == shell) & V.label.isin(labs)]
    w = s.nvox.to_numpy(float)
    cols = DESC + ["tsnr_b0"]
    num = s[cols].mul(w, axis=0).groupby(s.Subject_ID).sum()
    out = num.div(s.assign(w=w).groupby("Subject_ID").w.sum(), axis=0)
    first = s.groupby("Subject_ID")[["age", "sexn", "motion_rel", "outlier_frac"]].first()
    return PS.region_measure(out.join(first).reset_index())


def age_slope(D, y):
    X = np.column_stack([np.ones(len(D)), D.age, D.sexn, D.motion_rel, D.outlier_frac,
                         pd.get_dummies(D.site, drop_first=True).to_numpy(float)])
    b, *_ = np.linalg.lstsq(X, D[y].to_numpy(float), rcond=None)
    return b[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp",
                    default="v2_noise_injection.csv" if PS.MEASURE == "K" else PS.name("noise_injection.csv"))
    ap.add_argument("--out", default=PS.name("noise_injection_summary.csv"))
    a = ap.parse_args()
    N = PS.region_measure(pd.read_csv(HCP / a.inp))     # K mode: NK per scan and noise level
    if "model" not in N:
        N["model"] = "rician"
    desc = [d for d in DESC if d in N.columns]
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}, in {a.inp}, out {a.out}", flush=True)
    V = PS.read_cohort(HCP)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    site = R.load_site()[["Subject_ID", "site"]]
    rows = []
    for model in N.model.unique():
        S = sensitivity(N[N.model == model], desc)
        for shell in (1500, 3000):
            Ss = S[S.shell == shell]
            for rname, labs in REGIONS.items():
                D = region(V, labs, shell).merge(site, on="Subject_ID", how="left").dropna()
                D["noisepow"] = 1.0 / D.tsnr_b0 ** 2
                dnp = age_slope(D, "noisepow")
                for d in desc:
                    obs = age_slope(D, d)
                    sens = np.median(Ss[d])
                    share = sens * dnp / obs
                    boots = []
                    for _ in range(2000):
                        sb = np.median(RNG.choice(Ss[d].to_numpy(), len(Ss)))
                        Db = D.iloc[RNG.integers(0, len(D), len(D))]
                        boots.append(sb * age_slope(Db, "noisepow") / age_slope(Db, d))
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    rows.append(dict(model=model, shell=shell, region=rname, descriptor=d, sensitivity_median=sens,
                                     sensitivity_q25=np.percentile(Ss[d], 25),
                                     sensitivity_q75=np.percentile(Ss[d], 75), noisepow_per_year=dnp,
                                     observed_age_slope=obs, noise_age_slope=sens * dnp, share=share, share_lo=lo,
                                     share_hi=hi, n_injection=len(Ss), n_cohort=len(D)))
    out = pd.DataFrame(rows)
    out.to_csv(HCP / a.out, index=False)
    pd.set_option("display.width", 200)
    print(out[["model", "shell", "region", "descriptor", "sensitivity_median", "noisepow_per_year",
               "observed_age_slope", "noise_age_slope", "share", "share_lo", "share_hi"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
