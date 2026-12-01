"""Within-person (longitudinal) change of the model-light descriptors.

Participants of the first-visit cohort with two or more visits processed identically (v1_cohort.py for V1,
followup_cohort.py for V2-V4), standard acquisitions only (14 b~0, 93 b=1500, and 92 b=3000 volumes, as
counted from each zip). For each shell, region, and descriptor, a linear mixed-effects model with a random
intercept per participant,
    d ~ age_at_first_visit + time_since_first_visit + sex + site + motion + outlier fraction,
gives the within-person rate as the coefficient of time (Hoffman and Stawski 2009), as in the companion
Jensen-gap paper. Time is the exact interval since the first visit (days_from_V1 in the AABC records), because
the released ages are whole years and top-coded at 90. Continuous covariates are z-scored. Each model is fitted
to the measured descriptor and to the descriptor with its noise bias removed, d - s_d * (1 / SNR0^2), with the
sensitivity s_d from the noise-injection test (noise_injection_summary.csv, measured for FA, R_aniso, H_SH, and
the coherences). A second model adds the concurrent second-order tensor (FA, AD, RD, squares and products, as
in v1_analysis.py) as time-varying covariates, so its time coefficient is the change not explained by the
tensor measured at the same visit.

Rates are reported in descriptor units and in percent of the first-visit mean per year, and are compared with
the cross-sectional age slope per year of the same participants' first visits.

Inputs:  HCP/v1_cohort.csv, HCP/followup_cohort.csv, AABC2_subjects_*.csv, noise_injection_summary.csv,
         raw zips (RAWDWI_ROOT) for the acquisition counts, cached in HCP/followup_acquisition.csv
Outputs: HCP/longitudinal.csv (aggregate), printed summary
Usage:   MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<zips> python longitudinal.py
"""
import glob
import os
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ZIPROOT = Path(os.environ.get("RAWDWI_ROOT", "."))
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Genu", "Body", "Splenium"]
DESC = {"gamma_avg": "gamma_inv", "gamma_0": "gamma_inv_scale0", "gamma_1": "gamma_inv_scale1",
        "gamma_2": "gamma_inv_scale2", "R_aniso": "R_aniso", "H_SH": "H_SH_bp", "H_aniso": "H_aniso_bp",
        "CDCI": "CDCI_bp", "PR_aniso": "PR_aniso_bp", "FA": "FA", "MD": "MD", "AD": "AD", "RD": "RD"}
NOISE = {"gamma_inv", "gamma_inv_scale0", "gamma_inv_scale1", "gamma_inv_scale2", "R_aniso", "H_SH_bp", "FA"}


def zip_counts(sid, visit):
    with zipfile.ZipFile(ZIPROOT / f"{sid}_{visit}_MR_DiffusionRecommended.zip") as z:
        name = [n for n in z.namelist() if n.endswith("T1w/Diffusion/bvals")][0]
        b = np.loadtxt(z.open(name)).ravel()
    return int((b < 50).sum()), int((abs(b - 1500) <= 150).sum()), int((abs(b - 3000) <= 150).sum())


def acquisition(pairs):
    out = HCP / "followup_acquisition.csv"
    have = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["Subject_ID", "visit", "n_b0", "n_b1500", "n_b3000"])
    known = set(zip(have.Subject_ID, have.visit))
    new = [(s, v, *zip_counts(s, v)) for s, v in pairs if (s, v) not in known]
    if new:
        have = pd.concat([have, pd.DataFrame(new, columns=have.columns[:5])], ignore_index=True)
        have.to_csv(out, index=False)
    have["standard"] = (have.n_b0 == 14) & (have.n_b1500 == 93) & (have.n_b3000 == 92)
    return have


def region_table():
    V1 = pd.read_csv(HCP / "v1_cohort.csv")
    FU = pd.read_csv(HCP / "followup_cohort.csv")
    V = pd.concat([V1[V1.reg == "nonlin"], FU[FU.reg == "nonlin"]], ignore_index=True)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    V["key"] = V.Subject_ID + "|" + V.visit
    rows = []
    for shell in (1500, 3000):
        s = V[V.shell == shell].copy()
        s["Subject_ID"] = s.key                      # regions() groups by Subject_ID
        R = A.regions(s, A.CORE)
        R["shell"] = shell
        rows.append(R)
    R = pd.concat(rows, ignore_index=True)
    R[["Subject_ID", "visit"]] = R.Subject_ID.str.split("|", expand=True)
    R["noisepow"] = 1.0 / R.tsnr_b0 ** 2
    return R


def demographics():
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a.dropna(subset=["id_event"]).copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    a["visit"] = a.id_event.str.rsplit("_", n=1).str[1]
    return a.drop_duplicates(["Subject_ID", "visit"])[["Subject_ID", "visit", "days_from_V1", "site", "scanner"]]


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def fit(s, col, extra=()):
    d = s.copy()
    d["y"] = d[col]
    for c in ("age_bl", "motion_rel", "outlier_frac"):
        d[c + "_z"] = z(d[c])
    terms = ["age_bl_z", "t", "C(sexn)", "C(site)", "motion_rel_z", "outlier_frac_z"] + list(extra)
    model = smf.mixedlm("y ~ " + " + ".join(terms), d, groups=d.Subject_ID)
    for method in ("lbfgs", "powell"):
        try:
            m = model.fit(method=method, reml=True)
            lo, hi = m.conf_int().loc["t"].values
            return m.params["t"], lo, hi, m.pvalues["t"]
        except (np.linalg.LinAlgError, ValueError):
            continue
    return np.nan, np.nan, np.nan, np.nan        # not estimable (reported as missing, never silently dropped)


def main():
    R = region_table()
    dem = demographics()
    R = R.merge(dem, on=["Subject_ID", "visit"], how="left")
    acq_v1 = pd.read_csv(HCP / "v1_acquisition.csv")[["Subject_ID", "standard"]].assign(visit="V1")
    acq_fu = acquisition(sorted({(s, v) for s, v in zip(R.Subject_ID, R.visit) if v != "V1"}))[["Subject_ID", "visit", "standard"]]
    R = R.merge(pd.concat([acq_v1, acq_fu], ignore_index=True), on=["Subject_ID", "visit"], how="left")
    R = R[R.standard.fillna(False).astype(bool) & R.days_from_V1.notna()]
    sens = pd.read_csv(HCP / "noise_injection_summary.csv").drop_duplicates(["shell", "descriptor"])
    sens = {(r.shell, r.descriptor): r.sensitivity_median for r in sens.itertuples()}

    out = []
    for shell in (1500, 3000):
        for roi in ROIS:
            s = R[(R.shell == shell) & (R.ROI == roi)].copy()
            s = s[s.groupby("Subject_ID").visit.transform("nunique") >= 2]
            first = s.groupby("Subject_ID").days_from_V1.transform("min")
            s["t"] = (s.days_from_V1 - first) / 365.25
            s["age_bl"] = s.Subject_ID.map(s[s.days_from_V1 == first].set_index("Subject_ID").age)
            s = s.reset_index(drop=True)
            T = A.tensor_block(s, 2)
            for i in range(T.shape[1]):
                s[f"tb{i}"] = T[:, i]
            n_p, n_s = s.Subject_ID.nunique(), len(s)
            fu = s.groupby("Subject_ID").t.max().median()
            changed = (s.groupby("Subject_ID").scanner.nunique() > 1).mean()
            base = s[s.t == 0]
            for name, col in DESC.items():
                mu = base[col].mean()
                kinds = [("measured", col, ())]
                if col in NOISE:
                    s[col + "_nc"] = s[col] - sens[(shell, col)] * s.noisepow
                    kinds.append(("noise removed", col + "_nc", ()))
                if col not in ("FA", "MD", "AD", "RD"):
                    kinds.append(("tensor-adjusted", col, tuple(f"tb{i}" for i in range(T.shape[1]))))
                bx = s[s.t == 0].copy()
                for c in ("age_bl", "motion_rel", "outlier_frac"):
                    bx[c + "_z"] = z(bx[c])
                for kind, c, extra in kinds:
                    # cross-sectional slope per year at the first visit, same participants, same covariates and
                    # the same adjustment (the tensor terms too for the tensor-adjusted row), so the ratio is like for like
                    rhs = " + ".join(["age_bl", "C(sexn)", "C(site)", "motion_rel_z", "outlier_frac_z"] + list(extra))
                    cs = smf.ols(f"{c} ~ {rhs}", bx).fit().params["age_bl"]
                    b, lo, hi, p = fit(s, c, extra)
                    out.append(dict(shell=shell, ROI=roi, desc=name, kind=kind, n_participants=n_p, n_sessions=n_s,
                                    median_followup_y=fu, scanner_changed=changed, rate=b, ci_lo=lo, ci_hi=hi, p=p,
                                    rate_pct=100 * b / mu, cross_sectional_rate=cs, ratio_to_cross=b / cs))
    out = pd.DataFrame(out)
    out.to_csv(HCP / "longitudinal.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400)
    show = out[out.ROI.isin(["CR_all", "SCR"])]
    print(show[["shell", "ROI", "desc", "kind", "n_participants", "rate_pct", "p", "ratio_to_cross"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
