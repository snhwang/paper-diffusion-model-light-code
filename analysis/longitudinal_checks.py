"""Checks on the within-person rates of longitudinal.py: is the change aging or drift?

Within-person rates exceed the cross-sectional slopes for every descriptor, including MD. Three readings
separate aging from scanner or protocol drift over the 5.5-year follow-up:
  1. SNR drift: within-person change of tSNR(b0) and of the noise power 1/SNR0^2 per year, and the
     tensor-adjusted rate with the time-varying noise power added as a covariate.
  2. Site dependence: the within-person rate per site (time x site interaction). Aging should not depend on
     the site, drift can.
  3. Age dependence: the within-person rate at ages 45 and 75 (time x age-at-first-visit interaction),
     beside the cross-sectional derivative at the same ages (quadratic fit to the first visits). Drift adds
     the same offset at every age.
  4. Study era: HCP-A sessions ran 2017-2021 and AABC sessions 2022-2025 (AABC2 `study`). The step model
     adds a time-varying AABC-era indicator, so the time coefficient comes from changes within an era and a
     protocol or scanner-software step between eras goes into the indicator. The HCP-A-only model uses
     participants with two HCP-A sessions (V1 and V2, about 2 years apart, one protocol). Each is compared
     with the cross-sectional slope of the same participants' first visits, with the same adjustment.
Regions CR_all and SCR, both shells.

Inputs:  as longitudinal.py
Outputs: HCP/longitudinal_checks.csv (aggregate), printed summary
Usage:   MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<zips> python longitudinal_checks.py
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402
import longitudinal as L  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
DESC = {"gamma_avg": "gamma_inv", "R_aniso": "R_aniso", "H_SH": "H_SH_bp", "FA": "FA", "MD": "MD", "RD": "RD"}
COV = ["C(sexn)", "C(site)", "motion_rel_z", "outlier_frac_z"]


def table():
    R = L.region_table()
    R = R.merge(L.demographics(), on=["Subject_ID", "visit"], how="left")
    acq_v1 = pd.read_csv(HCP / "v1_acquisition.csv")[["Subject_ID", "standard"]].assign(visit="V1")
    acq_fu = L.acquisition(sorted({(s, v) for s, v in zip(R.Subject_ID, R.visit) if v != "V1"}))[["Subject_ID", "visit", "standard"]]
    R = R.merge(pd.concat([acq_v1, acq_fu], ignore_index=True), on=["Subject_ID", "visit"], how="left")
    R = R[R.standard.fillna(False).astype(bool) & R.days_from_V1.notna()]
    a = pd.read_csv(sorted(HCP.glob("AABC2_subjects_*.csv"))[-1], low_memory=False, usecols=["id_event", "study"]).dropna()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    a["visit"] = a.id_event.str.rsplit("_", n=1).str[1]
    R = R.merge(a.drop_duplicates(["Subject_ID", "visit"])[["Subject_ID", "visit", "study"]], on=["Subject_ID", "visit"], how="left")
    R["aabc"] = (R.study == "AABC").astype(float)
    return R


def prep(R, shell, roi):
    s = R[(R.shell == shell) & (R.ROI == roi)].copy()
    s = s[s.groupby("Subject_ID").visit.transform("nunique") >= 2]
    first = s.groupby("Subject_ID").days_from_V1.transform("min")
    s["t"] = (s.days_from_V1 - first) / 365.25
    s["age_bl"] = s.Subject_ID.map(s[s.days_from_V1 == first].set_index("Subject_ID").age)
    return add_terms(s)


def add_terms(s):
    s = s.reset_index(drop=True)
    T = A.tensor_block(s, 2)
    for i in range(T.shape[1]):
        s[f"tb{i}"] = T[:, i]
    for c in ("motion_rel", "outlier_frac", "noisepow"):
        s[c + "_z"] = L.z(s[c])
    s["age_c"] = (s.age_bl - 60) / 10                     # decades from 60
    return s


def mixed(s, formula):
    for method in ("lbfgs", "powell"):
        try:
            return smf.mixedlm(formula, s, groups=s.Subject_ID).fit(method=method, reml=True)
        except (np.linalg.LinAlgError, ValueError):
            continue
    return None


def main():
    R = table()
    rows = []
    for shell in (1500, 3000):
        for roi in ("CR_all", "SCR"):
            s = prep(R, shell, roi)
            tb = [f"tb{i}" for i in range(9)]
            # 1. SNR drift
            for col in ("tsnr_b0", "noisepow"):
                m = mixed(s, f"{col} ~ age_c + t + " + " + ".join(COV))
                rows.append(dict(shell=shell, ROI=roi, check="snr drift", desc=col, term="t",
                                 value=m.params["t"], p=m.pvalues["t"], pct_per_y=100 * m.params["t"] / s.loc[s.t == 0, col].mean()))
            base = s[s.t == 0].copy()
            for name, col in DESC.items():
                mu = base[col].mean()
                # 1b. tensor-adjusted, with the time-varying noise power
                if name not in ("FA", "MD", "RD"):
                    for label, extra in (("tensor-adjusted", tb), ("tensor-adjusted + noise", tb + ["noisepow_z"])):
                        m = mixed(s, f"{col} ~ age_c + t + " + " + ".join(COV + extra))
                        rows.append(dict(shell=shell, ROI=roi, check=label, desc=name, term="t", value=m.params["t"],
                                         p=m.pvalues["t"], pct_per_y=100 * m.params["t"] / mu))
                # 1c. tensor-adjusted, with the tensor split into person mean and deviation from it (Mundlak), so the
                # within-person tensor adjustment gets its own coefficients
                if name not in ("FA", "MD", "RD"):
                    w = s.copy()
                    for c in tb:
                        w[c + "_pm"] = w.groupby("Subject_ID")[c].transform("mean")
                        w[c + "_dev"] = w[c] - w[c + "_pm"]
                    split = [c + "_pm" for c in tb] + [c + "_dev" for c in tb]
                    m = mixed(w, f"{col} ~ age_c + t + " + " + ".join(COV + split))
                    rows.append(dict(shell=shell, ROI=roi, check="tensor-adjusted, within/between split", desc=name,
                                     term="t", value=m.params["t"], p=m.pvalues["t"], pct_per_y=100 * m.params["t"] / mu))
                # 2. rate per site
                m = mixed(s, f"{col} ~ age_c + t:C(site) + " + " + ".join(COV))
                for k in [k for k in m.params.index if k.startswith("t:")]:
                    rows.append(dict(shell=shell, ROI=roi, check="rate by site", desc=name, term=k, value=m.params[k],
                                     p=m.pvalues[k], pct_per_y=100 * m.params[k] / mu,
                                     n=int(s[s.site == k.split("[")[1].rstrip("]")].Subject_ID.nunique())))
                # 3. rate by age, against the cross-sectional derivative at the same age
                m = mixed(s, f"{col} ~ age_c + t + t:age_c + " + " + ".join(COV))
                c = smf.ols(f"{col} ~ age_c + I(age_c ** 2) + " + " + ".join(COV), base).fit().params
                for age in (45, 75):
                    a = (age - 60) / 10
                    w = m.params["t"] + m.params["t:age_c"] * a
                    x = (c["age_c"] + 2 * c["I(age_c ** 2)"] * a) / 10   # per year
                    rows.append(dict(shell=shell, ROI=roi, check="rate at age", desc=name, term=f"age {age}",
                                     value=w, cross_sectional=x, pct_per_y=100 * w / mu,
                                     cross_pct_per_y=100 * x / mu))
                # 4. study era: step model, and HCP-A V1 to V2 only
                h = s[s.study == "HCA"]
                h = add_terms(h[h.groupby("Subject_ID").visit.transform("nunique") >= 2])
                for label, d, step in (("era step model", s, ["aabc"]), ("HCP-A only", h, [])):
                    kinds = [("measured", [])] + ([] if name in ("FA", "MD", "RD") else [("tensor-adjusted", tb)])
                    b0 = d[d.t == 0]
                    for kind, extra in kinds:
                        m = mixed(d, f"{col} ~ age_c + t + " + " + ".join(COV + step + extra))
                        rhs = " + ".join(["age_c"] + COV + extra)
                        x = smf.ols(f"{col} ~ {rhs}", b0).fit().params["age_c"] / 10
                        row = dict(shell=shell, ROI=roi, check=label, desc=name, term=kind, value=m.params["t"],
                                   p=m.pvalues["t"], pct_per_y=100 * m.params["t"] / mu, cross_sectional=x,
                                   cross_pct_per_y=100 * x / mu, ratio_to_cross=m.params["t"] / x,
                                   n=d.Subject_ID.nunique())
                        if step:
                            row.update(step_pct=100 * m.params["aabc"] / mu, p_step=m.pvalues["aabc"])
                        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(HCP / "longitudinal_checks.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400)
    for chk in ("snr drift", "tensor-adjusted", "tensor-adjusted + noise", "tensor-adjusted, within/between split", "rate at age"):
        print(f"\n== {chk}")
        cols = ["shell", "ROI", "desc", "term", "pct_per_y"] + (["cross_pct_per_y"] if chk == "rate at age" else ["p"])
        print(out[out.check == chk][cols].round(4).to_string(index=False))
    print("\n== rate by site (% per year)")
    site = out[out.check == "rate by site"].pivot_table(index=["shell", "ROI", "desc"], columns="term", values="pct_per_y", sort=False)
    print(site.round(3).to_string())
    print(out[out.check == "rate by site"].groupby("term").n.max().to_dict())
    for chk in ("era step model", "HCP-A only"):
        print(f"\n== {chk}")
        cols = ["shell", "ROI", "desc", "term", "n", "pct_per_y", "cross_pct_per_y", "ratio_to_cross", "p"]
        cols += ["step_pct", "p_step"] if chk == "era step model" else []
        print(out[out.check == chk][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
