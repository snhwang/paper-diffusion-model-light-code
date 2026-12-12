"""Does the noise conclusion depend on the noise model? (5 Nov 2026, Scott asked for a floor-matched injection.)

The first injection test added Rician noise (one complex channel). The HCP-A b = 3000 CSF floor fits a 4-channel
noncentral chi much better (noise_injection.py header). noise_injection.py --models rician chi4 reran the 50 screen
scans under both, and noise_injection_summary.py --in noise_injection_v2.csv --out noise_injection_summary_v2.csv
summarized them. The floor ladder on the unprocessed runs then showed the processed data are averaged Rician
magnitudes, so --models avg4 avg5 wrote noise_injection_v3.csv and its summary _v3 (read here when present).
Here, per model, shell and region (CR, SCR, PCR):
  share     the share of the observed age slope the noise bias could produce (from the summary, CR and SCR)
  rT        the partial r of gamma_avg with age given the covariates and the second-order tensor, after removing
            each participant's noise bias from gamma, FA, AD and RD (sensitivity x noise power, as
            v1_review_checks.py). AD and RD (and MD, reported only) take their sensitivities from the tensor-only
            injection, noise_injection_summary_v4_tensor.csv (19 Nov 2026, PLAN_noise_tensor_adrd_v2). Before
            that run, AD and RD entered the tensor block uncorrected. Without the file, this script does that still.
  r, r_nc   the age r of each descriptor, raw and with its noise bias removed. For the within-anisotropy shape
            descriptors this gives the b3000 - b1500 shift of the age r with and without the noise bias.
Writes reference_outputs/noise_model_check.csv (aggregate, no participant IDs).
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): by default (MODELLIGHT_COHORT=v2, paper_setting.py)
gamma is standard needlets at B = 2.5 and every input is the v2 one. One injection run holds all four models and the
tensor diffusivities from the same fits (HCP/v2_noise_injection.csv, checked against the v2, v3 and v4_tensor runs by
check_noise_injection_c4.py), so its summary HCP/v2_noise_injection_summary.csv replaces the three earlier summaries.
Regions from HCP/v2_regions_b<shell>.csv. Output reference_outputs/v2_noise_model_check.csv.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python noise_model_check.py
"""
import os
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402
from v1_review_checks import r_cond  # noqa: E402

sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
OUT = BASE / "reference_outputs" / PS.name("noise_model_check.csv")
ROIS = ["CR_all", "SCR", "PCR"]
DESC = ["FA", "R_aniso", "H_SH_bp", "gamma_inv", "H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "Ege4_frac"]
if PS.TAG == "v1":
    SUMMARIES = ["noise_injection_summary_v2.csv", "noise_injection_summary_v3.csv"]
    TENSOR_SUMMARY = "noise_injection_summary_v4_tensor.csv"
else:
    SUMMARIES = [PS.name("noise_injection_summary.csv")]
    TENSOR_SUMMARY = None
TDESC = ["MD", "AD", "RD"]


def main():
    S = pd.concat([pd.read_csv(HCP / f) for f in SUMMARIES if (HCP / f).exists()], ignore_index=True)
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}, summaries {SUMMARIES}", flush=True)
    desc = list(DESC)
    if TENSOR_SUMMARY is None:
        desc += [d for d in TDESC if d in set(S.descriptor)]
    elif (HCP / TENSOR_SUMMARY).exists():
        T = pd.read_csv(HCP / TENSOR_SUMMARY)
        S = pd.concat([S, T[T.descriptor.isin(TDESC)]], ignore_index=True)
        desc += TDESC
    D = {sh: pd.read_csv(HCP / PS.name(f"v1_regions_b{sh}.csv")) for sh in (1500, 3000)}
    rows = []
    for model, Sm in S.groupby("model"):
        sens = {(r.shell, r.descriptor): r.sensitivity_median
                for r in Sm.drop_duplicates(["shell", "descriptor"]).itertuples()}
        share = {(r.shell, r.region, r.descriptor): r.share for r in Sm.itertuples()}
        for sh, Dsh in D.items():
            for roi in ROIS:
                s = Dsh[Dsh.ROI == roi].reset_index(drop=True)
                c = s.copy()
                for d in desc:
                    c[d] = s[d] - sens[(sh, d)] * s.noisepow
                    rows.append(dict(model=model, shell=sh, ROI=roi, desc=d, sensitivity=sens[(sh, d)],
                                     share=share.get((sh, roi, d)), r=A.pr(s, d, A.FULL)[0],
                                     r_nc=A.pr(c, d, A.FULL)[0]))
                rows.append(dict(model=model, shell=sh, ROI=roi, desc="gamma_inv | tensor",
                                 r=r_cond(s, "gamma_inv"), r_nc=r_cond(c, "gamma_inv")))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))
    w = out[out.desc.isin(["H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "Ege4_frac"])]
    w = w.pivot_table(index=["model", "ROI", "desc"], columns="shell", values=["r", "r_nc"])
    w["shift_raw"] = w[("r", 3000)] - w[("r", 1500)]
    w["shift_nc"] = w[("r_nc", 3000)] - w[("r_nc", 1500)]
    print("\nshell shift of the age r (b3000 - b1500), raw and with the noise bias removed:")
    print(w[["shift_raw", "shift_nc"]].round(3).to_string())


if __name__ == "__main__":
    main()
