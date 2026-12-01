"""Exploratory screen of non-cognitive biomarkers against the model-light descriptors (same-visit pairing).

Biomarkers, grouped (log-transformed where right-skewed):
  neurodegeneration  plasma NfL, GFAP, total tau (log)
  vascular-metabolic systolic and diastolic blood pressure (sitting), BMI, HbA1c, glucose (log), insulin (log),
                     triglycerides (log), HDL, LDL, hsCRP (log)
  inflammation       IL-6 (log)
  genetics           APOE e4 carrier, Alzheimer's polygenic risk score without APOE
  sleep              PSQI global score
  physical           grip strength (dominant hand), 4-m walk time, 2-min walk distance
Descriptors: gamma_avg, gamma_1, gamma_2, R_aniso, H_SH, CDCI_SH, FA, MD, in the seven regions, both shells.

Pairing: a biomarker is used only with a scan from the SAME visit (genetic scores are fixed per participant and
are carried to every visit). Each participant contributes one session per biomarker, the earliest visit with
both a processed standard-acquisition scan and that biomarker (V1 for most measures, mostly V2 for the plasma
markers). Scans come from v1_cohort.py (V1) and followup_cohort.py (V2-V4).

Model: partial correlation of the descriptor with the biomarker, adjusted for age, age squared, sex, site, head
motion, and eddy outlier fraction (r). Two variants: with the second-order tensor (as in v1_analysis.py) added,
for the SH and needlet descriptors (r_tensor), with the noise power 1/SNR0^2 added (r_snr), because body size
changes coil loading and SNR (BMI and 1/SNR0^2 correlate at partial r ~0.28), and with both added
(r_tensor_snr). BH-FDR runs over all biomarker x descriptor x region cells of a shell, separately per variant.
Exploratory: no cell was pre-registered.

Inputs:  HCP/v1_cohort.csv, HCP/followup_cohort.csv, HCP/v1_acquisition.csv, HCP/followup_acquisition.csv,
         AABC2_subjects_*.csv
Outputs: HCP/phenotype_biomarkers.csv (aggregate), printed summary
Usage:   MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<zips> python phenotype_biomarkers.py
"""
import glob
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402
import longitudinal as L  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
DESC = {"gamma_avg": "gamma_inv", "gamma_1": "gamma_inv_scale1", "gamma_2": "gamma_inv_scale2", "R_aniso": "R_aniso",
        "H_SH": "H_SH_bp", "CDCI": "CDCI_bp", "FA": "FA", "MD": "MD"}
GROUPS = {"log_NfL": "neurodegeneration", "log_GFAP": "neurodegeneration", "log_tTau": "neurodegeneration",
          "SBP": "vascular-metabolic", "DBP": "vascular-metabolic", "BMI": "vascular-metabolic",
          "HbA1c": "vascular-metabolic", "log_glucose": "vascular-metabolic", "log_insulin": "vascular-metabolic",
          "log_triglyceride": "vascular-metabolic", "HDL": "vascular-metabolic", "LDL": "vascular-metabolic",
          "log_hsCRP": "vascular-metabolic", "log_IL6": "inflammation", "APOE_e4": "genetics",
          "PRS_nonAPOE": "genetics", "PSQI": "sleep", "grip": "physical", "walk4m_s": "physical",
          "walk2min": "physical"}
GENETIC = ["APOE_e4", "PRS_nonAPOE"]


def biomarkers():
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a.dropna(subset=["id_event"]).copy()
    sid = a.id_event.str.rsplit("_", n=1).str[0]
    num = lambda c: pd.to_numeric(a[c], errors="coerce")
    poslog = lambda c: np.log(num(c).where(num(c) > 0))
    bp = a.bp_sitting.astype(str).str.extract(r"(\d+)\s*/\s*(\d+)").astype(float)
    g = num("APOE_Genotype")
    out = pd.DataFrame({
        "Subject_ID": sid, "visit": a.id_event.str.rsplit("_", n=1).str[1],
        "log_NfL": poslog("NfL_Conc_pg_ml"), "log_GFAP": poslog("GFAP_Conc_pg_ml"), "log_tTau": poslog("tTau_Conc_pg_ml"),
        "SBP": bp[0], "DBP": bp[1], "BMI": num("bmi"), "HbA1c": num("hba1c"), "log_glucose": poslog("glucose"),
        "log_insulin": poslog("insulin"), "log_triglyceride": poslog("triglyceride"), "HDL": num("hdl"),
        "LDL": num("friedewald_ldl"), "log_hsCRP": poslog("hscrp"), "log_IL6": poslog("IL6"),
        "APOE_e4": np.where(g.isna(), np.nan, g.isin([24, 34, 44]).astype(float)),
        "PRS_nonAPOE": num("AD_nonAPOE_PRS"), "PSQI": num("psqi_global"),
        "grip": num("tlbx_grip_dominant_score"), "walk4m_s": num("tlbx_walk_4_rawscore"),
        "walk2min": num("tlbx_walk_2_rawscore")})
    # implausible physiological values are set missing, not winsorized
    out.loc[(out.SBP < 70) | (out.SBP > 250), "SBP"] = np.nan
    out.loc[(out.DBP < 40) | (out.DBP > 150), "DBP"] = np.nan
    out.loc[(out.BMI < 12) | (out.BMI > 70), "BMI"] = np.nan
    out.loc[out.walk4m_s < 1.5, "walk4m_s"] = np.nan            # 4 m in under 1.5 s is a recording error
    out = out.drop_duplicates(["Subject_ID", "visit"])
    for c in GENETIC:                                            # fixed per participant, carried to every visit
        out[c] = out.groupby("Subject_ID")[c].transform("first")
    return out


def partial(s, col, bm, C):
    y = A.resid(s[col].to_numpy(float), C)
    x = A.resid(s[bm].to_numpy(float), C)
    r = np.corrcoef(y, x)[0, 1]
    dof = len(s) - C.shape[1] - 2
    t = r * np.sqrt(dof / max(1 - r * r, 1e-12))
    return r, 2 * stats.t.sf(abs(t), dof)


def main():
    R = L.region_table()
    acq_v1 = pd.read_csv(HCP / "v1_acquisition.csv")[["Subject_ID", "standard"]].assign(visit="V1")
    acq_fu = L.acquisition(sorted({(s, v) for s, v in zip(R.Subject_ID, R.visit) if v != "V1"}))[["Subject_ID", "visit", "standard"]]
    R = R.merge(pd.concat([acq_v1, acq_fu], ignore_index=True), on=["Subject_ID", "visit"], how="left")
    R = R[R.standard.fillna(False).astype(bool)]
    R = R.merge(L.demographics()[["Subject_ID", "visit", "site"]], on=["Subject_ID", "visit"], how="left")
    R = R.merge(biomarkers(), on=["Subject_ID", "visit"], how="left")
    R["vorder"] = R.visit.str[1:].astype(int)

    rows = []
    for shell in (1500, 3000):
        for bm in GROUPS:
            for roi in L.ROIS:
                s = R[(R.shell == shell) & (R.ROI == roi) & R[bm].notna()].sort_values("vorder")
                s = s.drop_duplicates("Subject_ID").reset_index(drop=True)      # earliest same-visit session
                if len(s) < 60:
                    continue
                C = np.column_stack([A.covmat(s), A.ctr(s.age), A.ctr(s.age) ** 2])
                Ct = np.column_stack([C, A.tensor_block(s, 2)])
                Cs = np.column_stack([C, A.ctr(s.noisepow)])
                for name, col in DESC.items():
                    r, p = partial(s, col, bm, C)
                    rs, ps = partial(s, col, bm, Cs)
                    row = dict(shell=shell, group=GROUPS[bm], biomarker=bm, ROI=roi, desc=name, n=len(s),
                               visits=",".join(sorted(s.visit.unique())), r=r, p=p, r_snr=rs, p_snr=ps)
                    if name not in ("FA", "MD"):
                        rt, pt = partial(s, col, bm, Ct)
                        rts, pts = partial(s, col, bm, np.column_stack([Ct, A.ctr(s.noisepow)]))
                        row.update(r_tensor=rt, p_tensor=pt, r_tensor_snr=rts, p_tensor_snr=pts)
                    rows.append(row)
    out = pd.DataFrame(rows)
    for shell in (1500, 3000):
        m = out.shell == shell
        out.loc[m, "q"] = multipletests(out.loc[m, "p"], method="fdr_bh")[1]
        out.loc[m, "q_snr"] = multipletests(out.loc[m, "p_snr"], method="fdr_bh")[1]
        mt = m & out.p_tensor.notna()
        out.loc[mt, "q_tensor"] = multipletests(out.loc[mt, "p_tensor"], method="fdr_bh")[1]
        out.loc[mt, "q_tensor_snr"] = multipletests(out.loc[mt, "p_tensor_snr"], method="fdr_bh")[1]
    out.to_csv(HCP / "phenotype_biomarkers.csv", index=False)

    pd.set_option("display.width", 240, "display.max_rows", 300)
    for shell in (1500, 3000):
        b = out[out.shell == shell]
        print(f"\nb={shell}: cells with q < 0.05: {int((b.q < 0.05).sum())} of {len(b)}; with SNR covariate "
              f"{int((b.q_snr < 0.05).sum())}; tensor-adjusted {int((b.q_tensor < 0.05).sum())} of {int(b.q_tensor.notna().sum())}, "
              f"tensor-adjusted with SNR covariate {int((b.q_tensor_snr < 0.05).sum())}")
        top = b.loc[b.groupby("biomarker").p.idxmin()].sort_values("p")
        print(top[["biomarker", "n", "visits", "ROI", "desc", "r", "q", "r_snr", "q_snr", "r_tensor", "q_tensor"]]
              .round(3).to_string(index=False))
        bt = b[b.q_tensor_snr < 0.05].sort_values("p_tensor_snr")
        print("tensor-adjusted with SNR covariate, q < 0.05:")
        print(bt[["biomarker", "n", "ROI", "desc", "r", "r_tensor", "r_tensor_snr", "q_tensor_snr"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
