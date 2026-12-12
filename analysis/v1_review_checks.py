"""Checks prompted by the reviews of the companion Jensen-gap paper, applied to the model-light cohort.

1. Acquisition. Count the b~0, b=1500 and b=3000 volumes in each participant's V1 zip. The standard
   HCP-A/AABC acquisition has 14 / 93 / 92. Writes HCP/v1_acquisition.csv (participant-level, keep it
   out of any public repository) and prints the counts.
2. Standard acquisitions only. Repeat the primary age correlations and the needlet coherence conditioned
   on the second-order tensor with the non-standard acquisitions removed.
4. Relation to the tensor. Pearson r across participants of gamma_avg and R_aniso with FA and MD.
3. Noise and the tensor-adjusted residual. The companion paper found that its tensor-adjusted age effect came
   from measurement noise, whose share falls as SNR rises with age. Here the conditioned partial r of the
   needlet coherence is recomputed (a) with the region noise power 1/SNR0^2 added as a covariate, and
   (b) after removing each participant's noise bias from gamma and FA, using the sensitivities measured
   by the noise-injection test (noise_injection_summary.csv). AD and RD were not measured by the
   injection test and are left uncorrected.
The direction-set check reports, per shell, how far mean(g g^T) departs from I/3 and the condition number
of the order-6 SH design matrix.
Writes HCP/v1_review_checks.csv and HCP/v1_cohort_counts.csv (aggregate, no participant IDs).
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): file names and the gamma construction come
from paper_setting.py. MODELLIGHT_COHORT=v2 (default) reads and writes the v2_ files (standard needlets,
B = 2.5). MODELLIGHT_COHORT=v1 is the earlier record, unchanged.
In v2 the noise sensitivities come from the rician rows of HCP/v2_noise_injection_summary.csv (the C4
injection), and v1_acquisition.csv (scan acquisitions, the same scans) is shared by both.
Usage: MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<dir of V1 zips> python v1_review_checks.py
"""
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ZIPROOT = Path(os.environ.get("RAWDWI_ROOT", "."))
ROIS = ["CR_all", "SCR", "PCR"]


def counts(sid):
    """Volume counts per shell, and per shell the departure of the direction set from uniformity: the
    largest entry of |mean(g g^T) - I/3| relative to 1/3 (zero when the direction average of any tensor's
    ADC is MD), and the condition number of the order-6 real SH design matrix."""
    sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
    from invariant_needlet import _real_sh_basis
    zp = ZIPROOT / f"{sid}_V1_MR_DiffusionRecommended.zip"
    with zipfile.ZipFile(zp) as z:
        name = [n for n in z.namelist() if n.endswith("T1w/Diffusion/bvals")][0]
        b = np.loadtxt(z.open(name)).ravel()
        g = np.loadtxt(z.open(name[:-5] + "bvecs"))
    g = g if g.shape[0] == 3 else g.T
    out = [int((b < 50).sum()), int((abs(b - 1500) <= 150).sum()), int((abs(b - 3000) <= 150).sum())]
    for shell in (1500, 3000):
        G = g[:, abs(b - shell) <= 150].T
        G = G / np.linalg.norm(G, axis=1, keepdims=True)
        out.append(float(np.abs(G.T @ G / len(G) - np.eye(3) / 3).max() * 3))
        out.append(float(np.linalg.cond(_real_sh_basis(G, 6))))
    return tuple(out)


def acquisition(ids):
    out = HCP / "v1_acquisition.csv"
    cols = ["Subject_ID", "n_b0", "n_b1500", "n_b3000", "aniso_dirs_b1500", "cond_sh6_b1500",
            "aniso_dirs_b3000", "cond_sh6_b3000"]
    if out.exists():
        acq = pd.read_csv(out)
        if set(acq.Subject_ID) >= set(ids) and set(cols) <= set(acq.columns):
            return acq
    acq = pd.DataFrame([(s, *counts(s)) for s in ids], columns=cols)
    acq["standard"] = (acq.n_b0 == 14) & (acq.n_b1500 == 93) & (acq.n_b3000 == 92)
    acq.to_csv(out, index=False)
    return acq


def cohort_counts(ids, acq):
    """Release and cohort counts quoted in Methods (aggregate): participants in the AABC release, participants
    with diffusion (the cohort manifest), first visits analyzed, their study era and site, and the shortened
    acquisitions. Writes HCP/v1_cohort_counts.csv."""
    import glob
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a.dropna(subset=["id_event"]).copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    v1 = a[a.id_event.str.endswith("_V1")].drop_duplicates("Subject_ID").set_index("Subject_ID").loc[ids]
    man = pd.read_csv(HCP / "manifest_n1379_b1500.tsv", sep="	")
    rows = [("release_participants", a.Subject_ID.nunique()), ("with_diffusion", man.subject_id.nunique()),
            ("analyzed", len(ids))]
    rows += [(f"study_{k}", int(v)) for k, v in v1.study.value_counts().items()]
    rows += [(f"site_{k}", int(v)) for k, v in v1.site.value_counts().items()]
    ns = acq[~acq.standard]
    rows += [("shortened", len(ns)), ("shortened_46dirs", int(((ns.n_b1500 == 46) & (ns.n_b3000 == 46)).sum())),
             ("shortened_min_dirs", int(ns[["n_b1500", "n_b3000"]].min().min())),
             ("shortened_max_dirs", int(ns[["n_b1500", "n_b3000"]].max().max()))]
    pd.DataFrame(rows, columns=["item", "value"]).to_csv(HCP / PS.name("v1_cohort_counts.csv"), index=False)
    print(pd.DataFrame(rows, columns=["item", "value"]).to_string(index=False))


def r_cond(s, col, extra=None):
    """Partial r of col with age given the covariates and the second-order tensor (as v1_analysis)."""
    T = A.tensor_block(s, 2)
    ex = {f"t{i}": T[:, i] for i in range(T.shape[1])}
    if extra:
        ex.update(extra)
    return A.pr(s, col, A.FULL, ex)[0]


def main():
    D = {sh: pd.read_csv(HCP / PS.name(f"v1_regions_b{sh}.csv")) for sh in (1500, 3000)}
    ids = sorted(D[1500].Subject_ID.unique())
    acq = acquisition(ids)
    print("acquisitions (b0 / b1500 / b3000):")
    print(acq.groupby(["n_b0", "n_b1500", "n_b3000"]).size().to_string())
    std = set(acq[acq.standard].Subject_ID)
    cohort_counts(ids, acq)
    for sh in (1500, 3000):
        for lab, a in (("standard", acq[acq.standard]), ("non-standard", acq[~acq.standard])):
            print(f"b{sh} {lab}: direction-set anisotropy max {a[f'aniso_dirs_b{sh}'].max():.4f}, "
                  f"SH order-6 condition number median {a[f'cond_sh6_b{sh}'].median():.2f} max {a[f'cond_sh6_b{sh}'].max():.2f}")

    ni = pd.read_csv(HCP / PS.name("noise_injection_summary.csv"))
    if "model" in ni:
        ni = ni[ni.model == "rician"]        # v1's file holds rician only. The v2 file holds all four models
    sens = {(r.shell, r.descriptor): r.sensitivity_median for r in ni.drop_duplicates(["shell", "descriptor"]).itertuples()}

    rows = []
    for sh, Dsh in D.items():
        for roi in ROIS:
            s = Dsh[Dsh.ROI == roi].reset_index(drop=True)
            ss = s[s.Subject_ID.isin(std)].reset_index(drop=True)
            row = dict(shell=sh, ROI=roi, n_all=len(s), n_standard=len(ss))
            for col in ("gamma_inv", "R_aniso", "H_SH_bp", "FA"):
                row[f"r_{col}_all"] = A.pr(s, col, A.FULL)[0]
                row[f"r_{col}_standard"] = A.pr(ss, col, A.FULL)[0]
            row["rT_gamma_all"] = r_cond(s, "gamma_inv")
            row["rT_gamma_standard"] = r_cond(ss, "gamma_inv")
            # noise: covariate, and first-order removal of the noise bias from gamma and FA
            row["rT_gamma_noisecov"] = r_cond(s, "gamma_inv", {"np_": s.noisepow.to_numpy(float)})
            c = s.copy()
            c["gamma_inv"] = s.gamma_inv - sens[(sh, "gamma_inv")] * s.noisepow
            c["FA"] = s.FA - sens[(sh, "FA")] * s.noisepow
            row["rT_gamma_noisecorr"] = r_cond(c, "gamma_inv")
            row["r_gamma_noisecorr"] = A.pr(c, "gamma_inv", A.FULL)[0]
            row["r_noisepow_age"] = np.corrcoef(s.noisepow, s.age)[0, 1]
            # basic relation to the tensor across participants (reviewer 1, comment 9)
            for a, b in (("gamma_inv", "FA"), ("gamma_inv", "MD"), ("R_aniso", "FA"), ("R_aniso", "MD")):
                row[f"r_{a}_{b}"] = np.corrcoef(s[a], s[b])[0, 1]
            rows.append(row)
    out = pd.DataFrame(rows)
    # every descriptor x region x shell: largest change from dropping the non-standard acquisitions
    d_raw, d_cond = 0.0, 0.0
    for sh, Dsh in D.items():
        for roi in A.CORE:
            s = Dsh[Dsh.ROI == roi].reset_index(drop=True)
            ss = s[s.Subject_ID.isin(std)].reset_index(drop=True)
            for _, col in A.DESC:
                d_raw = max(d_raw, abs(A.pr(s, col, A.FULL)[0] - A.pr(ss, col, A.FULL)[0]))
                if col != "FA":
                    d_cond = max(d_cond, abs(r_cond(s, col) - r_cond(ss, col)))
    for sh in (1500, 3000):
        a = acq[acq.standard]
        out.loc[out.shell == sh, "aniso_dirs_standard_max"] = a[f"aniso_dirs_b{sh}"].max()
        out.loc[out.shell == sh, "cond_sh6_standard_max"] = a[f"cond_sh6_b{sh}"].max()
        out.loc[out.shell == sh, "cond_sh6_nonstandard_max"] = acq[~acq.standard][f"cond_sh6_b{sh}"].max()
    out["max_dr_grid_standard"] = d_raw
    out["max_drT_grid_standard"] = d_cond
    out.to_csv(HCP / PS.name("v1_review_checks.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    print(f"dropping non-standard acquisitions: max |dr| over the grid {d_raw:.4f}, conditioned {d_cond:.4f}")


if __name__ == "__main__":
    main()
