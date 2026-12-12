"""Stage C cohort rebuild (PLAN_stage_c_needlets_v1.md, sha256 05ebd32b, approved by Scott 2026-12-06 21:22).

Same per-scan code as v1_cohort.py: it imports v1_cohort's extraction, covariates, tensor fit, band fractions, V1 ages
and atlas check, and repeats its per-scan steps (FA from b = 1500 for registration, FLIRT + FNIRT of the JHU labels to
the scan, order-6 SH fit of S/S0 per shell, band-power invariants, DIPY WLS tensor, SH-fit residual, b0 SNR, region
means of the 48 labels). v1's 50 screen scans again get both registrations. What is new:
  - the coherence gamma for several window constructions, per shell:
      the B chosen by the sweep (bsweep_synthetic_v1.csv, or bsweep_screen_summary_v1.csv if C2 ran), standard needlets
      B = 3, standard needlets (if not the chosen B)
      U, no filter (one window, every l >= 2 at weight 1)
      D, the hand-set windows of v1_cohort.py, for check (c) and the project records only
    For a standard-needlet form the summary gamma_<tag> is gamma_inv_excl_l2only (a scale that holds l = 2 alone is
    8/15 in every voxel and is left out). For U and D it is gamma_inv. gamma_<tag>_s<j> is scale j, numbered in the
    order standard_needlet_windows lists the scales (D keeps its scales 0 to 2).
  - reg_method: the registration that ran (fnirt, flirt or sitk). v1 could not record a silent FNIRT fallback.
  - scan_sec: wall time of the scan, for the run estimate.

Checks (exit 3): (a) test_standard_needlets.py passes before any scan. (b) After a full run, the scans with results
are the same 1,370 as in v1_cohort.csv. (c) After a full run, for FA, MD, R_aniso and D's gamma in the seven core
regions, both shells, the correlation across participants with v1_cohort.csv and the largest relative difference are
reported, and a correlation below 0.99 stops the run. With fewer scans (the pilot) only the differences are reported.

Output (long, resumable): HCP/v2_cohort.csv, one row per scan x registration x shell x label. Participant level, never
committed (AABC Data Use Terms). The aggregate check goes to reference_outputs/v2_cohort_check_v1.csv.
Usage: python v2_cohort.py run [n|all] [workers]      python v2_cohort.py check
Env as v1_cohort.py, plus V2_OUT_CSV and V1_COHORT_CSV. Printed output holds no participant IDs.
"""
import os
import re
import sys
import time
import shutil
import tempfile
import subprocess
import warnings
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
import v1_cohort as v1                                           # noqa: E402
import invariant_needlet as inv                                  # noqa: E402

HCP = v1.HCP
OUT = Path(os.environ.get("V2_OUT_CSV", str(HCP / "v2_cohort.csv")))
V1CSV = Path(os.environ.get("V1_COHORT_CSV", str(HCP / "v1_cohort.csv")))
REF = BASE / "reference_outputs"
CHECK_OUT = REF / "v2_cohort_check_v1.csv"
N_EXPECTED = 1370
R_MIN = 0.99
CORE = {"CR_all": [23, 24, 25, 26, 27, 28], "ACR": [23, 24], "SCR": [25, 26], "PCR": [27, 28],
        "Genu": [3], "Body": [4], "Splenium": [5]}
BASE_MAPS = ["R_aniso", "H_SH_bp", "H_aniso_bp", "CDCI_bp", "PR_aniso_bp", "E2_frac", "Ege4_frac",
             "FA", "MD", "AD", "RD", "sigres", "tsnr_b0"]


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    sys.exit(3)


def mask_ids(s):
    return re.sub(r"HCA\d{7}", "<HCA>", str(s))


def tag_of(cand):
    return cand.replace(".", "p")


def chosen_candidate():
    """The B chosen under the plan: C1's chosen row, else C2's. Stops if D beat the best (plan C1 rule 4) or if
    nothing is chosen yet."""
    s = pd.read_csv(REF / "bsweep_synthetic_v1.csv")
    s = s[s.shell == 1500]
    beat = s[(s.candidate == "D") & (s.quantity == "beats_best_by_more_than_tie")].value
    if len(beat) and float(beat.iloc[0]) > 0.5:
        stop("C1 found that D beats the best candidate by more than the tie margin. The plan sends that to Scott.")
    ch = s[(s.quantity == "chosen") & (s.value > 0.5)].candidate.tolist()
    if len(ch) == 1:
        return ch[0], "C1"
    c2 = REF / "bsweep_screen_summary_v1.csv"
    if c2.exists():
        t = pd.read_csv(c2)
        ch = t[(t.quantity == "chosen") & (t.value > 0.5)].candidate.unique().tolist()
        if len(ch) == 1:
            return ch[0], "C2"
    stop("no single B chosen yet (C1 left a tie and C2 has not run)")


def build_forms(cand):
    forms = {}
    if cand != "U":
        forms[tag_of(cand)] = dict(windows="standard", B=float(cand[1:]))
    forms.setdefault("B3", dict(windows="standard", B=3.0))
    forms["U"] = dict(windows="unfiltered")
    forms["D"] = dict(windows="discrete")
    return forms


def form_columns(forms):
    cols = []
    for tag, kw in forms.items():
        if kw["windows"] == "standard":
            ns = len(inv.standard_needlet_windows(v1.ORDER, kw["B"])[0])
        elif kw["windows"] == "unfiltered":
            ns = 1
        else:
            ns = 3
        cols += [f"gamma_{tag}"] + [f"gamma_{tag}_s{j}" for j in range(ns)]
    return cols


def form_maps(sh, roi, tag, kw):
    ni = inv.invariant_needlet_descriptors(sh, mask=roi, **kw)
    summ = ni["gamma_inv_excl_l2only"] if kw["windows"] == "standard" else ni["gamma_inv"]
    out = {f"gamma_{tag}": summ}
    j = 0
    while f"gamma_inv_scale{j}" in ni:
        out[f"gamma_{tag}_s{j}"] = ni[f"gamma_inv_scale{j}"]
        j += 1
    return out


def one(args):
    """One V1 scan. args = (sid, age, sexn, zip path, screen, forms)."""
    sid, age, sexn, zp, screen, forms = args
    t0 = time.time()
    import nibabel as nib
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True                    # as in v1_cohort.py
    tmp = tempfile.mkdtemp(prefix="v2_", dir=v1.SCRATCH)
    try:
        f = v1.extract(zp, tmp)
        if f is None:
            return [{"Subject_ID": sid, "error": "extract"}]
        mot, ofr = v1.covariates(f)
        img = nib.load(str(f["data.nii.gz"]))
        dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        b0 = bvals < 50
        s15 = b0 | (np.abs(bvals - 1500) <= v1.TOL)
        fa_reg = v1.tensor_maps(dwi[..., s15], bvals[s15], bvecs[:, s15], mask, method="OLS")["fa"]
        fap = Path(tmp) / "fa.nii.gz"; mp = Path(tmp) / "m.nii.gz"
        nib.save(nib.Nifti1Image(fa_reg.astype(np.float32), img.affine, img.header), str(fap))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))
        labs, regq, regm = {}, {}, {}
        for name, nonlin in [("nonlin", True)] + ([("lin", False)] if screen else []):
            reg = core.register_atlas_to_subject(fap, v1.ATLAS_FA, v1.ATLAS_LAB, Path(tmp) / f"atlas_{name}",
                                                 use_nonlinear=nonlin, brain_mask_path=mp)
            labs[name] = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
            regq[name] = float(reg.get("quality", np.nan))
            regm[name] = str(reg.get("method", ""))
        union = np.zeros(mask.shape, bool)
        for lab in labs.values():
            union |= np.isin(lab, v1.LABELS)
        union &= mask
        if union.sum() < 1000:
            return [{"Subject_ID": sid, "error": f"label union too small ({int(union.sum())})"}]
        xs, ys, zs = np.where(union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        dwi_c = np.ascontiguousarray(dwi[sl]); del dwi
        roi_c = union[sl]; labs_c = {k: v[sl] for k, v in labs.items()}

        s0 = dwi_c[..., b0].mean(-1); sd0 = dwi_c[..., b0].std(-1, ddof=1)
        tsnr = np.where((s0 > 0) & (sd0 > 0), s0 / np.where(sd0 > 0, sd0, 1), np.nan)
        maps = {}
        for shell in v1.SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= v1.TOL)
            d, bv, bvec = dwi_c[..., sel], bvals[sel], bvecs[:, sel]
            sh, _ = core.compute_spherical_harmonics_decomposition(d, bv, bvec, roi_c, v1.ORDER)
            bp = inv.sh_bandpower_invariants(sh, mask=roi_c)
            e2f, eg4 = v1.band_fracs(sh)
            ten = v1.tensor_maps(d, bv, bvec, roi_c)
            dw = ~(bv < 50)
            Bm = inv._real_sh_basis(bvec[:, dw].T, v1.ORDER).astype(np.float64)
            y = d[roi_c][:, dw].astype(np.float64) / np.maximum(s0[roi_c], 1e-6)[:, None]
            res = y - (y @ np.linalg.pinv(Bm).T) @ Bm.T
            sres = np.full(roi_c.shape, np.nan); sres[roi_c] = np.sqrt((res ** 2).sum(1) / (dw.sum() - Bm.shape[1]))
            m = {"R_aniso": bp["R_aniso"], "H_SH_bp": bp["H_SH_bp"], "H_aniso_bp": bp["H_aniso_bp"],
                 "CDCI_bp": bp["CDCI_bp"], "PR_aniso_bp": bp["PR_aniso_bp"], "E2_frac": e2f, "Ege4_frac": eg4,
                 "FA": ten["fa"], "MD": ten["md"], "AD": ten["ad"], "RD": ten["rd"], "sigres": sres, "tsnr_b0": tsnr}
            for tag, kw in forms.items():
                m.update(form_maps(sh, roi_c, tag, kw))
            maps[shell] = m
        sec = time.time() - t0
        rows = []
        for regname, lab_c in labs_c.items():
            for L in v1.LABELS:
                selL = (lab_c == L) & roi_c
                n = int(selL.sum())
                if n < 10:
                    continue
                for shell in v1.SHELLS:
                    row = dict(Subject_ID=sid, visit="V1", age=age, sexn=sexn, reg=regname, reg_q=regq[regname],
                               reg_method=regm[regname], shell=shell, label=L, nvox=n, motion_rel=mot,
                               outlier_frac=ofr, scan_sec=sec)
                    for k, arr in maps[shell].items():
                        row[k] = float(np.nanmean(arr[selL]))
                    rows.append(row)
        return rows
    except Exception as e:
        return [{"Subject_ID": sid, "error": f"{type(e).__name__}: {e}"}]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def region_means(df, val_cols):
    """Voxel-weighted region means of the label rows, per scan x registration x shell."""
    out = []
    for rname, labs in CORE.items():
        d = df[df.label.isin(labs)].copy()
        w = d.nvox.astype(float)
        agg = d[["Subject_ID", "reg", "shell"]].copy()
        for c in val_cols:
            agg[c] = d[c] * w
        agg["w"] = w
        g = agg.groupby(["Subject_ID", "reg", "shell"]).sum()
        for c in val_cols:
            g[c] = g[c] / g["w"]
        g = g.drop(columns="w").reset_index()
        g["region"] = rname
        out.append(g)
    return pd.concat(out, ignore_index=True)


def compare_v1(v2, v1t):
    """Core-region means of FA, MD, R_aniso and D's gamma (summary and scales) against v1_cohort.csv, per
    registration and shell, over the scans in both. Returns the aggregate table and the lowest r of FA, MD, R_aniso
    and D's summary gamma (r only where at least 10 scans)."""
    s1, s2 = set(v1t.Subject_ID.astype(str)), set(v2.Subject_ID.astype(str))
    pairs = [("FA", "FA"), ("MD", "MD"), ("R_aniso", "R_aniso"), ("gamma_D", "gamma_inv"),
             ("gamma_D_s0", "gamma_inv_scale0"), ("gamma_D_s1", "gamma_inv_scale1"), ("gamma_D_s2", "gamma_inv_scale2")]
    a = region_means(v2[v2.Subject_ID.astype(str).isin(s1)], [p[0] for p in pairs])
    b = region_means(v1t[v1t.Subject_ID.astype(str).isin(s2)], [p[1] for p in pairs])
    m = a.merge(b, on=["Subject_ID", "reg", "shell", "region"], suffixes=("", "_v1"))
    rows, worst = [], 1.0
    for (reg, shell, region), g in m.groupby(["reg", "shell", "region"]):
        for c2, c1 in pairs:
            x, y = g[c2].to_numpy(float), g[c1 + ("_v1" if c1 == c2 else "")].to_numpy(float)
            rel = np.abs(x - y) / np.maximum(np.abs(y), 1e-12)
            r = float(np.corrcoef(x, y)[0, 1]) if len(g) >= 10 else np.nan
            rows.append(dict(reg=reg, shell=shell, region=region, metric=c1, n=len(g), r=r,
                             max_rel_diff=float(np.nanmax(rel)), median_rel_diff=float(np.nanmedian(rel))))
            if np.isfinite(r) and c1 in ("FA", "MD", "R_aniso", "gamma_inv"):
                worst = min(worst, r)
    return pd.DataFrame(rows), worst


def print_compare(t):
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(t.groupby(["reg", "metric"]).agg(n=("n", "max"), r_min=("r", "min"),
                                               max_rel_diff=("max_rel_diff", "max")).to_string(), flush=True)


def cohort():
    """The V1 cohort as v1_cohort.py builds it (manifest, V1 ages, V1 zip present), sorted by age, and the screen
    scans, which are v1's 50 (the scans with a FLIRT-only pass in v1_cohort.csv)."""
    man = pd.read_csv(v1.MANIFEST, sep="\t").rename(columns={"subject_id": "Subject_ID", "sex": "Sex"})
    c = man.drop_duplicates("Subject_ID").copy()
    c["sexn"] = (c.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    c["age"] = c.Subject_ID.map(v1.v1_ages())
    c["zip"] = [v1.ZIPROOT / f"{s}_V1_MR_DiffusionRecommended.zip" for s in c.Subject_ID]
    ok = c.zip.map(lambda p: p.exists() and p.stat().st_size > 100e6) & c.age.notna()
    print(f"cohort {len(c)}: V1 zip + V1 age available for {int(ok.sum())}, excluded {int((~ok).sum())}", flush=True)
    c = c[ok].sort_values("age").reset_index(drop=True)
    # The screen scans are v1's 50, read from v1_cohort.csv. v1 drew them from the age order of the older ROI table.
    # Ages are whole years, so the manifest's row order picks another 50 among tied ages (pilot job 1589, 2026-12-06).
    scr = set(pd.read_csv(V1CSV, usecols=["Subject_ID", "reg"]).query("reg == 'lin'").Subject_ID.astype(str))
    if len(scr) != v1.N_SCREEN or not scr <= set(c.Subject_ID.astype(str)):
        stop(f"v1's screen scans: {len(scr)} found, expected {v1.N_SCREEN} within the cohort")
    return c, scr


def check(full):
    """Checks (b) and (c) against v1_cohort.csv. Aggregates only are printed and written."""
    v2 = pd.read_csv(OUT, low_memory=False)
    v1t = pd.read_csv(V1CSV, low_memory=False)
    s2, s1 = set(v2.Subject_ID.astype(str)), set(v1t.Subject_ID.astype(str))
    print(f"scans with results: v2 {len(s2)}, v1 {len(s1)}, in both {len(s2 & s1)}, v2 only {len(s2 - s1)}, "
          f"v1 only {len(s1 - s2)}", flush=True)
    l2 = set(v2[v2.reg == "lin"].Subject_ID.astype(str)); l1 = set(v1t[v1t.reg == "lin"].Subject_ID.astype(str))
    print(f"screen scans (both registrations): v2 {len(l2)}, v1 {len(l1)}, in both {len(l2 & l1)}", flush=True)
    meth = v2.drop_duplicates(["Subject_ID", "reg"]).groupby(["reg", "reg_method"]).size()
    print("registration method by pass (scans):", dict(meth), flush=True)
    sec = v2.drop_duplicates("Subject_ID").scan_sec
    print(f"scan seconds: median {sec.median():.0f}, max {sec.max():.0f}", flush=True)
    t, worst = compare_v1(v2, v1t)
    print_compare(t)
    if not full:
        print("pilot: differences reported, no stop rule applied", flush=True)
        return
    REF.mkdir(exist_ok=True)
    t.to_csv(CHECK_OUT, index=False)
    print(f"wrote {CHECK_OUT.name}", flush=True)
    if s2 != s1 or len(s2) != N_EXPECTED:
        stop(f"check (b): the scans with results differ from v1_cohort.csv (v2 {len(s2)}, v1 {len(s1)})")
    print("check (b) passed: the same 1,370 scans", flush=True)
    if worst < R_MIN:
        stop(f"check (c): a core-region correlation with v1 is {worst:.4f}, below {R_MIN}")
    print(f"check (c) passed: lowest core-region correlation with v1 {worst:.6f}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "check":
        full = len(set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID)) >= N_EXPECTED
        check(full)
        return
    r = subprocess.run([sys.executable, str(BASE / "test_standard_needlets.py")], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        stop("check (a): test_standard_needlets.py failed")
    print("check (a): test_standard_needlets.py passed", flush=True)
    v1.check_atlas()
    cand, src = chosen_candidate()
    forms = build_forms(cand)
    print(f"chosen {cand} (from {src}); forms {forms}", flush=True)
    cols = ["Subject_ID", "visit", "age", "sexn", "reg", "reg_q", "reg_method", "shell", "label", "nvox",
            "motion_rel", "outlier_frac", "scan_sec"] + BASE_MAPS + form_columns(forms)
    if OUT.exists():
        have = list(pd.read_csv(OUT, nrows=0).columns)
        if have != cols:
            stop("the partial output has other columns than this run would write (forms changed?)")
    n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    c, scr = cohort()
    done = set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID.astype(str)) if OUT.exists() else set()
    jobs = [(r.Subject_ID, r.age, r.sexn, str(r.zip), r.Subject_ID in scr, forms) for r in c.itertuples()
            if r.Subject_ID not in done]
    jobs.sort(key=lambda j: not j[4])
    if n:
        jobs = jobs[:n]
    print(f"screen scans {len(scr)}, done {len(done)}, to do {len(jobs)}, workers {workers}", flush=True)
    errf = OUT.with_name(OUT.stem + "_errors.csv")
    nerr = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                nerr += 1
                pd.DataFrame([{"Subject_ID": rows[0].get("Subject_ID") if rows else "", "error": err}]).to_csv(
                    errf, mode="a", header=not errf.exists(), index=False)
            else:
                pd.DataFrame(rows).reindex(columns=cols).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            if i % 10 == 0 or err or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {mask_ids(err)}", flush=True)
    print(f"run done, {nerr} errors", flush=True)


if __name__ == "__main__":
    main()
