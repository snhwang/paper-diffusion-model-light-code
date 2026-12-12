"""Voxel pass for the comparator blocks (PLAN_invariant_compare_v1.md in the paper repo, sha256 89e6662a, approved by
Scott 2026-12-10, Section 4).

Purpose. The plan asks whether the needlet kurtosis NK adds age information to Zucchelli et al.'s 25 rotation
invariants (Z) and Schwab et al.'s T_6 eigenvalue features (S), and the reverse. NK is a voxel quantity, so the
comparators must be voxel quantities too, averaged over each label as NK's gamma is. Job 1725 saved no label or
coefficient maps, so the scans are processed again.

Same per-scan code as v2_cohort.py, by import of v1_cohort's helpers, as v2 did with v1: extraction, covariates, FA
from b = 1500 (OLS) for registration, FLIRT + FNIRT of the JHU labels to the scan, the order-6 SH fit of S/S0 per shell,
the DIPY WLS tensor, b0 SNR, label means with nvox. What differs from v2_cohort.py:
  - only the nonlinear registration and only the B = 2.5 form (gamma_B2p5_s1 and gamma_B2p5_s2, the voxel gamma of
    scales 1 and 2 by the call v2_cohort.py makes)
  - per voxel, the 25 Z invariants (the set in reference_outputs/zucchelli_set_v1.csv, written by
    test_invariant_blocks.py) and the 6 S features, from invariant_blocks.py, on the same SH coefficients
  - no band-power maps, no SH-fit residual (not needed by the comparison)

Checks. Before any scan: the stored Z set exists and the selection reproduces it, the quadrature is exact for both
bases, and the atlas has 48 labels (exit 3 otherwise). (d) Reproduction: for every scan, label and shell, FA, MD,
gamma_B2p5_s1 and gamma_B2p5_s2 against v2_cohort.csv (reg nonlin), with the largest relative difference reported. Job
1725 reproduced C2's 50 screen scans exactly on this host, so above 1e-9 in any row the check stops (exit 3), and a
label row present in one file and not the other also stops. (e) After a full run, the scans with results are the same
1,370 as in v2_cohort.csv.

Output (long, resumable): HCP/inv_cohort_v1.csv, one row per scan x shell x label. Participant level, never
committed (AABC Data Use Terms). The aggregate check of a full run goes to reference_outputs/inv_cohort_check_v1.csv.
Printed output holds no participant IDs.
Usage: python invariant_cohort_v1.py run [n|all] [workers]      python invariant_cohort_v1.py check
With n, the pilot takes n scans spread evenly over the age order. Env as v1_cohort.py, plus INV_OUT_CSV and
V2_COHORT_CSV.
"""
import os
import re
import sys
import time
import shutil
import tempfile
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
import invariant_blocks as ib                                    # noqa: E402

HCP = v1.HCP
OUT = Path(os.environ.get("INV_OUT_CSV", str(HCP / "inv_cohort_v1.csv")))
V2CSV = Path(os.environ.get("V2_COHORT_CSV", str(HCP / "v2_cohort.csv")))
REF = BASE / "reference_outputs"
SET_CSV = REF / "zucchelli_set_v1.csv"
CHECK_OUT = REF / "inv_cohort_check_v1.csv"
N_EXPECTED = 1370
REL_MAX = 1e-9
FORM = dict(windows="standard", B=2.5)
TAG = "B2p5"
GCOLS = [f"gamma_{TAG}_s1", f"gamma_{TAG}_s2"]
CHECK_COLS = ["FA", "MD"] + GCOLS
TENSOR = ["FA", "MD", "AD", "RD", "tsnr_b0"]
S_COLS = ["S_" + f for f in ib.S_FEATS]
KEYS = ["Subject_ID", "shell", "label"]


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    sys.exit(3)


def mask_ids(s):
    return re.sub(r"HCA\d{7}", "<HCA>", str(s))


def z_set():
    """The stored Z set, after checking that the selection reproduces it."""
    if not SET_CSV.exists():
        stop(f"{SET_CSV.name} is missing. Run test_invariant_blocks.py first (plan Section 3).")
    stored = ib.read_set(SET_CSV)
    kept, _, _ = ib.select_zucchelli()
    if kept != stored or len(stored) != ib.N_TARGET:
        stop(f"the selection does not reproduce {SET_CSV.name} ({len(kept)} kept, {len(stored)} stored)")
    return stored


def columns(zset):
    return (["Subject_ID", "visit", "age", "sexn", "reg", "reg_q", "reg_method", "shell", "label", "nvox",
             "motion_rel", "outlier_frac", "scan_sec"] + TENSOR + GCOLS + [ib.inv_name(t) for t in zset] + S_COLS)


def one(args):
    """One V1 scan. args = (sid, age, sexn, zip path, zset)."""
    sid, age, sexn, zp, zset = args
    t0 = time.time()
    import nibabel as nib
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True                    # as in v1_cohort.py and v2_cohort.py
    q = ib.Quad()
    znames = [ib.inv_name(t) for t in zset]
    tmp = tempfile.mkdtemp(prefix="inv_", dir=v1.SCRATCH)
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
        reg = core.register_atlas_to_subject(fap, v1.ATLAS_FA, v1.ATLAS_LAB, Path(tmp) / "atlas_nonlin",
                                             use_nonlinear=True, brain_mask_path=mp)
        lab = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
        regq = float(reg.get("quality", np.nan)); regm = str(reg.get("method", ""))
        union = np.isin(lab, v1.LABELS) & mask
        if union.sum() < 1000:
            return [{"Subject_ID": sid, "error": f"label union too small ({int(union.sum())})"}]
        xs, ys, zs = np.where(union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        dwi_c = np.ascontiguousarray(dwi[sl]); del dwi
        roi_c = union[sl]; lab_c = lab[sl]
        lab_roi = lab_c[roi_c]                         # labels of the ROI voxels, in np.where(roi_c) order

        s0 = dwi_c[..., b0].mean(-1); sd0 = dwi_c[..., b0].std(-1, ddof=1)
        tsnr = np.where((s0 > 0) & (sd0 > 0), s0 / np.where(sd0 > 0, sd0, 1), np.nan)
        maps, vox = {}, {}
        for shell in v1.SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= v1.TOL)
            d, bv, bvec = dwi_c[..., sel], bvals[sel], bvecs[:, sel]
            sh, _ = core.compute_spherical_harmonics_decomposition(d, bv, bvec, roi_c, v1.ORDER)
            ten = v1.tensor_maps(d, bv, bvec, roi_c)
            ni = inv.invariant_needlet_descriptors(sh, mask=roi_c, **FORM)      # the call v2_cohort.py makes
            maps[shell] = {"FA": ten["fa"], "MD": ten["md"], "AD": ten["ad"], "RD": ten["rd"], "tsnr_b0": tsnr,
                           GCOLS[0]: ni["gamma_inv_scale1"], GCOLS[1]: ni["gamma_inv_scale2"]}
            C = np.asarray(sh, np.float64)[roi_c]                                # (n_roi, 28)
            vox[shell] = np.column_stack([ib.invariant_values(C, zset, q), ib.schwab_features(C, q)])
        sec = time.time() - t0
        rows = []
        for L in v1.LABELS:
            selL = (lab_c == L) & roi_c
            n = int(selL.sum())
            if n < 10:
                continue
            inL = lab_roi == L
            for shell in v1.SHELLS:
                row = dict(Subject_ID=sid, visit="V1", age=age, sexn=sexn, reg="nonlin", reg_q=regq,
                           reg_method=regm, shell=shell, label=L, nvox=n, motion_rel=mot, outlier_frac=ofr,
                           scan_sec=sec)
                for k, arr in maps[shell].items():
                    row[k] = float(np.nanmean(arr[selL]))
                vals = np.nanmean(vox[shell][inL], 0)
                row.update(dict(zip(znames + S_COLS, map(float, vals))))
                rows.append(row)
        return rows
    except Exception as e:
        return [{"Subject_ID": sid, "error": f"{type(e).__name__}: {e}"}]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cohort():
    """The V1 cohort as v2_cohort.py builds it (manifest, V1 ages, V1 zip present), sorted by age."""
    man = pd.read_csv(v1.MANIFEST, sep="\t").rename(columns={"subject_id": "Subject_ID", "sex": "Sex"})
    c = man.drop_duplicates("Subject_ID").copy()
    c["sexn"] = (c.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    c["age"] = c.Subject_ID.map(v1.v1_ages())
    c["zip"] = [v1.ZIPROOT / f"{s}_V1_MR_DiffusionRecommended.zip" for s in c.Subject_ID]
    ok = c.zip.map(lambda p: p.exists() and p.stat().st_size > 100e6) & c.age.notna()
    print(f"cohort {len(c)}: V1 zip + V1 age available for {int(ok.sum())}, excluded {int((~ok).sum())}", flush=True)
    return c[ok].sort_values("age").reset_index(drop=True)


def check():
    """Checks (d) and (e) against v2_cohort.csv. Aggregates only are printed and written."""
    a = pd.read_csv(OUT, usecols=KEYS + ["nvox", "scan_sec"] + CHECK_COLS, low_memory=False)
    a["Subject_ID"] = a.Subject_ID.astype(str)
    b = pd.read_csv(V2CSV, usecols=KEYS + ["reg", "nvox"] + CHECK_COLS, low_memory=False)
    b = b[b.reg == "nonlin"].drop(columns="reg")
    b["Subject_ID"] = b.Subject_ID.astype(str)
    sa, sb = set(a.Subject_ID), set(b.Subject_ID)
    full = len(sa) >= N_EXPECTED
    print(f"scans with results: this pass {len(sa)}, v2_cohort {len(sb)}, in both {len(sa & sb)}, "
          f"this pass only {len(sa - sb)}", flush=True)
    sec = a.drop_duplicates("Subject_ID").scan_sec
    print(f"scan seconds: median {sec.median():.0f}, max {sec.max():.0f}", flush=True)
    bb = b[b.Subject_ID.isin(sa)]
    m = a.merge(bb, on=KEYS, how="outer", suffixes=("", "_v2"), indicator=True)
    n_only = int((m._merge != "both").sum())
    m = m[m._merge == "both"]
    n_nvox = int((m.nvox != m.nvox_v2).sum())
    rows, worst = [], 0.0
    for c in CHECK_COLS:
        x, y = m[c].to_numpy(float), m[c + "_v2"].to_numpy(float)
        r = np.abs(x - y) / np.maximum(np.abs(y), 1e-12)
        rows.append(dict(metric=c, n_rows=len(m), rows_unmatched=n_only, rows_other_nvox=n_nvox,
                         max_rel_diff=float(np.nanmax(r)), median_rel_diff=float(np.nanmedian(r))))
        worst = max(worst, float(np.nanmax(r)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False), flush=True)
    if full:
        REF.mkdir(exist_ok=True)
        t.to_csv(CHECK_OUT, index=False)
        print(f"wrote {CHECK_OUT.name}", flush=True)
    if n_only or n_nvox:
        stop(f"check (d): {n_only} label rows in one file only, {n_nvox} with another nvox")
    if worst > REL_MAX:
        stop(f"check (d): largest relative difference from v2_cohort.csv is {worst:.2e}, above {REL_MAX:.0e}")
    print(f"check (d) passed: largest relative difference {worst:.2e}", flush=True)
    if full:
        if sa != sb or len(sa) != N_EXPECTED:
            stop(f"check (e): the scans with results differ from v2_cohort.csv ({len(sa)} and {len(sb)})")
        print("check (e) passed: the same 1,370 scans", flush=True)
    else:
        print("pilot: check (e) applies to the full run only", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "check":
        check()
        return
    if mode != "run":
        stop(f"unknown mode {mode!r}")
    v1.check_atlas()
    q = ib.Quad()
    e_real = np.abs((q.Bq.T * q.w) @ q.Bq - np.eye(ib.NCOEF)).max()
    e_cplx = np.abs((q.Y.conj().T * q.w) @ q.Y - np.eye(q.Y.shape[1])).max()
    if max(e_real, e_cplx) > 1e-12:
        stop(f"quadrature not exact (real {e_real:.1e}, complex {e_cplx:.1e})")
    zset = z_set()
    print(f"Z set reproduced: {len(zset)} invariants ({', '.join(ib.inv_name(t) for t in zset)})", flush=True)
    cols = columns(zset)
    if OUT.exists():
        have = list(pd.read_csv(OUT, nrows=0).columns)
        if have != cols:
            stop("the partial output has other columns than this run would write")
    n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    c = cohort()
    done = set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID.astype(str)) if OUT.exists() else set()
    jobs = [(r.Subject_ID, r.age, r.sexn, str(r.zip), zset) for r in c.itertuples() if r.Subject_ID not in done]
    if n:
        idx = np.unique(np.linspace(0, len(jobs) - 1, n).round().astype(int))
        jobs = [jobs[i] for i in idx]
    print(f"done {len(done)}, to do {len(jobs)}, workers {workers}", flush=True)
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
