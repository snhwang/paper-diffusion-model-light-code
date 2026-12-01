"""Full-cohort recompute of the SH/needlet descriptors in BOTH original and
rotation-invariant form, for the model-light paper.

Per subject (parallelized): extract the DiffusionRecommended b=1500 shell (ACPC/T1w
space), fit order-6 SH, compute the original descriptors (sh_needlet_core) and the
invariant reformulations (invariant_needlet: SH band-power entropies + integral-form
needlet coherence), register the JHU atlas (FSL, subject space), and extract ROI
means for the corona-radiata subdivisions and callosal ROIs.

Checkpointing: results are appended to HCP/invariant_cohort_b1500.csv as each
subject finishes; already-done subjects are skipped, so the run is resumable.

Usage: python recompute_invariant_cohort.py [n_subjects] [n_workers]
"""
import os
import sys
import tempfile
import shutil
import logging
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent                      # analysis/
REPO = BASE.parent                                          # repo root
sys.path.insert(0, str(REPO / "sh_needlet_computation"))    # sh_needlet_core, invariant_needlet
sys.path.insert(0, str(BASE))                               # rotation_invariance_cohort (extract, fa_map)

# Data root (see README): MODELLIGHT_DATA/HCP holds the cohort CSVs; JHU atlases from
# ATLAS_DIR (default = FSL's JHU atlas dir); HCP-A zips from HCPA_ZIP_DIR (see zip list below).
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"
ATLAS_DIR = Path(os.environ.get("ATLAS_DIR", str(Path(os.environ.get("FSLDIR", "/usr/share/fsl")) / "data" / "atlases" / "JHU")))
ATLAS_FA = ATLAS_DIR / "JHU-ICBM-FA-1mm.nii.gz"
ATLAS_LAB = ATLAS_DIR / "JHU-ICBM-labels-1mm.nii.gz"
SHELL = int(os.environ.get("INV_SHELL", "1500"))
TOL = 150
OUT_CSV = Path(os.environ.get("INV_OUT_CSV", str(HCP / f"invariant_cohort_b{SHELL}.csv")))
COHORT_CSV = HCP / f"cr_metrics_long_b{SHELL}_n1379.csv"
# HCP-A DiffusionRecommended zips may be spread over several dirs (comma-separated); scratch dir for extraction.
ZIP_DIRS = os.environ.get("HCPA_ZIP_DIRS", "H:/,P:/").split(",")
SCRATCH = os.environ.get("SCRATCH_DIR") or None
ROIS = {"Genu": [3], "Body": [4], "Splenium": [5], "ACR": [23, 24],
        "SCR": [25, 26], "PCR": [27, 28], "CR_all": [23, 24, 25, 26, 27, 28]}
ORIG = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI", "PR_aniso", "gamma_avg", "PR_pos_avg"]
INV = ["H_SH_bp", "H_aniso_bp", "CDCI_bp", "PR_aniso_bp", "gamma_inv", "PRfrac_pos_inv",
       "gamma_inv_scale0", "gamma_inv_scale1", "gamma_inv_scale2"]


def clean_age(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")


def one_subject(args):
    sid, age, sexn, zpath = args
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True   # FA_2_FMRIB58_1mm.cnf is present; enable FNIRT (matches original cohort)
    import invariant_needlet as inv
    from rotation_invariance_cohort import extract, fa_map
    tmp = tempfile.mkdtemp(prefix=f"rc_{sid}_", dir=SCRATCH)
    try:
        f = extract(Path(zpath), tmp)
        if f is None:
            return None
        img = nib.load(str(f["data.nii.gz"])); dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["nodif_brain_mask.nii.gz"])).dataobj) > 0
        keep = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
        dwi, bvals, bvecs = dwi[..., keep], bvals[keep], bvecs[:, keep]

        fa = fa_map(dwi, bvals, bvecs, mask)          # whole-brain FA for registration + comparator

        # Register first, then compute the (expensive) descriptors ONLY in the ROI
        # voxels rather than the whole WM mask -- large speedup at no cost to the result.
        # ROI = JHU label intersected with the brain mask, matching the canonical
        # batch_cr_metrics_hcp.py exactly (NO FA threshold; an FA gate shifts the ROI-mean
        # age associations relative to the published cohort).
        fap = Path(tmp) / "fa.nii.gz"; nib.save(nib.Nifti1Image(fa.astype(np.float32), img.affine, img.header), str(fap))
        mp = Path(tmp) / "m.nii.gz"; nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))
        reg = core.register_atlas_to_subject(fap, ATLAS_FA, ATLAS_LAB, Path(tmp) / "atlas",
                                             use_nonlinear=True, brain_mask_path=mp)
        lab = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
        all_ids = sorted({i for ids in ROIS.values() for i in ids})
        roi_union = np.isin(lab, all_ids) & mask
        if roi_union.sum() < 100:
            return {"error": f"{sid}: ROI union empty ({int(roi_union.sum())})"}

        # Crop everything to the ROI bounding box (+2 vox margin) so the SH-coefficient
        # array is ~0.3 GB instead of full-brain 2.4 GB -- big memory + speed win.
        xs, ys, zs = np.where(roi_union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        dwi_c = np.ascontiguousarray(dwi[sl]); roi_c = roi_union[sl]; lab_c = lab[sl]; fa_c = fa[sl]

        sh, nc = core.compute_spherical_harmonics_decomposition(dwi_c, bvals, bvecs, roi_c, 6)
        shm = core.compute_sh_entropy_metrics(sh, nc, mask=roi_c)
        nlc, npl = core.compute_needlet_coefficients(sh, 6, 2.0, 3)
        nlm = core.compute_needlet_entropy_metrics(nlc, npl, mask=roi_c)
        bp = inv.sh_bandpower_invariants(sh, mask=roi_c)
        ni = inv.invariant_needlet_descriptors(sh, mask=roi_c)
        maps = {"FA": fa_c, "R_aniso": shm["R_aniso"], "H_SH": shm["H_SH"],
                "H_aniso": shm["H_aniso"], "CDCI": shm["CDCI"], "PR_aniso": shm["PR_aniso"],
                "gamma_avg": nlm["gamma_avg"], "PR_pos_avg": nlm["PR_pos_avg"],
                "H_SH_bp": bp["H_SH_bp"], "H_aniso_bp": bp["H_aniso_bp"], "CDCI_bp": bp["CDCI_bp"],
                "PR_aniso_bp": bp["PR_aniso_bp"], "gamma_inv": ni["gamma_inv"],
                "PRfrac_pos_inv": ni["PRfrac_pos_inv"],
                "gamma_inv_scale0": ni["gamma_inv_scale0"], "gamma_inv_scale1": ni["gamma_inv_scale1"],
                "gamma_inv_scale2": ni["gamma_inv_scale2"]}
        rows = []
        for roi, ids in ROIS.items():
            sel = np.isin(lab_c, ids) & roi_c
            if sel.sum() < 50:
                continue
            row = dict(Subject_ID=sid, age=age, sexn=sexn, ROI=roi, nvox=int(sel.sum()),
                       reg_q=float(reg.get("quality", np.nan)))
            for m, arr in maps.items():
                row[m] = float(arr[sel].mean())
            rows.append(row)
        return rows
    except Exception as e:
        return {"error": f"{sid}: {e}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    if SCRATCH: Path(SCRATCH).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(COHORT_CSV)
    d = df[df.ROI == "CR_all"].drop_duplicates("Subject_ID").copy()
    d["age"] = clean_age(d["Age"]); d["sexn"] = (d.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    zips = {}
    for drv in ZIP_DIRS:
        for p in Path(drv).glob("*DiffusionRecommended.zip"):
            zips.setdefault(p.name.split("_")[0], p)
    d = d[d.Subject_ID.astype(str).isin(zips)].dropna(subset=["age"])
    done = set()
    if OUT_CSV.exists():
        done = set(pd.read_csv(OUT_CSV).Subject_ID.astype(str))
    todo = [(r.Subject_ID, r.age, r.sexn, str(zips[str(r.Subject_ID)]))
            for r in d.itertuples() if str(r.Subject_ID) not in done][:n]
    print(f"cohort on H:={len(d)}, already done={len(done)}, to process={len(todo)}, workers={workers}", flush=True)
    if not todo:
        return
    header = not OUT_CSV.exists()
    ndone, nerr = 0, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one_subject, t): t[0] for t in todo}
        for fut in as_completed(futs):
            res = fut.result()
            if isinstance(res, dict) and "error" in res:
                nerr += 1; print(f"  ERR {res['error'][:80]}", flush=True); continue
            if not res:
                nerr += 1; continue
            pd.DataFrame(res).to_csv(OUT_CSV, mode="a", header=header, index=False)
            header = False; ndone += 1
            if ndone % 20 == 0:
                print(f"  {ndone}/{len(todo)} done ({nerr} err)", flush=True)
    print(f"finished: {ndone} subjects written, {nerr} errors -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
