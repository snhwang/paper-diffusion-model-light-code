"""Registration-robustness (reproducibility) check for the invariant needlet
coherence.

For a subset of subjects, register the JHU atlas TWO independent ways (affine vs
FNIRT), which place CR_all slightly differently -- the same kind of registration
variability that made the original gamma_avg reproduce at only r=0.66 against the
published cohort. Descriptors are computed once in native space; only the ROI mask
differs between the two registrations. We then correlate, across subjects, each
descriptor's value under registration A vs registration B.

Expected: R_aniso (exactly rotation-invariant) reproduces at ~0.97; original
gamma_avg (orientation-sensitive) at ~0.66; the test is whether the INVARIANT
gamma reproduces like R_aniso (robust) rather than like the original gamma.

Writes HCP/reproducibility_check.csv. Usage: python reproducibility_check.py [n] [workers]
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

warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent                      # analysis/
REPO = BASE.parent                                          # repo root
sys.path.insert(0, str(REPO / "sh_needlet_computation"))    # sh_needlet_core, invariant_needlet
sys.path.insert(0, str(BASE))                               # rotation_invariance_cohort (extract, fa_map)
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"
ATLAS_DIR = Path(os.environ.get("ATLAS_DIR", str(Path(os.environ.get("FSLDIR", "/usr/share/fsl")) / "data" / "atlases" / "JHU")))
ATLAS_FA = ATLAS_DIR / "JHU-ICBM-FA-1mm.nii.gz"
ATLAS_LAB = ATLAS_DIR / "JHU-ICBM-labels-1mm.nii.gz"
OUT = HCP / "reproducibility_check.csv"
ZIP_DIRS = os.environ.get("HCPA_ZIP_DIRS", "H:/,P:/").split(",")
SCRATCH = os.environ.get("SCRATCH_DIR") or None
CR = [23, 24, 25, 26, 27, 28]
SHELL, TOL = 1500, 150


def one(args):
    sid, age, zpath = args
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True
    import invariant_needlet as inv
    from rotation_invariance_cohort import extract, fa_map
    tmp = tempfile.mkdtemp(prefix=f"rep_{sid}_", dir=SCRATCH)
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
        fa = fa_map(dwi, bvals, bvecs, mask); wm = mask   # ROI = labels & brain mask (canonical; no FA gate)
        fap = Path(tmp) / "fa.nii.gz"; nib.save(nib.Nifti1Image(fa.astype(np.float32), img.affine, img.header), str(fap))
        mp = Path(tmp) / "m.nii.gz"; nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))

        # two independent registrations
        regA = core.register_atlas_to_subject(fap, ATLAS_FA, ATLAS_LAB, Path(tmp) / "A",
                                              use_nonlinear=False, brain_mask_path=mp)   # affine
        regB = core.register_atlas_to_subject(fap, ATLAS_FA, ATLAS_LAB, Path(tmp) / "B",
                                              use_nonlinear=True, brain_mask_path=mp)     # FNIRT
        labA = np.asarray(nib.load(str(regA["labels"])).dataobj).astype(int)
        labB = np.asarray(nib.load(str(regB["labels"])).dataobj).astype(int)
        crA = np.isin(labA, CR) & wm; crB = np.isin(labB, CR) & wm
        if crA.sum() < 100 or crB.sum() < 100:
            return None

        union = (crA | crB)
        xs, ys, zs = np.where(union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        dwi_c = np.ascontiguousarray(dwi[sl]); u_c = union[sl]
        crA_c = crA[sl]; crB_c = crB[sl]
        sh, nc = core.compute_spherical_harmonics_decomposition(dwi_c, bvals, bvecs, u_c, 6)
        shm = core.compute_sh_entropy_metrics(sh, nc, mask=u_c)
        nlc, npl = core.compute_needlet_coefficients(sh, 6, 2.0, 3)
        nlm = core.compute_needlet_entropy_metrics(nlc, npl, mask=u_c)
        ni = inv.invariant_needlet_descriptors(sh, mask=u_c)
        maps = {"R_aniso": shm["R_aniso"], "H_SH": shm["H_SH"],
                "gamma_avg": nlm["gamma_avg"], "gamma_inv": ni["gamma_inv"]}
        row = dict(Subject_ID=sid, age=age, regq_A=float(regA.get("quality", np.nan)),
                   regq_B=float(regB.get("quality", np.nan)))
        for m, arr in maps.items():
            row[f"{m}_A"] = float(arr[crA_c].mean())
            row[f"{m}_B"] = float(arr[crB_c].mean())
        return row
    except Exception as e:
        return {"error": f"{sid}: {e}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    df = pd.read_csv(HCP / "cr_metrics_long_b1500_n1379.csv")
    d = df[df.ROI == "CR_all"].drop_duplicates("Subject_ID").copy()
    d["age"] = pd.to_numeric(d["Age"].astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
    zips = {}
    for drv in ZIP_DIRS:
        for p in Path(drv).glob("*DiffusionRecommended.zip"):
            zips.setdefault(p.name.split("_")[0], p)
    d = d[d.Subject_ID.astype(str).isin(zips)].dropna(subset=["age"]).sort_values("age")
    take = np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int)
    todo = [(r.Subject_ID, r.age, str(zips[str(r.Subject_ID)])) for r in d.iloc[np.unique(take)].itertuples()]
    print(f"reproducibility check on {len(todo)} subjects, {workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed({ex.submit(one, t): t for t in todo}):
            r = fut.result()
            if isinstance(r, dict) and "error" not in r:
                rows.append(r)
                if len(rows) % 10 == 0:
                    print(f"  {len(rows)}/{len(todo)}", flush=True)
    m = pd.DataFrame(rows); m.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(m)} subjects)\n")
    print(f"{'descriptor':<12}{'corr(A,B)':>12}   interpretation")
    for name in ["R_aniso", "H_SH", "gamma_avg", "gamma_inv"]:
        cc = np.corrcoef(m[f"{name}_A"], m[f"{name}_B"])[0, 1]
        tag = {"R_aniso": "invariant control", "H_SH": "robust control",
               "gamma_avg": "ORIGINAL (expect fragile ~0.66)",
               "gamma_inv": "INVARIANT (robust? -> like R_aniso)"}[name]
        print(f"{name:<12}{cc:>+12.3f}   {tag}")


if __name__ == "__main__":
    main()
