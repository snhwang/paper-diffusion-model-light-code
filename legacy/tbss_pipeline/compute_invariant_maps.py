"""Compute native-space rotation-invariant descriptor MAPS per subject, for the
invariant TBSS recompute on the Sparks.

For each subject on H:, compute the invariant descriptor maps over the WM in the
DiffusionRecommended native space (121x145x121, 1.5mm -- matches the FA the Spark
warps were built from), and save them as {sid}_{metric}.nii.gz. These are then
shipped to the Spark and pushed to FMRIB58 standard space with the EXISTING
per-subject warps (no re-registration), projected onto the skeleton, and fed to
randomise.

Maps: gamma_inv (headline), and the SH band-power invariants H_SH_bp, H_aniso_bp,
CDCI_bp, PR_aniso_bp. (R_aniso is already invariant and already has TBSS maps.)

Checkpointed (skips subjects whose maps exist). Output: HCP/invariant_maps/.
Usage: python compute_invariant_maps.py [n] [workers]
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
BASE = Path(__file__).resolve().parent                      # tbss_pipeline/
REPO = BASE.parent                                          # repo root
sys.path.insert(0, str(REPO / "sh_needlet_computation"))    # sh_needlet_core, invariant_needlet
sys.path.insert(0, str(REPO / "analysis"))                  # rotation_invariance_cohort (extract, fa_map)
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"
ZIP_DIRS = os.environ.get("HCPA_ZIP_DIRS", "H:/,P:/").split(",")
SCRATCH = os.environ.get("SCRATCH_DIR") or None
# shell selectable via env INV_SHELL (default 1500); b=1500 -> HCP/invariant_maps,
# other shells -> HCP/invariant_maps_b{shell}
SHELL = int(os.environ.get("INV_SHELL", "1500"))
TOL = 150
OUTDIR = HCP / ("invariant_maps" if SHELL == 1500 else f"invariant_maps_b{SHELL}")
OUTDIR.mkdir(parents=True, exist_ok=True)
MAPS = ["gamma_inv", "H_SH_bp", "H_aniso_bp", "CDCI_bp", "PR_aniso_bp"]


def one(args):
    sid, zpath = args
    if all((OUTDIR / f"{sid}_{m}.nii.gz").exists() for m in MAPS):
        return f"{sid} skip"
    import sh_needlet_core as core
    import invariant_needlet as inv
    from rotation_invariance_cohort import extract, fa_map
    tmp = tempfile.mkdtemp(prefix=f"im_{sid}_", dir=SCRATCH)
    try:
        f = extract(Path(zpath), tmp)
        if f is None:
            return f"{sid} extract-fail"
        img = nib.load(str(f["data.nii.gz"])); dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["nodif_brain_mask.nii.gz"])).dataobj) > 0
        keep = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
        dwi, bvals, bvecs = dwi[..., keep], bvals[keep], bvecs[:, keep]
        fa = fa_map(dwi, bvals, bvecs, mask)
        wm = mask & (fa > 0.2)
        sh, nc = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, wm, 6)
        bp = inv.sh_bandpower_invariants(sh, mask=wm)
        ni = inv.invariant_needlet_descriptors(sh, mask=wm)
        out = {"gamma_inv": ni["gamma_inv"], "H_SH_bp": bp["H_SH_bp"],
               "H_aniso_bp": bp["H_aniso_bp"], "CDCI_bp": bp["CDCI_bp"], "PR_aniso_bp": bp["PR_aniso_bp"]}
        for m, arr in out.items():
            nib.save(nib.Nifti1Image(arr.astype(np.float32), img.affine, img.header),
                     str(OUTDIR / f"{sid}_{m}.nii.gz"))
        return f"{sid} ok"
    except Exception as e:
        return f"{sid} ERR {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if SCRATCH: Path(SCRATCH).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(HCP / "cr_metrics_long_b1500_n1379.csv")
    d = df[df.ROI == "CR_all"].drop_duplicates("Subject_ID")
    zips = {}
    for drv in ZIP_DIRS:
        for p in Path(drv).glob("*DiffusionRecommended.zip"):
            zips.setdefault(p.name.split("_")[0], p)
    todo = [(str(r.Subject_ID), str(zips[str(r.Subject_ID)])) for r in d.itertuples()
            if str(r.Subject_ID) in zips][:n]
    print(f"{len(todo)} subjects with DWI on H:/P:, workers={workers}", flush=True)
    ok = err = skip = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed({ex.submit(one, t): t for t in todo}):
            r = fut.result()
            if "ok" in r: ok += 1
            elif "skip" in r: skip += 1
            else: err += 1; print(f"  {r}", flush=True)
            if (ok + err + skip) % 25 == 0:
                print(f"  {ok} ok, {skip} skip, {err} err / {len(todo)}", flush=True)
    print(f"done: {ok} ok, {skip} skip, {err} err -> {OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
