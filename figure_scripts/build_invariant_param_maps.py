"""Single-subject parameter-map panel on the ROTATION-INVARIANT descriptors, for
param_maps.png. Computes FA, R_aniso, H_SH_bp, H_aniso_bp, CDCI_bp, PR_aniso_bp,
gamma_inv for one representative mid-aged participant's baseline (V1) scan from the
b=1500 shell and renders one axial slice.

Without a Subject_ID it takes the participant at the median of the cohort aged 50-60
(V1 ages from HCP/v1_regions_b1500.csv), so the choice is reproducible.
Env: MODELLIGHT_DATA, RAWDWI_ROOT (folder of <id>_V1_MR_DiffusionRecommended.zip),
MODELLIGHT_FIGS, SCRATCH_DIR.
Usage: python build_invariant_param_maps.py [Subject_ID]
"""
import sys
import tempfile
import shutil
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(REPO / "analysis"))
import sh_needlet_core as core
import invariant_needlet as inv
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)
from rotation_invariance_cohort import extract, fa_map
import os
FIG = Path(os.environ.get("MODELLIGHT_FIGS",
                         REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
ZIPROOT = Path(os.environ.get("RAWDWI_ROOT", "."))
SHELL, TOL = 1500, 150

PANELS = [("FA", "FA"), ("R_aniso", r"$R_{\mathrm{aniso}}$"), ("H_SH_bp", r"$H_{\mathrm{SH}}$"),
          ("H_aniso_bp", r"$H_{\mathrm{aniso}}$"), ("CDCI_bp", r"$\mathrm{CDCI}_{\mathrm{SH}}$"),
          ("PR_aniso_bp", r"$\mathrm{PR}_{\mathrm{aniso}}$"),
          ("gamma_inv", PS.sym() if PS.MEASURE == "K" else r"$\gamma_{\mathrm{avg}}$")]   # K mode: NK


def v1_zip(sid):
    return ZIPROOT / f"{sid}_V1_MR_DiffusionRecommended.zip"


def pick_subject():
    import pandas as pd
    d = pd.read_csv(Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP" / PS.name("v1_regions_b1500.csv"))
    d = d[(d.ROI == "CR_all") & d.age.between(50, 60)].sort_values(["age", "Subject_ID"])
    d = d[[v1_zip(s).exists() for s in d.Subject_ID]]
    return str(d.iloc[len(d) // 2].Subject_ID)


def main():
    sid = sys.argv[1] if len(sys.argv) > 1 else pick_subject()
    zp = v1_zip(sid)
    print(f"participant {sid}, {zp.name}")
    tmp = tempfile.mkdtemp(prefix="pm_", dir=os.environ.get("SCRATCH_DIR") or None)
    try:
        f = extract(Path(zp), tmp)
        img = nib.load(str(f["data.nii.gz"])); dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["nodif_brain_mask.nii.gz"])).dataobj) > 0
        keep = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
        dwi, bvals, bvecs = dwi[..., keep], bvals[keep], bvecs[:, keep]
        fa = fa_map(dwi, bvals, bvecs, mask)
        wm = mask & (fa > 0.15)
        sh, nc = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, wm, 6)
        bp = inv.sh_bandpower_invariants(sh, mask=wm)
        ni = PS.gamma_maps(sh, wm)
        M = {"FA": fa, "R_aniso": bp["R_aniso"], "H_SH_bp": bp["H_SH_bp"], "H_aniso_bp": bp["H_aniso_bp"],
             "CDCI_bp": bp["CDCI_bp"], "PR_aniso_bp": bp["PR_aniso_bp"],
             "gamma_inv": PS.to_measure(ni["gamma_inv"])}          # one value per voxel: NK in K mode
        z = dwi.shape[2] // 2 + 6
        fig, axes = plt.subplots(1, len(PANELS), figsize=(2.0 * len(PANELS), 2.9))
        for ax, (k, lab) in zip(axes, PANELS):
            a = np.rot90(M[k][:, :, z])
            inside = np.rot90(wm[:, :, z]) if k != "FA" else np.rot90(mask[:, :, z])
            # 1st-99th percentile inside the mask, so descriptors with a narrow range (gamma) are not washed out
            lo, hi = np.percentile(a[inside], [1, 99]) if inside.any() else (0, 1)
            im = ax.imshow(np.ma.masked_where(~inside, a), cmap="gray" if k == "FA" else "viridis",
                           vmin=0 if k == "FA" else lo, vmax=hi)
            ax.set_facecolor("black")
            ax.set_title(lab, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
            cb.ax.tick_params(labelsize=7); cb.locator = matplotlib.ticker.MaxNLocator(3); cb.update_ticks()
        fig.suptitle(f"Rotation-invariant parameter maps, representative HCP-Aging subject ($b$=1500)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        FIG.mkdir(parents=True, exist_ok=True)
        out = FIG / (PS.name("param_maps.png") if PS.MEASURE == "K" else "param_maps.png")   # K mode: v2k_
        fig.savefig(out, dpi=600, bbox_inches="tight"); plt.close(fig)
        print(f"wrote {out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
