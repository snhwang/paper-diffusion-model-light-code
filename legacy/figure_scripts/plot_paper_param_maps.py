"""Generate parameter-map panel figures for the two theory papers.

Uses one HCP-A representative subject (<withheld HCP-A ID>_V1, mid-aged healthy
adult) at b=1500 s/mm^2.  Two figures:

  paper_dd_param_maps  - F1+F2 family for paper-directional-diffusivities
  paper_ml_param_maps  - F3+F4 family for paper-diffusion-model-light

Both written as PNG + PDF into figures/ in the diffusion repo, then
copied into each paper repo's figures/.
"""
from pathlib import Path
import argparse
import os
import shutil

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

BASE = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
except ImportError:
    pass
DTI_OUTPUT_DIR = Path(os.environ.get("DTI_OUTPUT_DIR", str(BASE / "dti_output")))

FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

# Representative subject: <withheld HCP-A ID>_V1, healthy adult.
SESSION_ID = "session_20260222_031250"
SESSION = DTI_OUTPUT_DIR / SESSION_ID
CACHE   = SESSION / "processed" / "cr_metric_cache_b1500"
LABELS  = SESSION / "processed" / "atlas" / "jhu_labels_registered.nii.gz"
# Corrected diffusivity-domain maps (ADC_0 = exp<ln D>, J_ln_D = ln(ADC_1/ADC_0))
# produced by gap_voxel_maps.py; the cache's ADC_geo / J_dir are signal-domain.
VOXMAPS = BASE / "HCP" / "voxel_maps"

# JHU corona-radiata label IDs (combined CR for ROI overlay)
CR_IDS = [23, 24, 25, 26, 27, 28]


def axial(arr3d, z):
    return arr3d[:, :, z].T


def robust_range(arr3d, mask3d, lo=2, hi=98):
    vals = arr3d[mask3d & np.isfinite(arr3d)]
    if vals.size == 0:
        return 0.0, 1.0
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


def panel(ax, bg, mp_slice, bg_mask, vmin, vmax, cmap, title, roi_edge=None):
    ax.imshow(bg, cmap="gray", origin="lower")
    masked = np.ma.masked_where(~bg_mask, mp_slice)
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax,
                   origin="lower", alpha=0.95)
    if roi_edge is not None:
        ax.contour(roi_edge.astype(float), levels=[0.5],
                   colors=["red"], linewidths=1.1, origin="lower")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=7)


def build(panels, layout, slice_z, title, out_stem):
    """panels: list of (filename, label, cmap, scale[, src_dir])
    where scale is 'FA', 'robust', or an explicit (vmin, vmax) tuple, and
    src_dir (optional) overrides CACHE as the file source."""
    fa3d = nib.load(str(CACHE / "FA.nii.gz")).get_fdata()
    bg_mask = fa3d > 0.05

    labels = nib.load(str(LABELS)).get_fdata().astype(int)
    cr_mask3d = np.isin(labels, CR_IDS)
    cr_slice = axial(cr_mask3d, slice_z)
    cr_edge = cr_slice & ~binary_erosion(cr_slice)

    bg = axial(fa3d, slice_z)
    bg_m = axial(bg_mask, slice_z)

    rows, cols = layout
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.8 * rows))
    axes = np.atleast_2d(axes).flatten()

    for ax, spec in zip(axes, panels):
        fname, label, cmap, scale = spec[:4]
        src_dir = spec[4] if len(spec) > 4 else CACHE
        path = src_dir / fname
        if not path.exists():
            ax.text(0.5, 0.5, f"missing\n{fname}", ha="center", va="center",
                    transform=ax.transAxes, color="red", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        arr3d = nib.load(str(path)).get_fdata()
        sl = axial(arr3d, slice_z)
        if scale == "FA":
            vmin, vmax = 0.0, 0.8
            edge = cr_edge
        elif isinstance(scale, (tuple, list)):
            vmin, vmax = scale
            edge = None
        else:
            vmin, vmax = robust_range(arr3d, bg_mask)
            edge = None
        panel(ax, bg, sl, bg_m, vmin, vmax, cmap, label, roi_edge=edge)

    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.0, 1, 0.97])
    for ext in ("png", "pdf"):
        out = FIG / f"{out_stem}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / out_stem}.{{png,pdf}}")


def main():
    ap = argparse.ArgumentParser(description="Parameter-map panels for the theory papers.")
    ap.add_argument("--only", choices=["all", "dd", "ml", "infotheory"],
                    default="all", help="which paper figure(s) to build and copy")
    args = ap.parse_args()
    want = {"dd", "ml", "infotheory"} if args.only == "all" else {args.only}

    print(f"session: {SESSION}")
    print(f"cache:   {CACHE}")
    if not CACHE.exists():
        raise SystemExit(f"cache not found: {CACHE}")
    if not LABELS.exists():
        raise SystemExit(f"labels not found: {LABELS}")

    if "dd" in want:
        # paper-directional-diffusivities: F1 (DTI) + F2 (direction-domain) + R_aniso teaser.
        # ADC_0 and J_ln use the CORRECTED diffusivity-domain maps from VOXMAPS
        # (ADC_0 = exp<ln D>; J_ln_D = ln(ADC_1/ADC_0)), not the cache's signal-domain
        # ADC_geo / J_dir. J_ln_D is display-clipped to [0, 0.2] so the handful of
        # near-zero-D outlier voxels (CSF/edge) don't blow out the contrast.
        adc0_map = f"{SESSION_ID}_ADC_0_b1500.nii.gz"
        dd_panels = [
            # Row 1: tensor reference + scale-axis primaries
            ("FA.nii.gz",            "FA  (DTI ref.)",              "gray",    "FA"),
            ("MD.nii.gz",            "MD  (DTI ref.)",              "viridis", "robust"),
            ("ADC_lin.nii.gz",       r"$\mathrm{ADC}_1$ (arith., clinical trace)", "viridis", "robust"),
            (adc0_map,               r"$\mathrm{ADC}_0$ (geom. mean of $D$, primary)", "viridis", "robust", VOXMAPS),
            # Row 2: framework primaries on heterogeneity / information / dimensionality axes
            ("CV_D.nii.gz",          r"$\mathrm{CV}_D$ (heterogeneity, primary)", "magma",   "robust"),
            ("H_ang_norm.nii.gz",    r"$H_D$ (angular entropy, primary)", "cividis", "robust"),
            ("PR_ang_norm.nii.gz",   r"$\mathrm{PR}_{\mathrm{ang}}/N$ (effective dim., primary)", "plasma", "robust"),
            ("CDCI.nii.gz",          "CDCI (amount $\\times$ organization)", "cividis", "robust"),
        ]
        build(
            panels=dd_panels,
            layout=(2, 4),
            slice_z=60,
            title=("Direction-domain parameter maps  (HCP-A, b=1500, single subject)\n"
                   "FA panel: corona radiata ROI outline (red)"),
            out_stem="param_maps_directional",
        )

    if "ml" in want:
        # paper-diffusion-model-light: F3 (SH) + F4 (needlets) + reference
        ml_panels = [
            ("FA.nii.gz",            "FA (DTI ref.)",                            "gray",     "FA"),
            ("R_aniso.nii.gz",       r"$R_{\mathrm{aniso}}$ (SH band-power)",    "plasma",   "robust"),
            ("H_SH.nii.gz",          r"$H_{\mathrm{SH}}$ (SH entropy)",          "viridis",  "robust"),
            ("H_aniso.nii.gz",       r"$H_{\mathrm{aniso}}$ (within-aniso)",     "viridis",  "robust"),
            ("CDCI.nii.gz",          r"$\mathrm{CDCI}_{\mathrm{SH}}$ (composite)", "cividis",  "robust"),
            ("H_W.nii.gz",           r"$H_W$ (needlet entropy)",                 "viridis",  "robust"),
            ("H_scale.nii.gz",       r"$H_{\mathrm{scale}}$ (scale entropy)",    "viridis",  "robust"),
            ("gamma_avg.nii.gz",     r"$\gamma_{\mathrm{avg}}$ (avg pos. coh.)", "magma",    "robust"),
            ("gamma_scale0.nii.gz",  r"$\gamma_0$ (coarse pos. coh.)",           "magma",    "robust"),
            ("gamma_scale1.nii.gz",  r"$\gamma_1$ (medium pos. coh.)",           "magma",    "robust"),
            ("gamma_scale2.nii.gz",  r"$\gamma_2$ (fine pos. coh.)",             "magma",    "robust"),
            ("PR_pos_avg.nii.gz",    r"$\overline{\mathrm{PR}}_{\mathrm{pos}}$", "plasma",   "robust"),
        ]
        build(
            panels=ml_panels,
            layout=(3, 4),
            slice_z=60,
            title=("Spherical-harmonic and needlet parameter maps  (HCP-A, b=1500, single subject)\n"
                   "FA panel: corona radiata ROI outline (red)"),
            out_stem="param_maps_model_light",
        )

    if "infotheory" in want:
        # paper-diffusion-info-theory: framework parameter maps. FA/MD tensor
        # references, the heterogeneity anchor CV_D (tied to PR by the exact
        # identity), and the three information-theoretic descriptors analyzed
        # in the paper (Shannon entropy, participation ratio, CDCI).
        # CDCI_D is a null result (it degenerates to CV_D), so it is not
        # featured here; the panel shows the five framework descriptors.
        it_panels = [
            ("FA.nii.gz",            "FA  (DTI ref.)",                "gray",    "FA"),
            ("MD.nii.gz",            "MD  (DTI ref.)",                "viridis", "robust"),
            ("CV_D.nii.gz",          r"$\mathrm{CV}_D$ (heterogeneity)", "magma", "robust"),
            ("H_ang_norm.nii.gz",    r"$\tilde H_D$ (angular Shannon entropy)", "cividis", "robust"),
            ("PR_ang_norm.nii.gz",   r"$\mathrm{PR}_{\mathrm{ang}}/N$ (effective dimensionality)", "plasma", "robust"),
        ]
        build(
            panels=it_panels,
            layout=(2, 3),
            slice_z=60,
            title=("Information-theoretic parameter maps  (HCP-A, b=1500, single subject)\n"
                   "FA panel: corona radiata ROI outline (red)"),
            out_stem="param_maps_infotheory",
        )

    # Copy to the selected paper repos (as figures/param_maps.{png,pdf}).
    # The info-theory paper compiles from its hbm_submission/ subdir, so its
    # figures live there, not at the repo root like the other two papers.
    copies = {
        "dd": ("param_maps_directional", "paper-directional-diffusivities/figures"),
        "ml": ("param_maps_model_light", "paper-diffusion-model-light/figures"),
        "infotheory": ("param_maps_infotheory", "paper-diffusion-info-theory/hbm_submission/figures"),
    }
    # Sibling manuscript checkouts (if present) live one level up from this repo.
    for ext in ("png", "pdf"):
        for key in want:
            stem, dest = copies[key]
            dst_dir = BASE.parent.parent / dest
            if dst_dir.is_dir():
                shutil.copy2(FIG / f"{stem}.{ext}", dst_dir / f"param_maps.{ext}")
    print(f"param maps written to {FIG}; copied into any present sibling repos: {sorted(want)}")


if __name__ == "__main__":
    main()
