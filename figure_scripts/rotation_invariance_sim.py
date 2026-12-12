"""Rotation-invariance sweep (the 0.05% invariance check in the Methods. The figure was dropped from the paper on
3 November 2026.) Rotate one synthetic crossing voxel
through a range of orientations and recompute the descriptors. The exactly
rotation-invariant forms (integral needlet coherence gamma_inv, band-power fraction
R_aniso, band-power entropy H_SH) stay flat to <0.05% of their mean. The cubature coherence
gamma_avg, read off a grid fixed in the reference frame, swings by about 25%. (Before the
2026-10-01 fix to sh_needlet_core.compute_needlet_coefficients it swung by about 90%,
because the cubature code rebuilt a distorted profile.)

No cohort data needed. Writes analysis/reference_outputs/rotation_invariance_sim.csv and
the figure into the manuscript figures dir (MODELLIGHT_FIGS override).
Usage: python figure_scripts/rotation_invariance_sim.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import sh_needlet_core as core
import invariant_needlet as inv
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)

FIGDIR = Path(os.environ.get(
    "MODELLIGHT_FIGS",
    REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
CSVOUT = REPO / "analysis" / "reference_outputs" / PS.name("rotation_invariance_sim.csv")
N, B_VAL, ORDER = 93, 1500.0, 6


def figname(f):
    """Figure file name. K mode (needlet kurtosis NK) adds the v2k_ prefix so no v2 figure is overwritten."""
    return PS.name(f) if PS.MEASURE == "K" else f


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def prolate(axis, lpar, lperp):
    a = unit(axis)[:, None]; return lperp * np.eye(3) + (lpar - lperp) * (a @ a.T)


def rot_matrix(axis, deg):
    a = unit(axis); th = np.deg2rad(deg); c, s = np.cos(th), np.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def signal(G, tensors, fracs, b=B_VAL):
    return sum(f * np.exp(-b * np.einsum("ij,jk,ik->i", G, T, G)) for T, f in zip(tensors, fracs))


def descriptors(G, tensors, fracs):
    S = signal(G, tensors, fracs)
    dwi = np.zeros((1, 1, 1, N + 1), np.float32); dwi[0, 0, 0, 0] = 1.0; dwi[0, 0, 0, 1:] = S
    bvals = np.array([0.0] + [B_VAL] * N)
    bvecs = np.column_stack([[0.0, 0.0, 1.0], G.T])
    mask = np.ones((1, 1, 1), bool)
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, mask, ORDER)
    bp = inv.sh_bandpower_invariants(sh, mask=mask)
    ni = PS.gamma_maps(sh, mask)
    nlc, npl = core.compute_needlet_coefficients(sh, ORDER, 2.0, 3)
    nlm = core.compute_needlet_entropy_metrics(nlc, npl, mask=mask)
    return dict(gamma_inv=PS.to_measure(float(ni["gamma_inv"][0, 0, 0])),          # NK in K mode
                R_aniso=float(bp["R_aniso"][0, 0, 0]),
                H_SH=float(bp["H_SH_bp"][0, 0, 0]),
                gamma_cubature=PS.to_measure(float(np.asarray(nlm["gamma_avg"])[0, 0, 0])))   # same form as gamma_inv


def main():
    G = fibonacci_sphere(N)
    base = ([prolate([1, 0, 0], 1.7e-3, 0.3e-3), prolate([0, 1, 0], 1.7e-3, 0.3e-3)], [0.5, 0.5])
    axis = [0.3, 0.5, 0.8]
    rows = []
    for d in np.arange(0, 181, 5):
        R = rot_matrix(axis, d)
        tens = [R @ T @ R.T for T in base[0]]
        rows.append(dict(deg=int(d), **descriptors(G, tens, base[1])))
    df = pd.DataFrame(rows).set_index("deg")
    CSVOUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSVOUT)

    def pct_range(col):
        v = df[col]; return 100.0 * (v.max() - v.min()) / abs(v.mean())
    print("peak-to-peak variation across orientation (% of mean):")
    for c in ["gamma_inv", "R_aniso", "H_SH", "gamma_cubature"]:
        print(f"  {c:<16} {pct_range(c):6.2f}%")

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    styles = {"gamma_inv": ("invariant needlet coherence $\\gamma_{\\mathrm{inv}}$", "#1f5c8b", "-"),
              "R_aniso": ("$R_{\\mathrm{aniso}}$ (invariant)", "#4a9d5b", "-"),
              "H_SH": ("$H_{\\mathrm{SH}}$ (invariant)", "#8a6bbf", "-"),
              "gamma_cubature": ("cubature coherence $\\gamma$ (naive, orientation-sensitive)", "#c0392b", "--")}
    if PS.MEASURE == "K":                       # needlet kurtosis NK = 1/(1 - gamma), both forms converted
        styles["gamma_inv"] = (f"invariant needlet kurtosis {PS.sym()}", "#1f5c8b", "-")
        styles["gamma_cubature"] = ("cubature needlet kurtosis (naive, orientation-sensitive)", "#c0392b", "--")
    for c, (lab, col, ls) in styles.items():
        ax.plot(df.index, 100.0 * (df[c] / df[c].mean() - 1.0), ls, color=col, lw=1.8, label=lab)
    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("rotation of the voxel (degrees)"); ax.set_ylabel("deviation from mean (%)")
    ax.set_title("Under rotation, only the cubature " + ("needlet kurtosis" if PS.MEASURE == "K" else "coherence")
                 + " changes", fontsize=10, loc="left")
    ax.set_xlim(0, 180); ax.set_xticks(range(0, 181, 30))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / figname(f"rotation_invariance.{ext}"), dpi=300, bbox_inches="tight")
    print(f"\nwrote {CSVOUT}\nwrote {FIGDIR / figname('rotation_invariance.png')} (+.pdf)")


if __name__ == "__main__":
    main()
