"""Needlet-coherence showcase (Figure fig:gammaspec): a fixed-power-spectrum family.

The single-voxel configuration figure (fig:synthvox) is the wrong test for gamma, which
on a single clean voxel reads the localization of the smooth diffusion signal rather than
a sharpened orientation distribution. The test that isolates what gamma alone can see is a
family of angular profiles that share an IDENTICAL SH power spectrum, so R_aniso,
GFA, H_SH, and the degree >= 4 fraction E_{l>=4}/E_aniso are all constant by construction
(each is a function of the per-degree band powers), but differ in how that energy is
ARRANGED on the sphere. We generate the family by mixing the coefficients within each l>=2
band by a random orthogonal rotation, which preserves every band power E_l exactly, and keep
only non-negative profiles (plausible signals). gamma spans most of its cohort dynamic range
across this family while every SH descriptor is pinned, the tangible synthetic proof that
gamma is a fourth-order invariant not determined by the power spectrum.

No cohort data needed. Writes analysis/reference_outputs/gamma_fixed_spectrum.csv and the
figure (MODELLIGHT_FIGS override). Usage: python figure_scripts/gamma_fixed_spectrum.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import sh_needlet_core as core
import invariant_needlet as inv

FIGDIR = Path(os.environ.get(
    "MODELLIGHT_FIGS",
    REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / "figures"))
CSVOUT = REPO / "analysis" / "reference_outputs" / "gamma_fixed_spectrum.csv"
N, ORDER, B_VAL = 93, 6, 1500.0
NCOEF = 28                                     # order 6: 1+5+9+13
ELLS = [0, 2, 4, 6]
OFFS = np.cumsum([0] + [2 * l + 1 for l in ELLS])
BANDS = [slice(OFFS[i], OFFS[i + 1]) for i in range(len(ELLS))]   # l=0,2,4,6


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def prolate(axis, lpar, lperp):
    a = unit(axis)[:, None]; return lperp * np.eye(3) + (lpar - lperp) * (a @ a.T)


def signal(G, tensors, fracs, b):
    return sum(f * np.exp(-b * np.einsum("ij,jk,ik->i", G, T, G)) for T, f in zip(tensors, fracs))


def crossing_sh(G):
    """SH coefficients of a 90-deg two-fiber crossing (core ordering), shape (NCOEF,)."""
    e3 = 1e-3
    S = signal(G, [prolate([1, 0, 0], 1.7 * e3, 0.3 * e3), prolate([0, 1, 0], 1.7 * e3, 0.3 * e3)], [0.5, 0.5], B_VAL)
    dwi = np.zeros((1, 1, 1, N + 1), np.float32); dwi[0, 0, 0, 0] = 1.0; dwi[0, 0, 0, 1:] = S
    bvals = np.array([0.0] + [B_VAL] * N); bvecs = np.column_stack([[0.0, 0.0, 1.0], G.T])
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, np.ones((1, 1, 1), bool), ORDER)
    return sh[0, 0, 0].astype(np.float64)


def scramble(c, rng):
    """Random orthogonal mixing within each l>=2 band: preserves every band power E_l exactly."""
    out = c.copy()
    for s in BANDS[1:]:
        n = s.stop - s.start
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        out[s] = Q @ c[s]
    return out


def descriptors(c):
    sh = c.reshape(1, 1, 1, NCOEF); mask = np.ones((1, 1, 1), bool)
    bp = inv.sh_bandpower_invariants(sh, mask=mask)
    ni = inv.invariant_needlet_descriptors(sh, mask=mask)
    E = np.array([(c[s] ** 2).sum() for s in BANDS]); Eaniso = E[1:].sum()
    R = float(bp["R_aniso"][0, 0, 0])
    return dict(gamma=float(ni["gamma_inv"][0, 0, 0]), R_aniso=R, GFA=np.sqrt(max(R, 0)),
                Ege4_frac=(E[2] + E[3]) / Eaniso, H_SH=float(bp["H_SH_bp"][0, 0, 0]))


def latlon_grid(nth=64, nph=128):
    th = np.linspace(0.01, np.pi - 0.01, nth); ph = np.linspace(0, 2 * np.pi, nph)
    T, P = np.meshgrid(th, ph, indexing="ij")
    dirs = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    return dirs, (nth, nph)


def main():
    rng = np.random.default_rng(7)
    G = fib(N)
    c0 = crossing_sh(G)
    base = descriptors(c0)
    dense = fib(2000); Bd = inv._real_sh_basis(dense, ORDER).astype(np.float64)   # for non-neg check
    grid_dirs, gshape = latlon_grid(); Bg = inv._real_sh_basis(grid_dirs, ORDER).astype(np.float64)

    keep = []
    for _ in range(4000):
        c = scramble(c0, rng)
        if (c @ Bd.T).min() < -0.01 * abs(c[0]):        # reject implausible (negative) profiles
            continue
        d = descriptors(c); d["c"] = c
        keep.append(d)
    keep.sort(key=lambda d: d["gamma"])
    gam = np.array([d["gamma"] for d in keep])
    print(f"seed 90-deg crossing: gamma={base['gamma']:.3f}")
    print(f"kept {len(keep)} non-negative fixed-spectrum arrangements")
    print(f"gamma range at ONE fixed spectrum: {gam.min():.3f} .. {gam.max():.3f} (range {np.ptp(gam):.3f})")
    for k in ("R_aniso", "GFA", "Ege4_frac", "H_SH"):
        vals = np.array([d[k] for d in keep])
        print(f"  {k:<10} constant across family: {vals.min():.5f} .. {vals.max():.5f}")

    df = pd.DataFrame([{k: d[k] for k in ("gamma", "R_aniso", "GFA", "Ege4_frac", "H_SH")} for d in keep])
    df.insert(0, "rank", np.arange(len(df)))
    CSVOUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSVOUT, index=False)

    lo, hi = keep[0], keep[-1]
    rank = np.linspace(0, 1, len(keep))
    fig = plt.figure(figsize=(8.8, 4.2))
    gs = GridSpec(2, 3, width_ratios=[2.5, 0.06, 1.0], height_ratios=[1, 1], wspace=0.28, hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(rank, gam, color="#c0392b", lw=2.2, label=r"needlet coherence $\gamma$")
    for val, lab, col in [(base["R_aniso"], r"$R_{\mathrm{aniso}}$", "#1f5c8b"),
                          (base["Ege4_frac"], r"$E_{\ell\geq4}/E_{\mathrm{aniso}}$", "#2f6b3a"),
                          (base["H_SH"], r"$H_{\mathrm{SH}}$", "#8a6bbf")]:
        ax.axhline(val, ls="--", lw=1.3, color=col)
        ax.text(1.005, val, lab, transform=ax.get_yaxis_transform(), fontsize=8, va="center", color=col)
    ax.set_xlim(0, 1); ax.set_ylim(0, max(gam.max(), base["H_SH"]) * 1.12)
    ax.set_xlabel("fixed-spectrum arrangement (sorted by $\\gamma$)")
    ax.set_ylabel("descriptor value")
    ax.set_title("At one identical power spectrum, only $\\gamma$ moves", fontsize=10.5, loc="left")
    ax.annotate("", xy=(0.12, gam.min()), xytext=(0.12, gam.max()),
                arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.1))
    ax.text(0.14, (gam.min() + gam.max()) / 2, f"$\\gamma$ spans\n{np.ptp(gam):.2f}", fontsize=8, color="#c0392b", va="center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    for r, (d, tag) in enumerate([(hi, f"localized\n$\\gamma={hi['gamma']:.2f}$"),
                                  (lo, f"diffuse\n$\\gamma={lo['gamma']:.2f}$")]):
        gax = fig.add_subplot(gs[r, 2])
        f = (d["c"] @ Bg.T).reshape(gshape)
        gax.imshow(f, cmap="magma", aspect="auto", origin="lower", extent=[0, 360, 0, 180])
        gax.set_xticks([0, 180, 360]); gax.set_yticks([0, 90, 180])
        gax.tick_params(labelsize=7, length=2)
        gax.set_ylabel("polar angle (deg)", fontsize=7.5)
        if r == 1:
            gax.set_xlabel("azimuth (deg)", fontsize=7.5)
        else:
            gax.set_xticklabels([])
        gax.set_title(tag, fontsize=8.5)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.9, bottom=0.13)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"gamma_fixed_spectrum.{ext}", dpi=300, bbox_inches="tight")
    print(f"\nwrote {CSVOUT}\nwrote {FIGDIR/'gamma_fixed_spectrum.png'} (+.pdf)")


if __name__ == "__main__":
    main()
