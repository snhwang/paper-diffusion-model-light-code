"""Figure fig:synthglyphs: the eight synthetic voxels of Table tab:synthvox in 3D, the fiber components and the
diffusion signal on the sphere.

Cases and signal model are those of synthetic_needlet.py (build_cases, signal), so the voxels are the ones in the
table. The figure carries no numbers. The descriptor values are in the table, which build_tables.py checks.

Top row: the component diffusion tensors as ellipsoids, semi-axes proportional to the square root of the eigenvalues,
superimposed. Middle row: the voxel's signal S(g)/S0 at b = 1500 as a surface, radius normalized to the column's
maximum, coloured by S/S0 on a common scale. This is the function the SH fit and the needlet coherence read. A single
fiber's signal is low along the fiber and high in a girdle around it.

The signal surfaces are unshaded, so their colour matches the colorbar (viridis carries the value mostly in
lightness, and shading would change it). Each surface is drawn as a translucent back half, then a small x, y, z triad
at the origin, then a translucent front half, with parallels and meridians every 45 degrees. The colorbar shows viridis
as two translucent layers show it on white.

The 3D rendering (component ellipsoids, layered translucent surfaces, globe lines, triad, view) is copied from the
Jensen-gap paper's fig_configurations.py (paper-jensen-gap-revision/revision/analysis, 3 November 2026). Scott decided
that each paper keeps its own copy of that code. The panels differ from that figure on purpose: the eight table voxels
rather than its five, the signal rather than the ADC profile, and no fitted-tensor row.

Writes the figure into the manuscript figures dir (MODELLIGHT_FIGS override). No cohort data needed.
Usage: python figure_scripts/synthetic_glyphs.py
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(BASE))
from synthetic_needlet import build_cases, signal          # noqa: E402  (same repo: the table's voxels)

FIGDIR = Path(os.environ.get("MODELLIGHT_FIGS",
                             REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / "figures"))
matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})
INK = "0.15"
COLORS = ["#c0392b", "#1f5fa8", "#2e8b57"]
B = 1500.0
LMAX = np.sqrt(1.7e-3)                                      # the strong fiber's axial diffusivity sets the ellipsoid scale
LABELS = [("isotropic", "Isotropic"), ("single fiber, weak", "Weak fiber"), ("single fiber, strong", "Strong fiber"),
          ("dispersed fiber", "Dispersed fiber"), ("planar (oblate)", "Planar"), ("crossing 60 deg", r"Crossing $60^\circ$"),
          ("crossing 90 deg", r"Crossing $90^\circ$"), ("three-way crossing", "Three-way")]

# drawing grid (copied from fig_configurations.py)
TH, PH = np.meshgrid(np.linspace(0, np.pi, 41), np.linspace(0, 2 * np.pi, 81), indexing="ij")
GS = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)


def setup(ax):
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.set_axis_off(); ax.view_init(elev=22, azim=-55)


def fa_of(T):
    lam = np.linalg.eigvalsh(T)
    return np.sqrt(1.5 * ((lam - lam.mean()) ** 2).sum() / (lam ** 2).sum())


FAN = 14                                                    # components drawn for a dispersed fiber


def draw_components(ax, tensors, fracs):
    if len(tensors) > len(COLORS):                          # one dispersed population: a fan of weighted draws
        pick = np.random.default_rng(0).choice(len(tensors), FAN, replace=False, p=fracs)
        tensors, cols, alpha = [tensors[i] for i in pick], [COLORS[0]] * FAN, 0.22
    else:
        cols = ["0.6" if fa_of(T) < 1e-6 else COLORS[j] for j, T in enumerate(tensors)]
        alpha = 0.8 if len(tensors) == 1 else 0.5
    for T, col in zip(tensors, cols):
        lam, vec = np.linalg.eigh(T)
        E = GS @ (vec @ np.diag(np.sqrt(lam) / LMAX) @ vec.T).T
        ax.plot_surface(E[..., 0], E[..., 1], E[..., 2], color=col, alpha=alpha, linewidth=0, shade=True, rasterized=True)
    setup(ax)


NORM = plt.Normalize(0.0, 0.7)                              # S/S0 at b = 1500 spans about 0.08-0.64 here
_e, _a = np.radians(22), np.radians(-55)                    # the view of setup()
VIEW = np.array([np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a), np.sin(_e)])
ALPHA = 0.5                                                 # opacity of each layer of a surface
ALPHA_SEEN = 1 - (1 - ALPHA) ** 2                           # a closed surface puts two layers over the page
AXIS_LEN = 0.55                                             # of the column's largest radius


def translucent(im, dpi):
    """Agg filter: make an opaquely rendered half-surface translucent as a whole, so that the overlapping edges of
    its faces cannot show as a lattice. A cap, not a product, because matplotlib applies the filter of a 3D
    collection twice."""
    im = im.copy()
    im[..., 3] = np.minimum(im[..., 3], ALPHA)
    return im, 0, 0


def draw_signal(ax, S, label_axes=False):
    P = (S / S.max())[..., None] * GS
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    flat = np.linalg.norm(n, axis=-1) < 1e-12               # the poles of the grid: use the radial direction
    n[flat] = GS[flat]
    n *= np.sign((n * P).sum(-1, keepdims=True))            # outward, since every profile is star-shaped
    front = n @ VIEW > 0
    ax.computed_zorder = False
    for half, z in ((~front, 1), (front, 3)):
        fc = cm.viridis(NORM(S))
        fc[..., 3] = np.where(half, 1.0, 0.0)
        s = ax.plot_surface(*(P[..., i] for i in range(3)), facecolors=fc, rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False, rasterized=True, zorder=z)
        s.set_agg_filter(translucent)
    # parallels and meridians every 45 degrees (every 10th grid line), split at the silhouette
    grid = [P[i] for i in (10, 20, 30)] + [P[:, j] for j in range(0, 80, 10)]
    fmask = [front[i] for i in (10, 20, 30)] + [front[:, j] for j in range(0, 80, 10)]
    for line, f in zip(grid, fmask):
        for half, z in ((~f, 2), (f, 4)):
            keep = half | np.roll(half, 1) | np.roll(half, -1)   # overlap one point, so the halves meet
            seg = np.where(keep[:, None], line, np.nan)
            ax.plot(*seg.T, color=INK, lw=0.3, alpha=0.4, zorder=z)
    for k, name in enumerate("xyz"):
        tip = np.eye(3)[k] * AXIS_LEN
        ax.plot(*([0, t] for t in tip), color=INK, lw=0.6, zorder=2)
        if label_axes:
            ax.text(*(1.2 * tip), name, fontsize=6, color=INK, ha="center", va="center", zorder=4)
    setup(ax)


def main():
    cases = build_cases()
    fig = plt.figure(figsize=(8.8, 2.4))
    gs = fig.add_gridspec(2, len(LABELS), hspace=0.0, wspace=0.0)
    for c, (case, label) in enumerate(LABELS):
        tensors, fracs = cases[case]
        ax = fig.add_subplot(gs[0, c], projection="3d")
        draw_components(ax, tensors, fracs)
        ax.set_title(label, pad=-4)
        S = signal(GS.reshape(-1, 3), tensors, fracs, B).reshape(GS.shape[:2])
        draw_signal(fig.add_subplot(gs[1, c], projection="3d"), S, label_axes=(c == 0))
    for y, label in ((0.70, "Components"), (0.30, "Signal\n$b=1500$")):
        fig.text(0.105, y, label, rotation=90, ha="center", va="center", multialignment="center", fontsize=8)
    cax = fig.add_axes([0.915, 0.14, 0.008, 0.32])
    seen = cm.viridis(np.linspace(0, 1, 256))                 # viridis as the translucent surfaces show it on white
    seen[:, :3] = ALPHA_SEEN * seen[:, :3] + (1 - ALPHA_SEEN)
    cb = fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=matplotlib.colors.ListedColormap(seen)), cax=cax)
    cb.set_label(r"$S/S_0$", fontsize=6.5); cb.ax.tick_params(labelsize=6, length=2)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "synthetic_glyphs.pdf", dpi=300, bbox_inches="tight")   # surfaces rasterized, text vector
    fig.savefig(FIGDIR / "synthetic_glyphs.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIGDIR / 'synthetic_glyphs.png'} (+.pdf)")


if __name__ == "__main__":
    main()
