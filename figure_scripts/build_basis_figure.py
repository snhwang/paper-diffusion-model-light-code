"""
Schematic Figure 1 for paper-diffusion-model-light: what the two bases look like.

Top row    - real zonal spherical harmonics Y_l^0 for l = 0, 2, 4, 6
             (the even bands the order-6 fit uses): each is a GLOBAL angular
             pattern, with more sign reversals as the degree l rises.
Bottom row - antipodally-symmetric needlets at coarse / medium / fine scale
             (the gamma_0 / gamma_1 / gamma_2 axes), plus the fine needlet
             steered to an oblique axis: LOCALIZED bumps that tighten with scale
             and can be centred on any direction.

Each function is drawn as a unit sphere whose surface is coloured by the signed
value (red = +, blue = -), the ODF-glyph convention. Rendered with matplotlib
only, so it runs anywhere.

Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): the windows come from paper_setting.py. With
MODELLIGHT_COHORT=v2 (default) the bottom row draws the standard needlets at B = 2.5 (scale 0 holds l = 2 alone, scale 1
is gamma_1, scale 2 is gamma_2) and the figure goes to nmrbiomed_submission/figures_v2. MODELLIGHT_COHORT=v1 draws the
hand-set windows, as before.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from scipy.special import eval_legendre
try:                                   # scipy >= 1.15
    from scipy.special import sph_harm_y
    def _Ylm(l, m, th, ph):
        return sph_harm_y(l, m, th, ph)
except ImportError:                    # older scipy
    from scipy.special import sph_harm
    def _Ylm(l, m, th, ph):
        return sph_harm(m, l, ph, th)

import os
import sys
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C step C4: the windows and the figure folder)
FIGDIR = Path(os.environ.get(
    "MODELLIGHT_FIGS",
    REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
FIGDIR.mkdir(parents=True, exist_ok=True)
OUT = FIGDIR / (PS.name("sh_needlet_basis.png") if PS.MEASURE == "K" else "sh_needlet_basis.png")   # K mode: v2k_

# unit-sphere parametrization
nt, nph = 120, 240
theta = np.linspace(0, np.pi, nt)          # colatitude
phi = np.linspace(0, 2 * np.pi, nph)       # longitude
TH, PH = np.meshgrid(theta, phi, indexing="ij")
X = np.sin(TH) * np.cos(PH)
Y = np.sin(TH) * np.sin(PH)
Z = np.cos(TH)


def sh_zonal(l):
    """Real zonal spherical harmonic Y_l^0 on the grid (already real for m=0)."""
    return np.real(_Ylm(l, 0, TH, PH))


def needlet(weights, axis=(0, 0, 1)):
    """Antipodally-symmetric zonal needlet centred on `axis`:
        psi(x) = sum_l w_l (2l+1)/(4pi) P_l(x . axis),  even l only.
    `weights` maps degree l -> window weight b(l/B^j)."""
    ax = np.array(axis, float)
    ax /= np.linalg.norm(ax)
    cosg = X * ax[0] + Y * ax[1] + Z * ax[2]   # x . axis
    f = np.zeros_like(cosg)
    for l, w in weights.items():
        f += w * (2 * l + 1) / (4 * np.pi) * eval_legendre(l, cosg)
    return f


# The windows the coherence actually uses (sh_needlet_core.needlet_window_function), so the
# figure draws the filters behind gamma_0 / gamma_1 / gamma_2. Until 2026-12-05 this figure
# used illustrative windows (coarse l0 1, l2 0.6; medium l2 0.7, l4 0.7; fine l4 0.6, l6 1)
# that did not match the code.
if PS.TAG == "v1":
    from sh_needlet_core import needlet_window_function
    COARSE, MEDIUM, FINE = ({l: needlet_window_function(l, j) for l in (0, 2, 4, 6)
                             if needlet_window_function(l, j) > 0} for j in range(3))
    NLT_TITLES = [r"needlet, coarse ($\gamma_0$)", r"needlet, medium ($\gamma_1$)", r"needlet, fine ($\gamma_2$)"]
else:
    import invariant_needlet as inv
    PS.check_scales()
    _, _info = inv.standard_needlet_windows(PS.ORDER, PS.WINDOWS["B"])
    COARSE, MEDIUM, FINE = (dict(d["weights"]) for d in _info)
    NLT_TITLES = [r"needlet, $j=0$ ($\ell=2$ only)", r"needlet, $j=1$ ($\gamma_1$)", r"needlet, $j=2$ ($\gamma_2$)"]
    if PS.MEASURE == "K":                       # needlet kurtosis: NK_1 and NK_2 label scales 1 and 2
        NLT_TITLES[1:] = [f"needlet, $j=1$ ({PS.sym(1)})", f"needlet, $j=2$ ({PS.sym(2)})"]

PANELS = [
    ("sh", sh_zonal(0), r"$Y_0^0$  (isotropic)"),
    ("sh", sh_zonal(2), r"$Y_2^0$"),
    ("sh", sh_zonal(4), r"$Y_4^0$"),
    ("sh", sh_zonal(6), r"$Y_6^0$"),
    ("nlt", needlet(COARSE), NLT_TITLES[0]),
    ("nlt", needlet(MEDIUM), NLT_TITLES[1]),
    ("nlt", needlet(FINE), NLT_TITLES[2]),
    ("nlt", needlet(FINE, axis=(1, 0, 1.4)), r"fine needlet, steered"),
]

fig = plt.figure(figsize=(12, 6.6))
# Render each basis function as a RADIUS-DEFORMED glyph: radius = |f| (the
# morphology itself shows the lobe / bump structure), surface coloured by sign
# (red +, blue -), with lambertian shading from the deformed surface normals.
light = np.array([0.35, 0.25, 1.0]); light /= np.linalg.norm(light)


def deformed_glyph(ax, f, title):
    vmax = np.abs(f).max() or 1.0
    r = np.abs(f) / vmax
    xg, yg, zg = r * X, r * Y, r * Z                 # deform the unit sphere by |f|
    # outward normals of the deformed surface, for shading
    xu, xv = np.gradient(xg); yu, yv = np.gradient(yg); zu, zv = np.gradient(zg)
    nx = yu * zv - zu * yv; ny = zu * xv - xu * zv; nz = xu * yv - yu * xv
    nn = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    nx, ny, nz = nx / nn, ny / nn, nz / nn
    s = np.sign(nx * X + ny * Y + nz * Z); s[s == 0] = 1    # orient outward
    nx, ny, nz = nx * s, ny * s, nz * s
    lam = np.clip(0.45 + 0.55 * (nx * light[0] + ny * light[1] + nz * light[2]), 0.28, 1.0)
    sat = np.sign(f) * r ** 0.6
    colors = cm.RdBu_r(Normalize(-1, 1)(sat))
    colors[..., :3] *= lam[..., None]
    ax.plot_surface(xg, yg, zg, facecolors=colors, rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    lim = 0.95
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=18, azim=35)
    ax.set_title(title, fontsize=11, pad=-4)


for k, (kind, f, title) in enumerate(PANELS):
    ax = fig.add_subplot(2, 4, k + 1, projection="3d")
    deformed_glyph(ax, f, title)

fig.text(0.5, 0.975, "Spherical harmonics: global angular patterns",
         ha="center", fontsize=12.5, weight="bold")
fig.text(0.5, 0.485, "Needlets: localized in angular scale and direction",
         ha="center", fontsize=12.5, weight="bold")
fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01,
                    wspace=0.02, hspace=0.26)
fig.savefig(OUT, dpi=600)
print("wrote", OUT)
