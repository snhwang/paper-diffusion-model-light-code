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
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)

FIGDIR = Path(os.environ.get(
    "MODELLIGHT_FIGS",
    REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
CSVOUT = Path(os.environ.get("FIXED_SPECTRUM_CSV",   # a booked run writes under its log and compares this file
                             REPO / "analysis" / "reference_outputs" / PS.name("gamma_fixed_spectrum.csv")))
SYNTH_CSV = REPO / "analysis" / "reference_outputs" / PS.name("synthetic_needlet.csv")   # Table 1 values
N, ORDER, B_VAL = 93, 6, 1500.0
NCOEF = 28                                     # order 6: 1+5+9+13


def figname(f):
    """Figure file name. K mode (needlet kurtosis NK) adds the v2k_ prefix so no v2 figure is overwritten."""
    return PS.name(f) if PS.MEASURE == "K" else f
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
    ni = PS.gamma_maps(sh, mask)
    E = np.array([(c[s] ** 2).sum() for s in BANDS]); Eaniso = E[1:].sum()
    R = float(bp["R_aniso"][0, 0, 0])
    return dict(gamma=PS.to_measure(float(ni["gamma_inv"][0, 0, 0])), R_aniso=R, GFA=np.sqrt(max(R, 0)),   # NK in K mode
                Ege4_frac=(E[2] + E[3]) / Eaniso, H_SH=float(bp["H_SH_bp"][0, 0, 0]))


def synth_range(path=SYNTH_CSV, b=B_VAL):
    """NK range over the anisotropic synthetic voxels of Table 1 at one b (the isotropic voxel has no NK).
    2026-12-19, Scott approved comparing the fixed-spectrum range with this range in the figure."""
    t = pd.read_csv(path)
    v = t.loc[(t["b"] == b) & t["gamma_inv"].notna(), "gamma_inv"]
    if len(v) != 7:
        raise SystemExit(f"STOP: expected 7 anisotropic synthetic voxels at b={b:g}, found {len(v)}")
    return float(v.min()), float(v.max())


def latlon_grid(nth=121, nph=241):
    th = np.linspace(0.0, np.pi, nth); ph = np.linspace(0, 2 * np.pi, nph)
    T, P = np.meshgrid(th, ph, indexing="ij")
    dirs = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    return dirs, (nth, nph)


def view_angles(f, dirs, tilt_deg):
    """Matplotlib (elev, azim) for a view direction tilted `tilt_deg` from the direction where |f - mean|
    peaks (the brightest lobe for the localized profile, the darkest pole for the diffuse one). The profiles
    are antipodally symmetric, so one view shows the whole profile, and the peak is taken in the upper half."""
    k = np.argmax(np.abs(f - f.mean())); a = dirs[k] * (1 if dirs[k, 2] >= 0 else -1)
    up = np.array([0.0, 0.0, 1.0]) - a[2] * a
    up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-6 else np.array([1.0, 0, 0])
    tt = np.deg2rad(tilt_deg); v = np.cos(tt) * a + np.sin(tt) * up
    return np.rad2deg(np.arcsin(np.clip(v[2], -1, 1))), np.rad2deg(np.arctan2(v[1], v[0]))


def sphere_panel(ax, f, dirs, gshape, tilt_deg, title):
    """Draw the profile as colour on the unit sphere (magma, scaled to this profile's own range)."""
    X, Y, Z = (dirs[:, i].reshape(gshape) for i in range(3))
    F = f.reshape(gshape)
    col = plt.get_cmap("magma")((F - F.min()) / (np.ptp(F) or 1.0))
    elev, azim = view_angles(f, dirs, tilt_deg)
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # toward the viewer
    light = v + 0.45 * np.array([0.0, 0.0, 1.0]); light /= np.linalg.norm(light)
    lam = 0.72 + 0.28 * np.clip(X * light[0] + Y * light[1] + Z * light[2], 0, 1)   # soft shading for depth
    col[..., :3] *= lam[..., None]
    ax.plot_surface(X, Y, Z, facecolors=col, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setlim(-0.62, 0.62)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=8.5, pad=-2)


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
    G_ = PS.sym(tex=False)                              # "gamma", or "NK" in K mode
    print(f"seed 90-deg crossing: {G_}={base['gamma']:.3f}")
    print(f"kept {len(keep)} non-negative fixed-spectrum arrangements")
    print(f"{G_} range at ONE fixed spectrum: {gam.min():.3f} .. {gam.max():.3f} (range {np.ptp(gam):.3f})")
    for k in ("R_aniso", "GFA", "Ege4_frac", "H_SH"):
        vals = np.array([d[k] for d in keep])
        print(f"  {k:<10} constant across family: {vals.min():.5f} .. {vals.max():.5f}")

    df = pd.DataFrame([{k: d[k] for k in ("gamma", "R_aniso", "GFA", "Ege4_frac", "H_SH")} for d in keep])
    df.insert(0, "rank", np.arange(len(df)))
    CSVOUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSVOUT, index=False)

    lo, hi = keep[0], keep[-1]
    # 2026-12-05 (Scott: "Can we show this on a sphere?"): the two extreme profiles are drawn on the sphere
    # instead of as latitude-longitude maps. Same profiles, same colour map, each scaled to its own range.
    sy = PS.sym()[1:-1]                                 # \gamma, or \mathrm{NK} in K mode
    if PS.MEASURE == "K":
        # 2026-12-19 (Scott, in Work PM's session: "I agree. remove the bidirectional arrow"). The NK panel sits between
        # the two spheres, the diffuse profile on the left beside the curve's left end and the localized one on the
        # right beside its right end. Each sphere takes one row, so it stays square with its title just above it.
        # Later the same day (Scott: "It looks good. Reducing the white space a little would be nice"): spacer columns
        # replace the even gaps, so the left gap fits the NK axis labels and the right gap is small, and the
        # band-power panel is shorter.
        srange = synth_range()
        print(f"{G_} range over the 7 anisotropic synthetic voxels: {srange[0]:.3f} .. {srange[1]:.3f}")
        fig = plt.figure(figsize=(9.2, 3.9))
        gs = GridSpec(2, 5, width_ratios=[1.0, 0.40, 2.6, 0.08, 1.0], height_ratios=[1.3, 0.75], wspace=0.0, hspace=0.16)
        ax_nk = fig.add_subplot(gs[0, 2])
        ax_bp = fig.add_subplot(gs[1, 2], sharex=ax_nk)
        k_mode_panels(ax_nk, ax_bp, np.arange(1, len(keep) + 1), gam, base, srange)
        spheres = [(gs[0, 0], lo, "diffuse", 50.0), (gs[0, 4], hi, "localized", 22.0)]
    else:
        fig = plt.figure(figsize=(8.8, 4.2))
        gs = GridSpec(2, 3, width_ratios=[2.5, 0.06, 1.0], height_ratios=[1, 1], wspace=0.28, hspace=0.18)
        gamma_mode_panel(fig.add_subplot(gs[:, 0]), np.linspace(0, 1, len(keep)), gam, base)
        spheres = [(gs[0, 2], hi, "localized", 22.0), (gs[1, 2], lo, "diffuse", 50.0)]
    for spec, d, word, tilt in spheres:
        gax = fig.add_subplot(spec, projection="3d")
        sphere_panel(gax, d["c"] @ Bg.T, grid_dirs, gshape, tilt, f"{word}\n${sy}={d['gamma']:.2f}$")
    fig.subplots_adjust(left=0.085, right=0.97, top=0.9, bottom=0.13)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / figname(f"gamma_fixed_spectrum.{ext}"), dpi=600, bbox_inches="tight")
    print(f"\nwrote {CSVOUT}\nwrote {FIGDIR / figname('gamma_fixed_spectrum.png')} (+.pdf)")


def gamma_mode_panel(ax, rank, gam, base):
    """The v2 panel, unchanged: gamma and the band-power descriptors share one axis."""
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


def k_mode_panels(ax_nk, ax_bp, rank, nk, base, srange):
    """K mode (needlet kurtosis NK), two stacked panels. rank is the profile count 1..n, nk sorted ascending.
    2026-12-19, first change (Scott approved, relayed by Work PM). The twin axis is gone, because the NK curve sat on
    the band-power axis and read as a band-power descriptor that rises. NK has its own panel above the three flat
    band-power lines, and the unreferenced "NK spans" label is gone. The gray band is the NK range over the
    anisotropic synthetic voxels of Table 1.
    2026-12-19, second change (Scott: "I agree. remove the bidirectional arrow"). A vertical arrow at one x read as
    one profile carrying the whole range. The arrow and its label are gone. A dot marks each end of the curve with its
    value, in the rounding of the sphere labels, and the horizontal axis says what is counted."""
    i_lo, i_hi = int(np.argmin(nk)), int(np.argmax(nk))
    lo, hi = float(nk[i_lo]), float(nk[i_hi])
    slo, shi = srange
    red = "#c0392b"
    ax_nk.axhspan(slo, shi, color="0.88", lw=0, zorder=0)
    ax_nk.text(0.98, slo + 0.04, f"7 synthetic voxel types, {PS.sym()} {slo:.2f} to {shi:.2f}",
               transform=ax_nk.get_yaxis_transform(), fontsize=7.5, color="0.35", ha="right", va="bottom", zorder=1)
    ax_nk.plot(rank, nk, color=red, lw=2.2, zorder=2)
    ax_nk.plot([rank[i_lo], rank[i_hi]], [lo, hi], "o", color=red, ms=5.5, zorder=3, clip_on=False)
    ax_nk.annotate(f"{lo:.2f}", xy=(rank[i_lo], lo), xytext=(6, -4), textcoords="offset points",
                   ha="left", va="top", fontsize=8.5, color=red)
    ax_nk.annotate(f"{hi:.2f}", xy=(rank[i_hi], hi), xytext=(-7, 0), textcoords="offset points",
                   ha="right", va="center", fontsize=8.5, color=red)
    ax_nk.set_ylim(min(lo, slo) - 0.2, max(hi, shi) + 0.2)
    ax_nk.set_ylabel(f"needlet kurtosis {PS.sym()}")
    ax_nk.set_title(f"At one identical power spectrum, only {PS.sym()} moves", fontsize=10.5, loc="left")
    ax_nk.tick_params(labelbottom=False)
    vals = [(base["R_aniso"], r"$R_{\mathrm{aniso}}$", "#1f5c8b"),
            (base["Ege4_frac"], r"$E_{\ell\geq4}/E_{\mathrm{aniso}}$", "#2f6b3a"),
            (base["H_SH"], r"$H_{\mathrm{SH}}$", "#8a6bbf")]
    for val, lab, col in vals:
        ax_bp.axhline(val, ls="--", lw=1.3, color=col)
        ax_bp.annotate(lab, xy=(0.995, val), xycoords=ax_bp.get_yaxis_transform(), xytext=(0, 3),
                       textcoords="offset points", fontsize=8, va="bottom", ha="right", color=col)
    # From 0, so the axis has a 0 tick. A 1.5% margin past the last profile keeps the near-vertical end of the curve
    # from being clipped at the axes edge (Scott on v5: "the thickness of the red plot as it nears 3.59 and becomes
    # almost vertical is partially covered towards the right").
    ax_bp.set_xlim(0, rank[-1] * 1.015); ax_bp.set_ylim(0, max(v for v, _, _ in vals) * 1.3)
    ax_bp.set_xlabel(f"{len(nk):,} signal profiles with identical band powers, sorted by {PS.sym()}")
    ax_bp.set_ylabel("band-power\ndescriptor value")
    for a in (ax_nk, ax_bp):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)


if __name__ == "__main__":
    main()
