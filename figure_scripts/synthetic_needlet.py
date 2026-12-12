"""Model-light synthetic demonstration (Table tab:synthvox, Figure fig:synthvox):
the seven multi-tensor voxels of the companion identity paper, plus a Watson-dispersed
single fiber with the FA of the 90-degree crossing, read through the
spherical-harmonic / needlet representation instead of the diffusivity-profile
spread/entropy family.

Point: for a crossing the tensor FA and the scalar spread (CV_D) both collapse toward
isotropy. The SH degree->=4 band power and the needlet positional descriptors instead
read the discrete multi-lobe geometry -- structure the rank-2 tensor cannot represent.
The three-way orthogonal crossing is exact: FA=0 (l=2 cancels by symmetry) yet all
anisotropic power at l>=4. Separations sharpen from b=1500 to b=3000.

No cohort data needed (voxels are synthetic). Writes analysis/reference_outputs/
synthetic_needlet.csv and the figure into the manuscript figures dir (override with
MODELLIGHT_FIGS). Usage: python figure_scripts/synthetic_needlet.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent          # figure_scripts/
REPO = BASE.parent                              # paper-diffusion-model-light-code/
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import sh_needlet_core as core
import invariant_needlet as inv
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)

FIGDIR = Path(os.environ.get(
    "MODELLIGHT_FIGS",
    REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
CSVOUT = REPO / "analysis" / "reference_outputs" / PS.name("synthetic_needlet.csv")
N, ORDER = 93, 6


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


def oblate(axis, lplane, lsmall):
    a = unit(axis)[:, None]; return lsmall * (a @ a.T) + lplane * (np.eye(3) - a @ a.T)


def signal(G, tensors, fracs, b):
    """Fraction-weighted multi-tensor SIGNAL S_i (S0=1); D_i = -ln S_i / b."""
    return sum(f * np.exp(-b * np.einsum("ij,jk,ik->i", G, T, G)) for T, f in zip(tensors, fracs))


def fa_of_tensor(T):
    lam = np.linalg.eigvalsh(T); m = lam.mean()
    return np.sqrt(1.5 * ((lam - m) ** 2).sum() / (lam ** 2).sum())


def fit_tensor(G, D):
    X = np.column_stack([G[:, 0] ** 2, G[:, 1] ** 2, G[:, 2] ** 2,
                         2 * G[:, 0] * G[:, 1], 2 * G[:, 0] * G[:, 2], 2 * G[:, 1] * G[:, 2]])
    t, *_ = np.linalg.lstsq(X, D, rcond=None)
    return np.array([[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]])


def band_powers(sh):
    c2 = sh.astype(np.float64) ** 2; out, s = [], 0
    for ell in range(0, ORDER + 1, 2):
        n = 2 * ell + 1; out.append(c2[..., s:s + n].sum(-1)); s += n
    return np.stack(out, -1)  # E0,E2,E4,E6


KAPPA_DISP = 2.92     # Watson concentration that gives the dispersed fiber the 90-degree crossing's FA (0.41)


def watson_fiber(axis, kappa, lpar, lperp, n=3000):
    """A single fiber fanned about `axis`: n strong prolate tensors with Watson weights exp(kappa (u.axis)^2)."""
    dirs = fibonacci_sphere(n); w = np.exp(kappa * (dirs @ unit(axis)) ** 2)
    return [prolate(d, lpar, lperp) for d in dirs], list(w / w.sum())


def build_cases():
    e3 = 1e-3
    c60 = unit([np.cos(np.pi / 3), np.sin(np.pi / 3), 0])
    return {
        "isotropic":            ([prolate([0, 0, 1], 0.8 * e3, 0.8 * e3)], [1.0]),
        "single fiber, weak":   ([prolate([0, 0, 1], 1.0 * e3, 0.7 * e3)], [1.0]),
        "single fiber, strong": ([prolate([0, 0, 1], 1.7 * e3, 0.3 * e3)], [1.0]),
        "dispersed fiber":      watson_fiber([0, 0, 1], KAPPA_DISP, 1.7 * e3, 0.3 * e3),
        "planar (oblate)":      ([oblate([0, 0, 1], 1.2 * e3, 0.3 * e3)], [1.0]),
        "crossing 60 deg":      ([prolate([1, 0, 0], 1.7 * e3, 0.3 * e3), prolate(c60, 1.7 * e3, 0.3 * e3)], [0.5, 0.5]),
        "crossing 90 deg":      ([prolate([1, 0, 0], 1.7 * e3, 0.3 * e3), prolate([0, 1, 0], 1.7 * e3, 0.3 * e3)], [0.5, 0.5]),
        "three-way crossing":   ([prolate([1, 0, 0], 1.7 * e3, 0.3 * e3), prolate([0, 1, 0], 1.7 * e3, 0.3 * e3),
                                  prolate([0, 0, 1], 1.7 * e3, 0.3 * e3)], [1 / 3] * 3),
    }


def main():
    G = fibonacci_sphere(N)
    bvecs = np.column_stack([[0.0, 0.0, 1.0], G.T])   # (3, N+1); b0 dir arbitrary
    mask = np.ones((1, 1, 1), bool)
    cases = build_cases()
    rows = []
    for bval in (1500.0, 3000.0):
        bvals = np.array([0.0] + [bval] * N)
        for name, (tens, fr) in cases.items():
            S = signal(G, tens, fr, bval); D = -np.log(S) / bval
            fa = fa_of_tensor(fit_tensor(G, D))
            Db = D.mean(); cv_d = np.sqrt(D.var()) / Db
            gfa = np.sqrt(N * ((D - Db) ** 2).sum() / ((N - 1) * (D ** 2).sum()))
            dwi = np.zeros((1, 1, 1, N + 1), np.float32); dwi[0, 0, 0, 0] = 1.0; dwi[0, 0, 0, 1:] = S
            sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, mask, ORDER)
            E = band_powers(sh)[0, 0, 0]; Eaniso = E[1:].sum()
            bp = inv.sh_bandpower_invariants(sh, mask=mask)
            ni = PS.gamma_maps(sh, mask)
            R_aniso = float(bp["R_aniso"][0, 0, 0]); org = R_aniso > 1e-3; nan = float("nan")
            rows.append(dict(
                b=int(bval), case=name, FA=fa, CV_D=cv_d, GFA=gfa, R_aniso=R_aniso,
                E2_frac=(E[1] / Eaniso) if org else nan,
                Ege4_frac=((E[2] + E[3]) / Eaniso) if org else nan,
                gamma_inv=PS.to_measure(float(ni["gamma_inv"][0, 0, 0])) if org else nan,   # NK in K mode
                n_lobes_eff=(1.0 / max(1.0 - float(ni["gamma_inv"][0, 0, 0]), 1e-9)) if org else nan,   # 1/(1-gamma)
            ))
    df = pd.DataFrame(rows).set_index(["b", "case"])
    CSVOUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSVOUT)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for bval in (1500, 3000):
        print(f"\n=== b = {bval} ===\n{df.loc[bval].round(3).to_string()}")

    order = ["isotropic", "single fiber, weak", "single fiber, strong", "dispersed fiber", "planar (oblate)",
             "crossing 60 deg", "crossing 90 deg", "three-way crossing"]
    labels = ["iso", "1 fiber\n(weak)", "1 fiber\n(strong)", "1 fiber\n(dispersed)", "planar",
              "cross\n60°", "cross\n90°", "3-way"]

    def series(col):
        v15 = [np.nan_to_num(df.loc[(1500, c), col]) for c in order]
        v30 = [np.nan_to_num(df.loc[(3000, c), col]) for c in order]
        return v15, v30

    # grouped small multiples: one row per taxonomy group, 7 voxels on x, b1500/b3000 paired
    panels = [("FA", "FA"), ("R_aniso", r"$R_{\mathrm{aniso}}$"),
              ("Ege4_frac", r"$E_{\ell\geq4}/E_{\mathrm{aniso}}$"),
              ("n_lobes_eff", PS.sym() if PS.MEASURE == "K" else r"$1/(1-\gamma)$")]   # not a lobe count (review, 2026-11-28)
    c15, c30 = "#a9c7e0", "#1f5c8b"
    x = np.arange(len(order)); w = 0.38
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), sharex=True)
    for ax, (col, ylab) in zip(axes.flat, panels):
        v15, v30 = series(col)
        ax.bar(x - w / 2, v15, w, color=c15, label=r"$b{=}1500$")
        ax.bar(x + w / 2, v30, w, color=c30, label=r"$b{=}3000$")
        ax.set_title(ylab, fontsize=11, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes[1, :]:
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    fig.text(0.008, 0.74, "MAGNITUDE\n(tensor-visible)", rotation=90, va="center", ha="center",
             fontsize=9, weight="bold", color="#555")
    fig.text(0.008, 0.28, "ORGANIZATION\n(not from one tensor)", rotation=90, va="center", ha="center",
             fontsize=9, weight="bold", color="#2f6b3a")
    fig.suptitle("Magnitude descriptors are blind to symmetric crossings. Organization descriptors flag them.",
                 fontsize=10.5, x=0.55, y=0.99)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / figname(f"synthetic_needlet.{ext}"), dpi=600, bbox_inches="tight")
    print(f"\nwrote {CSVOUT}\nwrote {FIGDIR / figname('synthetic_needlet.png')} (+.pdf)")


if __name__ == "__main__":
    main()
