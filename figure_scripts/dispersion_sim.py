"""Orientation-dispersion / configuration sweep (Figure fig:dispersion). Three ways to
lower FA: (a) fanning a coherent fiber (Watson dispersion), (b) losing single-fiber
anisotropy (lambda_par -> lambda_perp), (c) adding a second crossing fiber. FA drops in
all three and cannot tell them apart. The model-light SH degree->=4 fraction separates
the crossing (rising) from the two single-fiber changes (falling, and overlapping each
other). Shows the framework reads fiber configuration versus anisotropy magnitude, which
FA conflates, and honestly does not separate dispersion from anisotropy loss.

No cohort data needed. Writes analysis/reference_outputs/dispersion_sim_{disp,aniso,cross}.csv
and the figure (MODELLIGHT_FIGS override). Usage: python figure_scripts/dispersion_sim.py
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
REF = REPO / "analysis" / "reference_outputs"
N, B_VAL, ORDER, NDISP = 93, 1500.0, 6, 3000


def figname(f):
    """Figure file name. K mode (needlet kurtosis NK) adds the v2k_ prefix so no v2 figure is overwritten."""
    return PS.name(f) if PS.MEASURE == "K" else f


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def watson_signal(G, mu, kappa, lpar, lperp, ndir=NDISP):
    dirs = fib(ndir); w = np.exp(kappa * (dirs @ mu) ** 2); w /= w.sum()
    gn2 = (G @ dirs.T) ** 2; adc = lperp + (lpar - lperp) * gn2
    return (np.exp(-B_VAL * adc) * w).sum(1)


def fa_of(G, S):
    D = -np.log(np.clip(S, 1e-9, None)) / B_VAL
    X = np.column_stack([G[:, 0] ** 2, G[:, 1] ** 2, G[:, 2] ** 2,
                         2 * G[:, 0] * G[:, 1], 2 * G[:, 0] * G[:, 2], 2 * G[:, 1] * G[:, 2]])
    t, *_ = np.linalg.lstsq(X, D, rcond=None)
    T = np.array([[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]])
    lam = np.linalg.eigvalsh(T); m = lam.mean()
    return np.sqrt(1.5 * ((lam - m) ** 2).sum() / max((lam ** 2).sum(), 1e-30))


def band_powers(sh):
    c2 = sh.astype(np.float64) ** 2; out, s = [], 0
    for ell in range(0, ORDER + 1, 2):
        n = 2 * ell + 1; out.append(c2[..., s:s + n].sum(-1)); s += n
    return np.stack(out, -1)


def descriptors(G, S):
    dwi = np.zeros((1, 1, 1, N + 1), np.float32); dwi[0, 0, 0, 0] = 1.0; dwi[0, 0, 0, 1:] = S
    bvals = np.array([0.0] + [B_VAL] * N); bvecs = np.column_stack([[0.0, 0.0, 1.0], G.T])
    mask = np.ones((1, 1, 1), bool)
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, mask, ORDER)
    bp = inv.sh_bandpower_invariants(sh, mask=mask); ni = PS.gamma_maps(sh, mask)
    E = band_powers(sh)[0, 0, 0]; Eaniso = max(E[1:].sum(), 1e-30)
    return dict(FA=fa_of(G, S), R_aniso=float(bp["R_aniso"][0, 0, 0]),
                H_SH=float(bp["H_SH_bp"][0, 0, 0]), Ege4_frac=(E[2] + E[3]) / Eaniso,
                gamma_inv=PS.to_measure(float(ni["gamma_inv"][0, 0, 0])),   # NK in K mode
                n_lobes=1.0 / max(1.0 - float(ni["gamma_inv"][0, 0, 0]), 1e-9))   # 1/(1-gamma)


def main():
    G = fib(N); z = np.array([0., 0., 1.]); xx = np.array([1., 0., 0.])
    disp = [dict(param=k, **descriptors(G, watson_signal(G, z, k, 1.7e-3, 0.3e-3)))
            for k in [512, 64, 32, 16, 8, 4, 2, 1]]
    aniso = [dict(param=lp * 1e3, **descriptors(G, watson_signal(G, z, 512, lp, 0.3e-3)))
             for lp in np.linspace(1.7e-3, 0.5e-3, 8)]
    cross = [dict(param=f2, **descriptors(G, (1 - f2) * watson_signal(G, z, 512, 1.7e-3, 0.3e-3)
                                          + f2 * watson_signal(G, xx, 512, 1.7e-3, 0.3e-3)))
             for f2 in np.linspace(0.0, 0.5, 8)]
    dd, da, dc = pd.DataFrame(disp), pd.DataFrame(aniso), pd.DataFrame(cross)
    REF.mkdir(parents=True, exist_ok=True)
    dd.to_csv(REF / PS.name("dispersion_sim_disp.csv"), index=False)
    da.to_csv(REF / PS.name("dispersion_sim_aniso.csv"), index=False)
    dc.to_csv(REF / PS.name("dispersion_sim_cross.csv"), index=False)
    cols = ["param", "FA", "R_aniso", "Ege4_frac", "gamma_inv", "n_lobes"]
    for name, d in [("DISPERSION", dd), ("ANISOTROPY-LOSS", da), ("CROSSING", dc)]:
        print(f"=== {name} ===\n{d[cols].round(3).to_string(index=False)}\n")

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(dd.FA, dd.Ege4_frac, "o-", color="#4a9d5b", lw=1.6, ms=5, label="single fiber, increasing dispersion (fanning)")
    ax.plot(da.FA, da.Ege4_frac, "s--", color="#8a6bbf", lw=1.6, ms=4, label="single fiber, decreasing anisotropy")
    ax.plot(dc.FA, dc.Ege4_frac, "^-", color="#c0392b", lw=1.8, ms=6, label="two-fiber crossing, increasing second fraction")
    ax.set_xlabel("tensor FA"); ax.set_ylabel(r"model-light $E_{\ell\geq4}/E_{\mathrm{aniso}}$")
    ax.set_xlim(0.82, 0.25); ax.invert_xaxis()
    ax.set_title("At matched FA, only the model-light degree spectrum separates one fiber from two",
                 fontsize=9.5, loc="left")
    ax.annotate("crossing", xy=(0.47, 0.122), xytext=(0.40, 0.10), fontsize=8, color="#c0392b")
    ax.annotate("dispersion and\nanisotropy loss\noverlap", xy=(0.47, 0.005), xytext=(0.40, 0.03),
                fontsize=8, color="0.3", ha="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / figname(f"dispersion.{ext}"), dpi=300, bbox_inches="tight")
    print(f"wrote {FIGDIR / figname('dispersion.png')} (+.pdf) and CSVs -> {REF}")


if __name__ == "__main__":
    main()
