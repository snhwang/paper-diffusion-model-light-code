"""Figures for the aging-mechanism and crossing-count simulations.

aging_mechanisms.{png,pdf}   (a) relative change of FA, MD, R_aniso, and gamma_avg per unit of each elementary
                             aging change (region mixture, b = 1500, b0 SNR 30); (b) fraction of the cohort's
                             per-decade change reproduced by the fitted mix of changes, with and without loss
                             of a secondary fiber population (CR_all, SCR, PCR, b = 1500, SNR 30).
crossing_count.{png,pdf}     gamma_avg, gamma_2, and FA against the number of equal fiber populations, noise-free
                             and at b0 SNR 30 (mean and SD over random arrangements), both shells.
Reads analysis/reference_outputs/aging_sim_{jacobian,fit}.csv and crossing_count_sim.csv (written by
aging_mechanism_sim.py and crossing_count_sim.py). Writes to MODELLIGHT_FIGS (default: the sibling
manuscript's figures folder).
Usage: python figure_scripts/build_mechanism_figs.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C step C4: cohort, gamma and file names)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
REF = REPO / "analysis" / "reference_outputs"
FIGDIR = Path(os.environ.get("MODELLIGHT_FIGS",
                             REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
BLUE, ORANGE = "#2a78d6", "#eb6834"           # categorical slots 1 and 2 (validated pair)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
CHANGE_LABEL = {"diffusivity": "diffusivity +5%", "radial": "radial diffusivity +10%",
                "axial": "axial diffusivity −5%", "dispersion": "dispersion (κ 64→32)",
                "free water": "free water +5 points", "crossing loss": "secondary fibers −5 points"}
DESC_LABEL = {"FA": "FA", "MD": "MD", "R_aniso": r"$R_{\mathrm{aniso}}$", "H_SH": r"$H_{\mathrm{SH}}$",
              "gamma_avg": r"$\gamma_{\mathrm{avg}}$"}
GAMMA2_LABEL = r"$\gamma_2$ (fine scale)"
if PS.MEASURE == "K":
    # K mode (needlet kurtosis NK): the simulation outputs read here already hold NK in their gamma-named columns
    # (aging_mechanism_sim.py and crossing_count_sim.py convert), so only labels and file names change.
    DESC_LABEL["gamma_avg"] = PS.sym()
    GAMMA2_LABEL = f"{PS.sym(2)} (fine scale)"


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    stem = PS.name(name) if PS.MEASURE == "K" else name     # K mode: v2k_, so no v2 figure is overwritten
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGDIR / f"{stem}.png")


def mechanisms():
    J = pd.read_csv(REF / PS.name("aging_sim_jacobian.csv"))
    J = J[(J.arch == "region") & (J.b == 1500) & (J.noise == "SNR30") & (J.change != "SNR rise")]
    J = J.assign(rel=100 * J.delta / J.base)
    F = pd.read_csv(REF / PS.name("aging_sim_fit.csv"))
    F = F[(F.b == 1500) & (F.noise == "SNR30") & F.without.isin(["-", "crossing loss"])]
    changes = list(CHANGE_LABEL)
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.6, wspace=0.12)
    for i, d in enumerate(["FA", "MD", "R_aniso", "gamma_avg"]):
        ax = fig.add_subplot(gs[0, i])
        v = J[J.desc == d].set_index("change").rel.reindex(changes)
        y = np.arange(len(changes))[::-1]
        ax.barh(y, v.values, height=0.62, color=BLUE)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([CHANGE_LABEL[c] for c in changes] if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(DESC_LABEL[d], fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        lim = max(abs(v).max() * 1.15, 0.5)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("relative change (%)")
    fig.text(0.07, 0.955, "a", fontsize=13, weight="bold")
    targets = ["FA", "MD", "R_aniso", "H_SH", "gamma_avg"]
    for i, roi in enumerate(["CR_all", "SCR", "PCR"]):
        ax = fig.add_subplot(gs[1, i])
        x = np.arange(len(targets))
        for k, (w, lab, col) in enumerate([("-", "all changes", BLUE), ("crossing loss", "without secondary-fiber loss", ORANGE)]):
            r = F[(F.ROI == roi) & (F.without == w)].iloc[0]
            frac = [r[f"fit_{t}"] / r[f"obs_{t}"] for t in targets]
            ax.bar(x + (k - 0.5) * 0.36, frac, width=0.34, color=col, label=lab)
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(x); ax.set_xticklabels([DESC_LABEL[t] for t in targets])
        ax.set_ylim(0, 1.4)
        ax.set_title({"CR_all": "corona radiata", "SCR": "superior CR", "PCR": "posterior CR"}[roi], fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("fraction of observed\nper-decade change")
        else:
            ax.set_yticklabels([])
    h, l = ax.get_legend_handles_labels()
    lax = fig.add_subplot(gs[1, 3]); lax.axis("off")
    lax.legend(h, l, loc="center left", frameon=False, fontsize=10, title="fitted mix of changes", title_fontsize=10)
    fig.text(0.07, 0.47, "b", fontsize=13, weight="bold")
    save(fig, "aging_mechanisms")


def crossing_count():
    D = pd.read_csv(REF / PS.name("crossing_count_sim.csv"))
    D = D[D.arrangement != "spread"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for row, b in enumerate((1500, 3000)):
        for col, (d, lab) in enumerate([("gamma_avg", DESC_LABEL["gamma_avg"]), ("gamma_2", GAMMA2_LABEL),
                                        ("FA", "FA")]):
            ax = axes[row, col]
            for noise, name, c, mk in (("none", "noise-free", BLUE, "o"), ("SNR30", "b0 SNR 30", ORANGE, "s")):
                m, s = PS.mean_sd(D[(D.b == b) & (D.noise == noise)], ["K"], [d])   # K mode: NK of mean gamma
                m, s = m[d], s[d]
                ax.fill_between(m.index, m - s, m + s, color=c, alpha=0.15, lw=0)
                ax.plot(m.index, m.values, color=c, lw=2, marker=mk, ms=6, label=name)
            ax.set_title(f"{lab}, b = {b:,}", fontsize=10.5, color=INK)
            ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
            if row == 1:
                ax.set_xlabel("number of fiber populations")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "crossing_count")


if __name__ == "__main__":
    mechanisms()
    crossing_count()
