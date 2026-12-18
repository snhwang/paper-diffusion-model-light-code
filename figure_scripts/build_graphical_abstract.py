"""
Graphical abstract for paper-diffusion-model-light (NMR in Biomedicine).

NMR in Biomed requires ONE figure that fits within 50 mm x 60 mm and is fully
legible at that size. We render at exactly that physical size (portrait) with
large relative fonts so nothing is lost when the journal places it in the TOC.

Content: a compact method strip (SH + needlet decomposition -> rotation-invariant
entropy and kurtosis scalars) above the headline result (needlet kurtosis NK vs age
in superior corona radiata, adjusted r ~ -0.5, supplementing the tensor). In NK mode
(PS.MEASURE == "K") the region file holds NK in the gamma_inv column, so the plotting
code below keeps the old column names. Reads the V1 region table HCP/v1_regions_b1500.csv (analysis/v1_analysis.py).
Writes graphical_abstract.{png,pdf} to MODELLIGHT_FIGS (default: the sibling
paper-diffusion-model-light/nmrbiomed_submission/figures).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from numpy.linalg import lstsq
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C step C4: cohort, gamma and file names)


BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))                # HCP/ lives under here
OUT = Path(os.environ.get("MODELLIGHT_FIGS",
                          BASE.parent.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))

# V1 cohort region table (analysis/v1_analysis.py): integral-form needlet coherence gamma_inv
# (renamed to gamma_avg_mean for the plotting code below). The reported r uses the same full
# adjustment as the manuscript (sex + site + motion + outlier fraction).
df = pd.read_csv(DATA / "HCP" / PS.name("v1_regions_b1500.csv"))
df = df.rename(columns={"gamma_inv": "gamma_avg_mean", "sexn": "sex_n", "motion_rel": "avg_rel_motion"})
RHS = "sex_n + C(site) + avg_rel_motion + outlier_frac"


def presid(sub, y, rhs):
    return smf.ols(f"{y} ~ {rhs}", data=sub).fit().resid.to_numpy()


scr = df[df.ROI == "SCR"][["Subject_ID", "age", "sex_n", "site", "avg_rel_motion", "outlier_frac", "gamma_avg_mean"]].dropna(
).drop_duplicates("Subject_ID")
r_adj = stats.pearsonr(presid(scr, "age", RHS),
                       presid(scr, "gamma_avg_mean", RHS))[0]
n = len(scr)

# --- figure sized to 50 mm x 60 mm (portrait), high dpi ---
MM = 1 / 25.4
fig = plt.figure(figsize=(50 * MM, 60 * MM), dpi=600)
gs = gridspec.GridSpec(1, 1, left=0.20, right=0.97, top=0.62, bottom=0.115)

# ---- top: 3-stage method flow (signal -> coefficients -> scalars), full figure width ----
axm = fig.add_axes([0.0, 0.66, 1.0, 0.33]); axm.axis("off"); axm.set_xlim(0, 1); axm.set_ylim(0, 1)
yc = 0.62
# small directional (dODF-like) glyph = the diffusion signal
th = np.linspace(0, 2 * np.pi, 200)
rr = 0.30 + 0.70 * np.abs(np.cos(th))               # 2-lobe directional motif
axm.fill(0.07 + 0.055 * rr * np.cos(th), yc + 0.20 * rr * np.sin(th),
         color="#2166ac", alpha=0.85, lw=0)
axm.annotate("", xy=(0.215, yc), xytext=(0.14, yc),
             arrowprops=dict(arrowstyle="-|>", color="0.4", lw=1.0))
axm.text(0.415, yc, "SH + needlet\ncoefficients", ha="center", va="center",
         fontsize=5.4, fontweight="bold", color="#0b3d6b", linespacing=0.95)
axm.annotate("", xy=(0.685, yc), xytext=(0.615, yc),
             arrowprops=dict(arrowstyle="-|>", color="0.4", lw=1.0))
axm.text(0.845, yc, "entropy &\nkurtosis" if PS.MEASURE == "K" else "entropy &\ncoherence", ha="center", va="center",
         fontsize=5.4, fontweight="bold", color="#0b3d6b", linespacing=0.95)
axm.text(0.5, 0.12, r"rotation-invariant $\cdot$ no compartment model",
         ha="center", va="center", fontsize=4.9, color="0.3")

# ---- bottom: headline scatter ----
ax = fig.add_subplot(gs[0])
ax.scatter(scr["age"], scr["gamma_avg_mean"], s=1.2, alpha=0.28,
           color="#4575b4", edgecolors="none", rasterized=True)
sl, ic, *_ = stats.linregress(scr["age"], scr["gamma_avg_mean"])[:4] + (0,)
xs = np.array([scr["age"].min(), scr["age"].max()])
ax.plot(xs, ic + sl * xs, color="#d73027", lw=1.6)
ax.set_xlabel("age (years)", fontsize=6.2, labelpad=1.5)
ax.set_ylabel(f"needlet kurtosis {PS.sym()}" if PS.MEASURE == "K" else r"needlet coherence $\gamma$",
              fontsize=6.2, labelpad=1.5)            # K mode: the region file already holds NK
ax.tick_params(labelsize=5.2, length=2, pad=1.5)
ax.text(0.03, 0.05, f"$r = {r_adj:+.2f}$", transform=ax.transAxes,
        fontsize=7.2, fontweight="bold", color="#b2182b", va="bottom")
ax.text(0.97, 0.96, f"superior corona radiata\n$N$ = {n:,}; distinct from FA",
        transform=ax.transAxes, fontsize=4.9, ha="right", va="top", color="0.25",
        linespacing=1.0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

OUT.mkdir(parents=True, exist_ok=True)
STEM = PS.name("graphical_abstract") if PS.MEASURE == "K" else "graphical_abstract"   # K mode: v2k_
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=600,
                bbox_inches="tight", pad_inches=0.01)
plt.close(fig)
print(f"{'NK' if PS.MEASURE == 'K' else 'gamma_avg'} SCR adjusted r = {r_adj:+.3f}  (N={n})")
print("wrote", OUT / f"{STEM}.png", "and .pdf")
