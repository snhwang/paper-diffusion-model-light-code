"""
Regenerate the model-light HCP-Aging figures (fig1-4) from the sex-adjusted
full-model ROI results.
  fig1: primary-test forest (partial r, 95% Fisher CI)
  fig2: metric x ROI heatmap, b1500 (* primary/Bonferroni, bold BH-FDR, boxed primary)
  fig3: SCR per-subject scatter for the composite-primary metrics
  fig4: metric x ROI heatmap, b3000

Data root: MODELLIGHT_DATA env var (default: repo root); its HCP/ subfolder must
hold roi_age_fullmodel_b{1500,3000}.csv (from analysis/roi_age_fullmodel.py) and
cr_metrics_long_b1500_n1379.csv. Figures are written to MODELLIGHT_FIGS (default:
repo-root/figures/) and, as a convenience, also copied into a sibling
paper-diffusion-model-light/ checkout if one is present.
"""
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numpy.linalg import lstsq
from scipy import stats
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MODELLIGHT_DATA", BASE.parent))       # HCP/ lives under here
FIGDIR = Path(os.environ.get("MODELLIGHT_FIGS", BASE.parent / "figures"))
FIGDIR.mkdir(parents=True, exist_ok=True)
d = {1500: pd.read_csv(DATA / "HCP" / "roi_age_fullmodel_b1500.csv"),
     3000: pd.read_csv(DATA / "HCP" / "roi_age_fullmodel_b3000.csv")}

ROWS = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI", "H_W", "H_scale",
        "gamma_avg", "gamma_scale0", "gamma_scale1", "gamma_scale2", "PR_pos_avg"]
COLS = ["ACR", "SCR", "PCR", "CR_all", "Genu", "Body", "Splenium"]
PRIMARIES = [("R_aniso", "CR_all"), ("H_SH", "CR_all"),
             ("gamma_avg", "CR_all"), ("gamma_avg", "SCR")]
LBL = {"gamma_avg": r"$\gamma_{\mathrm{avg}}$", "gamma_scale0": r"$\gamma_0$",
       "gamma_scale1": r"$\gamma_1$", "gamma_scale2": r"$\gamma_2$",
       "R_aniso": r"$R_{\mathrm{aniso}}$", "H_SH": r"$H_{\mathrm{SH}}$",
       "H_aniso": r"$H_{\mathrm{aniso}}$", "H_W": r"$H_W$", "H_scale": r"$H_{\mathrm{scale}}$",
       "PR_pos_avg": r"$\overline{\mathrm{PR}}_{\mathrm{pos}}$",
       "CDCI": r"$\mathrm{CDCI}_{\mathrm{SH}}$", "FA": "FA"}


def fisher_ci(r, n, k=1):
    z = np.arctanh(r); se = 1.0 / np.sqrt(n - 2 - k)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(adj, 0, 1)


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = lstsq(Xc, y, rcond=None)
    return y - Xc @ b


# ---- fig1: primary forest ----
fig, ax = plt.subplots(figsize=(7, 3.2))
labs = []
for i, (m, roi) in enumerate(PRIMARIES):
    row = d[1500][(d[1500].metric == m) & (d[1500].roi == roi)].iloc[0]
    r = row.r_adj; lo, hi = fisher_ci(r, int(row.n))
    ax.errorbar(r, i, xerr=[[r - lo], [hi - r]], fmt="o", color="#2166ac", capsize=3, ms=8)
    labs.append(LBL.get(m, m) + (r"  $\times$ SCR" if roi == "SCR" else r"  $\times$ CR$_{\mathrm{all}}$"))
ax.axvline(0, color="0.7", lw=1, ls="--")
ax.set_yticks(range(len(PRIMARIES))); ax.set_yticklabels(labs); ax.invert_yaxis()
ax.set_xlabel("partial $r$ with age (adjusted for sex)")
ax.set_title("Pre-specified primary tests  (N=1,379, Bonferroni $\\alpha$=0.0125)", fontsize=10)
fig.tight_layout(); fig.savefig(FIGDIR / "hcpaging_fig1.png", dpi=150); plt.close(fig)


def grid_fig(shell, fname, title):
    df = d[shell]
    R = df.pivot(index="metric", columns="roi", values="r_adj").reindex(ROWS)[COLS]
    P = df.pivot(index="metric", columns="roi", values="p_adj").reindex(ROWS)[COLS]
    flat, idx = [], []
    for i, m in enumerate(ROWS):
        for j, c in enumerate(COLS):
            if (m, c) not in PRIMARIES and not pd.isna(P.loc[m, c]):
                flat.append(P.loc[m, c]); idx.append((i, j))
    q = bh_fdr(flat) if flat else []
    qsig = {idx[k]: q[k] < 0.05 for k in range(len(idx))}
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(R.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, rotation=40, ha="right")
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([LBL.get(m, m) for m in ROWS])
    for i, m in enumerate(ROWS):
        for j, c in enumerate(COLS):
            r = R.loc[m, c]
            if pd.isna(r):
                continue
            prim = (m, c) in PRIMARIES
            ax.text(j, i, f"{r:+.2f}{'*' if prim else ''}", ha="center", va="center",
                    fontsize=7.5, fontweight="bold" if (prim or qsig.get((i, j))) else "normal",
                    color="white" if abs(r) > 0.4 else "black")
            if prim:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="k", lw=2))
    ax.set_title(title, fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("partial $r$ with age")
    fig.tight_layout(); fig.savefig(FIGDIR / fname, dpi=150); plt.close(fig)


grid_fig(1500, "hcpaging_fig2.png",
         "Metric $\\times$ ROI age correlation (sex-adjusted), $b$=1500\n"
         "* primary (Bonferroni); bold = BH-FDR $q<0.05$; boxed = pre-specified primary")
grid_fig(3000, "hcpaging_fig4.png",
         "Metric $\\times$ ROI age correlation (sex-adjusted), $b$=3000  (same conventions)")

# ---- fig3: SCR per-subject scatter ----
cm = pd.read_csv(DATA / "HCP" / "cr_metrics_long_b1500_n1379.csv")
cm["age"] = pd.to_numeric(cm["Age"].astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
cm["sex_n"] = (cm["Sex"].astype(str).str.upper().str[0] == "M").astype(float)
scr = cm[cm["ROI"] == "SCR"].drop_duplicates("Subject_ID")
PANELS = [("gamma_avg_mean", LBL["gamma_avg"]), ("gamma_scale0_mean", LBL["gamma_scale0"]),
          ("gamma_scale1_mean", LBL["gamma_scale1"]), ("R_aniso_mean", LBL["R_aniso"]),
          ("H_SH_mean", LBL["H_SH"]), ("FA_mean", "FA")]
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, (col, lab) in zip(axes.ravel(), PANELS):
    sub = scr[["age", "sex_n", col]].dropna()
    ax.scatter(sub["age"], sub[col], s=5, alpha=0.25, color="#4575b4")
    rr = d[1500][(d[1500].metric == col.replace("_mean", "")) & (d[1500].roi == "SCR")]
    r = float(rr.r_adj.iloc[0]) if len(rr) else float("nan")   # fully-adjusted partial r
    sl, ic, *_ = stats.linregress(sub["age"], sub[col])
    xs = np.array([sub["age"].min(), sub["age"].max()])
    ax.plot(xs, ic + sl * xs, color="#d73027", lw=2)
    ax.set_title(f"{lab}   ($r={r:+.2f}$)", fontsize=10)
    ax.set_xlabel("age"); ax.set_ylabel(lab)
fig.suptitle("Per-subject SCR scatter, $b$=1500 (N=1,379; partial $r$ adjusted for sex)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(FIGDIR / "hcpaging_fig3.png", dpi=150); plt.close(fig)

print("wrote hcpaging_fig1-4 to", FIGDIR)
# convenience: also copy into a sibling manuscript checkout if one is present
for sib in (BASE.parent.parent / "paper-diffusion-model-light" / "figures",
            BASE.parent.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / "figures"):
    if sib.is_dir():
        for f in ("hcpaging_fig1.png", "hcpaging_fig2.png", "hcpaging_fig3.png", "hcpaging_fig4.png"):
            shutil.copy2(FIGDIR / f, sib / f)
        print("  copied to", sib)

print("saved hcpaging_fig1-4 to", FIGDIR)
