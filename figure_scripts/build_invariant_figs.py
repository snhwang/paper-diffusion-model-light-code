"""Regenerate the model-light HCP-Aging data figures (fig1-4) on the rotation-invariant
descriptors of the V1 cohort, from HCP/v1_regions_b{1500,3000}.csv (written by
analysis/v1_analysis.py), fully adjusted (sex + site + motion + eddy-outlier burden).

  fig1: primary-test forest (partial r, 95% Fisher CI)
  fig2: metric x ROI heatmap, b1500 (* primary/Bonferroni, bold BH-FDR, boxed primary)
  fig3: Figure 6, SCR at b=1500. K mode on the v2 cohort: the line and the 5-knot spline with their bands
        (PLAN_age_shape_v4, read from job 2080's CSVs). Other modes: the per-subject scatter.
  fig4: metric x ROI heatmap, b3000

Writes hcpaging_fig{1,2,3,4}.png to the manuscript figures dir (MODELLIGHT_FIGS env,
default ../paper-diffusion-model-light/nmrbiomed_submission/figures).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent            # figure_scripts/
REPO = BASE.parent                                  # paper-diffusion-model-light-code/
sys.path.insert(0, str(REPO / "analysis"))          # robustness_motion_site
import robustness_motion_site as R  # noqa: E402
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C step C4: cohort, gamma scales and file names)
HCP = Path(os.environ.get("MODELLIGHT_DATA", REPO)) / "HCP"
FIGDIR = Path(os.environ.get("MODELLIGHT_FIGS",
              REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / ("figures" if PS.TAG == "v1" else "figures_v2")))
FIGDIR.mkdir(parents=True, exist_ok=True)

# label -> column in invariant_cohort
ROWS = [("FA", "FA"), ("R_aniso", "R_aniso"), ("H_SH", "H_SH_bp"), ("H_aniso", "H_aniso_bp"),
        ("CDCI", "CDCI_bp"), ("PR_aniso", "PR_aniso_bp"), ("gamma_avg", "gamma_inv")] + [
    (f"gamma_{j}", f"gamma_inv_scale{j}") for j in PS.SCALES]
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
PRIMARIES = [("R_aniso", "CR_all"), ("H_SH", "CR_all"), ("gamma_avg", "CR_all"), ("gamma_avg", "SCR")]
SHOW = {r: ("CR" if r == "CR_all" else r) for r in ROIS}   # display names; CR = whole corona radiata
LBL = {"FA": "FA", "R_aniso": r"$R_{\mathrm{aniso}}$", "H_SH": r"$H_{\mathrm{SH}}$",
       "H_aniso": r"$H_{\mathrm{aniso}}$", "CDCI": r"$\mathrm{CDCI}_{\mathrm{SH}}$",
       "PR_aniso": r"$\mathrm{PR}_{\mathrm{aniso}}$", "gamma_avg": r"$\gamma_{\mathrm{avg}}$",
       "gamma_0": r"$\gamma_0$", "gamma_1": r"$\gamma_1$", "gamma_2": r"$\gamma_2$"}
if PS.MEASURE == "K":
    # K mode (needlet kurtosis): v1_analysis already wrote NK into the gamma-named columns of the region files
    # (paper_setting.region_measure), so only the labels and file names change here.
    LBL.update({"gamma_avg": PS.sym(), **{f"gamma_{j}": PS.sym(j) for j in PS.SCALES}})
FULL = ["sexn", "site", "avg_rel_motion", "outlier_frac"]


def figname(f):
    """Figure file name. K mode (needlet kurtosis NK) adds the v2k_ prefix so no v2 figure is overwritten."""
    return PS.name(f) if PS.MEASURE == "K" else f


def load(shell):
    """V1 cohort region table written by analysis/v1_analysis.py. Site, motion and the eddy
    outlier fraction are already attached and come from the same V1 scan as the descriptors."""
    return pd.read_csv(HCP / PS.name(f"v1_regions_b{shell}.csv")).rename(
        columns={"age": "Age", "motion_rel": "avg_rel_motion"})


def grid(D):
    r = np.full((len(ROWS), len(ROIS)), np.nan)
    p = np.full_like(r, np.nan)
    for i, (_, col) in enumerate(ROWS):
        for j, roi in enumerate(ROIS):
            s = D[D.ROI == roi]
            rr, pp, _ = R.partial_r(s, col, FULL)
            r[i, j], p[i, j] = rr, pp
    q = multipletests(p.ravel(), method="fdr_bh")[1].reshape(p.shape)
    return r, p, q


def heatmap(D, fname, title):
    r, p, q = grid(D)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(ROIS))); ax.set_xticklabels([SHOW[r] for r in ROIS], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([LBL[l] for l, _ in ROWS], fontsize=9)
    prim = {(l, roi) for l, roi in PRIMARIES}
    for i, (lab, _) in enumerate(ROWS):
        for j, roi in enumerate(ROIS):
            txt = f"{r[i,j]:+.2f}"
            star = "*" if (p[i, j] < 0.0125 and (lab, roi) in prim) else ""
            wt = "bold" if q[i, j] < 0.05 else "normal"
            ax.text(j, i, txt + star, ha="center", va="center", fontsize=6.5, fontweight=wt,
                    color="black" if abs(r[i, j]) < 0.4 else "white")
            if (lab, roi) in prim:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="lime", lw=2))
    ax.set_title(title, fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("partial $r$ with age")
    fig.tight_layout(); fig.savefig(FIGDIR / figname(fname), dpi=600); plt.close(fig)


def fisher_ci(r, n, k):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3 - k)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def fig3_scatter(b15):
    """The scatter Figure 6 of the earlier cohorts and modes (kept so their figures reproduce)."""
    # fig3 SCR scatter (age residualized on covariates)
    scr = b15[b15.ROI == "SCR"].dropna(subset=["Age", "avg_rel_motion", "outlier_frac", "site"]).copy()
    Xd = np.column_stack([np.ones(len(scr)), scr.sexn.values, scr.avg_rel_motion.values, scr.outlier_frac.values,
                          *[lv.astype(float) for lv in pd.get_dummies(scr.site, drop_first=True).values.T]])
    age_res = scr.Age.values - Xd @ np.linalg.lstsq(Xd, scr.Age.values, rcond=None)[0]
    PANELS = [("gamma_inv", "gamma_avg")] + [(f"gamma_inv_scale{j}", f"gamma_{j}") for j in PS.SCALES[:2]] + [
              ("R_aniso", "R_aniso"), ("H_SH_bp", "H_SH"), ("FA", "FA")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, (col, lab) in zip(axes.ravel(), PANELS):
        y = scr[col].values - Xd @ np.linalg.lstsq(Xd, scr[col].values, rcond=None)[0]
        r, _ = stats.pearsonr(age_res, y)
        ax.scatter(scr.Age.values, scr[col].values, s=4, alpha=0.25, color="#357")
        ax.set_title(f"{LBL[lab]}   r={r:+.2f}", fontsize=10)
        ax.set_xlabel("age"); ax.tick_params(labelsize=7)
    fig.suptitle(f"Per-subject SCR scatter, $b$=1500 (N={len(scr):,}, partial $r$ adjusted)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(FIGDIR / figname("hcpaging_fig3.png"), dpi=600); plt.close(fig)


def _p_tex(p):
    """p for the panel text, two significant figures as in the paper (6.2e-84 -> 6.2 x 10^-84)."""
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def fig6_age_shape(path, tol=1e-8):
    """Figure 6 in K mode on the v2 cohort (hcpaging_fig3.png). PLAN_age_shape_v4 (paper repo, sha256 e380936c), Scott
    2026-12-13: "yes. use the new fig." SCR at b = 1500, one panel per metric. The dashed line is the linear fit L and
    the solid curve the 5-knot restricted cubic spline S, each with its exact 95% band, and S is drawn thick where its
    simultaneous 95% slope band excludes zero. Points are participants, adjusted to the covariate means by S's covariate
    part. Every curve, band, r, p and curvature p is read from job 2080's CSVs (run on ws, copied to
    analysis/reference_outputs/age_shape_v4_{cells,curves}.csv, or AGE_SHAPE_V4_DIR for a made-up-data test). Only S's
    covariate part is refit here, and S's refit curve must match the CSV's to tol in SD units, else exit 3 and no file
    is written."""
    import age_shape_v4 as A4
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    V2 = A4.V2
    ref = Path(os.environ.get("AGE_SHAPE_V4_DIR", REPO / "analysis" / "reference_outputs"))
    cells = pd.read_csv(ref / "age_shape_v4_cells.csv", float_precision="round_trip")
    curves = pd.read_csv(ref / "age_shape_v4_curves.csv", float_precision="round_trip")
    cl = cells[(cells.shell == 1500) & (cells.roi == "SCR")].set_index("metric")
    cv = curves[(curves.shell == 1500) & (curves.roi == "SCR")]
    cols = [c for c, _ in A4.METRICS]
    s = V2.load(HCP, 1500)
    s = s[s.ROI == "SCR"].reset_index(drop=True)
    Y = s[cols].to_numpy(float)
    Rg = A4.RegionS(s["Age"].to_numpy(float), V2.covmat(s), s["site"])
    full = Rg.fit(np.arange(Rg.n), Y)
    worst = 0.0
    for j, col in enumerate(cols):
        u = cv[cv.metric == col].sort_values("age")
        if int(cl.loc[col, "n"]) != Rg.n or len(u) != len(Rg.grid) or not np.allclose(u.age.to_numpy(), Rg.grid):
            print(f"STOP: Figure 6 rows or ages differ from the CSV for {col}. No figure written.")
            raise SystemExit(3)
        worst = max(worst, float(np.max(np.abs(Rg.XSg @ full["bS"][:, j] - u.S_fit.to_numpy())) / full["sd"][j]))
    print(f"Figure 6: n {Rg.n}, S refit against the CSV, largest difference {worst:.1e} SD (tolerance {tol:g})")
    if not worst <= tol:
        print("STOP: S's refit does not match the CSV. No figure written.")
        raise SystemExit(3)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    Cz = Rg.X0[:, 1:]
    for j, (ax, (col, lab)) in enumerate(zip(axes.ravel(), A4.METRICS)):
        c, u = cl.loc[col], cv[cv.metric == col].sort_values("age")
        g = u.age.to_numpy()
        yadj = Y[:, j] - Cz @ full["bS"][1:Rg.k, j]
        ax.scatter(Rg.age, yadj, s=4, alpha=0.22, color="#357", lw=0, rasterized=True)
        ax.fill_between(g, u.L_lo, u.L_hi, color="0.78", lw=0, alpha=0.8)
        ax.plot(g, u.L_fit, color="0.25", lw=1.3, ls="--")
        ax.fill_between(g, u.S_lo, u.S_hi, color="#f4a582", lw=0, alpha=0.6)
        ax.plot(g, u.S_fit, color="#b2182b", lw=1.0)
        ax.plot(g, np.where(u.S_slope_changes.astype(bool), u.S_fit, np.nan), color="#b2182b", lw=2.8)
        ax.text(0.02, 0.98, rf"$r={c.r_lin:+.2f}$ $[{{{c.r_lo:+.2f}}},\ {{{c.r_hi:+.2f}}}]$, $p={_p_tex(c.p_lin)}$"
                + "\n" + rf"curvature $p={_p_tex(c.p_nonlin_S)}$",
                transform=ax.transAxes, va="top", fontsize=7.5, bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("age (years)", fontsize=8)
        ax.tick_params(labelsize=7)
    handles = [Line2D([], [], color="0.25", ls="--", lw=1.3), Patch(color="0.78"),
               Line2D([], [], color="#b2182b", lw=1.0), Patch(color="#f4a582", alpha=0.6),
               Line2D([], [], color="#b2182b", lw=2.8)]
    labels = ["linear fit", "its 95% band", "spline fit (5 knots)", "its 95% band",
              "slope differs from zero (simultaneous 95%)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    fig.savefig(path, dpi=600)
    plt.close(fig)


def main():
    b15, b30 = load(1500), load(3000)
    # fig1 forest
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ys = range(len(PRIMARIES))
    labels, ns = [], []
    for y, (lab, roi) in enumerate(PRIMARIES):
        col = dict(ROWS)[lab]
        s = b15[b15.ROI == roi]
        rr, pp, n = R.partial_r(s, col, FULL)
        ns.append(n)
        lo, hi = fisher_ci(rr, n, 1 + 3 + 1 + 1)  # covariate dof approx
        ax.plot([lo, hi], [y, y], "-", color="#333", lw=1.5)
        ax.plot(rr, y, "o", color="#c22", ms=7)
        labels.append(f"{LBL[lab]} in {SHOW[roi]}")
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(list(ys)); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("partial $r$ with age (sex+site+motion+outlier adjusted)")
    ax.set_title(f"Primary tests  (N={max(ns):,}, Bonferroni $\\alpha$=0.0125)", fontsize=10)
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(FIGDIR / figname("hcpaging_fig1.png"), dpi=650); plt.close(fig)

    heatmap(b15, "hcpaging_fig2.png",
            "Metric $\\times$ ROI age correlation (adjusted), $b$=1500\n"
            "* primary (Bonferroni); bold = BH-FDR $q<0.05$; boxed = primary test")
    heatmap(b30, "hcpaging_fig4.png",
            "Metric $\\times$ ROI age correlation (adjusted), $b$=3000  (same conventions)")

    # fig3 = Figure 6, SCR at b=1500
    if PS.TAG == "v2" and PS.MEASURE == "K":
        fig6_age_shape(FIGDIR / figname("hcpaging_fig3.png"))
    else:
        fig3_scatter(b15)
    print(f"wrote hcpaging_fig1-4 to {FIGDIR}")


if __name__ == "__main__":
    main()
