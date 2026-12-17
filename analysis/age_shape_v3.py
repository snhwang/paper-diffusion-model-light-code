"""Figure 6 with the line, the curve and their intervals. PLAN_age_shape_v3.md (paper repo, sha256 3257e8d5), approved by
Scott on 2026-12-13 ("The plan seems fine").

Scott, 2026-12-12: "Can we describe the significance of the fits with p values and/or confidence interevals?", then
"What would be most informative in Fig. 6. We should show the line as well as a curve. I'd like some depiction or
quantification of significant and/or confidence intervals. Write the v3 plan". Not for the paper unless Scott asks.

v3 builds on age_shape_v2.py (PLAN_age_shape_v1, 9366074c) and changes nothing in it. Same data, cells and models: L
(OLS on age and the paper's covariates), S (5-knot restricted cubic spline in age) and G (10-df penalized B-spline,
smoothing chosen by GCV). What v3 adds, per region and shell:
  - A case bootstrap. Participants are resampled with replacement within each site (site counts fixed), 2,000
    resamples, seeds [20261212, 3, shell index, region index]. All six metrics use the same resamples, so differences
    between metrics are paired. L, S and G are refitted on every resample and G's smoothing is chosen again by GCV.
    Knots, z-scoring and the B-spline basis are those of the full sample, so a resample's design is rows of the full
    design. Intervals are percentile intervals.
  - Per cell: the partial r of age under L with its 95% Fisher interval and its t-test p (n - 2 - k df, as the paper).
    Fits of L and G at the covariate means on an age grid (36 to 90 in steps of 0.5, within the sample's age range),
    with L's exact t band and G's bootstrap band. Slopes of S and G at 45 and 75 and their difference (SD of the
    metric per decade), with bootstrap intervals, and S's exact t intervals as a check. G's slope over the grid with a
    simultaneous 95% max-t band (Ruppert, Wand and Carroll 2003), and the age ranges where it excludes zero.
  - Paired against FA: NK, NK_1 and NK_2 minus FA in the partial R^2 of age under L, S and G (36 rows).
  - The candidate Figure 6 for SCR and CR_all at b = 1500. Points are each participant's value minus the covariate
    part of G's fit. The PNGs hold participant points and are never opened in a session.

Every v2 number is reproduced first. v2's cell() runs unchanged (999 residual-bootstrap copies, v2's seeds) and every
column must equal age_shape_v2.csv to 1e-12 relative, and the linear r and p must equal reference_outputs/v2k_grid.csv
to 1e-6 at b = 1500, else exit 3 before anything is written.

Runs in K mode (MODELLIGHT_COHORT=v2, MODELLIGHT_MEASURE=K). Reads MODELLIGHT_DATA/HCP/v2k_regions_b{1500,3000}.csv,
analysis/reference_outputs/v2k_grid.csv (AGE_SHAPE_GRID_REF overrides it, for the dry run on made-up files only)
and AGE_SHAPE_V2_CSV (age_shape_v2.csv). Writes only to AGE_SHAPE_OUT:
age_shape_v3_cells.csv, age_shape_v3_vsFA.csv, age_shape_v3_curves.csv (aggregates) and age_shape_v3_{SCR,CR}_b1500.png.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import RepeatedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import age_shape_v2 as V2  # noqa: E402

PS = V2.PS
METRICS, ROIS, SHOW, SHELLS = V2.METRICS, V2.ROIS, V2.SHOW, V2.SHELLS
NBOOT = 2000
SEED = 20261212
GRID_LO, GRID_HI, GRID_STEP = 36.0, 90.0, 0.5
Z95 = 1.96
NK3 = ["gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2"]
MODELS = ["L", "S", "G"]
TOL_V2 = 1e-12
TOL_SELF = 1e-9
TOL_REF = 1e-6


def stop(msg):
    print(f"STOP: {msg}. Nothing was written.", flush=True)
    raise SystemExit(3)


def _ls(X, Y):
    """Least squares for every column of Y. Raises on a design that is not of full column rank."""
    b, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
    if rank < X.shape[1]:
        raise np.linalg.LinAlgError(f"a design of {X.shape[1]} columns has rank {rank}")
    E = Y - X @ b
    return b, (E * E).sum(axis=0)


def r_stats(r, n, kc):
    """The p of a partial r (t test on n - 2 - kc df, as robustness_motion_site.partial_r) and its 95% Fisher interval
    tanh(atanh(r) +/- 1.96 / sqrt(n - 3 - kc))."""
    dof = n - 2 - kc
    t = r * np.sqrt(dof / max(1e-12, 1.0 - r * r))
    p = float(2.0 * stats.t.sf(abs(t), dof))
    h = Z95 / np.sqrt(n - 3 - kc)
    z = np.arctanh(r)
    return p, float(np.tanh(z - h)), float(np.tanh(z + h))


def runs(g, lo, hi):
    """The age ranges where a band lies wholly below zero (falls) or wholly above it (rises)."""
    out = []
    for word, mask in (("falls", hi < 0), ("rises", lo > 0)):
        i = 0
        while i < len(g):
            if mask[i]:
                j = i
                while j + 1 < len(g) and mask[j + 1]:
                    j += 1
                span = f"{g[i]:g}" if j == i else f"{g[i]:g}-{g[j]:g}"
                out.append((g[i], f"{span} {word}"))
                i = j + 1
            else:
                i += 1
    return ", ".join(t for _, t in sorted(out)) or "none"


class Region:
    """The fixed parts of L, S and G for one region and shell, from the full sample: z-scored covariates (age_shape_v2's
    zscore and covmat), the z-scored age column, the restricted cubic spline with its knots, the B-spline basis with
    its penalty, and their rows at the grid ages and at the slope ages. A resample's design is rows of these
    matrices, so knots and scaling stay fixed."""

    def __init__(self, age, C, site, grid=None):
        age = np.asarray(age, float)
        self.n, self.age, self.kc = len(age), age, C.shape[1]
        Cz, _, _ = V2.zscore(C)
        Lz, lmu, lsd = V2.zscore(age[:, None])
        knots = np.quantile(age, V2.KNOTS_Q)
        Sz, smu, ssd = V2.zscore(V2.rcs(age, knots))
        one = np.ones((self.n, 1))
        self.X0 = np.hstack([one, Cz])
        self.XL = np.hstack([one, Cz, Lz])
        self.XS = np.hstack([one, Cz, Sz])
        ub, Z, P, k = V2.gam_design(age, Cz)
        self.Z, self.P, self.k = Z, P, k
        for X in (self.X0, self.XL, self.XS, Z):
            V2.full_rank(X)
        if grid is None:
            lo = max(GRID_LO, np.ceil(age.min() / GRID_STEP) * GRID_STEP)
            hi = min(GRID_HI, np.floor(age.max() / GRID_STEP) * GRID_STEP)
            grid = np.arange(lo, hi + 1e-9, GRID_STEP)
        self.grid = np.asarray(grid, float)
        G = len(self.grid)
        self.XLg = np.hstack([np.ones((G, 1)), np.zeros((G, self.kc)), (self.grid[:, None] - lmu) / lsd])
        self.Bg = ub.transform(self.grid)
        self.dBg = ub.transform(self.grid, deriv=1)
        self.dBs = ub.transform(np.array(V2.SLOPE_AGES), deriv=1)

        def s_row(a):
            zp, _, _ = V2.zscore(V2.rcs(np.array([a + 0.5]), knots), smu, ssd)
            zm, _, _ = V2.zscore(V2.rcs(np.array([a - 0.5]), knots), smu, ssd)
            return np.concatenate([np.zeros(1 + self.kc), (zp - zm)[0]])
        self.gS = np.array([s_row(a) for a in V2.SLOPE_AGES])
        site = np.asarray(site).astype(str)
        self.strata = [np.flatnonzero(site == u) for u in np.unique(site)]

    def resample(self, rng):
        """One resample: within each site, as many participants as the site has, drawn with replacement."""
        idx = np.empty(self.n, int)
        for pos in self.strata:
            idx[pos] = pos[rng.integers(0, len(pos), len(pos))]
        return idx

    def fit(self, idx, Y):
        """L, S and G for every column of Y on the rows idx (all rows for the estimate)."""
        Ys = np.asarray(Y, float)[idx]
        m = Ys.shape[1]
        sd = Ys.std(axis=0)
        _, r0 = _ls(self.X0[idx], Ys)
        bL, rL = _ls(self.XL[idx], Ys)
        bS, rS = _ls(self.XS[idx], Ys)
        Z, k = self.Z[idx], self.k
        if np.linalg.matrix_rank(Z) < Z.shape[1]:
            raise np.linalg.LinAlgError("the GAM design lost rank")
        ZtZ, M, edf = V2.gam_path(Z, self.P)
        ZY = Z.T @ Ys
        bG, rG, eG = np.empty((Z.shape[1], m)), np.empty(m), np.empty(m)
        for j in range(m):
            i, _ = V2.gam_select(Z, Ys[:, j], ZtZ, M, edf)
            bG[:, j] = M[i] @ ZY[:, j]
            e = Ys[:, j] - Z @ bG[:, j]
            rG[j], eG[j] = e @ e, edf[i, k:].sum()
        pr2L = (r0 - rL) / r0
        return dict(
            r_lin=np.sign(bL[-1]) * np.sqrt(np.maximum(pr2L, 0.0)),
            pr2_L=pr2L, pr2_S=(r0 - rS) / r0, pr2_G=(r0 - rG) / r0, edf_G=eG,
            L_grid=self.XLg @ bL, G_grid=bG[0] + self.Bg @ bG[k:], G_slope=self.dBg @ bG[k:] * 10.0 / sd,
            S_s=self.gS @ bS * 10.0 / sd, G_s=self.dBs @ bG[k:] * 10.0 / sd,
            bL=bL, bS=bS, bG=bG, rL=rL, rS=rS, sd=sd)


BOOT_KEYS = ["pr2_L", "pr2_S", "pr2_G", "G_grid", "G_slope", "S_s", "G_s"]


def bootstrap(R, Y, nboot, seed):
    """nboot site-stratified case resamples. Returns the replicates of BOOT_KEYS, each with a leading resample axis,
    and the resample indices of the first two draws (for the test of pairing)."""
    rng = np.random.default_rng(seed)
    reps, first = None, []
    for b in range(nboot):
        idx = R.resample(rng)
        if b < 2:
            first.append(idx.copy())
        f = R.fit(idx, Y)
        if reps is None:
            reps = {key: np.empty((nboot,) + np.shape(f[key])) for key in BOOT_KEYS}
        for key in BOOT_KEYS:
            reps[key][b] = f[key]
    return reps, first


def pct(a, axis=0):
    lo, hi = np.percentile(a, [2.5, 97.5], axis=axis)
    return lo, hi


def l_band(R, full, j):
    """L's fit at the covariate means on the grid with its exact 95% pointwise t band."""
    n, p = R.XL.shape
    s2 = full["rL"][j] / (n - p)
    A = np.linalg.inv(R.XL.T @ R.XL)
    se = np.sqrt(s2 * np.einsum("ij,jk,ik->i", R.XLg, A, R.XLg))
    t = stats.t.ppf(0.975, n - p)
    f = full["L_grid"][:, j]
    return f, f - t * se, f + t * se


def s_exact(R, full, j):
    """S's slopes at 45 and 75 and their difference with exact 95% t intervals (the slope is linear in the
    coefficients, the metric's SD taken as fixed)."""
    n, p = R.XS.shape
    cov = full["rS"][j] / (n - p) * np.linalg.inv(R.XS.T @ R.XS)
    t = stats.t.ppf(0.975, n - p)
    sc = 10.0 / full["sd"][j]
    out = []
    for g in (R.gS[0], R.gS[1], R.gS[1] - R.gS[0]):
        est = float(g @ full["bS"][:, j]) * sc
        se = float(np.sqrt(g @ cov @ g)) * sc
        out.append((est, est - t * se, est + t * se))
    return out


def sim_band(full, reps, j):
    """G's slope over the grid with the simultaneous 95% max-t band: se(a) is the bootstrap SD at age a, the critical
    value c the 95th percentile over resamples of max_a |slope*(a) - slope(a)| / se(a)."""
    s = full["G_slope"][:, j]
    Rj = reps["G_slope"][:, :, j]
    se = Rj.std(axis=0, ddof=1)
    c = float(np.quantile(np.max(np.abs(Rj - s) / se, axis=1), 0.95))
    return s, s - c * se, s + c * se, c


def summarize(R, Y, full, reps, metric_names, v2rows=None):
    """Per-cell rows, grid rows and the paired rows against FA for one region and shell."""
    cells, curves, vsfa = [], [], []
    g = R.grid
    for j, col in enumerate(metric_names):
        r = float(full["r_lin"][j])
        p, rlo, rhi = r_stats(r, R.n, R.kc)
        row = dict(metric=col, n=R.n, k_cov=R.kc, r_lin=r, r_lo=rlo, r_hi=rhi, p_lin=p)
        for mdl in MODELS:
            lo, hi = pct(reps[f"pr2_{mdl}"][:, j])
            row.update({f"pr2_{mdl}": float(full[f"pr2_{mdl}"][j]), f"pr2_{mdl}_lo": lo, f"pr2_{mdl}_hi": hi})
        row["gam_edf"] = float(full["edf_G"][j])
        for arm, key in (("S", "S_s"), ("G", "G_s")):
            est, rep = full[key][:, j], reps[key][:, :, j]
            for name, e, rr in (("45", est[0], rep[:, 0]), ("75", est[1], rep[:, 1]),
                                ("diff", est[1] - est[0], rep[:, 1] - rep[:, 0])):
                lo, hi = pct(rr)
                row.update({f"{arm}_slope{name}": float(e), f"{arm}_slope{name}_lo": lo, f"{arm}_slope{name}_hi": hi})
        for name, (e, lo, hi) in zip(("45", "75", "diff"), s_exact(R, full, j)):
            row.update({f"S_slope{name}_t_lo": lo, f"S_slope{name}_t_hi": hi})
        s, slo, shi, c = sim_band(full, reps, j)
        row["G_sim_c"] = c
        row["G_change_ages"] = runs(g, slo, shi)
        bG, bL = full["bG"][:, j], full["bL"][:, j]
        Cz = R.X0[:, 1:]
        row["adj_diff_max_sd"] = float(np.max(np.abs(Cz @ (bG[1:R.k] - bL[1:R.k]))) / full["sd"][j])
        row["grid_lo"], row["grid_hi"], row["nboot"] = float(g[0]), float(g[-1]), reps["pr2_L"].shape[0]
        if v2rows is not None:
            row["gam_p_nonlin"] = float(v2rows[col]["gam_p_nonlin"])
        cells.append(row)
        lf, llo, lhi = l_band(R, full, j)
        glo, ghi = pct(reps["G_grid"][:, :, j])
        for a in range(len(g)):
            curves.append(dict(metric=col, age=g[a], L_fit=lf[a], L_lo=llo[a], L_hi=lhi[a],
                               G_fit=full["G_grid"][a, j], G_lo=glo[a], G_hi=ghi[a], G_slope=s[a],
                               G_slope_sim_lo=slo[a], G_slope_sim_hi=shi[a],
                               G_slope_changes=bool(slo[a] > 0 or shi[a] < 0)))
    if "FA" in metric_names:
        fa = metric_names.index("FA")
        for col in [c for c in NK3 if c in metric_names]:
            j = metric_names.index(col)
            for mdl in MODELS:
                e = float(full[f"pr2_{mdl}"][j] - full[f"pr2_{mdl}"][fa])
                lo, hi = pct(reps[f"pr2_{mdl}"][:, j] - reps[f"pr2_{mdl}"][:, fa])
                vsfa.append(dict(metric=col, model=mdl, diff_pr2=e, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    return cells, curves, vsfa


def fmt_p(p):
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def display(R, s, Y, full, cells, curves, roi, path):
    """The candidate Figure 6 for one region at b = 1500."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.9))
    cv = pd.DataFrame(curves)
    cl = {c["metric"]: c for c in cells}
    Cz = R.X0[:, 1:]
    for j, (ax, (col, lab)) in enumerate(zip(axes.ravel(), METRICS)):
        c, u = cl[col], cv[cv.metric == col]
        g = u.age.to_numpy()
        yadj = Y[:, j] - Cz @ full["bG"][1:R.k, j]
        ax.scatter(R.age, yadj, s=4, alpha=0.22, color="#357", lw=0, rasterized=True)
        ax.fill_between(g, u.L_lo, u.L_hi, color="0.78", lw=0, alpha=0.8)
        ax.plot(g, u.L_fit, color="0.25", lw=1.3, ls="--")
        ax.fill_between(g, u.G_lo, u.G_hi, color="#f4a582", lw=0, alpha=0.6)
        ax.plot(g, u.G_fit, color="#b2182b", lw=1.0)
        ax.plot(g, np.where(u.G_slope_changes, u.G_fit, np.nan), color="#b2182b", lw=2.8)
        gp = c.get("gam_p_nonlin", np.nan)
        gtxt = f"p ≤ {1 / (V2.BOOT + 1):.3f}" if gp <= 1 / (V2.BOOT + 1) + 1e-12 else f"p = {gp:.3f}"
        ax.text(0.02, 0.98, f"line, r = {c['r_lin']:+.2f} [{c['r_lo']:+.2f}, {c['r_hi']:+.2f}], p = {fmt_p(c['p_lin'])}\n"
                f"curve, curvature {gtxt}, edf {c['gam_edf']:.1f}", transform=ax.transAxes, va="top", fontsize=7.2,
                bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("age")
        ax.tick_params(labelsize=7)
    handles = [Line2D([], [], color="0.25", ls="--", lw=1.3), Patch(color="0.78"),
               Line2D([], [], color="#b2182b", lw=1.0), Patch(color="#f4a582", alpha=0.6),
               Line2D([], [], color="#b2182b", lw=2.8)]
    labels = ["linear fit", "its 95% band", "penalized spline", "its 95% bootstrap band",
              "slope differs from zero (simultaneous 95%)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.suptitle(f"{SHOW[roi]}, $b$=1500 (N={R.n:,}). Points are adjusted to the covariate means. "
                 f"r is the partial r of age with its 95% interval. The curvature p compares the curve with the line (bootstrap).",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def v2_frame(rows):
    """v2's table from its cell() rows, with the BH columns as age_shape_v2.main adds them."""
    T = pd.DataFrame(rows)
    T["q_nonlin"] = multipletests(T.p_nonlin, method="fdr_bh")[1]
    T["curved"] = (T.q_nonlin < 0.05) & (T.cv_gain > 0)
    T["gam_q_nonlin"] = multipletests(T.gam_p_nonlin, method="fdr_bh")[1]
    T["gam_curved"] = (T.gam_q_nonlin < 0.05) & (T.gam_cv_gain > 0)
    return T


def compare_v2(T, ref):
    """Every column of age_shape_v2.csv against the recomputed table. Returns the worst relative difference and a list
    of mismatching non-numeric columns."""
    key = ["shell", "roi", "metric"]
    A = T.set_index(key).loc[ref.set_index(key).index]
    B = ref.set_index(key)
    worst, bad = 0.0, []
    for c in B.columns:
        a, b = A[c], B[c]
        if pd.api.types.is_bool_dtype(b) or not pd.api.types.is_numeric_dtype(b):
            if not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
                bad.append(c)
        else:
            d = np.abs(a.to_numpy(float) - b.to_numpy(float)) / np.maximum(1.0, np.abs(b.to_numpy(float)))
            worst = max(worst, float(np.nanmax(d)))
            if (np.isnan(a.to_numpy(float)) != np.isnan(b.to_numpy(float))).any():
                bad.append(c)
    return worst, bad


def main():
    if PS.TAG != "v2" or PS.MEASURE != "K":
        stop("run in K mode (MODELLIGHT_COHORT=v2, MODELLIGHT_MEASURE=K)")
    hcp = Path(os.environ["MODELLIGHT_DATA"]) / "HCP"
    out = Path(os.environ["AGE_SHAPE_OUT"])
    v2ref = pd.read_csv(os.environ["AGE_SHAPE_V2_CSV"], float_precision="round_trip")
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty")
    gpath = Path(os.environ.get("AGE_SHAPE_GRID_REF", HERE / "reference_outputs" / "v2k_grid.csv"))
    grid_ref = pd.read_csv(gpath)
    print(f"reference grid {gpath.name}, v2 table {Path(os.environ['AGE_SHAPE_V2_CSV']).name}", flush=True)
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    cols = [c for c, _ in METRICS]
    v2rows, cells, curves, vsfa, keep = [], [], [], [], {}
    worst_self = 0.0
    for si, shell in enumerate(SHELLS):
        D = V2.load(hcp, shell)
        for ri, roi in enumerate(ROIS):
            s = D[D.ROI == roi].reset_index(drop=True)
            if s[cols].isna().any().any():
                stop(f"missing metric values at b={shell} {roi}")
            C = V2.covmat(s)
            age = s["Age"].to_numpy(float)
            Y = s[cols].to_numpy(float)
            vr = {}
            for mi, col in enumerate(cols):
                r = V2.cell(age, Y[:, mi], C, cv, V2.BOOT, [V2.BOOT_SEED, si, ri, mi])
                v2rows.append(dict(shell=shell, roi=roi, metric=col, **r))
                vr[col] = r
            R = Region(age, C, s["site"])
            full = R.fit(np.arange(R.n), Y)
            for j, col in enumerate(cols):     # v3's vectorized fits against v2's cell()
                for mine, theirs in ((full["r_lin"][j], vr[col]["r_lin"]), (full["pr2_L"][j], vr[col]["pr2_lin"]),
                                     (full["pr2_S"][j], vr[col]["pr2_spline"]), (full["pr2_G"][j], vr[col]["gam_pr2"]),
                                     (full["edf_G"][j], vr[col]["gam_edf"]),
                                     (full["S_s"][0, j], vr[col]["slope45_sd_per_decade"]),
                                     (full["S_s"][1, j], vr[col]["slope75_sd_per_decade"]),
                                     (full["G_s"][0, j], vr[col]["gam_slope45_sd_per_decade"]),
                                     (full["G_s"][1, j], vr[col]["gam_slope75_sd_per_decade"])):
                    worst_self = max(worst_self, abs(mine - theirs) / max(1.0, abs(theirs)))
            try:
                reps, _ = bootstrap(R, Y, NBOOT, [SEED, 3, si, ri])
            except np.linalg.LinAlgError as e:
                stop(f"a resample at b={shell} {roi}: {e}")
            c1, c2, c3 = summarize(R, Y, full, reps, cols, vr)
            for lst, add in ((cells, c1), (curves, c2), (vsfa, c3)):
                lst.extend(dict(shell=shell, roi=roi, **x) for x in add)
            if shell == 1500:
                keep[roi] = (R, s, Y, full, c1, c2)
            print(f"b={shell} {SHOW[roi]}: n {R.n}, grid {R.grid[0]:g} to {R.grid[-1]:g}, {NBOOT} resamples done",
                  flush=True)
    T = v2_frame(v2rows)
    worst_v2, bad = compare_v2(T, v2ref)
    print(f"reproduction of age_shape_v2.csv: worst relative difference {worst_v2:.2e} over "
          f"{v2ref.shape[1] - 3} columns and {len(v2ref)} rows (tolerance {TOL_V2:g}), non-numeric mismatches "
          f"{bad or 'none'}", flush=True)
    if worst_v2 > TOL_V2 or bad:
        stop("v2 does not reproduce")
    print(f"v3 fits against v2's cell(): worst relative difference {worst_self:.2e} (tolerance {TOL_SELF:g})")
    if worst_self > TOL_SELF:
        stop("v3's fits differ from v2's")
    C = pd.DataFrame(cells)
    wr, wp = 0.0, 0.0
    for _, t in C[C.shell == 1500].iterrows():
        g = grid_ref[(grid_ref.shell == 1500) & (grid_ref.ROI == t.roi) & (grid_ref.col == t.metric)]
        if len(g) != 1:
            stop(f"no single reference row for {t.roi} {t.metric}")
        wr = max(wr, abs(float(g.r.iloc[0]) - t.r_lin))
        wp = max(wp, abs(float(g.p.iloc[0]) - t.p_lin) / max(float(g.p.iloc[0]), 1e-300))
    print(f"reproduction of v2k_grid at b=1500: max |r| difference {wr:.2e}, max relative p difference {wp:.2e} "
          f"(tolerance {TOL_REF:g})", flush=True)
    if wr > TOL_REF or wp > TOL_REF:
        stop("r or p does not reproduce the reference grid")
    out.mkdir(parents=True, exist_ok=True)
    C.to_csv(out / "age_shape_v3_cells.csv", index=False)
    pd.DataFrame(vsfa).to_csv(out / "age_shape_v3_vsFA.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "age_shape_v3_curves.csv", index=False)
    for roi in ROIS:
        R, s, Y, full, c1, c2 = keep[roi]
        display(R, s, Y, full, c1, c2, roi, out / f"age_shape_v3_{SHOW[roi]}_b1500.png")
    report(C, pd.DataFrame(vsfa))
    print(f"\nwrote 3 CSVs and 2 PNGs to {out.name}/", flush=True)


def report(C, V):
    pd.set_option("display.width", 250)
    f3 = lambda v: f"{v:.3g}"
    print("\nPartial r of age under L, 95% Fisher interval and p. Partial R^2 under L, S and G with bootstrap intervals")
    print(C[["shell", "roi", "metric", "r_lin", "r_lo", "r_hi", "p_lin", "pr2_L", "pr2_L_lo", "pr2_L_hi", "pr2_S",
             "pr2_S_lo", "pr2_S_hi", "pr2_G", "pr2_G_lo", "pr2_G_hi", "gam_edf", "gam_p_nonlin"]].to_string(
        index=False, float_format=f3))
    print("\nSlopes in SD of the metric per decade, 95% bootstrap intervals (S also with exact t intervals)")
    print(C[["shell", "roi", "metric", "S_slope45", "S_slope45_lo", "S_slope45_hi", "S_slope45_t_lo", "S_slope45_t_hi",
             "S_slope75", "S_slope75_lo", "S_slope75_hi", "S_slopediff", "S_slopediff_lo", "S_slopediff_hi",
             "S_slopediff_t_lo", "S_slopediff_t_hi"]].to_string(index=False, float_format=f3))
    print(C[["shell", "roi", "metric", "G_slope45", "G_slope45_lo", "G_slope45_hi", "G_slope75", "G_slope75_lo",
             "G_slope75_hi", "G_slopediff", "G_slopediff_lo", "G_slopediff_hi", "G_sim_c", "adj_diff_max_sd"]].to_string(
        index=False, float_format=f3))
    print("\nWhere G's simultaneous 95% slope band excludes zero")
    for _, t in C.iterrows():
        print(f"  b={t.shell} {SHOW[t.roi]} {t.metric}: {t.G_change_ages}")
    print("\nPaired against FA: partial R^2 of the metric minus FA's, 95% bootstrap interval")
    print(V.to_string(index=False, float_format=f3))
    print("\nreading (PLAN_age_shape_v3 section 4). The intervals are per cell and not adjusted for the number of cells.")
    u = V[(V.shell == 1500) & (V.roi == "SCR")].set_index(["metric", "model"])
    for col in NK3:
        L = u.loc[(col, "L")]
        others = [u.loc[(col, m)] for m in ("S", "G")]
        if L.lo > 0 and all(o.lo > 0 for o in others):
            word = "supported (interval above zero under L, S and G)"
        elif L.lo > 0:
            word = "PROBLEM for Scott (above zero under L but not under S or G)"
        else:
            word = "PROBLEM for Scott (the interval under L does not lie above zero)"
        print(f"  caption, SCR b=1500, {col} tracks age more strongly than FA: {word}. L {L.diff_pr2:.3f} "
              f"[{L.lo:.3f}, {L.hi:.3f}], S {others[0].diff_pr2:.3f} [{others[0].lo:.3f}, {others[0].hi:.3f}], "
              f"G {others[1].diff_pr2:.3f} [{others[1].lo:.3f}, {others[1].hi:.3f}]")
    for _, t in C.iterrows():
        glo, ghi, slo, shi = t.G_slopediff_lo, t.G_slopediff_hi, t.S_slopediff_lo, t.S_slopediff_hi
        if glo > 0 or ghi < 0:
            sgn = 1 if glo > 0 else -1
            s_agrees = (slo > 0) if sgn > 0 else (shi < 0)
            direction = np.sign(t.G_slope75)
            shape = "steeper" if sgn == direction else "flatter"
            verdict = (f"may be said: the {'decline' if direction < 0 else 'rise'} is {shape} at 75 than at 45"
                       if s_agrees else "not said (S's interval does not agree in sign)")
        else:
            verdict = "not said (G's interval includes zero)"
        print(f"  b={t.shell} {SHOW[t.roi]} {t.metric}: slope 75 minus 45, G {t.G_slopediff:+.3f} [{glo:+.3f}, "
              f"{ghi:+.3f}], S [{slo:+.3f}, {shi:+.3f}]: {verdict}")


if __name__ == "__main__":
    main()
