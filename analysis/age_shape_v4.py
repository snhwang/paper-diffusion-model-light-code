"""Figure 6 with the spline curve and exact bands. PLAN_age_shape_v4.md (paper repo, sha256 e380936c), approved by Scott
on 2026-12-13 ("yes").

Why. In v3 (job 2058) the drawn curve was G, the penalized spline, with bootstrap bands. Case resamples repeat
participants and GCV then undersmooths, so G's simultaneous slope band was too wide to show where a metric changes
(critical value about 4). Scott, 2026-12-13, to "Should I write the v4 plan that draws the 5-knot spline with exact
bands in place of the penalized curve?": "yes". Not for the paper unless Scott asks.

v4 reruns v3's computation unchanged (age_shape_v3, which it imports) and checks every column of v3's three CSVs to
1e-12 relative, else exit 3 before writing. Then, per cell, S (the 5-knot restricted cubic spline of v2) gets:
  - its fit at the covariate means on v3's age grid with the exact 95% pointwise t band
  - its slope (the change over one year, a - 0.5 to a + 0.5, in SD of the metric per decade, the SD held fixed)
  - a simultaneous 95% slope band slope(a) +/- c se(a), c the 95th percentile of max_a |g(a)'u| / se(a) over 50,000
    draws u from the multivariate t on n - p df with scale s^2 (X'X)^-1 (Ruppert, Wand and Carroll 2003), seed
    [20261213, shell index, region index, metric index], and the age ranges where it excludes zero
  - covariate-adjusted points (value minus S's covariate part)
The candidate Figure 6 (SCR and CR_all at b = 1500) draws L with its exact band and S with its exact band, thick where
S's simultaneous slope band excludes zero. G stays in the CSVs as a check and is not drawn. The PNGs hold participant
points and are never opened in a session.

Runs in K mode. Reads MODELLIGHT_DATA/HCP/v2k_regions_b{1500,3000}.csv and AGE_SHAPE_V3_DIR (v3's three CSVs). Writes
only to AGE_SHAPE_OUT: age_shape_v4_cells.csv, age_shape_v4_curves.csv, age_shape_v4_vsFA.csv and
age_shape_v4_{SCR,CR}_b1500.png.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import age_shape_v3 as A3  # noqa: E402

V2, PS = A3.V2, A3.PS
METRICS, ROIS, SHOW, SHELLS = A3.METRICS, A3.ROIS, A3.SHOW, A3.SHELLS
NDRAW = 50000
SEED4 = 20261213
TOL_V3 = 1e-12


def stop(msg):
    print(f"STOP: {msg}. Nothing was written.", flush=True)
    raise SystemExit(3)


class RegionS(A3.Region):
    """v3's Region plus S's rows at the grid ages: the fit (XSg) and the one-year slope (gSg), on the full sample's
    knots and z-scoring."""

    def __init__(self, age, C, site, grid=None):
        super().__init__(age, C, site, grid)
        age = np.asarray(age, float)
        knots = np.quantile(age, V2.KNOTS_Q)
        _, smu, ssd = V2.zscore(V2.rcs(age, knots))

        def zrow(a):
            return V2.zscore(V2.rcs(np.atleast_1d(np.asarray(a, float)), knots), smu, ssd)[0]
        G = len(self.grid)
        self.XSg = np.hstack([np.ones((G, 1)), np.zeros((G, self.kc)), zrow(self.grid)])
        self.gSg = np.hstack([np.zeros((G, 1 + self.kc)), zrow(self.grid + 0.5) - zrow(self.grid - 0.5)])


def sim_c(Gm, A, se_raw, dof, seed, ndraw=NDRAW, chunk=10000):
    """The 95th percentile of max_a |g(a)'u| / se(a) for u from the multivariate t on dof df with scale A (s^2 cancels
    in the ratio, so A = (X'X)^-1 and se_raw = sqrt(g'Ag))."""
    rng = np.random.default_rng(seed)
    GL = Gm @ np.linalg.cholesky(A)
    mx, done = [], 0
    while done < ndraw:
        m = min(chunk, ndraw - done)
        z = rng.standard_normal((GL.shape[1], m))
        w = np.sqrt(rng.chisquare(dof, m) / dof)
        mx.append(np.max(np.abs(GL @ z) / se_raw[:, None], axis=0) / w)
        done += m
    return float(np.quantile(np.concatenate(mx), 0.95))


def s_band(R, full, j, seed, ndraw=NDRAW):
    """S's fit on the grid with its exact pointwise band, its slope with pointwise standard errors and the
    simultaneous band."""
    n, p = R.XS.shape
    dof = n - p
    A = np.linalg.inv(R.XS.T @ R.XS)
    s2 = full["rS"][j] / dof
    t = stats.t.ppf(0.975, dof)
    b = full["bS"][:, j]
    f = R.XSg @ b
    se_f = np.sqrt(s2 * np.einsum("ij,jk,ik->i", R.XSg, A, R.XSg))
    sc = 10.0 / full["sd"][j]
    se_raw = np.sqrt(np.einsum("ij,jk,ik->i", R.gSg, A, R.gSg))
    sl = R.gSg @ b * sc
    se_sl = se_raw * np.sqrt(s2) * sc
    c = sim_c(R.gSg, A, se_raw, dof, seed, ndraw)
    return dict(S_fit=f, S_lo=f - t * se_f, S_hi=f + t * se_f, S_slope=sl, S_slope_se=se_sl,
                S_slope_sim_lo=sl - c * se_sl, S_slope_sim_hi=sl + c * se_sl, S_sim_c=c)


def s_extras(R, Y, full, cols, vr, seed, ndraw=NDRAW):
    """v4's per-cell and per-grid-age additions for one region and shell."""
    cells, curves = [], []
    Cz = R.X0[:, 1:]
    k = R.k
    for j, col in enumerate(cols):
        sb = s_band(R, full, j, list(seed) + [j], ndraw)
        sd = full["sd"][j]
        adjS = Cz @ full["bS"][1:k, j]
        cells.append(dict(metric=col, S_sim_c=sb["S_sim_c"],
                          S_change_ages=A3.runs(R.grid, sb["S_slope_sim_lo"], sb["S_slope_sim_hi"]),
                          adj_S_vs_L_max_sd=float(np.max(np.abs(adjS - Cz @ full["bL"][1:k, j])) / sd),
                          adj_S_vs_G_max_sd=float(np.max(np.abs(adjS - Cz @ full["bG"][1:k, j])) / sd),
                          p_nonlin_S=float(vr[col]["p_nonlin"]) if vr is not None else np.nan))
        for a in range(len(R.grid)):
            curves.append(dict(metric=col, age=R.grid[a], S_fit=sb["S_fit"][a], S_lo=sb["S_lo"][a],
                               S_hi=sb["S_hi"][a], S_slope=sb["S_slope"][a], S_slope_se=sb["S_slope_se"][a],
                               S_slope_sim_lo=sb["S_slope_sim_lo"][a], S_slope_sim_hi=sb["S_slope_sim_hi"][a],
                               S_slope_changes=bool(sb["S_slope_sim_lo"][a] > 0 or sb["S_slope_sim_hi"][a] < 0)))
    return cells, curves


def compare(T, ref, key):
    """Every column of ref against T on the rows of ref (matched by key). Returns the worst relative numeric difference
    and the columns whose non-numeric values or missing values differ."""
    A = T.set_index(key).loc[ref.set_index(key).index]
    B = ref.set_index(key)
    worst, bad = 0.0, []
    for c in B.columns:
        a, b = A[c], B[c]
        if pd.api.types.is_bool_dtype(b) or not pd.api.types.is_numeric_dtype(b):
            if not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
                bad.append(c)
        else:
            x, y = a.to_numpy(float), b.to_numpy(float)
            if (np.isnan(x) != np.isnan(y)).any():
                bad.append(c)
            d = np.abs(x - y) / np.maximum(1.0, np.abs(y))
            if np.isfinite(d).any():
                worst = max(worst, float(np.nanmax(d)))
    return worst, bad


def display(R, Y, full, cells, curves, roi, path):
    """The candidate Figure 6 for one region at b = 1500: L with its exact band, S with its exact band, thick where S's
    simultaneous slope band excludes zero. Points are adjusted by S's covariate part."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.9))
    cv = pd.DataFrame(curves)
    cl = {c["metric"]: c for c in cells}
    Cz = R.X0[:, 1:]
    for j, (ax, (col, lab)) in enumerate(zip(axes.ravel(), METRICS)):
        c, u = cl[col], cv[cv.metric == col]
        g = u.age.to_numpy()
        yadj = Y[:, j] - Cz @ full["bS"][1:R.k, j]
        ax.scatter(R.age, yadj, s=4, alpha=0.22, color="#357", lw=0, rasterized=True)
        ax.fill_between(g, u.L_lo, u.L_hi, color="0.78", lw=0, alpha=0.8)
        ax.plot(g, u.L_fit, color="0.25", lw=1.3, ls="--")
        ax.fill_between(g, u.S_lo, u.S_hi, color="#f4a582", lw=0, alpha=0.6)
        ax.plot(g, u.S_fit, color="#b2182b", lw=1.0)
        ax.plot(g, np.where(u.S_slope_changes, u.S_fit, np.nan), color="#b2182b", lw=2.8)
        ax.text(0.02, 0.98, f"line, r = {c['r_lin']:+.2f} [{c['r_lo']:+.2f}, {c['r_hi']:+.2f}], "
                f"p = {A3.fmt_p(c['p_lin'])}\ncurve, curvature p = {A3.fmt_p(c['p_nonlin_S'])}, 4 age terms",
                transform=ax.transAxes, va="top", fontsize=7.2, bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("age")
        ax.tick_params(labelsize=7)
    handles = [Line2D([], [], color="0.25", ls="--", lw=1.3), Patch(color="0.78"),
               Line2D([], [], color="#b2182b", lw=1.0), Patch(color="#f4a582", alpha=0.6),
               Line2D([], [], color="#b2182b", lw=2.8)]
    labels = ["linear fit", "its 95% band", "spline fit (5 knots)", "its 95% band",
              "slope differs from zero (simultaneous 95%)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.suptitle(f"{SHOW[roi]}, $b$=1500 (N={R.n:,}). Points are adjusted to the covariate means. "
                 f"r is the partial r of age with its 95% interval. The curvature p compares the curve with the line.",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def report(C, V):
    pd.set_option("display.width", 250)
    f3 = lambda v: f"{v:.3g}"
    print("\nPartial r of age under L (95% Fisher interval, p) and S's curvature p (F test, per cell)")
    print(C[["shell", "roi", "metric", "r_lin", "r_lo", "r_hi", "p_lin", "p_nonlin_S", "pr2_L", "pr2_S"]].to_string(
        index=False, float_format=f3))
    print("\nS's slope 75 minus 45 (SD per decade): exact t interval, bootstrap interval, and G's bootstrap interval as a "
          "check. S's simultaneous critical value and the largest covariate-adjustment differences (SD)")
    print(C[["shell", "roi", "metric", "S_slopediff", "S_slopediff_t_lo", "S_slopediff_t_hi", "S_slopediff_lo",
             "S_slopediff_hi", "G_slopediff_lo", "G_slopediff_hi", "S_sim_c", "adj_S_vs_L_max_sd",
             "adj_S_vs_G_max_sd"]].to_string(index=False, float_format=f3))
    print("\nWhere S's simultaneous 95% slope band excludes zero (G's v3 band beside it)")
    for _, t in C.iterrows():
        print(f"  b={t.shell} {SHOW[t.roi]} {t.metric}: S {t.S_change_ages}. G {t.G_change_ages}")
    print("\nPaired against FA (v3's rows, reproduced): partial R^2 of the metric minus FA's, 95% bootstrap interval")
    print(V.to_string(index=False, float_format=f3))
    print("\nreading (PLAN_age_shape_v4 section 3). The intervals are per cell and not adjusted for the number of cells.")
    u = V[(V.shell == 1500) & (V.roi == "SCR")].set_index(["metric", "model"])
    for col in A3.NK3:
        L = u.loc[(col, "L")]
        word = ("stronger than FA (interval under L above zero)" if L.lo > 0 else
                "weaker than FA (interval under L below zero)" if L.hi < 0 else "not clearly stronger than FA")
        print(f"  caption, SCR b=1500, {col}: {word}, L {L.diff_pr2:.3f} [{L.lo:.3f}, {L.hi:.3f}]")
    for _, t in C.iterrows():
        tlo, thi, blo, bhi = t.S_slopediff_t_lo, t.S_slopediff_t_hi, t.S_slopediff_lo, t.S_slopediff_hi
        if tlo > 0 or thi < 0:
            sgn = 1 if tlo > 0 else -1
            agrees = (blo > 0) if sgn > 0 else (bhi < 0)
            direction = np.sign(t.S_slope75)
            shape = "steeper" if sgn == direction else "flatter"
            verdict = (f"may be said: the {'decline' if direction < 0 else 'rise'} is {shape} at 75 than at 45"
                       if agrees else "not said (S's bootstrap interval does not lie on the same side)")
        else:
            verdict = "not said (S's exact interval includes zero)"
        print(f"  b={t.shell} {SHOW[t.roi]} {t.metric}: S {t.S_slopediff:+.3f}, exact [{tlo:+.3f}, {thi:+.3f}], "
              f"bootstrap [{blo:+.3f}, {bhi:+.3f}], G [{t.G_slopediff_lo:+.3f}, {t.G_slopediff_hi:+.3f}]: {verdict}")


def main():
    if PS.TAG != "v2" or PS.MEASURE != "K":
        stop("run in K mode (MODELLIGHT_COHORT=v2, MODELLIGHT_MEASURE=K)")
    hcp = Path(os.environ["MODELLIGHT_DATA"]) / "HCP"
    out = Path(os.environ["AGE_SHAPE_OUT"])
    v3dir = Path(os.environ["AGE_SHAPE_V3_DIR"])
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty")
    rd = lambda n: pd.read_csv(v3dir / n, float_precision="round_trip")
    ref_c, ref_v, ref_g = rd("age_shape_v3_cells.csv"), rd("age_shape_v3_vsFA.csv"), rd("age_shape_v3_curves.csv")
    print(f"v3 tables from {v3dir.name}: {len(ref_c)} cells, {len(ref_v)} rows against FA, {len(ref_g)} grid rows",
          flush=True)
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    cols = [c for c, _ in METRICS]
    cells, curves, vsfa, s_cells, s_curves, keep = [], [], [], [], [], {}
    for si, shell in enumerate(SHELLS):
        D = V2.load(hcp, shell)
        for ri, roi in enumerate(ROIS):
            s = D[D.ROI == roi].reset_index(drop=True)
            if s[cols].isna().any().any():
                stop(f"missing metric values at b={shell} {roi}")
            C = V2.covmat(s)
            age = s["Age"].to_numpy(float)
            Y = s[cols].to_numpy(float)
            vr = {col: V2.cell(age, Y[:, mi], C, cv, V2.BOOT, [V2.BOOT_SEED, si, ri, mi]) for mi, col in enumerate(cols)}
            R = RegionS(age, C, s["site"])
            full = R.fit(np.arange(R.n), Y)
            try:
                reps, _ = A3.bootstrap(R, Y, A3.NBOOT, [A3.SEED, 3, si, ri])
            except np.linalg.LinAlgError as e:
                stop(f"a resample at b={shell} {roi}: {e}")
            c1, c2, c3 = A3.summarize(R, Y, full, reps, cols, vr)
            e1, e2 = s_extras(R, Y, full, cols, vr, [SEED4, si, ri])
            for lst, add in ((cells, c1), (curves, c2), (vsfa, c3), (s_cells, e1), (s_curves, e2)):
                lst.extend(dict(shell=shell, roi=roi, **x) for x in add)
            if shell == 1500:
                keep[roi] = (R, Y, full)
            print(f"b={shell} {SHOW[roi]}: n {R.n}, grid {R.grid[0]:g} to {R.grid[-1]:g}, done", flush=True)
    C3, V3, G3 = pd.DataFrame(cells), pd.DataFrame(vsfa), pd.DataFrame(curves)
    worst, bad = 0.0, []
    for T, ref, key, name in ((C3, ref_c, ["shell", "roi", "metric"], "cells"),
                              (V3, ref_v, ["shell", "roi", "metric", "model"], "vsFA"),
                              (G3, ref_g, ["shell", "roi", "metric", "age"], "curves")):
        if len(T) != len(ref):
            stop(f"v3 {name} has {len(ref)} rows, v4 made {len(T)}")
        w, b = compare(T, ref, key)
        worst = max(worst, w)
        bad += [f"{name}.{c}" for c in b]
    print(f"reproduction of v3's three CSVs: worst relative difference {worst:.2e} (tolerance {TOL_V3:g}), "
          f"non-numeric mismatches {bad or 'none'}", flush=True)
    if worst > TOL_V3 or bad:
        stop("v3 does not reproduce")
    key_c, key_g = ["shell", "roi", "metric"], ["shell", "roi", "metric", "age"]
    C4 = C3.merge(pd.DataFrame(s_cells), on=key_c, how="left", validate="one_to_one")
    G4 = G3.merge(pd.DataFrame(s_curves), on=key_g, how="left", validate="one_to_one")
    if C4.S_sim_c.isna().any() or G4.S_fit.isna().any():
        stop("S's additions did not match every row")
    out.mkdir(parents=True, exist_ok=True)
    C4.to_csv(out / "age_shape_v4_cells.csv", index=False)
    V3.to_csv(out / "age_shape_v4_vsFA.csv", index=False)
    G4.to_csv(out / "age_shape_v4_curves.csv", index=False)
    for roi in ROIS:
        R, Y, full = keep[roi]
        sel = C4[(C4.shell == 1500) & (C4.roi == roi)].to_dict("records")
        gsel = G4[(G4.shell == 1500) & (G4.roi == roi)].to_dict("records")
        display(R, Y, full, sel, gsel, roi, out / f"age_shape_v4_{SHOW[roi]}_b1500.png")
    report(C4, V3)
    print(f"\nwrote 3 CSVs and 2 PNGs to {out.name}/", flush=True)


if __name__ == "__main__":
    main()
