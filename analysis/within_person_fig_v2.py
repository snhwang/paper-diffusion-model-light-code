"""Figure 8 as two panels with banded straight-line segments (PLAN_within_person_fig_v2.md in the paper repo, sha256
ce9cc192, approved by Scott 2026-12-18, "yes").

It redraws the figure of within_person_fig_v1.py (PLAN_within_person_fig_v1, 8153ac7a, job 2252) without the inset,
and gives each black segment a pointwise 95% band. It fits no new model and tests nothing new. within_person_fig_v1.py
is imported and not changed.

Cell. b = 1500 and SCR, the paper's primary cell. Sessions, region values, covariates and participants come from
longitudinal_nk_v1.py (region_table, session_table, prep).

Checks before anything is drawn or written (exit 3 if any fails):
  1. The first-visit region values reproduce the paper's v2k_regions tables (REPRO_TOL 1e-9).
  2. For NK and FA, model A's rate, interval, p and first-visit mean, and model B's rates and intervals at 45, 60 and
     75 and its interaction p, equal longitudinal_nk_v1_rates.csv to REL_TOL relative.
  3. Model B's rate, interval, level and interaction p on the 40 to 85 grid equal within_person_fig_v1_curves.csv of
     job 2252 to REL_TOL relative.
New, and needed only to draw the band:
  - model B's mean path from first-visit age a, x(t)'b for t from 0 to 10 years in 0.5-year steps, where x(t) is
    level_at's design row (every covariate column at its mean over sessions) with age_c = (a - 60)/10, t = t and
    t:age_c = t (a - 60)/10,
  - its pointwise 95% Wald interval, x(t)'b +/- 1.959964 sqrt(x(t)' V x(t)), V the fixed-effect block of model B's
    covariance.
Both in percent from the first-visit mean, as the segments are.

Figure. Panel (a) NK and (b) FA, one row. Each participant is a thin line through their sessions. Black segments show
model B's change over 10 years from first-visit ages 45, 60 and 75, each on its band. No inset. The label gives model
A's rate and interval and model B's interaction p. The PNG shows individual participants and is opened on Scott's
screen only.

Outputs (WPF2_OUT, default paper-diffusion-model-light-c5-work/within_person_fig_v2):
  within_person_fig_v2_paths.csv (aggregates), within_person_fig_v2_repro.csv (aggregates), within_person_fig_v4.png
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       WPF2_V1_CURVES=<within_person_fig_v1_curves.csv> python within_person_fig_v2.py
Exit 3 on a failed check.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as W1  # noqa: E402

C5 = BASE.parent.parent / "paper-diffusion-model-light-c5-work"
OUT = Path(os.environ.get("WPF2_OUT", str(C5 / "within_person_fig_v2")))
V1_CURVES = Path(os.environ.get("WPF2_V1_CURVES", str(C5 / "within_person_fig_v1" / "within_person_fig_v1_curves.csv")))
PNG_NAME = "within_person_fig_v4.png"
T_GRID = np.arange(0.0, 10.0 + 1e-9, 0.5)
Z95 = 1.959964
BAND_ALPHA = 0.7
CURVE_Q = ("rate", "ci_lo", "ci_hi", "level", "p_interaction", "first_mean")


# ---------------------------------------------------------------- the band

def design_row(m, a, t):
    """level_at's design row at first-visit age a, moved t years along the path."""
    x = pd.Series(np.asarray(m.model.exog, float).mean(axis=0), index=m.model.exog_names)
    ac = (a - 60) / 10
    x["age_c"], x["t"], x["t:age_c"] = ac, float(t), float(t) * ac
    return x[m.fe_params.index]


def path(m, a, mu, ts=T_GRID):
    """Model B's mean path from first-visit age a with its pointwise 95% Wald band. Raw units and percent from mu."""
    fe = m.fe_params
    V = m.cov_params().loc[fe.index, fe.index].to_numpy(float)
    rows = []
    for t in ts:
        x = design_row(m, a, t).to_numpy(float)
        c = float(x @ fe.to_numpy(float))
        se = float(np.sqrt(x @ V @ x))
        lo, hi = c - Z95 * se, c + Z95 * se
        rows.append(dict(age0=float(a), t=float(t), center=c, lo=lo, hi=hi, se=se,
                         center_pct=100 * (c / mu - 1), lo_pct=100 * (lo / mu - 1), hi_pct=100 * (hi / mu - 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- check 3, the stored curves of job 2252

def curve_values(cv, name, first_mean=None):
    """Map (metric, 'curve', age, quantity) to a value, from a curve frame of within_person_fig_v1.curve or the
    stored CSV."""
    out = {}
    for r in cv.itertuples():
        for q in CURVE_Q:
            if q == "first_mean":
                v = first_mean if first_mean is not None else getattr(r, q)
            else:
                v = getattr(r, q)
            out[(name, "curve", float(r.age), q)] = float(v)
    return out


# ---------------------------------------------------------------- figure

def draw(panels, out_png):
    """panels: list of (title, traj frame, curve frame, paths frame, model A (rate, lo, hi) in percent).
    Returns the participants with a point outside each panel's y limits, the number of axes and of inset axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, axs = plt.subplots(1, len(panels), figsize=(7.0, 3.3))
    axs = np.atleast_1d(axs)
    clipped = []
    for ax, (title, tr, cv, pa, ra) in zip(axs, panels):
        lo_y = 5 * np.floor(np.percentile(tr.y, 0.5) / 5)
        hi_y = 5 * np.ceil(np.percentile(tr.y, 99.5) / 5)
        segs = [g.sort_values("x")[["x", "y"]].to_numpy(float) for _, g in tr.groupby("Subject_ID")]
        ax.add_collection(LineCollection(segs, colors=W1.LINE, linewidths=0.3, alpha=0.18, rasterized=True,
                                         zorder=2))
        out = tr.groupby("Subject_ID").y.agg(lambda v: bool(((v < lo_y) | (v > hi_y)).any()))
        clipped.append(int(out.sum()))
        for a in W1.SEG_AGES:
            p = pa[pa.age0 == a].sort_values("t")
            ax.fill_between(a + p.t, p.lo_pct, p.hi_pct, color=W1.BAND, alpha=BAND_ALPHA, lw=0, zorder=3)
            ax.plot(a + p.t, p.center_pct, color="black", lw=1.4, solid_capstyle="round", zorder=4)
        ax.set_xlim(35, 100)
        ax.set_ylim(lo_y, hi_y)
        ax.axhline(0, color="0.8", lw=0.5, zorder=1)
        ax.set_xlabel("age (years)")
        ax.set_title(title, fontsize=8)
        p_int = float(cv.p_interaction.iloc[0])
        ax.text(0.03, 0.04, f"within person {ra[0]:+.3f}% per year [{ra[1]:+.3f}, {ra[2]:+.3f}]\n"
                f"rate depends on age at first visit, p = {W1.fmt_p(p_int)}",
                transform=ax.transAxes, fontsize=6.3, va="bottom",
                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.2), zorder=5)
    axs[0].set_ylabel("% from the first-visit mean")
    fig.tight_layout()
    n_axes, n_inset = len(fig.axes), sum(len(ax.child_axes) for ax in fig.axes)
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    return clipped, n_axes, n_inset


# ---------------------------------------------------------------- main

def main():
    if M.PS.TAG != "v2" or M.PS.MEASURE != "K":
        M.stop("run with MODELLIGHT_COHORT=v2 and MODELLIGHT_MEASURE=K")
    import v1_analysis as A
    R = M.region_table()
    refs = {sh: pd.read_csv(M.HCP / M.PS.name(f"v1_regions_b{sh}.csv"), low_memory=False) for sh in M.SHELLS}
    n_ref, matched, worst, wcol = M.reproduce_check(R, refs, A.MAPCOLS)
    print(f"check 1, the paper's first-visit regions: {matched} of {n_ref} rows matched, largest relative difference "
          f"{worst:.3g} ({wcol or 'none'})", flush=True)
    if matched != n_ref or worst > M.REPRO_TOL:
        M.stop("the first-visit region values do not reproduce the paper's")
    R = M.session_table(R)
    s = M.prep(R, *W1.CELL)
    print(f"cell b={W1.CELL[0]} {W1.CELL[1]}: {s.Subject_ID.nunique()} participants, {len(s)} sessions", flush=True)

    stored = pd.read_csv(W1.RATES_CSV)
    new, old = {}, {}
    for name in W1.METRICS:
        old.update(W1.stored_values(stored, name))
        new.update(W1.new_values(s, name))
    rep2, worst2 = W1.compare(new, old)
    print(f"check 2, the stored rates of models A and B: {int(rep2.ok.sum())} of {len(rep2)} values within "
          f"{W1.REL_TOL:g}, largest relative difference {worst2:.3g}", flush=True)
    if worst2 > W1.REL_TOL:
        print(rep2[~rep2.ok].to_string(index=False), flush=True)
        M.stop("models A and B do not reproduce longitudinal_nk_v1_rates.csv")

    v1c = pd.read_csv(V1_CURVES)
    new3, old3, panels, paths = {}, {}, [], []
    for tag, name in zip("ab", W1.METRICS):
        col = M.DESC[name]
        mu = float(s.loc[s.t == 0, col].mean())
        cv, m = W1.curve(s, col, mu)
        new3.update(curve_values(cv, name, first_mean=mu))
        st = v1c[(v1c.shell == W1.CELL[0]) & (v1c.ROI == W1.CELL[1]) & (v1c.metric == name)]
        old3.update(curve_values(st, name))
        pa = pd.concat([path(m, a, mu) for a in W1.SEG_AGES], ignore_index=True)
        for a in W1.SEG_AGES:   # the band's center is the segment of v1
            r = cv[cv.age == a].iloc[0]
            p = pa[pa.age0 == a]
            want = r.level_pct + p.t * r.rate_pct
            if not np.allclose(p.center_pct, want, rtol=0, atol=1e-9):
                M.stop(f"the band's center at {a} is not model B's segment for {name}")
        w, lo, hi = (new[(name, "A", None, q)] for q in ("rate", "ci_lo", "ci_hi"))
        panels.append((f"({tag}) {name}, superior corona radiata, b = 1500 s/mm$^2$", W1.trajectories(s, col, mu),
                       cv, pa, (100 * w / mu, 100 * lo / mu, 100 * hi / mu)))
        paths.append(pa.assign(shell=W1.CELL[0], ROI=W1.CELL[1], metric=name, first_mean=mu,
                               n_participants=s.Subject_ID.nunique(), n_sessions=len(s)))
    rep3, worst3 = W1.compare(new3, old3)
    print(f"check 3, the stored curves of job 2252: {int(rep3.ok.sum())} of {len(rep3)} values within "
          f"{W1.REL_TOL:g}, largest relative difference {worst3:.3g}", flush=True)
    if len(rep3) != 2 * len(W1.GRID) * len(CURVE_Q) or worst3 > W1.REL_TOL:
        print(rep3[~rep3.ok].to_string(index=False), flush=True)
        M.stop("model B's curves do not reproduce within_person_fig_v1_curves.csv")

    OUT.mkdir(parents=True, exist_ok=True)
    clipped, n_axes, n_inset = draw(panels, OUT / PNG_NAME)
    cols = ["shell", "ROI", "metric", "age0", "t", "center_pct", "lo_pct", "hi_pct", "center", "lo", "hi", "se",
            "first_mean", "n_participants", "n_sessions"]
    pa_all = pd.concat(paths, ignore_index=True)[cols]
    pa_all.to_csv(OUT / "within_person_fig_v2_paths.csv", index=False)
    pd.concat([rep2.assign(check=2), rep3.assign(check=3)], ignore_index=True).to_csv(
        OUT / "within_person_fig_v2_repro.csv", index=False)
    print(f"figure: {n_axes} axes, {n_inset} inset axes", flush=True)
    for name, c in zip(W1.METRICS, clipped):
        print(f"{name}: {c} participants with a point outside the y limits", flush=True)
    hw = pa_all[pa_all.t.isin([0.0, 10.0])].assign(half_width_pct=lambda d: (d.hi_pct - d.lo_pct) / 2)
    print(hw[["metric", "age0", "t", "center_pct", "half_width_pct"]].round(4).to_string(index=False), flush=True)
    print(f"wrote {OUT.name}/within_person_fig_v2_paths.csv, within_person_fig_v2_repro.csv, {PNG_NAME}", flush=True)


if __name__ == "__main__":
    main()
