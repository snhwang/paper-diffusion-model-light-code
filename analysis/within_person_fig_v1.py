"""Figure of within-person change in NK and FA (PLAN_within_person_fig_v1.md in the paper repo, sha256 8153ac7a,
approved by Scott 2026-12-15 21:40, "yes").

It draws the within-person models of PLAN_longitudinal_nk_v1 (59bcff47, jobs 2088 and 2161) the way the Jensen gap
paper draws its own (paper-jensen-gap-revision, analysis/fig_region.py, Figure 6c and 6d). It tests nothing new.

Cell. b = 1500 and SCR, the paper's primary cell. Sessions, region values, covariates and participants come from
longitudinal_nk_v1.py (region_table, session_table, prep), which this script imports and does not change.

Checks before anything is drawn or written (exit 3 if either fails):
  1. The first-visit region values reproduce the paper's v2k_regions tables (the check of job 2161, REPRO_TOL 1e-9).
  2. For NK and FA, model A's rate, interval and p, model B's rates and intervals at 45, 60 and 75, its interaction p
     and the first-visit mean equal longitudinal_nk_v1_rates.csv to REL_TOL relative.
New, and needed only to draw model B:
  - the rate and its 95% Wald interval at first-visit ages 40 to 85 in 1-year steps (rates_b's linear combination),
  - the model's mean level at first-visit age a, the fixed-effect prediction at t = 0 with age_c = (a - 60)/10 and
    every other covariate column at its mean over sessions.
Both in percent of the first-visit mean, the unit of SI Table S5.

Figure. Panel (a) NK and (b) FA. Each participant is a thin line through their sessions, at age at the first kept
session plus the exact time since it, in percent from the first-visit mean. Black segments show model B's change over
10 years from first-visit ages 45, 60 and 75, starting at the model's mean level there. The inset shows model B's rate
against first-visit age with its 95% band. The label gives model A's rate and interval and model B's interaction p.
The PNG shows individual participants and is opened on Scott's screen only.

Outputs (WPF_OUT, default paper-diffusion-model-light-c5-work/within_person_fig_v1):
  within_person_fig_v1_curves.csv (aggregates), within_person_fig_v1_repro.csv (aggregates),
  within_person_fig_v1.png
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       python within_person_fig_v1.py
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

OUT = Path(os.environ.get("WPF_OUT", str(BASE.parent.parent / "paper-diffusion-model-light-c5-work"
                                         / "within_person_fig_v1")))
RATES_CSV = Path(os.environ.get("WPF_RATES_CSV", str(M.REF / "longitudinal_nk_v1_rates.csv")))
CELL = (1500, "SCR")
METRICS = ("NK", "FA")
GRID = np.arange(40, 86, dtype=float)
SEG_AGES = (45, 60, 75)
REL_TOL = 1e-8
LINE = "#335577"      # the blue of Figure 6's points
BAND, CURVE = "#f4a582", "#b2182b"   # Figure 6's band and curve
FORMULA_B = "{col} ~ age_c + t + t:age_c + " + " + ".join(M.COV)


# ---------------------------------------------------------------- model B on a grid

def fit_b(s, col):
    """Model B exactly as longitudinal_nk_v1.rates_b fits it."""
    return M.mixed(s, FORMULA_B.format(col=col))


def level_at(m, a):
    """Model B's mean level at first-visit age a. Fixed-effect prediction at t = 0, age_c = (a - 60)/10, every other
    column of the fixed-effect design at its mean over sessions."""
    fe = m.fe_params
    x = pd.Series(np.asarray(m.model.exog, float).mean(axis=0), index=m.model.exog_names)
    x["age_c"], x["t"], x["t:age_c"] = (a - 60) / 10, 0.0, 0.0
    return float(x[fe.index].to_numpy(float) @ fe.to_numpy(float))


def curve(s, col, mu, ages=GRID):
    """Model B's rate, 95% Wald interval and mean level at each first-visit age. Raw units and percent of mu."""
    m = fit_b(s, col)
    if m is None:
        M.stop(f"model B could not be fitted for {col}")
    cov = m.cov_params()
    rows = []
    for a in ages:
        b, lo, hi = M.lincomb(m.params, cov, ["t", "t:age_c"], [1.0, (a - 60) / 10])
        lev = level_at(m, a)
        rows.append(dict(age=float(a), rate=b, ci_lo=lo, ci_hi=hi, level=lev, rate_pct=100 * b / mu,
                         ci_lo_pct=100 * lo / mu, ci_hi_pct=100 * hi / mu, level_pct=100 * (lev / mu - 1),
                         p_interaction=float(m.pvalues["t:age_c"])))
    return pd.DataFrame(rows), m


# ---------------------------------------------------------------- reproduction of the stored rates

def compare(new, old, tol=REL_TOL):
    """new and old map a key (metric, model, age, quantity) to a value. Returns the rows and the largest relative
    difference (inf for a key missing from new or a NaN on one side only)."""
    rows, worst = [], 0.0
    for k, v0 in old.items():
        v1 = new.get(k, np.nan)
        if np.isnan(v0) and np.isnan(v1):
            rel = 0.0
        elif np.isnan(v0) or np.isnan(v1):
            rel = np.inf
        else:
            rel = abs(v1 - v0) / max(abs(v0), 1e-300)
        worst = max(worst, rel)
        rows.append(dict(metric=k[0], model=k[1], age=k[2], quantity=k[3], stored=v0, new=v1, rel_diff=rel,
                         ok=rel <= tol))
    return pd.DataFrame(rows), worst


def stored_values(stored, name):
    st = stored[(stored.shell == CELL[0]) & (stored.ROI == CELL[1]) & (stored.metric == name)]
    a = st[st.model == "A"].iloc[0]
    out = {(name, "A", None, q): float(a[q]) for q in ("rate", "ci_lo", "ci_hi", "p", "first_mean")}
    for age in M.AGES:
        b = st[(st.model == "B") & (st.age == age)].iloc[0]
        for q in ("rate", "ci_lo", "ci_hi", "p_interaction"):
            out[(name, "B", float(age), q)] = float(b[q])
    return out


def new_values(s, name):
    col = M.DESC[name]
    mu = float(s.loc[s.t == 0, col].mean())
    w, lo, hi, p = M.rate_a(s, col)
    out = {(name, "A", None, "rate"): w, (name, "A", None, "ci_lo"): lo, (name, "A", None, "ci_hi"): hi,
           (name, "A", None, "p"): p, (name, "A", None, "first_mean"): mu}
    rb, pint = M.rates_b(s, col)
    for age, (b, l, h) in rb.items():
        out[(name, "B", float(age), "rate")] = b
        out[(name, "B", float(age), "ci_lo")] = l
        out[(name, "B", float(age), "ci_hi")] = h
        out[(name, "B", float(age), "p_interaction")] = pint
    return out


# ---------------------------------------------------------------- figure

def trajectories(s, col, mu):
    """One row per session, x = age at the first kept session plus t, y = 100 (value / mu - 1)."""
    return pd.DataFrame(dict(Subject_ID=s.Subject_ID.to_numpy(), x=(s.age_bl + s.t).to_numpy(float),
                             y=(100 * (s[col] / mu - 1)).to_numpy(float)))


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p <= 0:   # below the smallest double
        return r"$<10^{-300}$"
    if p >= 1e-3:
        return f"{p:.3f}"
    e = int(np.floor(np.log10(p)))
    return rf"${p / 10 ** e:.0f}\times10^{{{e}}}$"


def draw(panels, path):
    """panels: list of (title, traj frame, curve frame, model A (rate, lo, hi) in percent). Returns the number of
    participants with a point outside each panel's y limits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, axs = plt.subplots(1, len(panels), figsize=(7.0, 3.3))
    axs = np.atleast_1d(axs)
    clipped = []
    for ax, (title, tr, cv, ra) in zip(axs, panels):
        lo_y = 5 * np.floor(np.percentile(tr.y, 0.5) / 5)
        hi_y = 5 * np.ceil(np.percentile(tr.y, 99.5) / 5)
        segs = [g.sort_values("x")[["x", "y"]].to_numpy(float) for _, g in tr.groupby("Subject_ID")]
        ax.add_collection(LineCollection(segs, colors=LINE, linewidths=0.3, alpha=0.18, rasterized=True))
        out = tr.groupby("Subject_ID").y.agg(lambda v: bool(((v < lo_y) | (v > hi_y)).any()))
        clipped.append(int(out.sum()))
        for a in SEG_AGES:
            r = cv[cv.age == a].iloc[0]
            ax.plot([a, a + 10], [r.level_pct, r.level_pct + 10 * r.rate_pct], color="black", lw=1.4,
                    solid_capstyle="round", zorder=4)
        ax.set_xlim(35, 100)
        ax.set_ylim(lo_y, hi_y)
        ax.axhline(0, color="0.8", lw=0.5, zorder=1)
        ax.set_xlabel("age (years)")
        ax.set_title(title, fontsize=8)
        p_int = float(cv.p_interaction.iloc[0])
        ax.text(0.03, 0.04, f"within person {ra[0]:+.3f}% per year [{ra[1]:+.3f}, {ra[2]:+.3f}]\n"
                f"rate depends on age at first visit, p = {fmt_p(p_int)}",
                transform=ax.transAxes, fontsize=6.3, va="bottom",
                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.2), zorder=5)
        ins = ax.inset_axes([0.60, 0.64, 0.37, 0.31])
        ins.fill_between(cv.age, cv.ci_lo_pct, cv.ci_hi_pct, color=BAND, alpha=0.6, lw=0)
        ins.plot(cv.age, cv.rate_pct, color=CURVE, lw=1.0)
        ins.axhline(0, color="0.55", lw=0.5)
        seg = cv[cv.age.isin(SEG_AGES)]
        ins.plot(seg.age, seg.rate_pct, "o", color="black", ms=2.2, zorder=3)
        ins.set_xlim(40, 85)
        ins.set_xticks(list(SEG_AGES))
        ins.tick_params(labelsize=5.5, length=2, pad=1)
        ins.set_xlabel("age at first visit", fontsize=5.5, labelpad=1)
        ins.set_ylabel("% per year", fontsize=5.5, labelpad=1)
        ins.patch.set_alpha(0.85)
    axs[0].set_ylabel("% from the first-visit mean")
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
    return clipped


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
    s = M.prep(R, *CELL)
    print(f"cell b={CELL[0]} {CELL[1]}: {s.Subject_ID.nunique()} participants, {len(s)} sessions", flush=True)

    stored = pd.read_csv(RATES_CSV)
    new, old = {}, {}
    for name in METRICS:
        old.update(stored_values(stored, name))
        new.update(new_values(s, name))
    rep, worst = compare(new, old)
    print(f"check 2, the stored rates of models A and B: {int(rep.ok.sum())} of {len(rep)} values within {REL_TOL:g}, "
          f"largest relative difference {worst:.3g}", flush=True)
    if worst > REL_TOL:
        print(rep[~rep.ok].to_string(index=False), flush=True)
        M.stop("models A and B do not reproduce longitudinal_nk_v1_rates.csv")

    curves, panels = [], []
    for tag, name in zip("ab", METRICS):
        col = M.DESC[name]
        mu = float(s.loc[s.t == 0, col].mean())
        cv, _ = curve(s, col, mu)
        for a in M.AGES:   # the grid's rows at 45, 60 and 75 are the stored ones
            r = cv[cv.age == a].iloc[0]
            if r.rate != new[(name, "B", float(a), "rate")]:
                M.stop(f"the curve at {a} differs from rates_b for {name}")
        w, lo, hi = (new[(name, "A", None, q)] for q in ("rate", "ci_lo", "ci_hi"))
        panels.append((f"({tag}) {name}, superior corona radiata, b = 1500 s/mm$^2$", trajectories(s, col, mu), cv,
                       (100 * w / mu, 100 * lo / mu, 100 * hi / mu)))
        curves.append(cv.assign(shell=CELL[0], ROI=CELL[1], metric=name, first_mean=mu,
                                n_participants=s.Subject_ID.nunique(), n_sessions=len(s)))
    OUT.mkdir(parents=True, exist_ok=True)
    clipped = draw(panels, OUT / "within_person_fig_v1.png")
    cols = ["shell", "ROI", "metric", "age", "rate_pct", "ci_lo_pct", "ci_hi_pct", "level_pct", "rate", "ci_lo",
            "ci_hi", "level", "first_mean", "p_interaction", "n_participants", "n_sessions"]
    cur = pd.concat(curves, ignore_index=True)[cols]
    cur.to_csv(OUT / "within_person_fig_v1_curves.csv", index=False)
    rep.to_csv(OUT / "within_person_fig_v1_repro.csv", index=False)
    for name, c in zip(METRICS, clipped):
        print(f"{name}: {c} participants with a point outside the y limits", flush=True)
    show = cur[cur.age.isin(SEG_AGES)][["metric", "age", "rate_pct", "ci_lo_pct", "ci_hi_pct", "level_pct"]]
    print(show.round(4).to_string(index=False), flush=True)
    print(f"wrote {OUT.name}/within_person_fig_v1_curves.csv, within_person_fig_v1_repro.csv, "
          f"within_person_fig_v1.png", flush=True)


if __name__ == "__main__":
    main()
