"""Checks on how the within-person rate depends on age at the first visit, and a clearer within-person figure
(PLAN_within_person_age_v1.md in the paper repo, sha256 a83a95ae, approved by Scott 2026-12-15, "Agree to plan.").

Cell b = 1500 SCR, metrics NK and FA, the cell and panels of the within-person figure (job 2252). Sessions,
covariates and models come from longitudinal_nk_v1.py and the figure helpers from within_person_fig_v1.py. This script
imports both and changes neither. The spline basis is age_shape_v2.rcs.

Reproduction first (exit 3 if any fails):
  1. the paper's first-visit regions (REPRO_TOL 1e-9, as in jobs 2161 and 2252),
  2. models A and B against longitudinal_nk_v1_rates.csv (as in job 2252),
  3. model A under checks 1 to 5 (longitudinal_nk_v1.cell) against longitudinal_nk_v1_checks.csv, every numeric
     field of every row of the cell, to REL_TOL relative.
Stored tables are read with pandas' exact (round_trip) float parser, so a difference comes from the fit, not parsing.
Step 1. Model B (metric ~ age_c + t + t:age_c + covariates, random intercept) plus each check of model A:
  0 model B, no check
  1 era      plus the time-varying AABC-era indicator
  2 HCP-A    HCP-A sessions only, participants with two or more, time and age from the first HCP-A session
  3 site     t x site with one common age term. A second fit adds t x age_c x site, and a joint Wald test (3 df)
             asks whether the age term differs between sites. That fit's per-site age terms are listed too.
  4 noise    plus the time-varying noise power 1/SNR0^2 (z-scored)
  5 scanner  without participants whose scanner label changed
  Reported: the age term (t:age_c, the change in the yearly rate per decade of age at the first visit) with its 95%
  CI and p, and the rates at first-visit ages 45, 60 and 75 with 95% CIs (not for check 3). Percent of the cell's
  first-visit mean, the unit of SI Table S5.
Step 2. Model S puts a restricted cubic spline in age at the first visit into the level and the rate, with 4 knots at
  the 5th, 35th, 65th and 95th percentiles of the participants' first-visit ages. The two nonlinear columns are
  divided by their SD over sessions (a rescaling that changes no fit or test). A joint Wald test (2 df) asks whether
  the rate's nonlinear terms are zero. S's rate is computed on ages 40 to 85 with a 95% pointwise band. Model S0 has
  the spline in the level only, and its age term is reported beside B's.
Figure (display only). Four panels on two rows. (a) NK and (b) FA show each participant's visits with the model's
  10-year segments from first-visit ages 45, 60 and 75. (c) NK and (d) FA show the yearly rate against age at the first
  visit with its 95% band. Each metric uses model B, or model S if its nonlinear test gives p < 0.05 (the plan's
  rule), for both its segments and its rate panel.

Outputs (WPA_OUT, default paper-diffusion-model-light-c5-work/within_person_age_v1):
  within_person_age_v1_checks.csv, within_person_age_v1_shape.csv, within_person_age_v1_repro.csv (aggregates),
  within_person_fig_v2.png (one line per participant, no IDs, opened on Scott's screen only).
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       python within_person_age_v1.py
Exit 3 on a failed reproduction check.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as F  # noqa: E402
from age_shape_v2 import rcs  # noqa: E402

OUT = Path(os.environ.get("WPA_OUT", str(BASE.parent.parent / "paper-diffusion-model-light-c5-work"
                                         / "within_person_age_v1")))
CHECKS_CSV = Path(os.environ.get("WPA_CHECKS_CSV", str(M.REF / "longitudinal_nk_v1_checks.csv")))
CELL, METRICS, GRID, SEG_AGES, REL_TOL = F.CELL, F.METRICS, F.GRID, F.SEG_AGES, F.REL_TOL
KNOTS_Q = (0.05, 0.35, 0.65, 0.95)
ALPHA = 0.05
CHECK_FIELDS = ("n_participants", "n_sessions", "rate", "ci_lo", "ci_hi", "p", "rate_pct", "ci_lo_pct", "ci_hi_pct",
                "step_pct", "p_step", "p_sites_equal")


# ---------------------------------------------------------------- helpers

def covs(extra=()):
    return " + ".join(M.COV + list(extra))


def term(m, name):
    ci = m.conf_int()
    return float(m.params[name]), float(ci.loc[name, 0]), float(ci.loc[name, 1]), float(m.pvalues[name])


def wald(m, names):
    """Joint Wald test that the named fixed effects are zero. Returns (statistic, df, p)."""
    b = m.params[names].to_numpy(float)
    V = m.cov_params().loc[names, names].to_numpy(float)
    stat = float(b @ np.linalg.solve(V, b))
    return stat, len(names), float(stats.chi2.sf(stat, len(names)))


def level(m, setvals):
    """Fixed-effect prediction at t = 0 (every column named t or t:...) with the named columns set and every other
    column of the design at its mean over sessions. For model B this is within_person_fig_v1.level_at."""
    fe = m.fe_params
    x = pd.Series(np.asarray(m.model.exog, float).mean(axis=0), index=m.model.exog_names)
    for k in x.index:
        if k == "t" or k.startswith("t:"):
            x[k] = 0.0
    for k, v in setvals.items():
        x[k] = v
    return float(x[fe.index].to_numpy(float) @ fe.to_numpy(float))


def hcpa_only(s):
    """Check 2's sessions, built as in longitudinal_nk_v1.cell."""
    h = s[s.study == "HCA"]
    h = h[h.groupby("Subject_ID").visit.transform("nunique") >= 2].copy()
    if not len(h):
        return h
    first = h.groupby("Subject_ID").days_from_V1.transform("min")
    h["t"] = (h.days_from_V1 - first) / 365.25
    h["age_bl"] = h.Subject_ID.map(h[h.days_from_V1 == first].drop_duplicates("Subject_ID").set_index("Subject_ID").age)
    return M.add_terms(h.reset_index(drop=True))


def scanner_unchanged(s):
    """Check 5's sessions, built as in longitudinal_nk_v1.cell."""
    changed = s.groupby("Subject_ID").scanner.transform("nunique") > 1
    return M.add_terms(s[~changed].reset_index(drop=True))


# ---------------------------------------------------------------- step 1, checks on the age term

def b_row(m, d, mu, name, check, rates=True):
    g, glo, ghi, gp = term(m, "t:age_c")
    row = dict(shell=CELL[0], ROI=CELL[1], metric=name, check=check, site="", n_participants=d.Subject_ID.nunique(),
               n_sessions=len(d), age_term=g, age_lo=glo, age_hi=ghi, age_p=gp, age_term_pct=100 * g / mu,
               age_lo_pct=100 * glo / mu, age_hi_pct=100 * ghi / mu, first_mean=mu)
    if rates:
        cov = m.cov_params()
        for a in M.AGES:
            b, lo, hi = M.lincomb(m.params, cov, ["t", "t:age_c"], [1.0, (a - 60) / 10])
            row.update({f"rate{a}_pct": 100 * b / mu, f"lo{a}_pct": 100 * lo / mu, f"hi{a}_pct": 100 * hi / mu})
    return row


def site_check(s, col, mu, name):
    """Check 3. Returns its rows (the common age term, then per-site age terms) and the Wald p."""
    m1 = M.mixed(s, f"{col} ~ age_c + t:C(site) + t:age_c + {covs()}")
    m2 = M.mixed(s, f"{col} ~ age_c + t:C(site) + t:age_c + t:age_c:C(site) + {covs()}")
    if m1 is None or m2 is None:
        return [dict(shell=CELL[0], ROI=CELL[1], metric=name, check="3 site", note="not estimable")], np.nan
    diffs = [k for k in m2.params.index if "age_c" in k and "C(site)" in k]
    _, df, p = wald(m2, diffs)
    row = b_row(m1, s, mu, name, "3 site", rates=False)
    row.update(p_sites_differ=p, wald_df=df)
    rows = [row]
    cov = m2.cov_params()
    sites = sorted(s.site.unique())
    for site in sites:
        names = ["t:age_c"] + [k for k in diffs if f"[T.{site}]" in k]
        b, lo, hi = M.lincomb(m2.params, cov, names, [1.0] * len(names))
        rows.append(dict(shell=CELL[0], ROI=CELL[1], metric=name, check="3 site, per site", site=site,
                         n_participants=s[s.site == site].Subject_ID.nunique(), age_term=b, age_lo=lo, age_hi=hi,
                         age_term_pct=100 * b / mu, age_lo_pct=100 * lo / mu, age_hi_pct=100 * hi / mu,
                         p_sites_differ=p, first_mean=mu))
    return rows, p


def checks_b(s, col, mu, name):
    rows = []

    def add(check, d, extra=()):
        if d.Subject_ID.nunique() < 20:
            rows.append(dict(shell=CELL[0], ROI=CELL[1], metric=name, check=check,
                             n_participants=d.Subject_ID.nunique(), note="fewer than 20 participants, not fitted"))
            return
        m = M.mixed(d, f"{col} ~ age_c + t + t:age_c + {covs(extra)}")
        if m is None:
            rows.append(dict(shell=CELL[0], ROI=CELL[1], metric=name, check=check, note="not estimable"))
            return
        rows.append(b_row(m, d, mu, name, check))

    add("0 model B", s)
    add("1 era", s, ["aabc"])
    add("2 HCP-A only", hcpa_only(s))
    rows += site_check(s, col, mu, name)[0]
    add("4 noise", s, ["noisepow_z"])
    add("5 scanner unchanged", scanner_unchanged(s))
    return rows


# ---------------------------------------------------------------- step 2, the shape of the rate

def knots_for(s):
    return np.quantile(s.drop_duplicates("Subject_ID").age_bl.to_numpy(float), KNOTS_Q)


def spline_cols(age, knots, sd=None):
    B = rcs(np.asarray(age, float), knots)[:, 1:]
    if sd is None:
        sd = B.std(axis=0)
    return B / sd, sd


def model_s(s, col, mu, knots):
    """Models S and S0. Returns S's curve on GRID, the 2-df Wald test and S0's age term."""
    d = s.copy()
    Bn, sd = spline_cols(d.age_bl, knots)
    d["n1"], d["n2"] = Bn[:, 0], Bn[:, 1]
    mS = M.mixed(d, f"{col} ~ age_c + n1 + n2 + t + t:age_c + t:n1 + t:n2 + {covs()}")
    mS0 = M.mixed(d, f"{col} ~ age_c + n1 + n2 + t + t:age_c + {covs()}")
    if mS is None or mS0 is None:
        M.stop(f"model S or S0 could not be fitted for {col}")
    stat, df, p = wald(mS, ["t:n1", "t:n2"])
    cov = mS.cov_params()
    rows = []
    for a in GRID:
        nb, _ = spline_cols([a], knots, sd)
        w = [1.0, (a - 60) / 10, nb[0, 0], nb[0, 1]]
        b, lo, hi = M.lincomb(mS.params, cov, ["t", "t:age_c", "t:n1", "t:n2"], w)
        lev = level(mS, {"age_c": (a - 60) / 10, "n1": nb[0, 0], "n2": nb[0, 1]})
        rows.append(dict(age=float(a), rate=b, ci_lo=lo, ci_hi=hi, level=lev, rate_pct=100 * b / mu,
                         ci_lo_pct=100 * lo / mu, ci_hi_pct=100 * hi / mu, level_pct=100 * (lev / mu - 1)))
    g0 = term(mS0, "t:age_c")
    info = dict(wald_stat=stat, wald_df=df, p_nonlin=p, s0_age_term=g0[0], s0_age_lo=g0[1], s0_age_hi=g0[2],
                s0_age_p=g0[3], knots=list(knots))
    return pd.DataFrame(rows), info


def choose(p_nonlin):
    """The plan's rule. Model S if the nonlinear test gives p < 0.05, otherwise model B."""
    return "S" if np.isfinite(p_nonlin) and p_nonlin < ALPHA else "B"


# ---------------------------------------------------------------- reproduction of model A's checks

def check_key(name, r):
    site = r.get("site")
    return (name, str(r.get("check")), site if isinstance(site, str) else "")


def check_values(rows, name):
    out = {}
    for r in rows:
        k = check_key(name, r)
        for f in CHECK_FIELDS:
            v = r.get(f, np.nan)
            out[k + (f,)] = float(v) if v is not None and v == v else np.nan
    return out


def compare(new, old, tol=REL_TOL):
    """Like within_person_fig_v1.compare, for keys (metric, check, site, field)."""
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
        rows.append(dict(metric=k[0], check=k[1], site=k[2], field=k[3], stored=v0, new=v1, rel_diff=rel,
                         ok=rel <= tol))
    return pd.DataFrame(rows), worst


def repro_checks(s, stored):
    new, old = {}, {}
    for name in METRICS:
        _, rows = M.cell(s, CELL[0], CELL[1], name, M.DESC[name], {})
        new.update(check_values(rows, name))
        st = stored[(stored.shell == CELL[0]) & (stored.ROI == CELL[1]) & (stored.metric == name)]
        old.update(check_values(st.to_dict("records"), name))
    return compare(new, old)


# ---------------------------------------------------------------- figure

def draw(panels, path):
    """panels: one dict per metric with name, traj, curve (age, rate_pct, ci_lo_pct, ci_hi_pct, level_pct), model,
    rate_a (percent triple), p_age and p_nonlin. Returns the number of participants with a point outside each top
    panel's y limits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    fig, axs = plt.subplots(2, len(panels), figsize=(7.0, 5.6), gridspec_kw=dict(height_ratios=[1.3, 0.85]),
                            squeeze=False)
    clipped = []
    box = dict(facecolor="white", alpha=0.85, lw=0, pad=1.2)
    for j, pnl in enumerate(panels):
        tr, cv, name = pnl["traj"], pnl["curve"], pnl["name"]
        ax = axs[0, j]
        lo_y = 5 * np.floor(np.percentile(tr.y, 0.5) / 5)
        hi_y = 5 * np.ceil(np.percentile(tr.y, 99.5) / 5)
        segs = [g.sort_values("x")[["x", "y"]].to_numpy(float) for _, g in tr.groupby("Subject_ID")]
        ax.add_collection(LineCollection(segs, colors=F.LINE, linewidths=0.3, alpha=0.18, rasterized=True))
        out = tr.groupby("Subject_ID").y.agg(lambda v: bool(((v < lo_y) | (v > hi_y)).any()))
        clipped.append(int(out.sum()))
        for a in SEG_AGES:
            r = cv[cv.age == a].iloc[0]
            ax.plot([a, a + 10], [r.level_pct, r.level_pct + 10 * r.rate_pct], color="black", lw=1.4,
                    solid_capstyle="round", zorder=4)
            ax.annotate(f"{a}", (a, r.level_pct), xytext=(-2, 2), textcoords="offset points", ha="right",
                        va="bottom", fontsize=6, zorder=5, bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=0.4))
        ax.set_xlim(35, 100)
        ax.set_ylim(lo_y, hi_y)
        ax.axhline(0, color="0.8", lw=0.5, zorder=1)
        ax.set_xlabel("age (years)")
        ax.set_title(f"({'ab'[j]}) {name}, each participant's visits", fontsize=8)
        ra = pnl["rate_a"]
        ax.text(0.03, 0.04, f"within person {ra[0]:+.3f}% per year [{ra[1]:+.3f}, {ra[2]:+.3f}]\n"
                f"rate depends on age at first visit, p = {F.fmt_p(pnl['p_age'])}",
                transform=ax.transAxes, fontsize=6.3, va="bottom", bbox=box, zorder=5)
        if j == 0:
            hl = [Line2D([], [], color=F.LINE, lw=0.8, alpha=0.7, label="one participant's visits"),
                  Line2D([], [], color="black", lw=1.4, label="model, 10 years from a first\nvisit at 45, 60 or 75")]
            ax.legend(handles=hl, loc="upper right", fontsize=6, frameon=True, framealpha=0.9, edgecolor="none")
            ax.set_ylabel("difference from the group's\nfirst-visit mean (%)")

        ax = axs[1, j]
        ax.fill_between(cv.age, cv.ci_lo_pct, cv.ci_hi_pct, color=F.BAND, alpha=0.6, lw=0)
        ax.plot(cv.age, cv.rate_pct, color=F.CURVE, lw=1.1)
        ax.axhline(0, color="0.55", lw=0.5)
        seg = cv[cv.age.isin(SEG_AGES)]
        ax.plot(seg.age, seg.rate_pct, "o", color="black", ms=2.6, zorder=3)
        for r in seg.itertuples():
            ax.annotate(f"{int(r.age)}", (r.age, r.rate_pct), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6)
        ax.set_xlim(40, 85)
        ax.set_xlabel("age at first visit (years)")
        ax.set_title(f"({'cd'[j]}) {name}, change per year by age at first visit", fontsize=8)
        shape = "straight line in age" if pnl["model"] == "B" else "spline in age"
        ax.text(0.03, 0.04, f"{shape}, curvature p = {F.fmt_p(pnl['p_nonlin'])}", transform=ax.transAxes,
                fontsize=6.3, va="bottom", bbox=box, zorder=5)
        if j == 0:
            ax.set_ylabel("change per year\n(% of the first-visit mean)")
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

    stored = pd.read_csv(F.RATES_CSV, float_precision="round_trip")
    new, old = {}, {}
    for name in METRICS:
        old.update(F.stored_values(stored, name))
        new.update(F.new_values(s, name))
    rep2, worst2 = F.compare(new, old)
    print(f"check 2, the stored rates of models A and B: {int(rep2.ok.sum())} of {len(rep2)} values within "
          f"{REL_TOL:g}, largest relative difference {worst2:.3g}", flush=True)
    if worst2 > REL_TOL:
        print(rep2[~rep2.ok].to_string(index=False), flush=True)
        M.stop("models A and B do not reproduce longitudinal_nk_v1_rates.csv")
    rep3, worst3 = repro_checks(s, pd.read_csv(CHECKS_CSV, float_precision="round_trip"))
    print(f"check 3, model A's checks: {int(rep3.ok.sum())} of {len(rep3)} values within {REL_TOL:g}, largest "
          f"relative difference {worst3:.3g}", flush=True)
    if worst3 > REL_TOL:
        print(rep3[~rep3.ok].to_string(index=False), flush=True)
        M.stop("model A's checks do not reproduce longitudinal_nk_v1_checks.csv")

    knots = knots_for(s)
    print("knots (age at the first visit): " + ", ".join(f"{k:.2f}" for k in knots), flush=True)
    check_rows, shapes, panels, summary = [], [], [], []
    for name in METRICS:
        col = M.DESC[name]
        mu = float(s.loc[s.t == 0, col].mean())
        check_rows += checks_b(s, col, mu, name)
        cvB, mB = F.curve(s, col, mu)
        cvS, info = model_s(s, col, mu, knots)
        use = choose(info["p_nonlin"])
        b0 = term(mB, "t:age_c")
        summary.append(dict(metric=name, b_age_term_pct=100 * b0[0] / mu, b_age_lo_pct=100 * b0[1] / mu,
                            b_age_hi_pct=100 * b0[2] / mu, b_age_p=b0[3],
                            s0_age_term_pct=100 * info["s0_age_term"] / mu, s0_age_lo_pct=100 * info["s0_age_lo"] / mu,
                            s0_age_hi_pct=100 * info["s0_age_hi"] / mu, s0_age_p=info["s0_age_p"],
                            wald_stat=info["wald_stat"], wald_df=info["wald_df"], p_nonlin=info["p_nonlin"],
                            drawn=use))
        for tag, cv in (("B", cvB), ("S", cvS)):
            shapes.append(cv[["age", "rate_pct", "ci_lo_pct", "ci_hi_pct", "level_pct", "rate", "ci_lo", "ci_hi",
                              "level"]].assign(shell=CELL[0], ROI=CELL[1], metric=name, model=tag, first_mean=mu,
                                               p_nonlin=info["p_nonlin"], drawn=(tag == use),
                                               knots=" ".join(f"{k:.4f}" for k in knots),
                                               n_participants=s.Subject_ID.nunique(), n_sessions=len(s)))
        w, lo, hi = (new[(name, "A", None, q)] for q in ("rate", "ci_lo", "ci_hi"))
        panels.append(dict(name=name, traj=F.trajectories(s, col, mu), curve=cvS if use == "S" else cvB, model=use,
                           rate_a=(100 * w / mu, 100 * lo / mu, 100 * hi / mu),
                           p_age=float(cvB.p_interaction.iloc[0]), p_nonlin=info["p_nonlin"]))

    OUT.mkdir(parents=True, exist_ok=True)
    clipped = draw(panels, OUT / "within_person_fig_v2.png")
    chk = pd.DataFrame(check_rows)
    chk.to_csv(OUT / "within_person_age_v1_checks.csv", index=False)
    shp = pd.concat(shapes, ignore_index=True)
    shp.to_csv(OUT / "within_person_age_v1_shape.csv", index=False)
    pd.concat([rep2.assign(source="rates"), rep3.assign(source="checks")], ignore_index=True).to_csv(
        OUT / "within_person_age_v1_repro.csv", index=False)
    pd.set_option("display.width", 200)
    show = ["metric", "check", "site", "n_participants", "age_term_pct", "age_lo_pct", "age_hi_pct", "age_p",
            "p_sites_differ"] + [f"{k}{a}_pct" for a in M.AGES for k in ("rate", "lo", "hi")]
    print("Step 1, model B's age term (% per year per decade) and rates (% per year)", flush=True)
    print(chk[[c for c in show if c in chk]].to_string(index=False, float_format=lambda v: f"{v:.4g}"), flush=True)
    print("Step 2, the shape of the rate", flush=True)
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4g}"), flush=True)
    for name in METRICS:
        part = shp[(shp.metric == name) & shp.drawn & shp.age.isin([40.0, 45.0, 60.0, 75.0, 85.0])]
        print(part[["metric", "model", "age", "rate_pct", "ci_lo_pct", "ci_hi_pct", "level_pct"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    for name, c in zip(METRICS, clipped):
        print(f"{name}: {c} participants with a point outside the y limits", flush=True)
    print(f"wrote {OUT.name}/within_person_age_v1_checks.csv, within_person_age_v1_shape.csv, "
          f"within_person_age_v1_repro.csv, within_person_fig_v2.png", flush=True)


if __name__ == "__main__":
    main()
