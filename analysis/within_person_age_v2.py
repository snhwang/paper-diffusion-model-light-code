"""A simultaneous band for the within-person spline, tested differences between ages, and checks on its shape
(PLAN_within_person_age_v2.md in the paper repo, sha256 1702169c, approved by Scott 2026-12-16, "yes").

Cell b = 1500 SCR, metrics NK and FA, as in within_person_age_v1.py (job 2253). Sessions, covariates and models come
from longitudinal_nk_v1.py, within_person_fig_v1.py and within_person_age_v1.py. This script imports all three and
changes none of them. Model S is v1's spline model. Its rate at first-visit age a is g(a)'b over the coefficients of
t, t:age_c and t x (the nonlinear spline columns).

Reproduction first (exit 3 if any fails):
  1 to 3. job 2253's three checks (the paper's first-visit regions, the stored rates of models A and B, model A's
     confound checks),
  4. model B's age term under each check (within_person_age_v1.checks_b) against within_person_age_v1_checks.csv,
     every numeric field of every row of the cell,
  5. models B and S on the age grid (within_person_fig_v1.curve, within_person_age_v1.model_s) against
     within_person_age_v1_shape.csv,
  6. this script's own main fit (4 knots, no check) against within_person_age_v1.model_s on the grid.
  Each to REL_TOL (1e-8) relative. Stored tables are read with pandas' exact (round_trip) float parser.
Step 1. A simultaneous band for model S's rate on ages 40 to 85 in 1-year steps. c is the 95th percentile of
  max_a |g(a)'z| / se(a) for z from N(0, V), V the covariance of the rate coefficients (Hothorn, Bretz and Westfall
  2008, sections 3.2 and 4, with normal draws because the mixed model's own intervals are normal). NDRAW draws, seeded.
Step 2. The differences of S's rate between ages, 60 minus 45, 75 minus 60 and 75 minus 45, each with a 95% interval
  and an adjusted p that are simultaneous over the three (single-step max-|z| with NDRAW draws). The adjusted p is the
  share of draws whose maximum reaches |z|. When no draw reaches it, p_adj is 1/NDRAW and p_adj_bound is True (the
  true value is smaller).
Step 3. Model S refitted under each check, with the main fit's knots kept in years.
  1 era      plus the AABC-era indicator
  2 HCP-A    HCP-A sessions only, participants with two or more, time and age from the first HCP-A session
  3 site     t x site in place of t, the spline part of the rate common (rates at 45, 60 and 75 are not reported,
             the differences between ages do not depend on site)
  4 noise    plus the noise power 1/SNR0^2 (z-scored)
  5 scanner  without participants whose scanner label changed
Step 4. Model S refitted with 3 knots (10th, 50th and 90th percentiles of first-visit age) and 5 knots (5th, 27.5th,
  50th, 72.5th and 95th), Harrell 2015 Table 2.3.
  Each fit reports the curvature Wald test (k - 2 df), the rates at 45, 60 and 75 with 95% pointwise intervals and
  the three differences with their simultaneous intervals and adjusted p. Percent of the cell's first-visit mean.
Reading (the plan's, printed, not applied to any text here). A difference is named in the text only if its
  simultaneous interval in the main fit excludes zero. It holds if the interval excludes zero with the same sign in
  all five checks and with 3 and 5 knots.
Figure (display only). Panels (a) and (b) as in v1. Panels (c) and (d) draw S's rate with the simultaneous band and
  model B's straight-line rate as a dashed black line, with a legend in (c).

Outputs (WPA2_OUT, default paper-diffusion-model-light-c5-work/within_person_age_v2):
  within_person_age_v2_shape.csv, within_person_age_v2_contrasts.csv, within_person_age_v2_repro.csv (aggregates),
  within_person_fig_v3.png (one line per participant, no IDs, opened on Scott's screen only).
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       python within_person_age_v2.py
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
import within_person_age_v1 as W  # noqa: E402

OUT = Path(os.environ.get("WPA2_OUT", str(BASE.parent.parent / "paper-diffusion-model-light-c5-work"
                                          / "within_person_age_v2")))
V1_CHECKS = Path(os.environ.get("WPA2_V1_CHECKS", str(M.REF / "within_person_age_v1_checks.csv")))
V1_SHAPE = Path(os.environ.get("WPA2_V1_SHAPE", str(M.REF / "within_person_age_v1_shape.csv")))
CELL, METRICS, GRID, SEG_AGES, REL_TOL = W.CELL, W.METRICS, W.GRID, W.SEG_AGES, W.REL_TOL
AGES = M.AGES
PAIRS = ((60, 45), (75, 60), (75, 45))
KNOTS_Q = {3: (0.10, 0.50, 0.90), 4: W.KNOTS_Q, 5: (0.05, 0.275, 0.50, 0.725, 0.95)}
NDRAW = 200_000
SEED = 20261216
Z975 = 1.959964
FITS = ("main", "1 era", "2 HCP-A only", "3 site", "4 noise", "5 scanner unchanged", "3 knots", "5 knots")
SHAPE_FIELDS = ("rate", "ci_lo", "ci_hi", "level", "rate_pct", "ci_lo_pct", "ci_hi_pct", "level_pct")


# ---------------------------------------------------------------- the spline model

def knots_k(s, k):
    """Harrell's knots for k knots at quantiles of the participants' first-visit ages."""
    return np.quantile(s.drop_duplicates("Subject_ID").age_bl.to_numpy(float), KNOTS_Q[k])


def design(s, knots):
    d = s.copy()
    Bn, sd = W.spline_cols(d.age_bl, knots)
    names = [f"n{i + 1}" for i in range(Bn.shape[1])]
    for i, nm in enumerate(names):
        d[nm] = Bn[:, i]
    return d, names, sd


def formula(col, names, extra=(), site=False):
    """For 4 knots and no check this is within_person_age_v1.model_s's formula, term for term."""
    lev = " + ".join(["age_c"] + names)
    rate = " + ".join(["t:age_c"] + [f"t:{n}" for n in names])
    return f"{col} ~ {lev} + {'t:C(site)' if site else 't'} + {rate} + {W.covs(extra)}"


def shape_w(a, knots, sd):
    """Weights of the rate's age-dependent part at age a, over t:age_c and t:n1 ... t:n(k-2)."""
    nb, _ = W.spline_cols([a], knots, sd)
    return np.r_[(a - 60) / 10, nb[0]]


def rate_w(a, knots, sd):
    """Weights of the rate at age a, over t, t:age_c and t:n1 ... t:n(k-2)."""
    return np.r_[1.0, shape_w(a, knots, sd)]


def max_t(Gm, V, seed, ndraw=NDRAW, chunk=20_000):
    """Single-step max-|z| for the contrasts in the rows of Gm with coefficient covariance V. Returns the 95th
    percentile c of max_i |G_i z| / se_i for z from N(0, V), the draws' maxima and the standard errors se_i."""
    Gm = np.atleast_2d(np.asarray(Gm, float))
    se = np.sqrt(np.einsum("ij,jk,ik->i", Gm, V, Gm))
    GL = (Gm @ np.linalg.cholesky(V)) / se[:, None]
    rng = np.random.default_rng(seed)
    mx, done = [], 0
    while done < ndraw:
        m = min(chunk, ndraw - done)
        mx.append(np.max(np.abs(GL @ rng.standard_normal((GL.shape[1], m))), axis=0))
        done += m
    mx = np.concatenate(mx)
    return float(np.quantile(mx, 0.95)), mx, se


def p_adjusted(mx, z):
    """Share of draws whose maximum reaches |z|, and whether no draw did (then 1/len(mx) is an upper bound)."""
    cnt = int((mx >= abs(z)).sum())
    return max(cnt, 1) / len(mx), cnt == 0


def fit_variant(d, col, mu, knots, name, fit, extra=(), site=False, seed=(SEED,)):
    """Model S on sessions d. Returns the contrasts row and (model, spline names, spline SDs), or None for the second
    item if the fit was not possible."""
    row = dict(shell=CELL[0], ROI=CELL[1], metric=name, fit=fit, n_knots=len(knots),
               knots=" ".join(f"{k:.4f}" for k in knots), n_participants=d.Subject_ID.nunique(), n_sessions=len(d),
               first_mean=mu)
    if d.Subject_ID.nunique() < 20:
        row["note"] = "fewer than 20 participants, not fitted"
        return row, None
    dd, names, sd = design(d, knots)
    m = M.mixed(dd, formula(col, names, extra, site))
    if m is None:
        row["note"] = "not estimable"
        return row, None
    nl = [f"t:{n}" for n in names]
    stat, df, p = W.wald(m, nl)
    row.update(wald_stat=stat, wald_df=df, p_nonlin=p)
    cov = m.cov_params()
    if not site:
        for a in AGES:
            b, lo, hi = M.lincomb(m.params, cov, ["t", "t:age_c"] + nl, rate_w(a, knots, sd))
            row.update({f"rate{a}_pct": 100 * b / mu, f"lo{a}_pct": 100 * lo / mu, f"hi{a}_pct": 100 * hi / mu})
    snames = ["t:age_c"] + nl
    D = np.array([shape_w(a2, knots, sd) - shape_w(a1, knots, sd) for a2, a1 in PAIRS])
    c, mx, se = max_t(D, cov.loc[snames, snames].to_numpy(float), list(seed))
    est = D @ m.params[snames].to_numpy(float)
    for (a2, a1), e, s_ in zip(PAIRS, est, se):
        k = f"d{a2}_{a1}"
        pa, bound = p_adjusted(mx, e / s_)
        row.update({f"{k}_pct": 100 * e / mu, f"{k}_lo_pct": 100 * (e - c * s_) / mu,
                    f"{k}_hi_pct": 100 * (e + c * s_) / mu, f"{k}_p_raw": float(2 * stats.norm.sf(abs(e / s_))),
                    f"{k}_p_adj": pa, f"{k}_p_adj_bound": bound})
    row["c_diff"] = c
    return row, (m, names, sd)


def band_curve(fitted, knots, mu, seed):
    """Model S's rate on GRID with its pointwise and simultaneous 95% bands, and its level."""
    m, names, sd = fitted
    rn = ["t", "t:age_c"] + [f"t:{n}" for n in names]
    cov = m.cov_params()
    G = np.array([rate_w(a, knots, sd) for a in GRID])
    c, _, se = max_t(G, cov.loc[rn, rn].to_numpy(float), list(seed))
    rows = []
    for a, g, s_ in zip(GRID, G, se):
        b, lo, hi = M.lincomb(m.params, cov, rn, g)
        nb, _ = W.spline_cols([a], knots, sd)
        lev = W.level(m, {"age_c": (a - 60) / 10, **{n: nb[0, i] for i, n in enumerate(names)}})
        rows.append(dict(age=float(a), rate=b, ci_lo=lo, ci_hi=hi, sim_lo=b - c * s_, sim_hi=b + c * s_, level=lev,
                         rate_pct=100 * b / mu, ci_lo_pct=100 * lo / mu, ci_hi_pct=100 * hi / mu,
                         sim_lo_pct=100 * (b - c * s_) / mu, sim_hi_pct=100 * (b + c * s_) / mu,
                         level_pct=100 * (lev / mu - 1), c_band=c))
    return pd.DataFrame(rows)


def all_fits(s, col, mu, name, mi):
    """The main fit, the five checks and the other two knot counts. Returns the contrasts rows and the main fit."""
    k4 = knots_k(s, 4)
    spec = {"main": (s, k4, (), False), "1 era": (s, k4, ("aabc",), False),
            "2 HCP-A only": (W.hcpa_only(s), k4, (), False), "3 site": (s, k4, (), True),
            "4 noise": (s, k4, ("noisepow_z",), False), "5 scanner unchanged": (W.scanner_unchanged(s), k4, (), False),
            "3 knots": (s, knots_k(s, 3), (), False), "5 knots": (s, knots_k(s, 5), (), False)}
    rows, main = [], None
    for fi, fit in enumerate(FITS):
        d, kn, extra, site = spec[fit]
        row, fitted = fit_variant(d, col, mu, kn, name, fit, extra, site, seed=(SEED, mi, fi))
        rows.append(row)
        if fit == "main":
            main = fitted
    return rows, main, k4


def reading(con):
    """The plan's reading for each metric and pair. Returns one row per (metric, pair)."""
    out = []
    for name in con.metric.unique():
        c = con[con.metric == name].set_index("fit")
        for a2, a1 in PAIRS:
            k = f"d{a2}_{a1}"
            lo, hi = c.loc["main", f"{k}_lo_pct"], c.loc["main", f"{k}_hi_pct"]
            named = bool(lo > 0 or hi < 0)
            sign = np.sign(c.loc["main", f"{k}_pct"])
            fails = [f for f in FITS[1:] if not (np.isfinite(c.loc[f, f"{k}_lo_pct"]) and
                                                 ((sign > 0 and c.loc[f, f"{k}_lo_pct"] > 0) or
                                                  (sign < 0 and c.loc[f, f"{k}_hi_pct"] < 0)))]
            out.append(dict(metric=name, difference=f"{a2} minus {a1}", estimate_pct=c.loc["main", f"{k}_pct"],
                            sim_lo_pct=lo, sim_hi_pct=hi, p_adj=c.loc["main", f"{k}_p_adj"], named_in_text=named,
                            holds=named and not fails, fails_in=", ".join(fails) if named else ""))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- reproduction against job 2253

def check_table(rows, name, fields):
    out = {}
    for r in rows:
        if r.get("metric") != name:
            continue
        k = W.check_key(name, r)
        for f in fields:
            v = r.get(f, np.nan)
            out[k + (f,)] = float(v) if v is not None and v == v else np.nan
    return out


def repro_b_checks(new_rows, stored):
    """Model B's check rows against within_person_age_v1_checks.csv, every numeric field of the cell's rows."""
    st = stored[(stored.shell == CELL[0]) & (stored.ROI == CELL[1])]
    fields = [c for c in st.columns if c not in ("shell", "ROI", "metric", "check", "site", "note")
              and pd.api.types.is_numeric_dtype(st[c])]
    new, old = {}, {}
    for name in METRICS:
        new.update(check_table(new_rows, name, fields))
        old.update(check_table(st.to_dict("records"), name, fields))
    return W.compare(new, old)


def shape_values(cv, name, model):
    return {(name, model, float(a), q): float(r[q]) for a, r in zip(cv.age, cv.to_dict("records")) for q in SHAPE_FIELDS}


def stored_shape(stored, name):
    st = stored[(stored.shell == CELL[0]) & (stored.ROI == CELL[1]) & (stored.metric == name)]
    out = {}
    for model in ("B", "S"):
        out.update(shape_values(st[st.model == model], name, model))
    return out


# ---------------------------------------------------------------- figure

def draw(panels, path):
    """As within_person_age_v1.draw, except that panels (c) and (d) draw the simultaneous band and, for model S, model
    B's straight-line rate as a dashed line. panels: one dict per metric with name, traj, curve (age, rate_pct,
    sim_lo_pct, sim_hi_pct, level_pct), line (model B's curve or None), model, rate_a, p_age and p_nonlin. Returns the
    number of participants with a point outside each top panel's y limits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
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
        ax.fill_between(cv.age, cv.sim_lo_pct, cv.sim_hi_pct, color=F.BAND, alpha=0.6, lw=0)
        ax.plot(cv.age, cv.rate_pct, color=F.CURVE, lw=1.1)
        if pnl["model"] == "S" and pnl.get("line") is not None:
            ln = pnl["line"]
            ax.plot(ln.age, ln.rate_pct, color="black", lw=0.8, ls=(0, (4, 2)), zorder=3)
        ax.axhline(0, color="0.55", lw=0.5)
        seg = cv[cv.age.isin(SEG_AGES)]
        ax.plot(seg.age, seg.rate_pct, "o", color="black", ms=2.6, zorder=4)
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
            hl = [Line2D([], [], color=F.CURVE, lw=1.1, label="spline in age"),
                  Patch(facecolor=F.BAND, alpha=0.6, lw=0, label="simultaneous 95% band"),
                  Line2D([], [], color="black", lw=0.8, ls=(0, (4, 2)), label="straight line in age")]
            ax.legend(handles=hl, loc="upper right", fontsize=6, frameon=True, framealpha=0.9, edgecolor="none")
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
    rep3, worst3 = W.repro_checks(s, pd.read_csv(W.CHECKS_CSV, float_precision="round_trip"))
    print(f"check 3, model A's checks: {int(rep3.ok.sum())} of {len(rep3)} values within {REL_TOL:g}, largest "
          f"relative difference {worst3:.3g}", flush=True)
    if worst3 > REL_TOL:
        print(rep3[~rep3.ok].to_string(index=False), flush=True)
        M.stop("model A's checks do not reproduce longitudinal_nk_v1_checks.csv")

    k4 = W.knots_for(s)
    print("knots, 4 (age at the first visit): " + ", ".join(f"{k:.2f}" for k in k4), flush=True)
    b_rows, v1_shape, v2_shape, con, shapes, panels = [], {}, {}, [], [], []
    v6_new, v6_old = {}, {}
    for mi, name in enumerate(METRICS):
        col = M.DESC[name]
        mu = float(s.loc[s.t == 0, col].mean())
        b_rows += W.checks_b(s, col, mu, name)
        cvB, mB = F.curve(s, col, mu)
        cvS1, info = W.model_s(s, col, mu, k4)
        v1_shape.update(shape_values(cvB, name, "B"))
        v1_shape.update(shape_values(cvS1, name, "S"))
        rows, main, kk = all_fits(s, col, mu, name, mi)
        if main is None:
            M.stop(f"the main spline fit could not be fitted for {name}")
        if not np.array_equal(kk, k4):
            M.stop("the 4-knot positions differ from within_person_age_v1.knots_for")
        con += rows
        cv = band_curve(main, k4, mu, (SEED, mi, 99))
        v6_new.update(shape_values(cv, name, "S"))
        v6_old.update(shape_values(cvS1, name, "S"))
        p_main = rows[0]["p_nonlin"]
        if abs(p_main - info["p_nonlin"]) > REL_TOL * max(info["p_nonlin"], 1e-300):
            M.stop(f"the main fit's curvature p differs from within_person_age_v1.model_s for {name}")
        use = W.choose(p_main)
        common = dict(shell=CELL[0], ROI=CELL[1], metric=name, first_mean=mu, p_nonlin=p_main,
                      n_participants=s.Subject_ID.nunique(), n_sessions=len(s))
        shapes.append(cv.assign(model="S", drawn=(use == "S"), knots=" ".join(f"{k:.4f}" for k in k4), **common))
        shapes.append(cvB.assign(model="B", drawn=(use == "B"), knots="", **common))
        w, lo, hi = (new[(name, "A", None, q)] for q in ("rate", "ci_lo", "ci_hi"))
        # Model B is drawn only if S's curvature test gives p >= 0.05 (v1's rule). Its band is then pointwise.
        panels.append(dict(name=name, traj=F.trajectories(s, col, mu),
                           curve=cv if use == "S" else cvB.assign(sim_lo_pct=cvB.ci_lo_pct, sim_hi_pct=cvB.ci_hi_pct),
                           line=cvB if use == "S" else None, model=use,
                           rate_a=(100 * w / mu, 100 * lo / mu, 100 * hi / mu),
                           p_age=float(cvB.p_interaction.iloc[0]), p_nonlin=p_main))

    rep4, worst4 = repro_b_checks(b_rows, pd.read_csv(V1_CHECKS, float_precision="round_trip"))
    print(f"check 4, model B under the checks: {int(rep4.ok.sum())} of {len(rep4)} values within {REL_TOL:g}, "
          f"largest relative difference {worst4:.3g}", flush=True)
    st_shape = pd.read_csv(V1_SHAPE, float_precision="round_trip")
    old5 = {}
    for name in METRICS:
        old5.update(stored_shape(st_shape, name))
    rep5, worst5 = F.compare(v1_shape, old5)
    print(f"check 5, models B and S on the grid: {int(rep5.ok.sum())} of {len(rep5)} values within {REL_TOL:g}, "
          f"largest relative difference {worst5:.3g}", flush=True)
    rep6, worst6 = F.compare(v6_new, v6_old)
    print(f"check 6, this script's main fit against within_person_age_v1.model_s: {int(rep6.ok.sum())} of {len(rep6)} "
          f"values within {REL_TOL:g}, largest relative difference {worst6:.3g}", flush=True)
    for rep, w_, msg in ((rep4, worst4, "model B's checks do not reproduce within_person_age_v1_checks.csv"),
                         (rep5, worst5, "models B and S do not reproduce within_person_age_v1_shape.csv"),
                         (rep6, worst6, "the main fit differs from within_person_age_v1.model_s")):
        if w_ > REL_TOL:
            print(rep[~rep.ok].to_string(index=False), flush=True)
            M.stop(msg)

    OUT.mkdir(parents=True, exist_ok=True)
    clipped = draw(panels, OUT / "within_person_fig_v3.png")
    con = pd.DataFrame(con)
    con.to_csv(OUT / "within_person_age_v2_contrasts.csv", index=False)
    pd.concat(shapes, ignore_index=True).to_csv(OUT / "within_person_age_v2_shape.csv", index=False)
    pd.concat([rep2.assign(source="2 rates"), rep3.assign(source="3 model A checks"),
               rep4.assign(source="4 model B checks"), rep5.assign(source="5 grid"),
               rep6.assign(source="6 main fit")], ignore_index=True).to_csv(OUT / "within_person_age_v2_repro.csv",
                                                                           index=False)
    pd.set_option("display.width", 220)
    ff = lambda v: f"{v:.4g}"  # noqa: E731
    print("simultaneous band, critical value c: " + ", ".join(
        f"{p['name']} {p['curve'].c_band.iloc[0]:.4f}" for p in panels if p["model"] == "S"), flush=True)
    show = ["metric", "fit", "n_knots", "n_participants", "wald_df", "p_nonlin"] + \
        [f"rate{a}_pct" for a in AGES]
    print("rates (% per year) and curvature p", flush=True)
    print(con[[c for c in show if c in con]].to_string(index=False, float_format=ff), flush=True)
    for a2, a1 in PAIRS:
        k = f"d{a2}_{a1}"
        print(f"difference {a2} minus {a1} (% per year), simultaneous 95% interval, adjusted p", flush=True)
        print(con[["metric", "fit", f"{k}_pct", f"{k}_lo_pct", f"{k}_hi_pct", f"{k}_p_adj",
                   f"{k}_p_adj_bound"]].to_string(index=False, float_format=ff), flush=True)
    print("the plan's reading", flush=True)
    print(reading(con).to_string(index=False, float_format=ff), flush=True)
    for name, c in zip(METRICS, clipped):
        print(f"{name}: {c} participants with a point outside the y limits", flush=True)
    print("wrote within_person_age_v2_contrasts.csv, within_person_age_v2_shape.csv, within_person_age_v2_repro.csv, "
          "within_person_fig_v3.png", flush=True)


if __name__ == "__main__":
    main()
