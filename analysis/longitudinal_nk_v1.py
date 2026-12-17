"""Within-person change of NK and its comparators (Steps 2 and 3 of PLAN_longitudinal_nk_v1.md in the paper repo,
sha256 59bcff47, approved by Scott 2026-12-13, "Agree with plan.").

Sessions. The first visits are the paper's (HCP/v2_cohort.csv, job 1725) and the follow-up visits come from
v2_followup.py (HCP/v2_followup.csv, job 2088), both with the nonlinear registration. Region values are formed
with v1_analysis.regions, so a region's NK is the harmonic mean of the voxel NK over the region, as in the paper.
Every visit with a standard acquisition (14 b0, 93 b=1500 and 92 b=3000 volumes) is kept, for participants with two
or more such visits, as in the Jensen gap paper. Before any model, the first-visit region values are checked against
the paper's HCP/v2k_regions_b<shell>.csv (largest relative difference at most REPRO_TOL, every paper row matched).

Step 2, per shell (1500, 3000), region (SCR, CR_all) and metric (NK, NK1, NK2, FA, MD, R_aniso, H_SH):
  A  linear mixed model, random intercept per participant (Hoffman and Stawski 2009):
       y ~ age at first visit + t + sex + site + motion + outlier fraction,
     t the exact years since the first visit (days_from_V1). The coefficient of t is the within-person rate.
  B  A plus t x age at first visit. Rates at first-visit ages 45, 60 and 75.
  C  each participant's own least-squares slope, regressed on age at first visit and sex (centered), weighted by the
     squared follow-up span, HC3 errors. Rates at 45, 60 and 75.
  X  the cross-sectional age slope per year of the same participants' first sessions, same covariates (OLS).
     The ratio A / X gets a 95% percentile interval from N_BOOT resamples of participants within site.
  T  for NK, NK1 and NK2, A plus the quadratic tensor model (v1_analysis.tensor_block) of the same visit, and the
     cross-sectional slope with the same adjustment.
Step 3, same cells:
  1 era      A plus a time-varying AABC-era indicator (study == AABC).
  2 HCP-A    A on HCP-A sessions only, participants with two or more of them.
  3 site     A with t x site. Per-site rates and the joint Wald test that they are equal.
  4 noise    A plus the time-varying noise power 1/SNR0^2 (z-scored), and the within-person rate of tSNR(b0).
  5 scanner  A without participants whose scanner label changed.
  6 attrition  at the first visit (the paper's region table, all participants), returners against the others in
             age, sex, the metric (adjusted as X, in SD) and the metric's age slope (returner x age).

Reading, fixed in the plan before any result. NK "declines within individuals" if A's 95% CI for NK in SCR at
b=1500 lies below zero. The decline holds under the confound checks if checks 1, 2, 4 and 5 each keep a 95% CI below
zero. A rate is faster or slower than the cross-section only if the ratio's interval lies above or below 1.

Outputs (aggregates only, no participant IDs) in analysis/reference_outputs:
  longitudinal_nk_v1_cohort.csv, longitudinal_nk_v1_rates.csv, longitudinal_nk_v1_checks.csv,
  longitudinal_nk_v1_attrition.csv
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       python longitudinal_nk_v1.py [workers]
Exit 3 on a failed reproduction check.
"""
import os
import sys
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
REF = BASE / "reference_outputs"
FU_CSV = Path(os.environ.get("V2F_OUT_CSV", str(HCP / "v2_followup.csv")))
SHELLS = (1500, 3000)
ROIS = ("SCR", "CR_all")
DESC = {"NK": "gamma_inv", "NK1": "gamma_inv_scale1", "NK2": "gamma_inv_scale2", "FA": "FA", "MD": "MD",
        "R_aniso": "R_aniso", "H_SH": "H_SH_bp"}
NK = ("NK", "NK1", "NK2")
COV = ["C(sexn)", "C(site)", "motion_rel_z", "outlier_frac_z"]
AGES = (45, 60, 75)
N_BOOT = int(os.environ.get("LONG_N_BOOT", "2000"))
SEED = 20261213
REPRO_TOL = 1e-9
PRIMARY = (1500, "SCR", "NK")


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    sys.exit(3)


def z(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


# ---------------------------------------------------------------- data

def followup_rows(path):
    """v2_followup.csv with the gamma columns under the paper's names, as paper_setting.read_cohort does for the
    first visits."""
    V = pd.read_csv(path, low_memory=False).rename(columns=PS._v2_map())
    drop = [c for c in V.columns if c.startswith("gamma_") and c not in PS.GAMMA_COLS]
    return V.drop(columns=drop)


def region_table():
    import v1_analysis as A
    v1 = PS.read_cohort(HCP, low_memory=False)
    fu = followup_rows(FU_CSV)
    V = pd.concat([v1[v1.reg == "nonlin"], fu[fu.reg == "nonlin"]], ignore_index=True)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    key = V.Subject_ID + "|" + V.visit
    rows = []
    for shell in SHELLS:
        s = V[V.shell == shell].copy()
        s["Subject_ID"] = key[s.index]            # regions() groups by Subject_ID
        R = A.regions(s, A.CORE)
        R["shell"] = shell
        rows.append(R)
    R = pd.concat(rows, ignore_index=True)
    R[["Subject_ID", "visit"]] = R.Subject_ID.str.split("|", expand=True)
    R["noisepow"] = 1.0 / R.tsnr_b0 ** 2
    return R


def reproduce_check(R, ref_by_shell, cols):
    """The first-visit region values against the paper's region tables. Returns (rows in the paper tables, rows
    matched, largest relative difference, its column)."""
    n_ref = matched = 0
    worst, wcol = 0.0, ""
    for shell, ref in ref_by_shell.items():
        ref = ref.copy()
        ref["Subject_ID"] = ref.Subject_ID.astype(str)
        mine = R[(R.shell == shell) & (R.visit == "V1")]
        m = ref.merge(mine, on=["Subject_ID", "ROI"], how="left", suffixes=("", "_new"), indicator=True)
        n_ref += len(ref)
        matched += int((m._merge == "both").sum())
        for c in cols:
            if c not in ref.columns:
                continue
            x = m[c + "_new"].to_numpy(float)
            y = m[c].to_numpy(float)
            rel = np.where(np.isnan(x) & np.isnan(y), 0.0, np.abs(x - y) / np.maximum(np.abs(y), 1e-300))
            rel = np.where(np.isnan(rel), np.inf, rel)
            if rel.size and rel.max() > worst:
                worst, wcol = float(rel.max()), c
    return n_ref, matched, worst, wcol


def session_table(R):
    import longitudinal as L
    dem = L.demographics()
    a = pd.read_csv(sorted(HCP.glob("AABC2_subjects_*.csv"))[-1], low_memory=False, usecols=["id_event", "study"])
    a = a.dropna(subset=["id_event"]).copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    a["visit"] = a.id_event.str.rsplit("_", n=1).str[1]
    dem = dem.merge(a.drop_duplicates(["Subject_ID", "visit"])[["Subject_ID", "visit", "study"]],
                    on=["Subject_ID", "visit"], how="left")
    R = R.merge(dem, on=["Subject_ID", "visit"], how="left")
    acq_v1 = pd.read_csv(HCP / "v1_acquisition.csv")[["Subject_ID", "standard"]].assign(visit="V1")
    acq_v1["Subject_ID"] = acq_v1.Subject_ID.astype(str)
    acq_fu = L.acquisition(sorted({(s, v) for s, v in zip(R.Subject_ID, R.visit) if v != "V1"}))
    acq_fu = acq_fu[["Subject_ID", "visit", "standard"]]
    R = R.merge(pd.concat([acq_v1, acq_fu], ignore_index=True), on=["Subject_ID", "visit"], how="left")
    R["standard"] = R.standard.fillna(False).astype(bool)
    R["aabc"] = (R.study == "AABC").astype(float)
    return R


def prep(R, shell, roi, min_sessions=2):
    """Sessions of one shell and region: standard, complete covariates, participants with min_sessions or more.
    Adds t (years since the first kept session), age_bl, age_c (decades from 60), z-scored covariates and the
    quadratic tensor block."""
    import v1_analysis as A
    s = R[(R.shell == shell) & (R.ROI == roi) & R.standard].dropna(
        subset=["age", "sexn", "site", "motion_rel", "outlier_frac", "days_from_V1"]).copy()
    s = s[s.groupby("Subject_ID").visit.transform("nunique") >= min_sessions]
    first = s.groupby("Subject_ID").days_from_V1.transform("min")
    s["t"] = (s.days_from_V1 - first) / 365.25
    s["age_bl"] = s.Subject_ID.map(s[s.days_from_V1 == first].drop_duplicates("Subject_ID").set_index("Subject_ID").age)
    return add_terms(s.reset_index(drop=True), A.tensor_block)


def add_terms(s, tensor_block=None):
    for c in ("motion_rel", "outlier_frac", "noisepow"):
        if c in s:
            s[c + "_z"] = z(s[c])
    s["age_c"] = (s.age_bl - 60) / 10
    s["age_bl_z"] = z(s.age_bl)
    if tensor_block is not None and len(s):
        T = tensor_block(s, 2)
        for i in range(T.shape[1]):
            s[f"tb{i}"] = T[:, i]
    return s


# ---------------------------------------------------------------- models

def mixed(s, formula):
    for method in ("lbfgs", "powell"):
        try:
            m = smf.mixedlm(formula, s, groups=s.Subject_ID).fit(method=method, reml=True)
            if np.all(np.isfinite(np.asarray(m.bse_fe, float))):
                return m
        except (np.linalg.LinAlgError, ValueError):
            continue
    return None


def rate_a(s, col, extra=()):
    """Model A. Returns (rate per year, CI low, CI high, p) or NaNs if it cannot be fitted."""
    m = mixed(s, f"{col} ~ age_bl_z + t + " + " + ".join(COV + list(extra)))
    if m is None:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = m.conf_int().loc["t"].values
    return float(m.params["t"]), float(lo), float(hi), float(m.pvalues["t"])


def cross_slope(s, col, extra=()):
    b = s[s.t == 0].copy()
    for c in ("motion_rel", "outlier_frac"):
        b[c + "_z"] = z(b[c])
    m = smf.ols(f"{col} ~ age_bl + " + " + ".join(COV + list(extra)), b).fit()
    lo, hi = m.conf_int().loc["age_bl"].values
    return float(m.params["age_bl"]), float(lo), float(hi), float(m.pvalues["age_bl"])


def lincomb(params, cov, names, weights):
    w = np.asarray(weights, float)
    b = float(np.dot(w, params[names].to_numpy(float)))
    se = float(np.sqrt(w @ cov.loc[names, names].to_numpy(float) @ w))
    return b, b - 1.959964 * se, b + 1.959964 * se


def rates_b(s, col):
    m = mixed(s, f"{col} ~ age_c + t + t:age_c + " + " + ".join(COV))
    if m is None:
        return {a: (np.nan,) * 3 for a in AGES}, np.nan
    cov = m.cov_params()
    out = {a: lincomb(m.params, cov, ["t", "t:age_c"], [1.0, (a - 60) / 10]) for a in AGES}
    return out, float(m.pvalues["t:age_c"])


def person_slopes(s, col):
    """Each participant's own least-squares slope of the metric on t, with the follow-up span."""
    rows = []
    for sid, g in s.groupby("Subject_ID"):
        tt, yy = g.t.to_numpy(float), g[col].to_numpy(float)
        if len(g) < 2 or np.ptp(tt) <= 0:
            continue
        tc = tt - tt.mean()
        rows.append(dict(Subject_ID=sid, slope=float(tc @ (yy - yy.mean()) / (tc @ tc)), span=float(np.ptp(tt)),
                         age_c=float(g.age_c.iloc[0]), sexn=float(g.sexn.iloc[0])))
    return pd.DataFrame(rows)


def rates_c(s, col):
    p = person_slopes(s, col)
    p["sex_c"] = p.sexn - p.sexn.mean()
    X = sm.add_constant(p[["age_c", "sex_c"]])
    m = sm.WLS(p.slope, X, weights=p.span ** 2).fit(cov_type="HC3")
    cov = m.cov_params()
    return {a: lincomb(m.params, cov, ["const", "age_c"], [1.0, (a - 60) / 10]) for a in AGES}, float(m.pvalues["age_c"])


def resample(s, rng):
    """Participants resampled with replacement within the site of their first session. Each draw gets its own ID."""
    site0 = s[s.t == 0].drop_duplicates("Subject_ID").set_index("Subject_ID").site
    groups = {k: g for k, g in s.groupby("Subject_ID")}
    parts = []
    k = 0
    for site, ids in site0.groupby(site0):
        pick = rng.choice(ids.index.to_numpy(), size=len(ids), replace=True)
        for sid in pick:
            g = groups[sid].copy()
            g["Subject_ID"] = f"b{k}"
            k += 1
            parts.append(g)
    return add_terms(pd.concat(parts, ignore_index=True))


def boot_ratio(args):
    s, col, n, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = resample(s, rng)
        w = rate_a(b, col)[0]
        x = cross_slope(b, col)[0]
        out.append(w / x if x != 0 else np.nan)
    return np.asarray(out, float)


# ---------------------------------------------------------------- checks

def site_rates(s, col):
    m = mixed(s, f"{col} ~ age_bl_z + t:C(site) + " + " + ".join(COV))
    rows = []
    if m is None:
        return rows, np.nan
    names = [k for k in m.params.index if k.startswith("t:C(site)")]
    ci = m.conf_int()
    for k in names:
        site = k.split("[")[1].rstrip("]")
        rows.append(dict(term=site, rate=float(m.params[k]), ci_lo=float(ci.loc[k, 0]), ci_hi=float(ci.loc[k, 1]),
                         p=float(m.pvalues[k]), n=int(s[s.site == site].Subject_ID.nunique())))
    # joint Wald test that the per-site rates are equal (differences from the first site are zero)
    L = np.zeros((len(names) - 1, len(m.params)))
    idx = [list(m.params.index).index(k) for k in names]
    for i in range(1, len(names)):
        L[i - 1, idx[0]], L[i - 1, idx[i]] = -1.0, 1.0
    try:
        p_equal = float(np.asarray(m.wald_test(L, scalar=True).pvalue))
    except Exception:
        p_equal = np.nan
    return rows, p_equal


def attrition(v1_by_shell, returners, shell, roi, col):
    """First-visit comparison of returners and the others (the paper's region table, all participants)."""
    d = v1_by_shell[shell]
    d = d[d.ROI == roi].dropna(subset=["age", "sexn", "site", "motion_rel", "outlier_frac", col]).copy()
    d["Subject_ID"] = d.Subject_ID.astype(str)
    d["ret"] = d.Subject_ID.isin(returners).astype(float)
    for c in ("motion_rel", "outlier_frac"):
        d[c + "_z"] = z(d[c])
    d["y_sd"] = z(d[col])
    d["age_c"] = (d.age - 60) / 10
    age = smf.ols("age ~ ret", d).fit()
    sex = smf.ols("sexn ~ ret", d).fit()
    lev = smf.ols("y_sd ~ ret + age_c + " + " + ".join(COV), d).fit()
    slo = smf.ols("y_sd ~ ret * age_c + " + " + ".join(COV), d).fit()
    return dict(n_returners=int(d.ret.sum()), n_others=int((1 - d.ret).sum()),
                age_diff=float(age.params["ret"]), p_age=float(age.pvalues["ret"]),
                male_share_diff=float(sex.params["ret"]), p_sex=float(sex.pvalues["ret"]),
                level_diff_sd=float(lev.params["ret"]), p_level=float(lev.pvalues["ret"]),
                slope_diff_sd_per_decade=float(slo.params["ret:age_c"]), p_slope=float(slo.pvalues["ret:age_c"]))


# ---------------------------------------------------------------- main

def cell(s, shell, roi, name, col, boots):
    mu = s.loc[s.t == 0, col].mean()
    pct = lambda v: 100 * v / mu
    rows, checks = [], []
    w, lo, hi, p = rate_a(s, col)
    x, xlo, xhi, xp = cross_slope(s, col)
    r = boots.get((shell, roi, name))
    rlo, rhi = (np.nanpercentile(r, [2.5, 97.5]) if r is not None and np.isfinite(r).sum() > 0 else (np.nan, np.nan))
    rows.append(dict(shell=shell, ROI=roi, metric=name, model="A", age=np.nan, rate=w, ci_lo=lo, ci_hi=hi, p=p,
                     rate_pct=pct(w), ci_lo_pct=pct(lo), ci_hi_pct=pct(hi), cross=x, cross_lo=xlo, cross_hi=xhi,
                     cross_p=xp, cross_pct=pct(x), ratio=w / x, ratio_lo=rlo, ratio_hi=rhi,
                     n_boot_ok=int(np.isfinite(r).sum()) if r is not None else 0, first_mean=mu))
    rb, pint = rates_b(s, col)
    for a, (b, l, h) in rb.items():
        rows.append(dict(shell=shell, ROI=roi, metric=name, model="B", age=a, rate=b, ci_lo=l, ci_hi=h,
                         p_interaction=pint, rate_pct=pct(b), ci_lo_pct=pct(l), ci_hi_pct=pct(h), first_mean=mu))
    rc, pc = rates_c(s, col)
    for a, (b, l, h) in rc.items():
        rows.append(dict(shell=shell, ROI=roi, metric=name, model="C", age=a, rate=b, ci_lo=l, ci_hi=h,
                         p_interaction=pc, rate_pct=pct(b), ci_lo_pct=pct(l), ci_hi_pct=pct(h), first_mean=mu))
    if name in NK:
        tb = [f"tb{i}" for i in range(9)]
        w2, lo2, hi2, p2 = rate_a(s, col, tb)
        x2 = cross_slope(s, col, tb)
        rows.append(dict(shell=shell, ROI=roi, metric=name, model="T", age=np.nan, rate=w2, ci_lo=lo2, ci_hi=hi2,
                         p=p2, rate_pct=pct(w2), ci_lo_pct=pct(lo2), ci_hi_pct=pct(hi2), cross=x2[0],
                         cross_lo=x2[1], cross_hi=x2[2], cross_p=x2[3], cross_pct=pct(x2[0]), ratio=w2 / x2[0],
                         first_mean=mu))

    def add(check, d, extra=(), step=None, **kw):
        if d.Subject_ID.nunique() < 20:
            checks.append(dict(shell=shell, ROI=roi, metric=name, check=check, n_participants=d.Subject_ID.nunique(),
                               note="fewer than 20 participants, not fitted"))
            return
        m = mixed(d, f"{col} ~ age_bl_z + t + " + " + ".join(COV + list(extra)))
        if m is None:
            checks.append(dict(shell=shell, ROI=roi, metric=name, check=check, note="not estimable"))
            return
        ci = m.conf_int()
        row = dict(shell=shell, ROI=roi, metric=name, check=check, n_participants=d.Subject_ID.nunique(),
                   n_sessions=len(d), rate=float(m.params["t"]), ci_lo=float(ci.loc["t", 0]),
                   ci_hi=float(ci.loc["t", 1]), p=float(m.pvalues["t"]), rate_pct=pct(float(m.params["t"])),
                   ci_lo_pct=pct(float(ci.loc["t", 0])), ci_hi_pct=pct(float(ci.loc["t", 1])), **kw)
        if step:
            row.update(step_pct=pct(float(m.params[step])), p_step=float(m.pvalues[step]))
        checks.append(row)

    add("1 era", s, ["aabc"], step="aabc")
    h = s[s.study == "HCA"]
    h = h[h.groupby("Subject_ID").visit.transform("nunique") >= 2].copy()
    if len(h):
        first = h.groupby("Subject_ID").days_from_V1.transform("min")
        h["t"] = (h.days_from_V1 - first) / 365.25
        h["age_bl"] = h.Subject_ID.map(h[h.days_from_V1 == first].drop_duplicates("Subject_ID").set_index("Subject_ID").age)
        h = add_terms(h.reset_index(drop=True))
    add("2 HCP-A only", h)
    srows, p_equal = site_rates(s, col)
    for r_ in srows:
        checks.append(dict(shell=shell, ROI=roi, metric=name, check="3 site", site=r_["term"], rate=r_["rate"],
                           ci_lo=r_["ci_lo"], ci_hi=r_["ci_hi"], p=r_["p"], rate_pct=pct(r_["rate"]),
                           ci_lo_pct=pct(r_["ci_lo"]), ci_hi_pct=pct(r_["ci_hi"]), n_participants=r_["n"],
                           p_sites_equal=p_equal))
    add("4 noise", s, ["noisepow_z"])
    changed = s.groupby("Subject_ID").scanner.transform("nunique") > 1
    add("5 scanner unchanged", add_terms(s[~changed].reset_index(drop=True)) if (~changed).any() else s.iloc[:0])
    return rows, checks


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if PS.TAG != "v2" or PS.MEASURE != "K":
        stop("run with MODELLIGHT_COHORT=v2 and MODELLIGHT_MEASURE=K")
    import v1_analysis as A
    R = region_table()
    refs = {sh: pd.read_csv(HCP / PS.name(f"v1_regions_b{sh}.csv"), low_memory=False) for sh in SHELLS}
    n_ref, matched, worst, wcol = reproduce_check(R, refs, A.MAPCOLS)
    print(f"reproduction of the paper's first-visit regions: {matched} of {n_ref} rows matched, largest relative "
          f"difference {worst:.3g} ({wcol or 'none'})", flush=True)
    if matched != n_ref or worst > REPRO_TOL:
        stop("the first-visit region values do not reproduce the paper's")
    R = session_table(R)

    cohort, preps = [], {}
    for shell in SHELLS:
        for roi in ROIS:
            s = prep(R, shell, roi)
            preps[(shell, roi)] = s
            nv = s.groupby("Subject_ID").visit.nunique()
            span = s.groupby("Subject_ID").t.max()
            cohort.append(dict(shell=shell, ROI=roi, n_participants=int(len(nv)), n_sessions=len(s),
                               with_2=int((nv == 2).sum()), with_3=int((nv == 3).sum()), with_4=int((nv == 4).sum()),
                               median_followup_y=float(span.median()), max_followup_y=float(span.max()),
                               scanner_changed_share=float((s.groupby("Subject_ID").scanner.nunique() > 1).mean()),
                               first_session_not_V1=int((s[s.t == 0].visit != "V1").sum()),
                               hca_pairs=int((s[s.study == "HCA"].groupby("Subject_ID").visit.nunique() >= 2).sum())))
    cohort = pd.DataFrame(cohort)
    print(cohort.to_string(index=False), flush=True)

    # bootstrap of the ratio, in parallel over cells
    cells = [(shell, roi, name) for shell in SHELLS for roi in ROIS for name in DESC]
    chunks = 4
    tasks, keys = [], []
    for i, (shell, roi, name) in enumerate(cells):
        for c in range(chunks):
            n = N_BOOT // chunks + (1 if c < N_BOOT % chunks else 0)
            tasks.append((preps[(shell, roi)], DESC[name], n, SEED + 1000 * i + c))
            keys.append((shell, roi, name))
    boots = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, r in zip(keys, ex.map(boot_ratio, tasks)):
            boots[k] = np.concatenate([boots[k], r]) if k in boots else r
    print(f"bootstrap done, {N_BOOT} resamples per cell", flush=True)

    rows, checks, attr = [], [], []
    for shell in SHELLS:
        for roi in ROIS:
            s = preps[(shell, roi)]
            returners = set(s.Subject_ID)
            for name, col in DESC.items():
                r_, c_ = cell(s, shell, roi, name, col, boots)
                rows += r_
                checks += c_
                attr.append(dict(shell=shell, ROI=roi, metric=name, **attrition(refs, returners, shell, roi, col)))
            for col in ("tsnr_b0", "noisepow"):
                w, lo, hi, p = rate_a(s, col)
                mu = s.loc[s.t == 0, col].mean()
                checks.append(dict(shell=shell, ROI=roi, metric=col, check="4 noise drift", rate=w, ci_lo=lo,
                                   ci_hi=hi, p=p, rate_pct=100 * w / mu, ci_lo_pct=100 * lo / mu,
                                   ci_hi_pct=100 * hi / mu, n_participants=s.Subject_ID.nunique()))
    rates, checks, attr = pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(attr)
    REF.mkdir(exist_ok=True)
    for t, f in ((cohort, "cohort"), (rates, "rates"), (checks, "checks"), (attr, "attrition")):
        t.to_csv(REF / f"longitudinal_nk_v1_{f}.csv", index=False)
    print("wrote reference_outputs/longitudinal_nk_v1_{cohort,rates,checks,attrition}.csv", flush=True)

    pd.set_option("display.width", 230, "display.max_rows", 500)
    a = rates[rates.model == "A"]
    print(a[["shell", "ROI", "metric", "rate_pct", "ci_lo_pct", "ci_hi_pct", "p", "cross_pct", "ratio", "ratio_lo",
             "ratio_hi"]].round(4).to_string(index=False))
    shell, roi, name = PRIMARY
    pa = a[(a.shell == shell) & (a.ROI == roi) & (a.metric == name)].iloc[0]
    held = pa.ci_hi < 0
    print(f"\nreading: NK in SCR at b=1500 {'declines' if held else 'does not clearly decline'} within individuals "
          f"({pa.rate_pct:+.3f}% per year, {pa.ci_lo_pct:+.3f} to {pa.ci_hi_pct:+.3f})", flush=True)
    pc = checks[(checks.shell == shell) & (checks.ROI == roi) & (checks.metric == name)]
    for chk in ("1 era", "2 HCP-A only", "4 noise", "5 scanner unchanged"):
        c = pc[pc.check == chk]
        ok = len(c) == 1 and c.ci_hi.iloc[0] < 0
        print(f"  check {chk}: CI {'below zero' if ok else 'not below zero'}"
              + (f" ({c.rate_pct.iloc[0]:+.3f}%, {c.ci_lo_pct.iloc[0]:+.3f} to {c.ci_hi_pct.iloc[0]:+.3f})"
                 if len(c) == 1 and 'rate_pct' in c and np.isfinite(c.rate_pct.iloc[0]) else ""), flush=True)


if __name__ == "__main__":
    main()
