"""Within-person aging of Ege4_frac against the tensor metrics: rates and detection times (ASNR 2027 abstract 39).

The design is fixed in ASNR2027/39_higher_degree/SPEC_39_yearly_diffusivity_change.txt (v3, fixed 29 Oct 2026
15:52 EDT), written before any real outcome was modelled. Same participants and scans as longitudinal.py (850
returners, 2,193 standard scans), the seven core regions, and age bands by age at the first scan. Five metrics:
Ege4_frac (the lead, the share of anisotropic SH power at degree 4 and above) and MD, FA, RD and AD (the clinical
reference). F0 (floor-corrected CV_D^2, yearly_change_floor.py) was cancelled in v3.
  P1  Mixed model per shell, region and metric,
          y ~ band + age_z + t:band + sex + site + motion_z + outlier_z,
      with a correlated random intercept and slope on t per participant (REML). The t:band terms are the
      yearly rates. Fallback: a random intercept only (flagged, no slope SD, so its P2 limits are not used).
  P2  95% normal limits of the change between two scans D years apart, b_k D +/- 1.96 sqrt(D^2 s_b^2 + 2 s_e^2).
  P3  Coverage of the P2 limits by each returner's first-to-second scan change. Outside 93-97% overall, the
      limits are rescaled by the empirical 2.5th and 97.5th percentiles of the standardized change.
  P4  Detection time T_k = 1.96 sqrt(2) s_e / |b_k|, only where the band's rate CI excludes zero, flagged when
      beyond the band's longest observed interval. Paired bootstrap ratio of each metric's T to MD's.
  Bootstrap  1,000 participant resamples, all five metrics refitted on the same resample (CR_all at b1500).
  S1  Healthy returners. Stabilized inverse-probability-of-return weights among first visits of the HCP-A era,
      and the P1 mean model by GEE, weighted vs unweighted.
  S2  P1 plus noise power. Ege4_frac is noise-dependent if its CR_all b1500 rate moves 25% or more in any band
      (or leaves its P1 CI, for a rate whose CI includes zero). The tensor metrics are only marked.
  S3  P1 plus an AABC-era indicator. S4 is P1 at b3000.
  S5  Ege4_frac only. P1 plus the concurrent tensor to second order (29's block), so the rate is the change the
      same-visit tensor does not account for.
  Stop rule. 39 stops if Ege4_frac is noise-dependent or its CR_all b1500 rate CI includes zero in every band.

Modes
  selftest  Simulated outcomes with known rates and spread on the real visit structure. No real outcome is
            modelled. Checks P1 to P4, S1, S2, S5, the stop rule and the paired bootstrap. Writes
            HCP/yearly_change_selftest.csv.
  run       The real analysis. Writes HCP/yearly_change_stop.csv, yearly_change_rates.csv,
            yearly_change_limits.csv, yearly_change_detection.csv and yearly_change_returners.csv (all aggregate).

Inputs:  as longitudinal_checks.py, plus HCP/v1_regions_b*.csv and AABC2_subjects_*.csv (MoCA)
Usage:   MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<zips> python yearly_change.py selftest|run [n_boot]
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import longitudinal_checks as LC  # noqa: E402
from attrition import era_v1  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
LABELS = ["36-49", "50-59", "60-69", "70-79", "80+"]
CUTS = [-np.inf, 50, 60, 70, 80, np.inf]
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
METRICS = ["MD", "FA", "RD", "AD", "Ege4_frac"]
LEAD = "Ege4_frac"                                   # the S2 gate, S5 and the stop rule apply to it
HEADLINE = ("CR_all", 1500)                          # bootstrap cell, every metric on the same resamples
REF = "MD"                                           # P4 comparisons are against MD
INTERVALS = (1, 2, 5)
Z95 = 1.96
TB = [f"tb{i}" for i in range(9)]                    # LC.add_terms: FA, AD, RD, squares, products (z-scored)
COV = "C(sexn) + C(site) + motion_rel_z + outlier_frac_z"
# random-effect structures in fallback order. Each is fitted with L-BFGS and Powell and the converged fit with the
# higher REML likelihood is kept: in the self-test L-BFGS reported convergence at a far worse optimum
RE = ("correlated", "intercept only")
WORKERS = min(4, os.cpu_count() or 1)               # leave margin on this machine


def visits(R, shell, roi):
    s = LC.prep(R, shell, roi)
    s["band"] = pd.cut(s.age_bl, CUTS, right=False, labels=LABELS).astype(str)
    s["age_z"] = LC.L.z(s.age_bl)
    return s


def complete(s, col):
    """Participants with a value at every scan for col (F0 can miss a region with too few window voxels)."""
    return s[~s.Subject_ID.isin(s.loc[s[col].isna(), "Subject_ID"].unique())]


def formula(extra=()):
    return "y ~ C(band) + age_z + t:C(band) + " + COV + "".join(f" + {e}" for e in extra)


def p1(s, col, extra=(), structures=RE):
    """P1 on s[col], standardized for the fit and returned in the metric's own units."""
    mu, sd = s[col].mean(), s[col].std()
    d = s.assign(y=(s[col] - mu) / sd)
    for name in structures:
        model = smf.mixedlm(formula(extra), d, groups=d.Subject_ID, re_formula=None if name == "intercept only" else "~t")
        best = None
        for method in ("lbfgs", "powell"):
            try:
                m = model.fit(reml=True, method=method)
            except (np.linalg.LinAlgError, ValueError):
                continue
            sb2 = 0.0 if name == "intercept only" else m.cov_re.loc["t", "t"]
            ok = m.converged and np.isfinite(m.scale) and np.isfinite(m.llf) and (name == "intercept only" or sb2 > 0)
            if ok and (best is None or m.llf > best[0].llf):
                best = (m, sb2)
        if best is None:
            continue
        m, sb2 = best
        ci = m.conf_int()
        out = dict(structure=name, s_b=np.sqrt(sb2) * sd, s_e=np.sqrt(m.scale) * sd)
        for k in LABELS:
            term = f"t:C(band)[{k}]"
            out[k] = (m.params[term] * sd, ci.loc[term, 0] * sd, ci.loc[term, 1] * sd, m.pvalues[term])
        return out
    return None


def base_means(s, col):
    return s[s.t == 0].groupby("band")[col].mean()


def first_pairs(s, col):
    a = s[s.t == 0].set_index("Subject_ID")[[col, "band"]]
    b = s[s.t > 0].sort_values("t").drop_duplicates("Subject_ID").set_index("Subject_ID")[[col, "t"]]
    p = a.join(b, rsuffix="_2", how="inner")
    return pd.DataFrame({"band": p.band, "D": p.t, "delta": p[col + "_2"] - p[col]})


def calibrate(s, col, f):
    """P3. Standardized first-to-second change against the P2 limits."""
    p = first_pairs(s, col)
    rate = p.band.map({k: f[k][0] for k in LABELS})
    zs = (p.delta - rate * p.D) / np.sqrt(p.D ** 2 * f["s_b"] ** 2 + 2 * f["s_e"] ** 2)
    cov = float((zs.abs() <= 1.96).mean())
    rescaled = not 0.93 <= cov <= 0.97
    q_lo, q_hi = np.quantile(zs, [0.025, 0.975]) if rescaled else (-1.96, 1.96)
    by_band = (zs.abs() <= 1.96).groupby(p.band).mean().to_dict()
    return dict(coverage=cov, rescaled=rescaled, q_lo=q_lo, q_hi=q_hi, by_band=by_band,
                n_pairs=p.band.value_counts().to_dict())


def limit_table(f, means, cal):
    rows = []
    for k in LABELS:
        for D in INTERVALS:
            sd = np.sqrt(D ** 2 * f["s_b"] ** 2 + 2 * f["s_e"] ** 2)
            mean = f[k][0] * D
            pc = 100 / means[k]
            rows.append(dict(band=k, D=D, mean_pct=mean * pc, sd_pct=sd * pc, lower_pct=(mean + cal["q_lo"] * sd) * pc,
                             upper_pct=(mean + cal["q_hi"] * sd) * pc, aging_sd_pct=D * f["s_b"] * pc))
    return rows


def detect_T(f, k):
    return Z95 * np.sqrt(2) * f["s_e"] / abs(f[k][0])


def detection(f, s):
    """P4 per band. T only where the rate CI excludes zero. Flagged when beyond the band's longest interval."""
    span = s.groupby("band").t.max()
    rows = []
    for k in LABELS:
        _, lo, hi, _ = f[k]
        reached = bool(lo > 0 or hi < 0)
        T = detect_T(f, k)
        rows.append(dict(band=k, s_e=f["s_e"], T_years=T if reached else np.nan, reached=reached,
                         longest_interval=span[k], beyond_followup=bool(reached and T > span[k])))
    return rows


# participant bootstrap, one process per worker. Every metric is refitted on the same resample, so ratios pair
_S = None


def _init(s):
    global _S
    _S = s


def _boot_one(task):
    cols, seed, rescale = task
    rng = np.random.default_rng(seed)
    idx = _S.groupby("Subject_ID").indices
    ids = np.array(list(idx))
    pick = rng.choice(ids, len(ids), replace=True)
    rows = np.concatenate([idx[i] for i in pick])
    d = _S.iloc[rows].copy()
    d["orig"] = d.Subject_ID
    d["Subject_ID"] = np.repeat(np.arange(len(pick)), [len(idx[i]) for i in pick]).astype(str)
    out = {}
    for col in cols:
        dm = d[~d.orig.isin(_S.loc[_S[col].isna(), "Subject_ID"].unique())]
        f = p1(dm, col)
        if f is None:
            return None                              # drop the resample for every metric, to keep the pairing
        cal = calibrate(dm, col, f) if rescale[col] else dict(q_lo=-1.96, q_hi=1.96)
        means = base_means(dm, col)
        for k in LABELS:
            out[f"rate_pct|{col}|{k}"] = 100 * f[k][0] / means[k]
            out[f"T|{col}|{k}"] = detect_T(f, k)
        for r in limit_table(f, means, cal):
            out[f"lower_pct|{col}|{r['band']}|{r['D']}"] = r["lower_pct"]
            out[f"upper_pct|{col}|{r['band']}|{r['D']}"] = r["upper_pct"]
    return out


def bootstrap(s, cols, n_boot, rescale, ref, seed0=1):
    tasks = [(tuple(cols), seed0 + i, rescale) for i in range(n_boot)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init, initargs=(s,)) as ex:
        res = [r for r in ex.map(_boot_one, tasks, chunksize=5) if r is not None]
    B = pd.DataFrame(res)
    for col in cols:
        if col != ref:
            for k in LABELS:
                B[f"Tratio|{col}|{k}"] = B[f"T|{col}|{k}"] / B[f"T|{ref}|{k}"]
    return B.quantile(0.025), B.quantile(0.975), B.quantile(0.5), len(B)


# S1 healthy returners
def moca():
    a = pd.read_csv(sorted(HCP.glob("AABC2_subjects_*.csv"))[-1], low_memory=False, usecols=["id_event", "moca_sum"])
    a = a.dropna(subset=["id_event"])
    a = a[a.id_event.str.endswith("_V1")]
    return pd.DataFrame({"Subject_ID": a.id_event.str.rsplit("_", n=1).str[0],
                         "moca_sum": pd.to_numeric(a.moca_sum, errors="coerce")}).drop_duplicates("Subject_ID")


def return_weights(shell, returners):
    """Stabilized inverse probability of return among first visits of the HCP-A era (they had time to return)."""
    D = pd.read_csv(HCP / f"v1_regions_b{shell}.csv")
    D = D[D.ROI == "CR_all"].copy()
    D["Subject_ID"] = D.Subject_ID.astype(str)
    D = D[D.Subject_ID.map(era_v1()) == 0].merge(moca(), on="Subject_ID", how="left").reset_index(drop=True)
    D["ret"] = D.Subject_ID.isin(returners).astype(float)
    X = pd.DataFrame({c + "_z": LC.L.z(D[c]) for c in ("age", "motion_rel", "outlier_frac", "tsnr_b0", "FA", "MD")})
    X["age_z2"] = X.age_z ** 2
    X["sexn"] = D.sexn.to_numpy(float)
    miss = D.moca_sum.isna().to_numpy()
    X["moca_z"] = LC.L.z(D.moca_sum.fillna(D.moca_sum.mean()))
    if miss.any():
        X["moca_missing"] = miss.astype(float)
    X = pd.concat([X, pd.get_dummies(D.site, drop_first=True, dtype=float)], axis=1)
    Xc = sm.add_constant(X)
    p = np.asarray(sm.Logit(D.ret.to_numpy(), Xc).fit(disp=0).predict(Xc))
    w = pd.Series(D.ret.mean() / p, index=D.Subject_ID)[D.ret.to_numpy() == 1]
    w = w.clip(*np.quantile(w, [0.01, 0.99]))
    ranks = stats.rankdata(p)
    n1 = int(D.ret.sum())
    auc = (ranks[D.ret.to_numpy() == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(D) - n1))
    info = dict(n_eligible=len(D), n_eligible_returners=n1, n_moca_missing=int(miss.sum()), auc=auc,
                w_min=w.min(), w_max=w.max())
    return w.to_dict(), info


def gee_rates(s, col, w=None):
    mu, sd = s[col].mean(), s[col].std()
    d = s.assign(y=(s[col] - mu) / sd).sort_values(["Subject_ID", "t"])
    weights = None if w is None else d.Subject_ID.map(w).to_numpy()
    m = smf.gee(formula(), "Subject_ID", d, cov_struct=sm.cov_struct.Exchangeable(), weights=weights).fit()
    return {k: m.params[f"t:C(band)[{k}]"] * sd for k in LABELS}


def moved(ref, new, lo, hi, frac):
    """Spec rule. A ratio change of frac or more, or for a rate whose CI includes zero, leaving that CI."""
    if lo > 0 or hi < 0:
        return abs(new / ref - 1) >= frac
    return not lo <= new <= hi


def rate_rows(s, metric, f, shell, roi, lead=LEAD):
    """P1, S2 and S3 rows of one cell (plus S5 for the lead index), and the fits (P4 is recomputed under S2)."""
    means, n_band, s_band = base_means(s, metric), s[s.t == 0].band.value_counts(), s.band.value_counts()
    rows, fits = [], {}
    models = [("P1", ()), ("S2 noise", ("noisepow_z",)), ("S3 era", ("aabc",))]
    if metric == lead:
        models.append(("S5 tensor", tuple(TB)))
    for label, extra in models:
        g = f if label == "P1" else p1(s, metric, extra)
        fits[label] = g
        for k in LABELS:
            b, lo, hi, p = g[k] if g else (np.nan,) * 4
            row = dict(shell=shell, ROI=roi, metric=metric, model=label, structure=g["structure"] if g else "failed",
                       band=k, n_participants=int(n_band[k]), n_scans=int(s_band[k]), base_mean=means[k],
                       rate=b, ci_lo=lo, ci_hi=hi, p=p, rate_pct=100 * b / means[k],
                       ci_lo_pct=100 * lo / means[k], ci_hi_pct=100 * hi / means[k],
                       s_b=g["s_b"] if g else np.nan, s_e=g["s_e"] if g else np.nan)
            if label != "P1" and g:
                b0, lo0, hi0 = f[k][:3]
                row.update(change_pct=100 * (b / b0 - 1), moved_25=moved(b0, b, lo0, hi0, 0.25))
            rows.append(row)
    return rows, fits


def noise_gate(rates):
    """S2. Noise-dependent if adding noise power moved the CR_all rate of any band (moved_25)."""
    g = rates[(rates.model == "S2 noise") & (rates.ROI == "CR_all")]
    return g.groupby(["shell", "metric"]).moved_25.any().rename("noise_dependent")


def stop_rule(rates, gate2, metric=LEAD):
    """Spec v3. 39 stops if the lead index is noise-dependent (S2) or its CR_all b1500 P1 rate CI includes zero
    in every band."""
    p = rates[(rates.metric == metric) & (rates.model == "P1") & (rates.ROI == "CR_all") & (rates.shell == 1500)]
    excl = (p.ci_lo > 0) | (p.ci_hi < 0)
    noise = bool(gate2.get((1500, metric), True))       # a missing S2 fit counts as failing the gate
    stop = noise or not excl.any()
    return dict(metric=metric, noise_dependent=noise, bands_ci_excluding_zero=int(excl.sum()),
                bands_excluding_zero=",".join(p.band[excl]), decision="stop: tensor P2 limits go to 37" if stop
                else "continue")


def run(n_boot):
    R = LC.table()
    metrics = [m for m in METRICS if m in R.columns and R[m].notna().any()]
    rates, lims, dets, rets = [], [], [], []
    for shell in (1500, 3000):
        weights = info = None
        for roi in ROIS:
            s = visits(R, shell, roi)
            if weights is None:
                weights, info = return_weights(shell, set(s.Subject_ID))
            Lm, Dm, rescale = {}, {}, {}
            for metric in metrics:
                sm_ = complete(s, metric)
                f = p1(sm_, metric)
                if f is None:
                    rates.append(dict(shell=shell, ROI=roi, metric=metric, model="P1", structure="failed"))
                    continue
                rows, fits = rate_rows(sm_, metric, f, shell, roi)
                rates += rows
                for label in ("P1", "S2 noise"):
                    if fits[label]:
                        for r in detection(fits[label], sm_):
                            dets.append(dict(shell=shell, ROI=roi, metric=metric, model=label,
                                             n_participants=sm_.Subject_ID.nunique(), **r))
                cal = calibrate(sm_, metric, f)
                rescale[metric] = cal["rescaled"]
                L = pd.DataFrame(limit_table(f, base_means(sm_, metric), cal))
                Lm[metric] = L.assign(shell=shell, ROI=roi, metric=metric, structure=f["structure"],
                                      rescaled=cal["rescaled"], q_lo=cal["q_lo"], q_hi=cal["q_hi"],
                                      coverage=cal["coverage"], coverage_band=L.band.map(cal["by_band"]),
                                      n_pairs_band=L.band.map(cal["n_pairs"]))
                # S1
                el = sm_[sm_.Subject_ID.isin(weights)]
                u, wtd = gee_rates(el, metric), gee_rates(el, metric, weights)
                for k in LABELS:
                    b0, lo0, hi0 = f[k][:3]
                    rets.append(dict(shell=shell, ROI=roi, metric=metric, band=k, **info, rate_unweighted=u[k],
                                     rate_weighted=wtd[k], ratio=wtd[k] / u[k], p1_ci_lo=lo0, p1_ci_hi=hi0,
                                     moved_10=moved(u[k], wtd[k], lo0, hi0, 0.10)))
            if (roi, shell) == HEADLINE and n_boot:
                cols = [m for m in metrics if m in Lm]
                lo, hi, med, n_ok = bootstrap(s, cols, n_boot, rescale, REF)
                for m in cols:
                    L = Lm[m]
                    for c in ("lower_pct", "upper_pct"):
                        L[c + "_boot_lo"] = [lo[f"{c}|{m}|{k}|{D}"] for k, D in zip(L.band, L.D)]
                        L[c + "_boot_hi"] = [hi[f"{c}|{m}|{k}|{D}"] for k, D in zip(L.band, L.D)]
                    L["rate_pct_boot_lo"] = L.band.map(lambda k: lo[f"rate_pct|{m}|{k}"])
                    L["rate_pct_boot_hi"] = L.band.map(lambda k: hi[f"rate_pct|{m}|{k}"])
                    L["n_boot_ok"] = n_ok
                for d in dets:
                    if (d["ROI"], d["shell"]) == HEADLINE and d["model"] == "P1":
                        m, k = d["metric"], d["band"]
                        d.update(T_boot_lo=lo[f"T|{m}|{k}"], T_boot_hi=hi[f"T|{m}|{k}"], n_boot_ok=n_ok)
                        if m != REF:
                            r_lo, r_hi = lo[f"Tratio|{m}|{k}"], hi[f"Tratio|{m}|{k}"]
                            d.update(T_ratio_to_MD=med[f"Tratio|{m}|{k}"], T_ratio_lo=r_lo, T_ratio_hi=r_hi,
                                     sooner_than_MD=bool(r_hi < 1))
            lims += list(Lm.values())
            print(f"b{shell} {roi} done", flush=True)
    rates, lims, dets, rets = pd.DataFrame(rates), pd.concat(lims, ignore_index=True), pd.DataFrame(dets), pd.DataFrame(rets)
    # S3 metric mark and S2 noise gate, judged in CR (spec): any band of the CR rate moved
    s3 = rates[(rates.model == "S3 era")]
    mark = s3[s3.ROI == "CR_all"].groupby(["shell", "metric"]).moved_25.any().rename("protocol_sensitive")
    gate = noise_gate(rates)
    stop = stop_rule(rates, gate)
    pd.DataFrame([stop]).to_csv(HCP / "yearly_change_stop.csv", index=False)
    print("STOP RULE", stop, flush=True)
    gate2 = gate.reset_index()
    rates = rates.merge(mark.reset_index(), on=["shell", "metric"], how="left").merge(gate2, on=["shell", "metric"], how="left")
    dets = dets.merge(gate2, on=["shell", "metric"], how="left")
    rates.to_csv(HCP / "yearly_change_rates.csv", index=False)
    lims.to_csv(HCP / "yearly_change_limits.csv", index=False)
    dets.to_csv(HCP / "yearly_change_detection.csv", index=False)
    rets.to_csv(HCP / "yearly_change_returners.csv", index=False)
    pd.set_option("display.width", 240, "display.max_rows", 300)
    h = rates[(rates.ROI == "CR_all") & (rates.shell == 1500)]
    print(h[["metric", "model", "structure", "band", "n_participants", "rate_pct", "ci_lo_pct", "ci_hi_pct",
             "change_pct", "moved_25", "protocol_sensitive", "noise_dependent"]].round(3).to_string(index=False))
    print(dets[(dets.ROI == "CR_all") & (dets.shell == 1500) & (dets.model == "P1")].round(3).to_string(index=False))
    print(lims[(lims.ROI == "CR_all") & (lims.shell == 1500) & (lims.D == 2)].round(3).to_string(index=False))
    print(rets[(rets.ROI == "CR_all") & (rets.shell == 1500)].round(4).to_string(index=False))


def selftest(n_boot=40):
    """Known rates and spread on the real visit structure. No real outcome value enters a model."""
    R = LC.table()
    s = visits(R, 1500, "CR_all")
    rng = np.random.default_rng(2026)
    truth = dict(zip(LABELS, [0.002, 0.004, 0.006, 0.009, 0.012]))
    s_b, s_e = 0.003, 0.010
    ids = s.Subject_ID.unique()
    a = dict(zip(ids, rng.normal(0, 0.05, len(ids))))
    b = dict(zip(ids, rng.normal(0, s_b, len(ids))))
    base = 1.0 + 0.01 * s.age_z + s.Subject_ID.map(a) + s.Subject_ID.map(b) * s.t
    s["sim"] = base + s.band.map(truth) * s.t + rng.normal(0, s_e, len(s))
    s["sim2"] = base + s.band.map(truth) * s.t + rng.normal(0, s_e / 2, len(s))       # true T ratio to sim 0.5
    zero = dict(truth, **{"36-49": 0.0})
    s["simz"] = base + s.band.map(zero) * s.t + rng.normal(0, s_e, len(s))             # no change at 36-49
    # S2: a synthetic scan noise covariate that falls with time replaces the real one, and simn depends on it
    nz = -0.15 * s.t + rng.normal(0, 1, len(s))
    s["noisepow_z"] = (nz - nz.mean()) / nz.std()
    s["simn"] = s.sim + 0.05 * s.noisepow_z
    checks = []
    first = s[s.t == 0]
    checks.append(("cohort 850 participants, 2,193 scans", (s.Subject_ID.nunique(), len(s)) == (850, 2193),
                   f"{s.Subject_ID.nunique()}, {len(s)}"))
    nb = first.band.value_counts().reindex(LABELS).tolist()
    checks.append(("band counts as in the spec", nb == [229, 172, 158, 144, 147], str(nb)))
    checks.append(("Ege4_frac in the long table", "Ege4_frac" in R.columns and R.Ege4_frac.notna().all(), ""))
    f = p1(s, "sim")
    checks.append(("P1 correlated structure fits", f is not None and f["structure"] == "correlated", f and f["structure"]))
    zs = {k: (f[k][0] - truth[k]) / ((f[k][2] - f[k][1]) / 3.92) for k in LABELS}
    checks.append(("P1 rates within 3 SE of truth", all(abs(v) < 3 for v in zs.values()),
                   " ".join(f"{k}:{v:+.2f}" for k, v in zs.items())))
    checks.append(("s_b within 25% of truth", abs(f["s_b"] / s_b - 1) < 0.25, f"{f['s_b']:.5f}"))
    checks.append(("s_e within 10% of truth", abs(f["s_e"] / s_e - 1) < 0.10, f"{f['s_e']:.5f}"))
    h = p1(s, "sim", structures=("intercept only",))
    checks.append(("intercept-only fallback fits", h is not None and h["s_b"] == 0, h and h["structure"]))
    cal = calibrate(s, "sim", f)
    checks.append(("P3 coverage 93-97%", 0.93 <= cal["coverage"] <= 0.97, f"{cal['coverage']:.3f}"))
    lt = pd.DataFrame(limit_table(f, base_means(s, "sim"), cal))
    checks.append(("P2 limits widen with the interval", bool((lt.groupby("band").sd_pct.apply(lambda x: x.is_monotonic_increasing)).all()), ""))
    # P4
    det = pd.DataFrame(detection(f, s)).set_index("band")
    T_true = {k: Z95 * np.sqrt(2) * s_e / truth[k] for k in LABELS}
    checks.append(("P4 reached in every band of sim", bool(det.reached.all()), ""))
    checks.append(("P4 flags T beyond follow-up (true T at 36-49 is 13.9 y)", bool(det.loc["36-49", "beyond_followup"]),
                   f"T {det.loc['36-49', 'T_years']:.1f}, longest {det.loc['36-49', 'longest_interval']:.1f}"))
    dz = pd.DataFrame(detection(p1(s, "simz"), s)).set_index("band")
    checks.append(("P4 'not reached' where the true rate is zero (36-49 of simz)",
                   (not dz.loc["36-49", "reached"]) and np.isnan(dz.loc["36-49", "T_years"]) and dz.drop("36-49").reached.all(), ""))
    # S2 gate on the shared code path
    rows = []
    for col in ("sim", "simn"):
        rows += rate_rows(s, col, p1(s, col), 1500, "CR_all")[0]
    gate = noise_gate(pd.DataFrame(rows))
    checks.append(("S2 gate marks the noise-dependent metric and not the clean one",
                   bool(gate[(1500, "simn")]) and not bool(gate[(1500, "sim")]), str(gate.to_dict())))
    g2 = p1(s, "simn", ("noisepow_z",))
    checks.append(("S2 fit recovers the true rates of simn (within 3 SE)",
                   all(abs(g2[k][0] - truth[k]) < 3 * (g2[k][2] - g2[k][1]) / 3.92 for k in LABELS), ""))
    # S5 on the real tensor block (covariates only). sim has no tensor link, so its rates should stand
    g5 = p1(s, "sim", tuple(TB))
    checks.append(("S5 tensor-block fit runs and keeps the simulated rates within 3 SE",
                   g5 is not None and all(abs(g5[k][0] - truth[k]) < 3 * (g5[k][2] - g5[k][1]) / 3.92 for k in LABELS),
                   g5 and g5["structure"]))
    # stop rule on constructed rows, so the check is exact

    def decision(cis, noise):
        r = pd.DataFrame([dict(metric="X", model="P1", ROI="CR_all", shell=1500, band=k, ci_lo=lo, ci_hi=hi)
                          for k, (lo, hi) in zip(LABELS, cis)])
        return stop_rule(r, pd.Series({(1500, "X"): noise}), "X")["decision"]
    none_, one_ = [(-1, 1)] * 5, [(-1, 1)] * 4 + [(0.1, 1)]
    checks.append(("stop rule: stops when every CI includes zero or when noise-dependent, else continues",
                   decision(none_, False).startswith("stop") and decision(one_, False) == "continue"
                   and decision(one_, True).startswith("stop"), ""))
    # S1
    w, info = return_weights(1500, set(s.Subject_ID))
    el = s[s.Subject_ID.isin(w)]
    u, wt = gee_rates(el, "sim"), gee_rates(el, "sim", w)
    se = {k: (f[k][2] - f[k][1]) / 3.92 for k in LABELS}
    checks.append(("S1 weights change rates < 3 SE (no selection simulated)",
                   all(abs(wt[k] - u[k]) < 3 * se[k] for k in LABELS),
                   f"AUC {info['auc']:.2f}, eligible {info['n_eligible']}, MoCA missing {info['n_moca_missing']}"))
    # paired bootstrap, with one scan of sim2 missing (as F0 can leave a gap)
    s.loc[s.index[5], "sim2"] = np.nan
    lo, hi, med, n_ok = bootstrap(s, ["sim", "sim2"], n_boot, {"sim": False, "sim2": False}, "sim")
    cover = [lo[f"rate_pct|sim|{k}"] <= 100 * truth[k] / base_means(s, "sim")[k] <= hi[f"rate_pct|sim|{k}"] for k in LABELS]
    checks.append((f"bootstrap runs ({n_ok}/{n_boot}) and its CI covers 4+ of 5 true rates", n_ok == n_boot and sum(cover) >= 4,
                   str(sum(cover))))
    coverT = [lo[f"T|sim|{k}"] <= T_true[k] <= hi[f"T|sim|{k}"] for k in LABELS]
    checks.append(("bootstrap T CI covers 4+ of 5 true detection times", sum(coverT) >= 4, str(sum(coverT))))
    soon = [hi[f"Tratio|sim2|{k}"] < 1 for k in LABELS]
    cov_r = [lo[f"Tratio|sim2|{k}"] <= 0.5 <= hi[f"Tratio|sim2|{k}"] for k in LABELS]
    checks.append(("paired T ratio: sim2 sooner in 5 of 5 bands, CI covers 0.5 in 4+",
                   all(soon) and sum(cov_r) >= 4, f"medians {[round(med[f'Tratio|sim2|{k}'], 2) for k in LABELS]}"))
    out = pd.DataFrame(checks, columns=["check", "pass", "detail"])
    out.to_csv(HCP / "yearly_change_selftest.csv", index=False)
    print(out.to_string(index=False))
    print("SELFTEST", "PASS" if out["pass"].all() else "FAIL")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if mode == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    else:
        selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
