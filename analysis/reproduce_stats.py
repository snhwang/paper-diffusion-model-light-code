"""Self-test: every number the model-light manuscript quotes, checked against the script outputs.

NK version (2026-12-11, PLAN_kurtosis_v1 908ffa32 step 8), from reproduce_stats_v2draft.py. Run it with
MODELLIGHT_MEASURE=K, so every file is the v2k_ output and every gamma column holds the needlet kurtosis
NK = 1/(1 - gamma). Three checks change with the measure: NK equals the lobe count 1/(1 - gamma) on every
voxel, a pure l=2 field has NK = 15/7, and group means of per-voxel values average gamma and then convert
(paper_setting.mean_sd), as the plan defines. The quoted strings follow the NK text.
Final version (reproduce_stats_nk_final.py, made by c5-work/scripts/make_nk_final_checker.py from the listing
version 5086fe50): the quoted strings are the NK values, the spectrum-matched null reads the v2k_ files, and the
SI B-sweep table and tie-break are checked (MODELLIGHT_SI_TEX names the SI source).
Code-repo version (2026-12-12): reproduce_stats_nk_final.py (b58cab51) moved here as analysis/reproduce_stats.py, with
the checks for the text fixes of 2026-12-12. The abstract's tensor-adjusted range is now the b = 1500 range. FA falls more steeply in ACR than in SCR and
PCR. The Discussion sentence and SI Table S4 on the invariant comparison read invariant_compare_v1.csv, and every row of
Table S4 (invariant_compare_table_v1.rows) must appear in the SI source.
2026-12-15: checks for the within-person section (PLAN_longitudinal_nk_v1 59bcff47, jobs 2088 and 2161; Methods,
Results, Discussion, Limitations, read from analysis/reference_outputs/longitudinal_nk_v1_*.csv), the regional contrast
of FA, NK and MD, the Discussion's NK/FA differences on the synthetic voxels and simulations, and the Theory paragraph
on diffusional kurtosis. The five-scan parity of job 2088 is checked with the participant-level tables when present.
2026-12-15, later: the within-person result in the abstract and Conclusion, and the Discussion paragraph on the shape
of the age trends (spline slopes at 45 and 75 from age_shape_v4_cells.csv with exact t intervals, and the rates by
age of NK, FA and MD from longitudinal_nk_v1_rates.csv).
2026-12-16: Figure 8 and SI Table S6 (PLAN_within_person_age_v1, a83a95ae, job 2253). The rates by age in the Results
and Discussion now come from the spline (within_person_age_v1_shape.csv), the checks on the age term from
within_person_age_v1_checks.csv. The Discussion's model-B rates of FA and MD left the text.
2026-12-17: PLAN_within_person_age_v2 (1702169c, job 2269). The Results name only the differences of the spline's
rate between 45, 60 and 75 whose simultaneous intervals exclude zero (within_person_age_v2_contrasts.csv), and the
claims that they hold under every check and knot count. FA's rates by age, the NK age-term range and its site p left
the Results text. They stay in SI Table S6, which build_tables.py checks.
2026-12-18: PLAN_within_person_fig_v2 (ce9cc192, job 2280). Figure 8 draws the straight-line model with banded
segments. The Results and Discussion now quote model B's rates at 45, 60 and 75 (longitudinal_nk_v1_rates.csv) and
its age term for NK and FA (within_person_age_v1_checks.csv). The spline's numbers left the main text except its
curvature p values, and stay checked here because SI Table S6 holds them.

Each value is read (or recomputed) from the analysis outputs, formatted at the precision the paper
quotes, and compared with the quoted string. Every check prints [ OK ] or [FAIL], and the script
exits non-zero if any check fails, so it doubles as a regression test for the paper's numbers.

Inputs, from --dir (default MODELLIGHT_DATA/HCP):
  aggregate outputs, no participant IDs (copies are committed in analysis/reference_outputs/):
    v1_grid.csv, v1_condition.csv, v1_incremental.csv, v1_bands.csv, v1_sex.csv, v1_screen.csv
        written by analysis/v1_analysis.py
    v1_entropy_share.csv
        written by analysis/v1_entropy_share.py
    v1_review_checks.csv, v1_cohort_counts.csv
        written by analysis/v1_review_checks.py
    noise_injection_summary_v2.csv (rician, chi4), noise_injection_summary_v3.csv (avg4, avg5)
        written by analysis/noise_injection_summary.py. avg5 is the primary noise test, the others bound it
    noise_model_check.csv
        written by analysis/noise_model_check.py (age r with each descriptor's noise bias removed)
    noise_model_calibration.csv
        written by analysis/noise_model_calibration.py (synthetic, injected over true sensitivity)
        (these two are always read from analysis/reference_outputs/, where their scripts write them)
    by_sensitivity_v1.csv
        written by analysis/by_sensitivity_v1.py (always read from analysis/reference_outputs/)
    study_check_v1.csv
        written by analysis/study_check_v1.py (always read from analysis/reference_outputs/)
  participant-level region tables (optional, never redistributed under the AABC Data Use Terms):
    v1_regions_b1500.csv, v1_regions_b3000.csv
        written by analysis/v1_analysis.py. The cohort description and the few numbers that need
        per-participant values are checked only when these are present.

Usage:
    MODELLIGHT_DATA=/path/to/data  python analysis/reproduce_stats.py
    python analysis/reproduce_stats.py --reference     # the committed aggregate outputs only

The simulation numbers are read from analysis/reference_outputs/ (synthetic_needlet.csv,
gamma_fixed_spectrum.csv, rotation_invariance_sim.csv, dispersion_sim_*.csv), which the scripts in
figure_scripts/ write. The numeric tables are generated and compared row by row by
figure_scripts/build_tables.py.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(os.environ.get("MODELLIGHT_CODE_ANALYSIS", Path(__file__).resolve().parent))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C: file names of the cohort in use)
FAILS = []
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
SCREEN_NAME = {"Genu": "GCC", "Body": "BCC", "Splenium": "SCC"}
INVARIANT = ["R_aniso", "H_SH_bp", "gamma_inv"]
WITHIN_ANISO = {"H_aniso_bp", "PR_aniso_bp", "CDCI_bp"}


class _Missing:
    """A row that is not in the outputs (e.g. scale 0 in v2). Every field reads as NaN."""
    def __getattr__(self, k):
        return float("nan")

    def __getitem__(self, k):
        return float("nan")


def _first(df):
    return df.iloc[0] if len(df) else _Missing()


def report(label, got, quoted):
    good = got == quoted
    if not good:
        FAILS.append(label)
    print(f"  [{' OK ' if good else 'FAIL'}] {label:<58} paper {quoted:<10} computed {got}")


def num(label, x, quoted, dp=2, sign=False):
    """Compare x formatted to dp decimals with the quoted string (e.g. '-0.447', '+0.24')."""
    report(label, f"{x:{'+' if sign else ''}.{dp}f}", quoted)


def pval(label, p, quoted):
    """Compare p in the paper's two-significant-figure form, e.g. '9.3e-20'."""
    m, e = f"{p:.1e}".split("e")
    report(label, f"{m}e{int(e)}", quoted)


def pct(label, share, quoted):
    report(label, f"{100 * share:.0f}", quoted)


def claim(label, ok, detail=""):
    if not ok:
        FAILS.append(label)
    print(f"  [{' OK ' if ok else 'FAIL'}] {label}  {detail}")


def section(title):
    print(f"\n== {title}")


def simulations():
    """Numbers quoted from the noise-free simulations (Section 2.6 text, Figures S1, 3, and 8, Discussion)."""
    REF = BASE / "reference_outputs"
    try:  # C4-PENDING (v2 values from the b4e4c13 reruns of 8 Dec 21:59)
        s = pd.read_csv(REF / PS.name("synthetic_needlet.csv")).set_index(["b", "case"])
        S = lambda b, case, col: s.loc[(b, case), col]

        section("Synthetic voxels (Section 2.6, Figure S1; Table 1 is checked by build_tables.py)")
        num("three-way crossing CV_D", S(1500, "three-way crossing", "CV_D"), "0.09")
        num("three-way crossing FA", S(1500, "three-way crossing", "FA"), "0.00")
        num("three-way crossing l>=4 share", S(1500, "three-way crossing", "Ege4_frac"), "1.00")
        num("90-degree crossing FA", S(1500, "crossing 90 deg", "FA"), "0.41")
        ratio = S(1500, "crossing 90 deg", "Ege4_frac") / S(1500, "single fiber, strong", "Ege4_frac")
        report("90-degree l>=4 share / strong single fiber's (to nearest half)", f"{round(2 * ratio) / 2:.1f}", "2.5")
        ratio = S(3000, "crossing 90 deg", "Ege4_frac") / S(1500, "crossing 90 deg", "Ege4_frac")
        claim("90-degree l>=4 share more than doubles from b1500 to b3000", ratio > 2, f"ratio {ratio:.2f}")
        num("lobe count, strong single fiber", S(1500, "single fiber, strong", "n_lobes_eff"), "1.5", 1)
        cross = [S(1500, c, "n_lobes_eff") for c in ("crossing 60 deg", "crossing 90 deg", "three-way crossing")]
        num("lobe count, crossings min", min(cross), "2.3", 1)
        num("lobe count, crossings max", max(cross), "2.7", 1)
        num("lobe count, planar", S(1500, "planar (oblate)", "n_lobes_eff"), "3.0", 1)
        an = s.loc[1500].dropna(subset=["n_lobes_eff"])
        claim("planar voxel has the highest lobe count", an.n_lobes_eff.idxmax() == "planar (oblate)")
        claim("strong single fiber has the lowest lobe count", an.n_lobes_eff.idxmin() == "single fiber, strong")
        if PS.MEASURE == "K":                       # NK is the lobe count itself
            dev = (s.gamma_inv - s.n_lobes_eff).abs().max()
            claim("NK = N_lobes on every voxel", dev < 1e-6, f"max deviation {dev:.1e}")
        else:
            dev = (s.gamma_inv - (1 - 1 / s.n_lobes_eff)).abs().max()
            claim("gamma = 1 - 1/N_lobes on every voxel", dev < 1e-6, f"max deviation {dev:.1e}")
        num("gamma, strong single fiber", S(1500, "single fiber, strong", "gamma_inv"), "1.53")
        num("gamma, planar", S(1500, "planar (oblate)", "gamma_inv"), "2.99")
        g = [S(1500, c, "gamma_inv") for c in ("crossing 60 deg", "crossing 90 deg", "three-way crossing")]
        num("gamma, crossings min", min(g), "2.27"); num("gamma, crossings max", max(g), "2.74")
        dfa, cfa = S(1500, "dispersed fiber", "FA"), S(1500, "crossing 90 deg", "FA")
        claim("dispersed fiber has the 90-degree crossing's FA", abs(dfa - cfa) < 0.005, f"{dfa:.3f} vs {cfa:.3f}")
        num("dispersed fiber CV_D", S(1500, "dispersed fiber", "CV_D"), "0.23")
        num("90-degree crossing CV_D", S(1500, "crossing 90 deg", "CV_D"), "0.25")
        num("dispersed fiber l>=4 share", S(1500, "dispersed fiber", "Ege4_frac"), "0.00")
        num("90-degree crossing l>=4 share", S(1500, "crossing 90 deg", "Ege4_frac"), "0.14")
        num("gamma, dispersed fiber", S(1500, "dispersed fiber", "gamma_inv"), "1.90")
        # 2026-12-15: the same values quoted again in the Discussion (NK/FA differences) and the Theory (DKI paragraph)
        num("Discussion: FA shared by the dispersed fiber and the 90-degree crossing", S(1500, "crossing 90 deg", "FA"), "0.41")
        num("Discussion: NK of the dispersed fiber", S(1500, "dispersed fiber", "gamma_inv"), "1.90")
        num("Discussion: NK of the 90-degree crossing", S(1500, "crossing 90 deg", "gamma_inv"), "2.74")
        num("Theory (diffusional kurtosis): NK of the strong single fiber", S(1500, "single fiber, strong", "gamma_inv"), "1.53")
        for b in (1500, 3000):
            st = S(b, "single fiber, strong", "Ege4_frac"); lt = S(b, "single fiber, strong", "n_lobes_eff")
            claim(f"b{b}: l>=4 share and lobe count exceed the strong single fiber's on the 90-degree and three-way crossings",
                  all(S(b, c, "Ege4_frac") > st and S(b, c, "n_lobes_eff") > lt for c in ("crossing 90 deg", "three-way crossing")))
        rise = (s.loc[3000].Ege4_frac - s.loc[1500].Ege4_frac).dropna().drop("three-way crossing")   # saturated at 1
        claim("l>=4 share rises from b1500 to b3000 on every anisotropic voxel", bool((rise > 0).all()),
              f"min rise {rise.min():.3f}; three-way crossing is 1.00 at both shells")

        section("Dispersion sweep (Section 2.6 text)")
        sw = {k: pd.read_csv(REF / PS.name(f"dispersion_sim_{k}.csv")) for k in ("disp", "aniso", "cross")}
        for k, d in sw.items():
            claim(f"{k}: FA falls monotonically", bool((np.diff(d.FA) < 0).all()), f"{d.FA.iloc[0]:.2f} -> {d.FA.iloc[-1]:.2f}")
        claim("second fiber: l>=4 share rises monotonically", bool((np.diff(sw["cross"].Ege4_frac) > 0).all()))
        for k in ("disp", "aniso"):
            d = sw[k]
            claim(f"{k}: l>=4 share falls monotonically toward zero",
                  bool((np.diff(d.Ege4_frac) < 0).all()) and d.Ege4_frac.iloc[-1] < 0.005, f"end {d.Ege4_frac.iloc[-1]:.3f}")
        for k, fa_end, g_end in (("disp", "0.14", "2.05"), ("aniso", "0.30", "2.00"), ("cross", "0.41", "2.74")):
            d = sw[k]
            num(f"{k}: FA at the start of the sweep", d.FA.iloc[0], "0.80")
            num(f"{k}: FA at the end of the sweep", d.FA.iloc[-1], fa_end)
            num(f"{k}: gamma at the start of the sweep", d.gamma_inv.iloc[0], "1.54")
            num(f"{k}: gamma at the end of the sweep", d.gamma_inv.iloc[-1], g_end)
            claim(f"{k}: gamma ends above its start (rises over the sweep)", d.gamma_inv.iloc[-1] > d.gamma_inv.iloc[0])
        claim("Discussion: dispersion, anisotropy loss, and a second fiber each lower FA while raising NK",
              all(d.FA.iloc[-1] < d.FA.iloc[0] and d.gamma_inv.iloc[-1] > d.gamma_inv.iloc[0] for d in sw.values()))
    except FileNotFoundError as e:  # C4-PENDING
        print(f"\n(SKIPPED, input missing: {Path(e.filename).name})")
        FAILS.append('skipped block')

    section("Needlet windows (Section 2.4)")
    sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
    import invariant_needlet as inv
    _, info = inv.standard_needlet_windows(6, PS.WINDOWS["B"])
    wt = {(d["j"], l): float(d["weights"].get(l, 0.0)) for d in info for l in (0, 2, 4, 6)}
    claim("scale 0 holds l=2 alone, scale 1 holds l=2, 4 and 6, scale 2 holds l=4 and 6, no scale holds l=0",
          [sorted(d["weights"]) for d in info] == [[2], [2, 4, 6], [4, 6]] and [d["l2_only"] for d in info] == [True, False, False])
    for j, l, q in ((0, 2, "0.48"), (1, 2, "0.87"), (1, 4, "0.81"), (1, 6, "0.03"), (2, 4, "0.58"), (2, 6, "1.00")):
        num(f"window weight, scale {j}, l={l}", wt[j, l], q)
    dev = max(abs(sum(wt[j, l] ** 2 for j in range(3)) - 1) for l in (2, 4, 6))
    claim("squared windows add to one at l = 2, 4 and 6 (tight frame)", dev < 1e-9, f"max deviation {dev:.1e}")

    section("Fixed power spectrum (Section 2.6, Figure 3)")
    f = pd.read_csv(REF / PS.name("gamma_fixed_spectrum.csv"))
    for c in ("R_aniso", "GFA", "Ege4_frac", "H_SH"):
        claim(f"{c} constant across the family", f[c].std() < 1e-9, f"sd {f[c].std():.1e}")
    claim("family of 4,000 non-negative profiles (none rejected)", len(f) == 4000, f"{len(f)} kept")
    num("gamma min across the family", f.gamma.min(), "1.60")
    num("gamma max across the family", f.gamma.max(), "3.59")

    section("Schwab et al. eigenvalue features at the fixed spectrum (Discussion)")
    e = pd.read_csv(REF / PS.name("schwab_eigen_fixed_spectrum.csv"))
    rel = lambda c: np.ptp(e[c]) / abs(e[c].mean())
    claim("eigenvalue variance fixed by the band powers", rel("lam_var") < 1e-9, f"relative spread {rel('lam_var'):.1e}")
    claim("extreme eigenvalues and higher moments vary with the arrangement",
          min(rel(c) for c in ("lam_min", "lam_max", "lam_kurt")) > 1e-3,
          f"relative spreads {rel('lam_min'):.2f}, {rel('lam_max'):.2f}, {rel('lam_kurt'):.2f}")

    section("Crossing count (Section 2.6, Figure S2)")
    K = pd.read_csv(REF / PS.name("crossing_count_sim.csv"))
    K = K[(K.arrangement != "spread") & (K.b == 1500)]
    # group means by the plan's rule (NK of the mean gamma in K mode; plain means in gamma mode)
    m0, s0 = PS.mean_sd(K[K.noise == "none"], ["K"], ["gamma_avg", "gamma_2", "FA"])
    mn, _ = PS.mean_sd(K[K.noise == "SNR30"], ["K"], ["gamma_2"])
    ga, sd = m0.gamma_avg, s0.gamma_avg
    num("gamma_avg, one population", ga.loc[1], "1.53")
    num("gamma_avg, two or more, lowest", ga.loc[2:].min(), "2.28")
    num("gamma_avg, two or more, highest", ga.loc[2:].max(), "2.50")
    claim("spread across arrangements exceeds the differences between two and six",
          ga.loc[2:].max() - ga.loc[2:].min() < sd.loc[2:].median(),
          f"range {ga.loc[2:].max() - ga.loc[2:].min():.3f}, median SD {sd.loc[2:].median():.3f}")
    g2 = m0.gamma_2
    num("gamma_2 noise-free, one population", g2.loc[1], "1.58")
    num("gamma_2 noise-free, five populations", g2.loc[5], "2.67")
    num("gamma_2 noise-free, six populations", g2.loc[6], "2.63")
    claim("gamma_2 noise-free rises up to five populations", bool((np.diff(g2.loc[1:5].values) > 0).all()))
    g2n = mn.gamma_2
    num("gamma_2 at SNR 30, one population", g2n.loc[1], "2.05")
    num("gamma_2 spread between two and six populations, noise-free", g2.loc[2:].max() - g2.loc[2:].min(), "0.44")
    num("gamma_2 spread between two and six populations, SNR 30", g2n.loc[2:].max() - g2n.loc[2:].min(), "0.16")
    fa = m0.FA
    claim("FA falls steadily with the number of populations", bool((np.diff(fa.values) < 0).all()))
    num("FA, one population", fa.loc[1], "0.80"); num("FA, six populations", fa.loc[6], "0.14")

    section("Simulated aging mechanisms (Results, Figure 8, Discussion, Limitations)")
    J = pd.read_csv(REF / PS.name("aging_sim_jacobian.csv"))
    Jf = J[J.change == "free water"]
    claim("free water lowers FA and raises MD in every simulated voxel set, shell, and noise level (Discussion)",
          bool((Jf[Jf.desc == "FA"].delta < 0).all() and (Jf[Jf.desc == "MD"].delta > 0).all()) and len(Jf) > 0)
    J = J[(J.arch == "region") & (J.desc == "gamma_avg")]
    rel = lambda b, c, n="SNR30": float(100 * J[(J.b == b) & (J.change == c) & (J.noise == n)].eval("delta / base").iloc[0])  # noqa: E731
    num("gamma per unit secondary-fiber loss, b1500 (%)", rel(1500, "crossing loss"), "-5.2", 1)
    num("gamma per unit secondary-fiber loss, b3000 (%)", rel(3000, "crossing loss"), "-5.2", 1)
    others = [abs(rel(b, c)) for b in (1500, 3000) for c in ("diffusivity", "radial", "axial", "dispersion", "free water")]
    claim("no other change moves gamma by more than 0.5%", max(others) <= 0.5, f"max {max(others):.3f}%")
    fwd = [abs(rel(b, c)) for b in (1500, 3000) for c in ("free water", "dispersion")]
    claim("free water and dispersion move gamma by less than 0.3% (Discussion)", max(fwd) < 0.3, f"max {max(fwd):.3f}%")
    fw = J[(J.noise == "none") & (J.change == "free water")].delta.abs().max()
    claim("free water leaves gamma unchanged without noise", fw < 1e-6, f"max |delta| {fw:.1e}")
    claim("b1500: dispersion, radial, and axial changes raise gamma slightly",
          all(rel(1500, c) > 0 for c in ("dispersion", "radial", "axial")))
    claim("b3000: dispersion and the axial change lower gamma slightly",
          all(rel(3000, c) < 0 for c in ("dispersion", "axial")))
    F = pd.read_csv(REF / PS.name("aging_sim_fit.csv"))
    T = ["FA", "MD", "R_aniso", "H_SH", "gamma_avg"]
    full = F[(F.noise == "SNR30") & (F.without == "-") & F.ROI.isin(["CR_all", "SCR", "PCR"])]
    dev = lambda x, ts: max(abs(r[f"fit_{t}"] / r[f"obs_{t}"] - 1) for _, r in x.iterrows() for t in ts)  # noqa: E731
    claim("fit reproduces all five trends within 10% at b1500", dev(full[full.b == 1500], T) <= 0.10, f"max {dev(full[full.b == 1500], T):.3f}")
    claim("fit within 34% at b3000", dev(full[full.b == 3000], T) <= 0.34, f"max {dev(full[full.b == 3000], T):.3f}")
    claim("gamma matched within 14% at b3000", dev(full[full.b == 3000], ["gamma_avg"]) <= 0.14, f"max {dev(full[full.b == 3000], ['gamma_avg']):.3f}")
    f15 = full[full.b == 1500]
    num("diffusivity rise per decade, lowest (%)", 5 * f15.w_diffusivity.min(), "4", 0)
    num("diffusivity rise per decade, highest (%)", 5 * f15.w_diffusivity.max(), "5", 0)
    num("secondary-share fall per decade, lowest (points)", 5 * f15["w_crossing loss"].min(), "0.9", 1)
    num("secondary-share fall per decade, highest (points)", 5 * f15["w_crossing loss"].max(), "1.7", 1)
    f30 = full[full.b == 3000]
    num("secondary-share fall per decade at b3000, lowest (points)", 5 * f30["w_crossing loss"].min(), "1.3", 1)
    num("secondary-share fall per decade at b3000, highest (points)", 5 * f30["w_crossing loss"].max(), "2.1", 1)
    claim("the fit has six amounts and five trends", len([c for c in F if c.startswith("w_") and "fixed" not in c]) == 6 and len(T) == 5)
    JM = pd.read_csv(REF / PS.name("aging_sim_jacobian.csv"))
    for arch, q in (("single-heavy", "2.7"), ("crossing-heavy", "7.1")):
        x = JM[(JM.b == 1500) & (JM.noise == "SNR30") & (JM.arch == arch) & (JM.change == "crossing loss") & (JM.desc == "gamma_avg")].iloc[0]
        num(f"SI: secondary-fiber loss lowers NK in the {arch} mixture (%)", -100 * x.delta / x.base, q, 1)
    claim("the fit uses an FA-lowering change in every region",
          bool((full[["w_radial", "w_axial", "w_dispersion", "w_free water"]].sum(axis=1) > 0).all()))
    wo = F[(F.noise == "SNR30") & (F.without == "crossing loss") & F.ROI.isin(["CR_all", "SCR", "PCR"])]
    claim("without secondary-fiber loss the fit reaches at most 5% of gamma's decline",
          F[(F.without == "crossing loss") & F.ROI.isin(["CR_all", "SCR", "PCR"])].gamma_explained.max() <= 0.05)
    w15 = wo[wo.b == 1500]
    claim("without secondary-fiber loss at b1500, MD and H_SH are missed by up to about a fifth (0.15 to 0.25)",
          0.15 <= dev(w15, ["MD"]) <= 0.25 and 0.15 <= dev(w15, ["H_SH"]) <= 0.25,
          f"MD {dev(w15, ['MD']):.3f}, H_SH {dev(w15, ['H_SH']):.3f}")
    acr = F[(F.ROI == "ACR") & (F.without == "-")]
    claim("ACR fit uses almost no secondary-fiber loss (< 0.05 points per decade)", (5 * acr["w_crossing loss"]).max() < 0.05)
    Cc = pd.read_csv(REF / PS.name("aging_sim_combined_check.csv")).set_index(["b", "desc"])
    ratio = Cc.direct_rel_change_pct / Cc.linear_fit_pct
    claim("direct simulation within 15% of the linear prediction for gamma, FA, MD",
          bool(((ratio.xs("gamma_avg", level="desc") - 1).abs().max() <= 0.15) and
               ((ratio.xs("FA", level="desc") - 1).abs().max() <= 0.15) and ((ratio.xs("MD", level="desc") - 1).abs().max() <= 0.15)))
    rb = pd.concat([ratio.xs("R_aniso", level="desc"), ratio.xs("H_SH", level="desc")])
    pct("direct / linear for R_aniso and H_SH, lowest (%)", rb.min(), "55")
    pct("direct / linear for R_aniso and H_SH, highest (%)", rb.max(), "77")
    S = pd.read_csv(REF / PS.name("aging_sim_slopes.csv"))
    reg = S[(S.arch == "region") & (S.b == 1500)]
    sl_g = -reg.slope_gamma_avg
    num("simulated gamma slope on MD, b1500, all noise levels, lowest", sl_g.min(), "0.049", 3)
    num("simulated gamma slope on MD, b1500, all noise levels, highest", sl_g.max(), "0.068", 3)
    num("simulated R_aniso slope on MD, b1500, noise-free", reg[reg.snr.astype(str) == "none"].slope_R_aniso.iloc[0], "0.20")
    claim("at b3000 diffusivity raises NK in the simulated region at every noise level",
          bool((S[(S.arch == "region") & (S.b == 3000)].slope_gamma_avg > 0).all()))

    section("Rotation sweep (Methods)")
    r = pd.read_csv(REF / PS.name("rotation_invariance_sim.csv"))
    swing = {c: 100 * (r[c].max() - r[c].min()) / r[c].mean() for c in ("gamma_inv", "R_aniso", "H_SH")}
    claim("invariant descriptors flat to within 0.1% of their mean", max(swing.values()) < 0.1,
          ", ".join(f"{c} {v:.3f}%" for c, v in swing.items()))


def cohort_extras(H):
    """Symmetric comparison, gamma-MD coupling, and the SNR trend (Results, Table S2)."""
    section("Symmetric comparison (Results, Table S2)")
    P = pd.read_csv(H / PS.name("v1_partition.csv")).set_index(["shell", "ROI"])
    for sh, roi, col, q in [(1500, "SCR", "alone_gamma_avg", "0.24"), (1500, "PCR", "alone_gamma_avg", "0.28"),
                            (1500, "SCR", "alone_FA", "0.09"), (1500, "PCR", "alone_FA", "0.09"),
                            (3000, "SCR", "alone_gamma_avg", "0.26"), (3000, "PCR", "alone_gamma_avg", "0.30"),
                            (3000, "SCR", "alone_FA", "0.05"), (3000, "PCR", "alone_FA", "0.04"),
                            (1500, "CR_all", "alone_gamma_avg", "0.20"), (1500, "CR_all", "alone_FA", "0.21")]:
        num(f"b{sh} {roi} {col}", P.loc[(sh, roi), col], q)
    claim("MD alone leads in every region and shell",
          bool((P.alone_MD >= P[["alone_FA", "alone_gamma_avg"]].max(axis=1)).all()))
    cr = P[P.index.get_level_values("ROI").isin(["CR_all", "SCR", "PCR"])]
    md15 = cr.xs(1500, level="shell").alone_MD
    num("MD alone in the corona radiata at b1500, lowest", md15.min(), "0.45")
    num("MD alone in the corona radiata at b1500, highest", md15.max(), "0.50")
    share = cr.marginal_gamma / cr.marginal_tensor
    pct("coherence family as share of the tensor family, lowest (%)", share.min(), "42")
    pct("coherence family as share of the tensor family, highest (%)", share.max(), "74")
    num("unique coherence in the corona radiata, lowest", cr.unique_gamma.min(), "0.01")
    num("unique coherence in the corona radiata, highest", cr.unique_gamma.max(), "0.05")
    agb = P[P.index.get_level_values("ROI").isin(["ACR", "Genu", "Body"])]
    low = agb.alone_gamma_avg.max()
    claim("gamma alone in ACR, genu, and body adds less than 0.03", low < 0.03, f"max {low:.4f}")
    claim("FA alone adds far more than gamma alone in ACR, genu, and body (both shells)",
          bool((agb.alone_FA - agb.alone_gamma_avg >= 0.2).all()),
          f"min difference {(agb.alone_FA - agb.alone_gamma_avg).min():.3f}")

    section("gamma-MD coupling and the SNR trend (Results, Methods)")
    cond = pd.read_csv(H / PS.name("v1_condition.csv"))
    g = cond[(cond.shell == 1500) & (cond.ROI == "CR_all") & (cond.col == "gamma_inv")].iloc[0]
    num("gamma vs MD at fixed FA, r", g.r_vs_MD_given_FA, "-0.80")
    num("gamma vs MD at fixed FA and age, r", g.r_vs_MD_given_FA_age, "-0.71")
    num("gamma slope on MD at fixed FA (per 1e-3)", -g.beta_MD_given_FA, "0.98")
    num("gamma slope on MD at fixed FA and age (per 1e-3)", -g.beta_MD_given_FA_age, "0.93")
    ra = cond[(cond.shell == 1500) & (cond.ROI == "CR_all") & (cond.col == "R_aniso")].iloc[0]
    num("R_aniso slope on MD at fixed FA (per 1e-3)", ra.beta_MD_given_FA, "0.10")
    sl = pd.read_csv(H / PS.name("v1_age_slopes.csv"))
    t = sl[(sl.shell == 1500) & (sl.ROI == "CR_all") & (sl.metric == "tsnr_b0")].iloc[0]
    num("b0 SNR rise per decade in CR_all (%)", 100 * t.slope_per_decade / t["mean"], "4.2", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"))
    ap.add_argument("--reference", action="store_true", help="use analysis/reference_outputs/")
    a = ap.parse_args()
    H = BASE / "reference_outputs" if a.reference else Path(a.dir)
    print(f"reading {H}")

    g = pd.read_csv(H / PS.name("v1_grid.csv"))
    cond = pd.read_csv(H / PS.name("v1_condition.csv"))
    inc = pd.read_csv(H / PS.name("v1_incremental.csv"))
    bands = pd.read_csv(H / PS.name("v1_bands.csv"))
    sex = pd.read_csv(H / PS.name("v1_sex.csv"))
    scr = pd.read_csv(H / PS.name("v1_screen.csv")).set_index("tract")

    def G(shell, roi, col):
        return _first(g[(g.shell == shell) & (g.ROI == roi) & (g.col == col)])

    def C(shell, roi, col="gamma_inv"):
        return _first(cond[(cond.shell == shell) & (cond.ROI == roi) & (cond.col == col)])

    def I(shell, roi):
        return _first(inc[(inc.shell == shell) & (inc.ROI == roi)])

    section("Primary tests, b=1500 (Results, abstract, Figure 5)")
    for col, roi, r_q, p_q, pb_q, lo_q, hi_q in [
                                     ("R_aniso", "CR_all", "+0.243", "9.8e-20", "3.9e-19", "0.19", "0.29"),
                                     ("H_SH_bp", "CR_all", "+0.178", "3.6e-11", "1.5e-10", "0.13", "0.23"),
                                     ("gamma_inv", "CR_all", "-0.450", "3.9e-69", "1.6e-68", "-0.49", "-0.41"),
                                     ("gamma_inv", "SCR", "-0.492", "6.2e-84", "2.5e-83", "-0.53", "-0.45")]:
        x = G(1500, roi, col)
        num(f"{col} {roi} r", x.r, r_q, 3, sign=True)
        pval(f"{col} {roi} p", x.p, p_q)
        pval(f"{col} {roi} Bonferroni p", min(1.0, 4 * x.p), pb_q)
        # 95% interval by Fisher's z, with the 6 covariate columns of the partial correlation (sex, site 3, motion,
        # outlier fraction). Quoted in the Results since the primary-test figure left the paper (2026-12-25).
        z, se = np.arctanh(x.r), 1.96 / np.sqrt(x.n - 3 - 6)
        num(f"{col} {roi} 95% low", np.tanh(z - se), lo_q)
        num(f"{col} {roi} 95% high", np.tanh(z + se), hi_q)
    num("abstract R_aniso CR_all", G(1500, "CR_all", "R_aniso").r, "+0.24", sign=True)
    num("abstract H_SH CR_all", G(1500, "CR_all", "H_SH_bp").r, "+0.18", sign=True)
    num("abstract gamma CR_all", G(1500, "CR_all", "gamma_inv").r, "-0.45")
    num("abstract gamma SCR", G(1500, "SCR", "gamma_inv").r, "-0.49")
    prim = [G(1500, r, c).p for c, r in [("R_aniso", "CR_all"), ("H_SH_bp", "CR_all"),
                                          ("gamma_inv", "CR_all"), ("gamma_inv", "SCR")]]
    claim("all four primaries p < 1e-10", max(prim) < 1e-10, f"max p {max(prim):.1e}")
    section("FA dissociation in SCR (Results, Figure 6, Discussion)")
    x = G(1500, "SCR", "FA"); num("FA SCR r", x.r, "-0.265", 3); pval("FA SCR p", x.p, "2.1e-23")
    num("gamma_1 SCR r", G(1500, "SCR", "gamma_inv_scale1").r, "-0.492", 3)
    num("gamma_2 SCR r", G(1500, "SCR", "gamma_inv_scale2").r, "-0.311", 3)
    x = G(1500, "SCR", "R_aniso"); num("R_aniso SCR r", x.r, "+0.268", 3, sign=True); pval("R_aniso SCR p", x.p, "6.4e-24")
    x = G(1500, "SCR", "H_SH_bp"); num("H_SH SCR r", x.r, "+0.234", 3, sign=True); pval("H_SH SCR p", x.p, "1.7e-18")
    for col, q in [("gamma_inv", "-0.49"), ("gamma_inv_scale1", "-0.49"), ("gamma_inv_scale2", "-0.31"),
                   ("FA", "-0.27"), ("R_aniso", "+0.27"), ("H_SH_bp", "+0.23")]:
        num(f"Figure 6 caption {col} SCR", G(1500, "SCR", col).r, q, sign=q.startswith("+"))
    claim("Figure 6 caption R_aniso, H_SH SCR p < 1e-17",
          max(G(1500, "SCR", "R_aniso").p, G(1500, "SCR", "H_SH_bp").p) < 1e-17)
    num("Discussion FA CR_all", G(1500, "CR_all", "FA").r, "-0.47")
    num("Discussion FA ACR", G(1500, "ACR", "FA").r, "-0.61")
    claim("FA falls more steeply in ACR than in SCR and PCR (Discussion)",
          G(1500, "ACR", "FA").r < min(G(1500, "SCR", "FA").r, G(1500, "PCR", "FA").r))
    num("Discussion FA SCR", G(1500, "SCR", "FA").r, "-0.27")
    cc = max(abs(G(1500, r, c).r) for r in ("Genu", "Body", "Splenium") for c in ("R_aniso", "H_SH_bp"))
    num("Discussion: R_aniso and H_SH in the callosum at b1500, max |r|", cc, "0.11")

    section("Figure 6 and the comparison with FA in SCR (Results, Methods)")
    # PLAN_age_shape_v4 (paper repo e380936c), job 2080 on ws, Scott 2026-12-13 "yes. use the new fig.". Aggregates only,
    # always read from analysis/reference_outputs/.
    a4c = pd.read_csv(BASE / "reference_outputs" / "age_shape_v4_cells.csv")
    a4v = pd.read_csv(BASE / "reference_outputs" / "age_shape_v4_vsFA.csv")

    def A4C(col, f):
        return float(a4c[(a4c.shell == 1500) & (a4c.roi == "SCR") & (a4c.metric == col)][f].iloc[0])

    def A4V(col, f):
        return float(a4v[(a4v.shell == 1500) & (a4v.roi == "SCR") & (a4v.metric == col) & (a4v.model == "L")][f].iloc[0])
    six = ["gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2", "R_aniso", "H_SH_bp", "FA"]
    claim("Figure 6 n is 1,370 in every panel", all(int(A4C(c, "n")) == 1370 for c in six))
    claim("Figure 6 panel r equal the grid r to 1e-6", all(abs(A4C(c, "r_lin") - G(1500, "SCR", c).r) < 1e-6 for c in six))
    for col, q in [("gamma_inv", ("0.17", "0.12", "0.22")), ("gamma_inv_scale1", ("0.17", "0.12", "0.22")),
                   ("gamma_inv_scale2", ("0.03", "-0.02", "0.07"))]:
        num(f"Results SCR {col} partial R2 minus FA's", A4V(col, "diff_pr2"), q[0])
        num(f"Results SCR {col} partial R2 minus FA's, 95% interval low", A4V(col, "lo"), q[1])
        num(f"Results SCR {col} partial R2 minus FA's, 95% interval high", A4V(col, "hi"), q[2])
    claim("NK and NK_1 stronger than FA in SCR (interval above zero), NK_2 not clearly (interval includes zero)",
          A4V("gamma_inv", "lo") > 0 and A4V("gamma_inv_scale1", "lo") > 0
          and A4V("gamma_inv_scale2", "lo") < 0 < A4V("gamma_inv_scale2", "hi"))
    v = a4v[(a4v.shell == 1500) & (a4v.roi == "CR_all") & (a4v.metric == "gamma_inv") & (a4v.model == "L")].iloc[0]
    for f, q in (("diff_pr2", "-0.01"), ("lo", "-0.07"), ("hi", "0.04")):
        num(f"Results CR: NK partial R2 minus FA's, {f}", v[f], q)
    num("FA CR r", G(1500, "CR_all", "FA").r, "-0.47")
    # MD is not in the grid file. noise_model_check.csv holds its r (no noise term), and its FA r must equal the grid's.
    mdr = pd.read_csv(BASE / "reference_outputs" / PS.name("noise_model_check.csv"))
    mdr = mdr[(mdr.shell == 1500) & (mdr.model == "avg5")].set_index(["ROI", "desc"]).r
    claim("noise_model_check r equals the grid r for FA (1e-6)",
          all(abs(mdr[(r_, "FA")] - G(1500, r_, "FA").r) < 1e-6 for r_ in ("CR_all", "SCR")))
    num("MD CR r (abstract, Results)", mdr[("CR_all", "MD")], "+0.67", sign=True)
    num("MD SCR r (Results)", mdr[("SCR", "MD")], "+0.63", sign=True)
    curved = max(A4C(c, "p_nonlin_S") for c in six[:5])
    claim("Results: curvature p < 1e-7 for NK, NK_1, NK_2, R_aniso and H_SH in SCR", curved < 1e-7, f"max {curved:.1e}")
    num("Results: FA curvature p in SCR", A4C("FA", "p_nonlin_S"), "0.98")
    # Discussion, shape (Scott 2026-12-15 "The discussion on curvature should be added."). Slopes of S in SD of the
    # metric per decade with exact t intervals (Methods). Declines are quoted as magnitudes.
    num("Discussion NK SCR spline decline at 45 (SD/decade)", -A4C("gamma_inv", "S_slope45"), "0.15")
    num("Discussion NK SCR spline decline at 75 (SD/decade)", -A4C("gamma_inv", "S_slope75"), "0.50")
    num("Discussion NK SCR steepening, 75 minus 45", -A4C("gamma_inv", "S_slopediff"), "0.35")
    num("Discussion NK SCR steepening, 95% t interval low", -A4C("gamma_inv", "S_slopediff_t_hi"), "0.21")
    num("Discussion NK SCR steepening, 95% t interval high", -A4C("gamma_inv", "S_slopediff_t_lo"), "0.50")
    num("Discussion FA SCR spline decline at 45 (SD/decade)", -A4C("FA", "S_slope45"), "0.14")
    num("Discussion FA SCR spline decline at 75 (SD/decade)", -A4C("FA", "S_slope75"), "0.17")
    num("Discussion FA SCR steepening, 75 minus 45", -A4C("FA", "S_slopediff"), "0.03")
    num("Discussion FA SCR steepening, 95% t interval low", -A4C("FA", "S_slopediff_t_hi"), "-0.14")
    num("Discussion FA SCR steepening, 95% t interval high", -A4C("FA", "S_slopediff_t_lo"), "0.20")
    claim("NK's decline steepens (interval below zero), FA's does not clearly (interval spans zero)",
          A4C("gamma_inv", "S_slopediff_t_hi") < 0 and A4C("FA", "S_slopediff_t_lo") < 0 < A4C("FA", "S_slopediff_t_hi"))
    claim("R_aniso and H_SH rise at 75 (interval above zero), not clearly at 45 (interval spans zero)",
          all(A4C(m, "S_slope75_t_lo") > 0 and A4C(m, "S_slope45_t_lo") < 0 < A4C(m, "S_slope45_t_hi")
              for m in ("R_aniso", "H_SH_bp")))

    section("Regional contrast of FA, NK and MD (Results, Discussion)")
    for roi, col, q in [("ACR", "FA", "-0.613"), ("SCR", "FA", "-0.265"), ("PCR", "FA", "-0.305"),
                        ("SCR", "gamma_inv", "-0.492"), ("PCR", "gamma_inv", "-0.539")]:
        num(f"Results {roi} {col} r", G(1500, roi, col).r, q, 3)
    num("Results ACR gamma_inv r", G(1500, "ACR", "gamma_inv").r, "+0.067", 3, sign=True)
    parts = ("ACR", "SCR", "PCR")
    fa_order = sorted(parts, key=lambda r: G(1500, r, "FA").r)
    nk_order = sorted(parts, key=lambda r: G(1500, r, "gamma_inv").r)
    claim("FA falls most in ACR, NK falls least there and does not decline",
          fa_order[0] == "ACR" and nk_order[-1] == "ACR" and G(1500, "ACR", "gamma_inv").r > 0)
    claim("FA falls least in SCR and PCR, where NK falls most", set(fa_order[1:]) == set(nk_order[:2]) == {"SCR", "PCR"})
    slp = pd.read_csv(H / PS.name("v1_age_slopes.csv"))
    md = slp[(slp.shell == 1500) & (slp.metric == "MD") & slp.ROI.isin(["CR_all", *parts])]
    mdp = 100 * md.slope_per_decade / md["mean"]
    claim("MD rises in CR and each of its parts", len(md) == 4 and bool((mdp > 0).all()))
    num("Results MD per decade, smallest over CR and its parts (%)", mdp.min(), "3.5", 1)
    num("Results MD per decade, largest over CR and its parts (%)", mdp.max(), "4.7", 1)

    section("Within-person change (Methods, Results, Discussion, Limitations, SI Table S5)")
    # PLAN_longitudinal_nk_v1 (paper repo, 59bcff47), jobs 2088 and 2161 on ws. Aggregates only, always read from
    # analysis/reference_outputs/. Rates are percent of the first-visit mean per year. Declines are quoted as magnitudes.
    RO = BASE / "reference_outputs"
    lr = pd.read_csv(RO / "longitudinal_nk_v1_rates.csv")
    lk = pd.read_csv(RO / "longitudinal_nk_v1_checks.csv")
    la = pd.read_csv(RO / "longitudinal_nk_v1_attrition.csv")
    lc = pd.read_csv(RO / "longitudinal_nk_v1_cohort.csv")

    def LR(shell, roi, m, model, f, age=None):
        q = lr[(lr.shell == shell) & (lr.ROI == roi) & (lr.metric == m) & (lr.model == model)]
        if age is not None:
            q = q[q.age == age]
        return float(q[f].iloc[0])

    def LK(roi, m, check, f):
        return float(lk[(lk.shell == 1500) & (lk.ROI == roi) & (lk.metric == m) & (lk.check == check)][f].iloc[0])

    claim("one cohort for both shells and regions", len(lc.drop(columns=["shell", "ROI"]).drop_duplicates()) == 1)
    c0 = lc.iloc[0]
    claim("1,370 first-visit participants", int(G(1500, "SCR", "gamma_inv").n) == 1370)
    claim("850 participants with later scans, 2,193 scans", (int(c0.n_participants), int(c0.n_sessions)) == (850, 2193))
    claim("two, three, and four visits for 435, 337, and 78 participants",
          (int(c0.with_2), int(c0.with_3), int(c0.with_4)) == (435, 337, 78))
    claim("one to three later visits for all 850 (Limitations)", int(c0.with_2 + c0.with_3 + c0.with_4) == 850)
    num("median follow-up (years)", c0.median_followup_y, "5.5", 1)
    num("longest follow-up (years)", c0.max_followup_y, "8.1", 1)
    claim("30 participants changed scanner", round(c0.scanner_changed_share * c0.n_participants) == 30)
    claim("rates by age at 45, 60, and 75 years", set(lr[lr.model == "B"].age.unique()) == {45.0, 60.0, 75.0})
    claim("2,000 bootstrap resamples for every ratio", bool((lr[lr.model == "A"].n_boot_ok == 2000).all()))
    for sh, roi, q in [(1500, "SCR", "0.213"), (1500, "CR_all", "0.137"), (3000, "SCR", "0.295"), (3000, "CR_all", "0.191")]:
        num(f"NK {roi} b{sh} within-person decline", -LR(sh, roi, "NK", "A", "rate_pct"), q, 3)
    num("NK SCR b1500 decline, 95% interval low", -LR(1500, "SCR", "NK", "A", "ci_hi_pct"), "0.201", 3)
    num("NK SCR b1500 decline, 95% interval high", -LR(1500, "SCR", "NK", "A", "ci_lo_pct"), "0.225", 3)
    for roi, q in [("SCR", ("1.58", "1.36", "1.84")), ("CR_all", ("1.64", "1.40", "1.97"))]:
        num(f"NK {roi} b1500 ratio to the cross-sectional slope", LR(1500, roi, "NK", "A", "ratio"), q[0])
        num(f"NK {roi} b1500 ratio, 95% interval low", LR(1500, roi, "NK", "A", "ratio_lo"), q[1])
        num(f"NK {roi} b1500 ratio, 95% interval high", LR(1500, roi, "NK", "A", "ratio_hi"), q[2])
    # PLAN_within_person_age_v1 (paper repo, a83a95ae), job 2253 on ws: the rate along a restricted cubic spline of
    # age at the first visit (model S) and the straight-line age term (model B) under each check. SCR at b = 1500 only.
    wc = pd.read_csv(RO / "within_person_age_v1_checks.csv", float_precision="round_trip")
    ws = pd.read_csv(RO / "within_person_age_v1_shape.csv", float_precision="round_trip")

    def WS(m, age, f="rate_pct"):
        return float(ws[(ws.metric == m) & (ws.model == "S") & (ws.age == age)][f].iloc[0])

    def WC(m, check, f):
        return float(wc[(wc.metric == m) & (wc.check == check)][f].iloc[0])
    WCHECKS = ("0 model B", "1 era", "2 HCP-A only", "3 site", "4 noise", "5 scanner unchanged")
    claim("Figure 8 and Table S6 cell is SCR at b=1500 with 850 participants and 2,193 scans",
          set(ws.shell) == {1500} and set(ws.ROI) == {"SCR"} and set(ws.n_participants) == {850}
          and set(ws.n_sessions) == {2193})
    claim("four knots at 38, 53, 69, and 87 years", set(ws.knots) == {"38.0000 53.0000 69.0000 87.0000"})
    claim("the spline is drawn for NK and FA (curvature p < 0.05)",
          bool(ws[ws.model == "S"].drawn.all()) and bool((ws.p_nonlin < 0.05).all()))
    for age, q in [(45.0, "0.088"), (60.0, "0.218"), (75.0, "0.347")]:
        num(f"NK SCR b1500 decline at {age:.0f}, spline", -WS("NK", age), q, 3)
    pval("NK spline against a straight line, p", WS("NK", 45.0, "p_nonlin"), "1.5e-13")
    claim("NK age term interval below zero in every check (Results, Limitations)",
          all(WC("NK", k, "age_hi_pct") < 0 for k in WCHECKS))
    # PLAN_within_person_age_v2 (paper repo, 1702169c), job 2269 on ws: differences of the spline's rate between 45,
    # 60 and 75 with single-step max-|z| intervals that hold jointly for the three, under each check and knot count.
    # Reading rule: a difference is named only if its interval excludes zero in the main fit, and it holds if it
    # excludes zero with the same sign in all five checks and with three and five knots.
    wd = pd.read_csv(RO / "within_person_age_v2_contrasts.csv", float_precision="round_trip")

    def WD(m, fit, f):
        return float(wd[(wd.metric == m) & (wd.fit == fit)][f].iloc[0])
    WFITS = ("main", "1 era", "2 HCP-A only", "3 site", "4 noise", "5 scanner unchanged", "3 knots", "5 knots")
    claim("v2 contrasts cover NK and FA in SCR at b=1500, 8 fits each", set(wd.shell) == {1500}
          and set(wd.ROI) == {"SCR"} and len(wd) == 16 and set(wd.fit) == set(WFITS))
    dev = max(abs(WD(m, "main", f"rate{a}_pct") - WS(m, float(a))) for m in ("NK", "FA") for a in (45, 60, 75))
    claim("v2 main fit gives v1's spline rates at 45, 60 and 75", dev < 1e-9, f"max difference {dev:.1e}")
    claim("three knots at 40, 61, and 84 years, five at 38, 50, 61, 73, and 87 (SI Table S6)",
          set(wd[wd.fit == "3 knots"].knots) == {"40.0000 61.0000 84.0000"}
          and set(wd[wd.fit == "5 knots"].knots) == {"38.0000 50.0000 61.0000 73.0000 87.0000"})
    v2src = (BASE / "within_person_age_v2.py").read_text(encoding="utf-8")
    claim("200,000 normal draws for the simultaneous intervals (Methods)",
          re.search(r"^NDRAW = 200_000\b", v2src, re.M) is not None)
    num("NK faster at 60 than at 45 (points per year)", -WD("NK", "main", "d60_45_pct"), "0.130", 3)
    num("NK faster at 75 than at 60 (points per year)", -WD("NK", "main", "d75_60_pct"), "0.129", 3)
    num("NK 60 minus 45, simultaneous interval low end of the speed-up", -WD("NK", "main", "d60_45_hi_pct"), "0.107", 3)
    num("NK 60 minus 45, simultaneous interval high end of the speed-up", -WD("NK", "main", "d60_45_lo_pct"), "0.152", 3)
    num("NK 75 minus 60, simultaneous interval low end of the speed-up", -WD("NK", "main", "d75_60_hi_pct"), "0.103", 3)
    num("NK 75 minus 60, simultaneous interval high end of the speed-up", -WD("NK", "main", "d75_60_lo_pct"), "0.154", 3)
    claim("NK's three differences exclude zero, below it, in every check and knot count (Results, Discussion)",
          all(WD("NK", f, f"{d}_hi_pct") < 0 for f in WFITS for d in ("d60_45", "d75_60", "d75_45")))
    num("NK spline against a straight line on the HCP-Aging visits alone, p", WD("NK", "2 HCP-A only", "p_nonlin"),
        "0.29", 2)
    pval("FA spline against a straight line, p", WS("FA", 45.0, "p_nonlin"), "6.4e-10")
    num("FA spline against a straight line on the HCP-Aging visits alone, p", WD("FA", "2 HCP-A only", "p_nonlin"), "0.27")
    claim("FA's rate at 75 does not differ clearly from its rate at 45", WD("FA", "main", "d75_45_lo_pct") < 0 < WD("FA", "main", "d75_45_hi_pct"))
    num("FA speed-up per decade on the HCP-Aging visits alone", -WC("FA", "2 HCP-A only", "age_term_pct"), "0.029", 3)
    claim("FA slower at 60 than at 45 and faster at 75 than at 60 in the main fit (simultaneous intervals)",
          WD("FA", "main", "d60_45_lo_pct") > 0 and WD("FA", "main", "d75_60_hi_pct") < 0)
    claim("FA's adjusted p values are not at the simulation bound",
          not wd[(wd.metric == "FA") & (wd.fit == "main")][["d60_45_p_adj_bound", "d75_60_p_adj_bound"]].any(axis=None))
    num("FA 60 minus 45, adjusted p", WD("FA", "main", "d60_45_p_adj"), "0.023", 3)
    num("FA 75 minus 60, adjusted p", WD("FA", "main", "d75_60_p_adj"), "0.0021", 4)
    claim("FA's two differences span zero on the HCP-Aging visits alone (Results, Discussion)",
          all(WD("FA", "2 HCP-A only", f"{d}_lo_pct") < 0 < WD("FA", "2 HCP-A only", f"{d}_hi_pct")
              for d in ("d60_45", "d75_60")))
    claim("FA's two differences hold in every other check and knot count",
          all(WD("FA", f, "d60_45_lo_pct") > 0 and WD("FA", f, "d75_60_hi_pct") < 0 for f in WFITS
              if f != "2 HCP-A only"))
    # PLAN_within_person_fig_v2 (paper repo, ce9cc192), job 2280 on ws: Figure 8 draws model B, the straight-line age
    # term, with banded segments. The Results and Discussion quote model B's rates at 45, 60 and 75 and its age term.
    for age, q in [(45.0, "0.115"), (60.0, "0.212"), (75.0, "0.309")]:
        num(f"NK SCR b1500 decline at {age:.0f}, straight-line model", -LR(1500, "SCR", "NK", "B", "rate_pct", age), q, 3)
    num("NK speed-up per decade of first-visit age", -WC("NK", "0 model B", "age_term_pct"), "0.064", 3)
    num("NK speed-up per decade, 95% interval low", -WC("NK", "0 model B", "age_hi_pct"), "0.057", 3)
    num("NK speed-up per decade, 95% interval high", -WC("NK", "0 model B", "age_lo_pct"), "0.072", 3)
    num("FA speed-up per decade of first-visit age", -WC("FA", "0 model B", "age_term_pct"), "0.029", 3)
    pval("FA age term, p", WC("FA", "0 model B", "age_p"), "1.1e-4")
    num("FA age term on the HCP-Aging visits alone, p", WC("FA", "2 HCP-A only", "age_p"), "0.067", 3)
    claim("FA age term interval spans zero on the HCP-Aging visits alone (Results, Discussion)",
          WC("FA", "2 HCP-A only", "age_lo_pct") < 0 < WC("FA", "2 HCP-A only", "age_hi_pct"))
    gap = max(abs(WC(m, "0 model B", "age_p") / LR(1500, "SCR", m, "B", "p_interaction", 45.0) - 1) for m in ("NK", "FA"))
    claim("the age term's p is the stored interaction p of model B (NK, FA)", gap < 1e-9, f"max relative {gap:.1e}")
    dev_b = max(abs(WC(m, "0 model B", f"rate{a}_pct") - LR(1500, "SCR", m, "B", "rate_pct", float(a)))
                for m in ("NK", "FA") for a in (45, 60, 75))
    claim("job 2253's model B rates equal the stored rates at 45, 60 and 75", dev_b < 1e-9, f"max {dev_b:.1e}")
    # Abstract and Conclusion (Scott 2026-12-15 "The within-person results should be mentioned in the abstract and
    # conclusion."). The tensor-adjusted decline is the claim on model T above.
    claim("abstract and Conclusion: 850 participants, median follow-up 5.5 years",
          int(c0.n_participants) == 850 and f"{c0.median_followup_y:.1f}" == "5.5")
    num("Conclusion NK SCR b1500 within-person decline", -LR(1500, "SCR", "NK", "A", "rate_pct"), "0.21", 2)
    bc = max(abs(LR(sh, r, m, "B", "rate_pct", a) - LR(sh, r, m, "C", "rate_pct", a))
             for sh in (1500, 3000) for r in ("SCR", "CR_all") for m in ("NK", "NK1", "NK2") for a in (45.0, 60.0, 75.0))
    claim("participants' own slopes give NK rates within 0.004 points per year of the model's", bc < 0.004, f"max {bc:.4f}")
    num("NK SCR b1500 decline with the tensor", -LR(1500, "SCR", "NK", "T", "rate_pct"), "0.090", 3)
    num("NK SCR b1500 decline with the tensor, low", -LR(1500, "SCR", "NK", "T", "ci_hi_pct"), "0.082", 3)
    num("NK SCR b1500 decline with the tensor, high", -LR(1500, "SCR", "NK", "T", "ci_lo_pct"), "0.098", 3)
    num("NK CR b1500 decline with the tensor", -LR(1500, "CR_all", "NK", "T", "rate_pct"), "0.080", 3)
    claim("with the tensor, NK keeps a decline with its interval below zero in SCR and CR at both shells (Discussion)",
          all(LR(sh, r, "NK", "T", "ci_hi_pct") < 0 for sh in (1500, 3000) for r in ("SCR", "CR_all")))
    num("FA SCR b1500 ratio", LR(1500, "SCR", "FA", "A", "ratio"), "1.40")
    num("MD SCR b1500 ratio", LR(1500, "SCR", "MD", "A", "ratio"), "1.19")
    claim("FA and MD also faster within individuals in SCR b1500 (ratio intervals above 1)",
          LR(1500, "SCR", "FA", "A", "ratio_lo") > 1 and LR(1500, "SCR", "MD", "A", "ratio_lo") > 1)
    claim("the NK ratio is not clearly larger (its interval overlaps those of FA and MD)",
          LR(1500, "SCR", "NK", "A", "ratio_lo") < min(LR(1500, "SCR", m, "A", "ratio_hi") for m in ("FA", "MD")))
    num("protocol step of NK in SCR (%)", LK("SCR", "NK", "1 era", "step_pct"), "+0.07", 2, sign=True)
    num("protocol step of NK in SCR, p", LK("SCR", "NK", "1 era", "p_step"), "0.39")
    num("NK SCR decline on the HCP-Aging visits alone", -LK("SCR", "NK", "2 HCP-A only", "rate_pct"), "0.251", 3)
    num("NK SCR rates equal across sites, p", LK("SCR", "NK", "3 site", "p_sites_equal"), "0.60")
    num("NK SCR decline with the noise power", -LK("SCR", "NK", "4 noise", "rate_pct"), "0.208", 3)
    num("NK SCR decline without scanner changes", -LK("SCR", "NK", "5 scanner unchanged", "rate_pct"), "0.215", 3)
    claim("without scanner changes 820 = 850 - 30", int(LK("SCR", "NK", "5 scanner unchanged", "n_participants")) == 820)
    held = lk[(lk.shell == 1500) & (lk.ROI == "SCR") & (lk.metric == "NK") & (lk.check != "4 noise drift")]
    claim("NK SCR decline holds in every check (every interval below zero)", len(held) == 8 and bool((held.ci_hi_pct < 0).all()))
    at = la[(la.shell == 1500) & (la.ROI == "SCR")].set_index("metric")
    num("returners vs others, NK at the first visit, p", at.loc["NK", "p_level"], "0.96")
    num("returners vs others, FA (SD)", at.loc["FA", "level_diff_sd"], "+0.16", 2, sign=True)
    num("returners vs others, MD (SD)", at.loc["MD", "level_diff_sd"], "-0.16", 2, sign=True)
    claim("returners differ in FA and MD (p < 0.05)", at.loc["FA", "p_level"] < 0.05 and at.loc["MD", "p_level"] < 0.05)
    num("protocol step of R_aniso in CR (%)", LK("CR_all", "R_aniso", "1 era", "step_pct"), "-0.69")
    num("protocol step of H_SH in CR (%)", LK("CR_all", "H_SH", "1 era", "step_pct"), "-0.51")
    claim("R_aniso and H_SH rates differ between sites in CR (p < 0.05)",
          max(LK("CR_all", m, "3 site", "p_sites_equal") for m in ("R_aniso", "H_SH")) < 0.05)
    num("H_SH CR within-person rate", LR(1500, "CR_all", "H_SH", "A", "rate_pct"), "-0.001", 3, sign=True)
    num("H_SH CR within-person rate, p", LR(1500, "CR_all", "H_SH", "A", "p"), "0.94")
    num("H_SH CR within-person rate with the study term", LK("CR_all", "H_SH", "1 era", "rate_pct"), "+0.087", 3, sign=True)
    num("H_SH CR within-person rate with the study term, p", LK("CR_all", "H_SH", "1 era", "p"), "0.007", 3)
    num("H_SH CR within-person rate, HCP-Aging visits alone", LK("CR_all", "H_SH", "2 HCP-A only", "rate_pct"), "+0.128", 3, sign=True)
    pval("H_SH CR within-person rate, HCP-Aging visits alone, p", LK("CR_all", "H_SH", "2 HCP-A only", "p"), "3.0e-5")

    section("Covariate sensitivity (Methods)")
    d = (g.r - g.r_sexonly).abs().max()
    claim("sex-only vs full model |dr| <= 0.03, all cells both shells", round(d, 2) <= 0.03, f"max {d:.3f}")

    section("Registration reliability (Table 2, Methods, Results, Discussion)")
    table = {"CR_all": (6955, "0.91", "0.93", "0.92", "0.95"), "ACR": (2734, "0.92", "0.79", "0.78", "0.76"),
             "SCR": (2860, "0.89", "0.97", "0.96", "0.97"), "PCR": (1430, "0.77", "0.80", "0.79", "0.78"),
             "Genu": (1508, "0.91", "0.55", "0.55", "0.43"), "Body": (2597, "0.81", "0.43", "0.45", "0.53"),
             "Splenium": (2042, "0.65", "0.21", "0.13", "0.13")}
    for roi, (nv, *rs) in table.items():
        s = scr.loc[SCREEN_NAME.get(roi, roi)]
        claim(f"{roi} median nvox {nv}", abs(s.nvox_median - nv) <= 0.5, f"computed {s.nvox_median}")
        for col, q in zip(["FA", "R_aniso", "H_SH_bp", "gamma_inv"], rs):
            num(f"{roi} r_{col}", s[f"r_{col}"], q)
    extra = scr[~scr.core]
    claim("no additional tract passes the screen", not extra["pass"].any())
    num("best non-core FA", extra.r_FA.max(), "0.86")
    num("best non-core R_aniso", extra.r_R_aniso.max(), "0.81")
    inv = lambda rois: scr.loc[rois, [f"r_{c}" for c in INVARIANT]].to_numpy()
    num("CR_all and SCR invariants, min", inv(["CR_all", "SCR"]).min(), "0.92")
    num("CR_all and SCR invariants, max", inv(["CR_all", "SCR"]).max(), "0.97")
    num("ACR and PCR invariants, min", inv(["ACR", "PCR"]).min(), "0.76")
    num("ACR and PCR invariants, max", inv(["ACR", "PCR"]).max(), "0.80")
    num("callosal invariants, min", inv(["GCC", "BCC", "SCC"]).min(), "0.13")
    num("callosal invariants, max", inv(["GCC", "BCC", "SCC"]).max(), "0.55")
    num("splenium invariants, max", inv(["SCC"]).max(), "0.21")

    try:  # C4-PENDING
        section("Cohort, acquisition, and review-prompted checks (Methods, Results)")
        rv_cc = pd.read_csv(H / PS.name("v1_cohort_counts.csv")).set_index("item").value
        for item, q in [("release_participants", 1396), ("with_diffusion", 1379), ("analyzed", 1370), ("study_HCA", 1178),
                        ("study_AABC", 192), ("site_WashU", 424), ("site_UMinn", 327), ("site_UCLA", 321), ("site_MGH", 298),
                        ("shortened", 16), ("shortened_46dirs", 11), ("shortened_min_dirs", 46), ("shortened_max_dirs", 85)]:
            claim(f"{item} = {q}", int(rv_cc[item]) == q, f"computed {int(rv_cc[item])}")
        rv_rc = pd.read_csv(H / PS.name("v1_review_checks.csv"))
        report("standard direction sets: max departure (%), one decimal", f"{100 * rv_rc.aniso_dirs_standard_max.max():.1f}", "2.5")
        num("SH order-6 condition number, standard max", rv_rc.cond_sh6_standard_max.max(), "1.44")
        num("SH order-6 condition number, shortened max", rv_rc.cond_sh6_nonstandard_max.max(), "2.22")
        rv_c15 = rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI == "CR_all")].iloc[0]
        num("r(gamma, FA) across participants, CR b1500", rv_c15.r_gamma_inv_FA, "-0.04")
        num("r(gamma, MD) across participants, CR b1500", rv_c15.r_gamma_inv_MD, "-0.56")
        num("r(R_aniso, FA) across participants, CR b1500", rv_c15.r_R_aniso_FA, "0.41")
        num("r(R_aniso, MD) across participants, CR b1500", rv_c15.r_R_aniso_MD, "0.38")
        num("conditioned gamma with noise power covariate, CR b1500", rv_c15.rT_gamma_noisecov, "-0.18")
        num("  ... min over CR/SCR/PCR and shells", rv_rc.rT_gamma_noisecov.min(), "-0.27")
        num("  ... max over CR/SCR/PCR and shells", rv_rc.rT_gamma_noisecov.max(), "-0.15")
        rv_pri = max(abs(rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI.isin(["CR_all", "SCR"]))][f"r_{c}_all"] -
                      rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI.isin(["CR_all", "SCR"]))][f"r_{c}_standard"]).max()
                  for c in ("gamma_inv", "R_aniso", "H_SH_bp"))
        rv_cond = (rv_rc.rT_gamma_all - rv_rc.rT_gamma_standard).abs().max()
        claim("shortened scans: primary tests and conditioned gamma in CR change by <= 0.006",
              round(max(rv_pri, rv_cond), 3) <= 0.006, f"max {max(rv_pri, rv_cond):.4f}")
        claim("shortened scans: every age correlation changes by <= 0.03", round(rv_rc.max_dr_grid_standard.iloc[0], 2) <= 0.03,
              f"max {rv_rc.max_dr_grid_standard.iloc[0]:.4f}")
        # the study of the first visit (HCP-Aging or AABC), PLAN_study_check_v1, analysis/study_check_v1.py
        st = pd.read_csv(BASE / "reference_outputs" / "study_check_v1.csv")
        st_p = st[st.version == "paper"]
        st_gap = max(abs(x.r - (G if x.kind == "primary" else C)(1500, x.ROI, x.col)[["r", "r_cond"][x.kind == "tensor"]])
                     for x in st_p.assign(col=st_p.metric.map({"R_aniso": "R_aniso", "H_SH": "H_SH_bp", "NK": "gamma_inv"})).itertuples())
        claim("study check: starts from the paper's six values", len(st_p) == 6 and st_gap <= 1e-9, f"largest gap {st_gap:.1e}")
        claim("study check: 1,178 HCP-Aging first visits", set(st[st.version == "hcpa"].n) == {1178})
        num("study check: largest change in r", st.dr.abs().max(), "0.013", 3)
        st_new = st[st.version != "paper"].merge(st_p[["kind", "metric", "ROI", "r"]], on=["kind", "metric", "ROI"], suffixes=("", "_paper"))
        claim("study check: all six stay significant with the same sign in both versions",
              len(st_new) == 12 and bool(((st_new.p < st_new.p_limit) & (np.sign(st_new.r) == np.sign(st_new.r_paper))).all()),
              f"largest p {st_new.p.max():.1e}")

    except FileNotFoundError as e:  # C4-PENDING
        print(f"\n(SKIPPED, input missing: {Path(e.filename).name})")
        FAILS.append('skipped block')
    section("Noise power as a covariate (Results sensitivity analyses, Limitations)")
    for roi, col, q0, q1 in [("CR_all", "gamma_inv", "-0.45", "-0.29"), ("SCR", "gamma_inv", "-0.49", "-0.37"),
                             ("CR_all", "R_aniso", "+0.24", "+0.06"), ("CR_all", "H_SH_bp", "+0.18", "+0.02"),
                             ("CR_all", "FA", "-0.47", "-0.34")]:
        x = G(1500, roi, col)
        num(f"{col} {roi} r", x.r, q0, sign=q0.startswith("+"))
        num(f"{col} {roi} r with noise power covariate", x.r_noise, q1, sign=q1.startswith("+"))
    claim("gamma in CR and SCR stays at p < 1e-25 with the SNR covariate",
          max(G(1500, roi, "gamma_inv").p_noise for roi in ("CR_all", "SCR")) < 1e-25)
    report("R_aniso CR p with SNR covariate", f"{G(1500, 'CR_all', 'R_aniso').p_noise:.2f}", "0.02")
    report("H_SH CR p with SNR covariate", f"{G(1500, 'CR_all', 'H_SH_bp').p_noise:.2f}", "0.38")
    claim("R_aniso and H_SH in CR fail Bonferroni (0.0125) with the SNR covariate",
          min(G(1500, "CR_all", c).p_noise for c in ("R_aniso", "H_SH_bp")) > 0.0125)
    for col, rq, pq in [("R_aniso", "+0.11", "3.5e-5"), ("H_SH_bp", "+0.09", "1.0e-3")]:
        num(f"{col} SCR r with SNR covariate", G(1500, "SCR", col).r_noise, rq, sign=True)
        pval(f"{col} SCR p with SNR covariate (two figures)", G(1500, "SCR", col).p_noise, pq)
    shrink = [1 - G(1500, roi, "gamma_inv").r_noise / G(1500, roi, "gamma_inv").r for roi in ("CR_all", "SCR")]
    claim("gamma in CR and SCR weakens by a quarter to a third with the SNR covariate",
          all(0.22 <= s <= 0.40 for s in shrink), f"{shrink[0]:.2f}, {shrink[1]:.2f}")

    section("H_SH is mostly the binary entropy of R_aniso (Results, Abstract, Discussion)")
    es = pd.read_csv(H / PS.name("v1_entropy_share.csv"))
    E15, E30 = es[es.shell == 1500], es[es.shell == 3000]
    pct("share of H_SH that is h(R_aniso), CR_all b1500", E15.set_index("ROI").share_h["CR_all"], "92")
    pct("share h(R_aniso), b1500 min over regions", E15.share_h.min(), "88")
    pct("share h(R_aniso), b1500 max over regions", E15.share_h.max(), "92")
    pct("share h(R_aniso), b3000 min over regions", E30.share_h.min(), "79")
    pct("share h(R_aniso), b3000 max over regions", E30.share_h.max(), "86")
    num("r(H_SH, R_aniso) CR_all b1500", E15.set_index("ROI").r_HSH_Raniso["CR_all"], "0.99")
    num("r(H_SH, R_aniso) min over regions and shells", es.r_HSH_Raniso.min(), "0.97")
    num("r(H_SH, R_aniso) max over regions and shells", es.r_HSH_Raniso.max(), "0.996", 3)
    num("max |r(R_aniso, H_aniso)| in CR and SCR, both shells",
        es[es.ROI.isin(["CR_all", "SCR"])].r_Raniso_Haniso.abs().max(), "0.36")
    num("max |r(R_aniso, H_aniso)| over every region and shell", es.r_Raniso_Haniso.abs().max(), "0.60")

    section("After adjusting for the tensor and the band-power summaries (Table 3, Results, Methods)")
    # r_BP and the cross-validated interval come from review_checks_v1.py (PLAN_review_checks_v1, 2026-11-28)
    bp = pd.read_csv(BASE / "reference_outputs" / PS.name("review_spectral_baseline_v1.csv"))
    cvg = pd.read_csv(BASE / "reference_outputs" / PS.name("review_cv_gain_v1.csv"))

    def BP(shell, roi, desc="gamma_inv"):
        return _first(bp[(bp.shell == shell) & (bp.ROI == roi) & (bp.desc == desc)])

    def CVG(shell, roi):
        return _first(cvg[(cvg.shell == shell) & (cvg.ROI == roi)])

    t3 = {1500: {"CR_all": ("-0.45", "-0.17", "-0.26", "0.019"), "ACR": ("+0.07", "-0.11", "+0.03", "0.009"),
                 "SCR": ("-0.49", "-0.15", "-0.31", "0.007"), "PCR": ("-0.54", "-0.14", "-0.28", "0.007"),
                 "Genu": ("+0.09", "-0.03", "-0.10", "0.003"), "Body": ("+0.09", "-0.05", "+0.11", "0.007"),
                 "Splenium": ("-0.40", "-0.28", "-0.51", "0.047")},
          3000: {"CR_all": ("-0.47", "-0.22", "-0.40", "0.028"), "ACR": ("+0.06", "-0.16", "-0.07", "0.012"),
                 "SCR": ("-0.51", "-0.26", "-0.42", "0.029"), "PCR": ("-0.55", "-0.19", "-0.31", "0.039"),
                 "Genu": ("-0.02", "-0.09", "-0.18", "0.001"), "Body": ("+0.13", "-0.08", "+0.05", "0.030"),
                 "Splenium": ("-0.47", "-0.32", "-0.50", "0.058")}}
    for shell, rows in t3.items():
        for roi, (r_q, rc_q, rr_q, d_q) in rows.items():
            sg = lambda q: q.startswith("+")
            num(f"b{shell} {roi} r", G(shell, roi, "gamma_inv").r, r_q, sign=sg(r_q))
            num(f"b{shell} {roi} r_T (second-order tensor)", C(shell, roi).r_cond, rc_q, sign=sg(rc_q))
            num(f"b{shell} {roi} r_BP (three band-power summaries, second order)", BP(shell, roi).r_S3, rr_q, sign=sg(rr_q))
            num(f"b{shell} {roi} dR2_cv", I(shell, roi).d, d_q, 3)
    po = inc.p_tensor_order2.max()
    claim("second-order tensor terms improve age prediction, every region and shell (p < 1e-6)", po < 1e-6, f"max p {po:.1e}")
    for roi, rq, pq in [("CR_all", "-0.26", "7.2e-22"), ("SCR", "-0.31", "3.1e-31"), ("PCR", "-0.28", "1.6e-25")]:
        num(f"band powers {roi} r", BP(1500, roi).r_S3, rq); pval(f"band powers {roi} p", BP(1500, roi).p_S3, pq)
    for roi, rq in [("CR_all", "-0.40"), ("SCR", "-0.42"), ("PCR", "-0.31")]:
        num(f"band powers {roi} r, b3000", BP(3000, roi).r_S3, rq)
    num("all six band-power summaries, CR_all r", BP(1500, "CR_all").r_S6, "+0.03", sign=True)
    num("all six band-power summaries, CR_all p", BP(1500, "CR_all").p_S6, "0.20")
    num("all six band-power summaries, CR_all r, b3000", BP(3000, "CR_all").r_S6, "-0.024", 3)
    num("all six band-power summaries, SCR r", BP(1500, "SCR").r_S6, "-0.12"); pval("all six, SCR p", BP(1500, "SCR").p_S6, "2.0e-5")
    num("all six band-power summaries, gamma_2 CR_all r", BP(1500, "CR_all", "gamma_inv_scale2").r_S6, "-0.03")
    num("all six, gamma_2 CR_all p", BP(1500, "CR_all", "gamma_inv_scale2").p_S6, "0.22")
    num("all six, gamma_2 CR_all r, b3000", BP(3000, "CR_all", "gamma_inv_scale2").r_S6, "-0.11")
    for (sh, roi), (lo_q, hi_q) in {(1500, "CR_all"): ("0.007", "0.030"), (1500, "SCR"): ("-0.002", "0.016")}.items():
        num(f"cv gain {roi} b{sh}, interval low", CVG(sh, roi).d_r2_lo, lo_q, 3)
        num(f"cv gain {roi} b{sh}, interval high", CVG(sh, roi).d_r2_hi, hi_q, 3)
    claim("cv gain intervals exclude zero at b3000 (CR_all, SCR)", all(CVG(3000, r).d_r2_lo > 0 for r in ("CR_all", "SCR")))
    num("MAE base, CR_all b1500 (years)", CVG(1500, "CR_all").mae_base_years, "8.88")
    num("MAE with gamma_1, gamma_2, CR_all b1500 (years)", CVG(1500, "CR_all").mae_aug_years, "8.74")
    num("MAE fall, CR_all b1500 (years)", -CVG(1500, "CR_all").d_mae_years, "0.15")
    num("MAE fall interval low", -CVG(1500, "CR_all").d_mae_hi, "0.01")
    num("MAE fall interval high", -CVG(1500, "CR_all").d_mae_lo, "0.28")
    claim("cv gains here equal v1_incremental.csv (same folds)", all(abs(CVG(s, r).d_r2 - I(s, r).d) < 1e-9
                                                                   for s in (1500, 3000) for r in ("CR_all", "SCR")))
    rng = np.random.default_rng(0); u = rng.normal(size=(400000, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    g215 = []
    for _ in range(5):
        A_ = rng.normal(size=(3, 3)); A_ = A_ + A_.T; A_ -= np.trace(A_) / 3 * np.eye(3)
        beta = np.einsum("ni,ij,nj->n", u, A_, u)
        g215.append(1 - (beta ** 2).mean() ** 2 / (beta ** 4).mean())
    if PS.MEASURE == "K":                           # NK = 1/(1 - gamma); 0.005 in gamma is about 0.023 in NK at 15/7
        k215 = [1 / (1 - g) for g in g215]
        claim("a pure l=2 field has NK = 15/7 (Monte Carlo, 5 random fields, within 0.025)",
              max(abs(k - 15 / 7) for k in k215) < 0.025, ", ".join(f"{k:.4f}" for k in k215))
    else:
        claim("a pure l=2 field has gamma = 8/15 (Monte Carlo, 5 random fields, within 0.005)",
              max(abs(g - 8 / 15) for g in g215) < 0.005, ", ".join(f"{g:.4f}" for g in g215))
    for roi, rq, pq in [("CR_all", "-0.17", "3.3e-10"), ("SCR", "-0.15", "3.5e-8"), ("PCR", "-0.14", "1.0e-7")]:
        num(f"conditioned {roi} r", C(1500, roi).r_cond, rq); pval(f"conditioned {roi} p", C(1500, roi).p_cond, pq)
    for roi, rq in [("CR_all", "-0.22"), ("SCR", "-0.26"), ("PCR", "-0.19")]:
        num(f"conditioned {roi} r, b3000", C(3000, roi).r_cond, rq)
    cub = max(abs(C(s, r).r_cond_cubic - C(s, r).r_cond) for s in (1500, 3000) for r in ("CR_all", "SCR", "PCR"))
    claim("adding cubic tensor terms changes gamma_avg in CR_all/SCR/PCR by at most 0.03", round(cub, 2) <= 0.03, f"max {cub:.3f}")
    bp = [C(s, r, c) for s in (1500, 3000) for r in ("CR_all", "SCR") for c in ("R_aniso", "H_SH_bp")]
    num("band-power residual after the tensor in CR/SCR, weakest", max(b.r_cond for b in bp), "-0.19")
    num("band-power residual after the tensor in CR/SCR, strongest", min(b.r_cond for b in bp), "-0.29")
    bcub = max(abs(b.r_cond_cubic - b.r_cond) for b in bp)
    claim("adding cubic tensor terms changes the band-power residual in CR/SCR by less than 0.02", bcub < 0.02, f"max {bcub:.3f}")
    num("abstract: conditioned NK across CR regions at b1500, weakest", max(C(1500, r).r_cond for r in ("CR_all", "SCR", "PCR")), "-0.14")
    num("abstract: conditioned NK across CR regions at b1500, strongest", min(C(1500, r).r_cond for r in ("CR_all", "SCR", "PCR")), "-0.17")
    g1 = [C(1500, roi, "gamma_inv_scale1").r_cond for roi in ["CR_all", "SCR", "PCR", "Splenium"]]
    num("gamma_1 conditioned, weakest of CR_all/SCR/PCR/splenium", max(g1), "-0.14")
    num("gamma_1 conditioned, strongest", min(g1), "-0.27")
    g2 = {roi: C(1500, roi, "gamma_inv_scale2") for roi in ["CR_all", "SCR", "PCR", "Splenium"]}
    claim("fine scale adds outside SCR (SCR n.s., the others negative and significant)",
          g2["SCR"].p_cond > 0.05 and all(g2[r].r_cond < 0 and g2[r].p_cond < 0.05 for r in ("CR_all", "PCR", "Splenium")))
    g2o = [g2[r].r_cond for r in ("CR_all", "PCR", "Splenium")]
    num("gamma_2 conditioned outside SCR, weakest", max(g2o), "-0.18")
    num("gamma_2 conditioned outside SCR, strongest", min(g2o), "-0.26")
    num("gamma_2 conditioned SCR r", g2["SCR"].r_cond, "-0.01")
    num("gamma_2 conditioned SCR p", g2["SCR"].p_cond, "0.59")
    ra, hsh = C(1500, "CR_all", "R_aniso"), C(1500, "CR_all", "H_SH_bp")
    num("R_aniso CR_all raw r", G(1500, "CR_all", "R_aniso").r, "+0.24", sign=True)
    num("R_aniso CR_all tensor-adjusted", ra.r_cond, "-0.19")
    num("H_SH CR_all raw r", G(1500, "CR_all", "H_SH_bp").r, "+0.18", sign=True)
    pct("tensor explains R_aniso variance (%)", ra.r2_tensor, "98")
    pct("tensor explains H_SH variance (%)", hsh.r2_tensor, "96")
    pct("tensor explains NK variance, CR (%)", C(1500, "CR_all", "gamma_inv").r2_tensor, "84")
    pct("tensor explains NK variance, SCR (%)", C(1500, "SCR", "gamma_inv").r2_tensor, "93")
    claim("R_aniso and H_SH keep larger residual associations than NK at b1500 in CR and SCR",
          all(abs(C(1500, r, c).r_cond) > abs(C(1500, r, "gamma_inv").r_cond) for r in ("CR_all", "SCR") for c in ("R_aniso", "H_SH_bp")))
    num("R_aniso vs MD at fixed FA (partial r)", ra.r_vs_MD_given_FA, "0.98")
    num("R_aniso age r after MD and MD^2 only", ra.r_cond_md_only, "-0.02")
    num("R_aniso age r after the linear tensor", ra.r_cond_linear, "-0.07")
    for shell, q in ((1500, "-0.26"), (3000, "-0.27")):
        num(f"H_SH conditioned CR_all, b{shell}", C(shell, "CR_all", "H_SH_bp").r_cond, q)
        num(f"l>=4 share conditioned CR_all, b{shell}", C(shell, "CR_all", "Ege4_frac").r_cond, "-0.01")
    sub = cond[cond.ROI.isin(["ACR", "SCR", "PCR"]) & (cond.col == "Ege4_frac")]
    num("l>=4 share conditioned, CR subdivisions max |r|", sub.r_cond.abs().max(), "0.12")
    for shell, m_q, s_q in [(1500, "0.90", "0.01"), (3000, "0.80", "0.02")]:
        b = bands[(bands.shell == shell) & (bands.ROI == "CR_all")].iloc[0]
        num(f"E2 share CR_all mean, b{shell}", b.E2_frac_mean, m_q); num(f"E2 share CR_all SD, b{shell}", b.E2_frac_sd, s_q)
    pval("nested F CR_all, b1500", I(1500, "CR_all").p, "3.6e-14")
    pval("nested F SCR, b1500", I(1500, "SCR").p, "1.4e-6")
    num("dR2_cv CR_all, b3000", I(3000, "CR_all").d, "0.028", 3)
    num("dR2_cv SCR, b3000", I(3000, "SCR").d, "0.029", 3)
    gains = [I(b_, r_).d for b_ in (1500, 3000) for r_ in ("CR_all", "SCR")]
    num("Discussion, Conclusion: dR2_cv in CR and SCR, lowest", min(gains), "0.007", 3)
    num("Discussion, Conclusion: dR2_cv in CR and SCR, highest", max(gains), "0.029", 3)

    try:  # C4-PENDING
        section("Noise bias, averaged-Rician injection avg5 (Results, abstract, conclusion, Limitations, SI S2)")
        # the processed data are averaged Rician magnitudes, so the primary injection is avg5 (mean of five Rician images),
        # with the single-Rician and 4-channel noncentral chi runs as bounds (noise_injection_summary_v2/_v3)
        ninj = (pd.read_csv(H / PS.name("noise_injection_summary.csv")) if PS.TAG == "v2" else
                pd.concat([pd.read_csv(H / "noise_injection_summary_v2.csv"), pd.read_csv(H / "noise_injection_summary_v3.csv")]))

        def NS(shell, roi, col, model="avg5"):
            return _first(ninj[(ninj.model == model) & (ninj.shell == shell) & (ninj.region == roi) & (ninj.descriptor == col)])

        pct("gamma CR_all share, b1500 (%)", NS(1500, "CR_all", "gamma_inv").share, "14")
        pct("gamma CR_all share lower 95%", NS(1500, "CR_all", "gamma_inv").share_lo, "12")
        pct("gamma CR_all share upper 95%", NS(1500, "CR_all", "gamma_inv").share_hi, "16")
        pct("gamma SCR share, b1500", NS(1500, "SCR", "gamma_inv").share, "7")
        pct("gamma CR_all share, b3000", NS(3000, "CR_all", "gamma_inv").share, "21")
        pct("gamma SCR share, b3000", NS(3000, "SCR", "gamma_inv").share, "11")
        pct("R_aniso CR_all share, b1500 (abstract, Results)", NS(1500, "CR_all", "R_aniso").share, "41")
        pct("H_SH CR_all share, b1500 (abstract, Results)", NS(1500, "CR_all", "H_SH_bp").share, "31")
        pct("FA CR_all share, b1500", NS(1500, "CR_all", "FA").share, "-8")
        claim("gamma share at most 1/6.5 of the slope in CR_all at b1500 (point estimate)",
              NS(1500, "CR_all", "gamma_inv").share <= 1 / 6.5, f"{100 * NS(1500, 'CR_all', 'gamma_inv').share:.1f}%")
        for col, lo, hi in [("gamma_inv", "14", "14"), ("R_aniso", "-7", "57"), ("H_SH_bp", "-35", "53")]:
            pct(f"SI bound: {col} CR_all share b1500, single Rician", NS(1500, "CR_all", col, "rician").share, lo)
            pct(f"SI bound: {col} CR_all share b1500, noncentral chi", NS(1500, "CR_all", col, "chi4").share, hi)
        for col, q in (("gamma_inv", "14"), ("R_aniso", "29"), ("H_SH_bp", "14")):
            pct(f"SI: {col} CR_all share b1500, averages of four images", NS(1500, "CR_all", col, "avg4").share, q)
        for r_ in ("CR_all", "SCR"):
            pct(f"NK_2 share, {r_} b1500", NS(1500, r_, "gamma_inv_scale2").share, "38")
        claim("NK's CR share is 14% under all four noise models (abstract, Conclusion)",
              {f"{100 * NS(1500, 'CR_all', 'gamma_inv', m_).share:.0f}" for m_ in ("rician", "chi4", "avg4", "avg5")} == {"14"})
        # noise_model_check.py and noise_model_calibration.py write to reference_outputs/ in every mode
        nmc = pd.read_csv(BASE / "reference_outputs" / PS.name("noise_model_check.csv"))

        def NM(shell, roi, desc, c="r_nc"):
            return float(nmc[(nmc.model == "avg5") & (nmc.shell == shell) & (nmc.ROI == roi) & (nmc.desc == desc)][c].iloc[0])

        for shell, roi, desc, q in [(1500, "CR_all", "R_aniso", "+0.15"), (1500, "CR_all", "H_SH_bp", "+0.13"),
                                    (1500, "SCR", "R_aniso", "+0.21"), (1500, "SCR", "H_SH_bp", "+0.21"),
                                    (1500, "CR_all", "FA", "-0.49"), (1500, "SCR", "FA", "-0.30"),
                                    (3000, "CR_all", "FA", "-0.48"), (3000, "SCR", "FA", "-0.28"),
                                    (1500, "CR_all", "gamma_inv", "-0.41"), (3000, "CR_all", "gamma_inv", "-0.40"),
                                    (3000, "CR_all", "R_aniso", "-0.04"), (3000, "CR_all", "H_SH_bp", "-0.06"),
                                    (3000, "SCR", "R_aniso", "+0.11"), (3000, "SCR", "H_SH_bp", "+0.11"),
                                    (1500, "CR_all", "gamma_inv | tensor", "-0.18")]:
            num(f"bias-removed r, {desc} {roi} b{shell}", NM(shell, roi, desc), q, sign=q.startswith("+"))
        gT = nmc[(nmc.model == "avg5") & (nmc.desc == "gamma_inv | tensor")].r_nc
        num("bias-removed conditioned gamma, min over CR/SCR/PCR and shells", gT.min(), "-0.31")
        num("bias-removed conditioned gamma, max over CR/SCR/PCR and shells", gT.max(), "-0.15")
        shifts = {d: NM(3000, "CR_all", d) - NM(1500, "CR_all", d) for d in ("H_aniso_bp", "PR_aniso_bp", "CDCI_bp")}
        claim("shape descriptors: bias-removed shell shifts in CR shrink to about 0.1 (0.05 to 0.15 in size)",
              all(0.05 <= abs(v) <= 0.15 for v in shifts.values()), ", ".join(f"{k} {v:+.3f}" for k, v in shifts.items()))
        cal = pd.read_csv(BASE / "reference_outputs" / PS.name("noise_model_calibration.csv"))
        cal = cal[(cal.arch == "region") & (cal.model == "avg5")]
        tri = cal[cal.desc.isin(["FA", "R_aniso", "H_SH"])].ratio
        num("calibration: avg5 over true sensitivity, FA/R_aniso/H_SH, lowest", tri.min(), "0.75")
        num("calibration: avg5 over true sensitivity, FA/R_aniso/H_SH, highest", tri.max(), "1.18")
        gc = cal[cal.desc == "gamma_avg"].set_index(["b", "true_n"]).ratio
        num("calibration: gamma b1500, lowest", min(gc[(1500, 4)], gc[(1500, 5)]), "1.25")
        num("calibration: gamma b1500, highest", max(gc[(1500, 4)], gc[(1500, 5)]), "1.88")
        num("calibration: gamma b3000, lowest", min(gc[(3000, 4)], gc[(3000, 5)]), "0.83")
        num("calibration: gamma b3000, highest", max(gc[(3000, 4)], gc[(3000, 5)]), "0.95")

    except FileNotFoundError as e:  # C4-PENDING
        print(f"\n(SKIPPED, input missing: {Path(e.filename).name})")
        FAILS.append('skipped block')
    section("Exploratory grid (Results, Figure 7)")
    ncell = 7 * (7 + len(PS.SCALES))   # 7 regions x (7 descriptors incl. gamma_avg + one per gamma scale): 63 in v2, 70 in v1
    for shell, q in [(1500, 59), (3000, 60)]:
        k = int((g[g.shell == shell].q < 0.05).sum()); n = int((g.shell == shell).sum())
        claim(f"b{shell}: {q} of {ncell} cells BH-FDR significant", (k, n) == (q, ncell), f"computed {k} of {n}")
    g2 = g[(g.shell == 1500) & (g.col == "gamma_inv_scale2")]
    claim("gamma_2 falls with age in every region, b1500", bool((g2.r < 0).all()))
    x = G(1500, "PCR", "gamma_inv_scale2"); num("gamma_2 PCR r", x.r, "-0.540", 3); pval("gamma_2 PCR p", x.p, "3.5e-104")
    num("gamma_2 splenium r", G(1500, "Splenium", "gamma_inv_scale2").r, "-0.466", 3)
    num("gamma_2 genu r", G(1500, "Genu", "gamma_inv_scale2").r, "-0.412", 3)
    for roi, col, q in [("PCR", "R_aniso", "+0.408"), ("PCR", "H_SH_bp", "+0.366"), ("ACR", "R_aniso", "-0.156"),
                        ("ACR", "H_SH_bp", "-0.225"), ("ACR", "CDCI_bp", "-0.345")]:
        num(f"{col} {roi} r", G(1500, roi, col).r, q, 3, sign=q.startswith("+"))

    section("High-b replication (Results, Figure S3, Discussion)")
    for roi, col, q in [("CR_all", "gamma_inv", "-0.467"), ("CR_all", "R_aniso", "+0.232"), ("CR_all", "H_SH_bp", "+0.174"),
                        ("SCR", "gamma_inv", "-0.511"), ("PCR", "gamma_inv", "-0.551"), ("CR_all", "FA", "-0.382"),
                        ("SCR", "FA", "-0.160")]:
        num(f"b3000 {col} {roi} r", G(3000, roi, col).r, q, 3, sign=q.startswith("+"))
    num("b1500 gamma PCR r", G(1500, "PCR", "gamma_inv").r, "-0.539", 3)
    num("b1500 FA CR_all r", G(1500, "CR_all", "FA").r, "-0.466", 3)
    w = g.pivot_table(index=["ROI", "col"], columns="shell", values="r")
    flip = w[np.sign(w[1500]) != np.sign(w[3000])]
    claim("4 of 63 cells change sign between shells", len(flip) == 4, f"computed {len(flip)}")
    num("sign-changing cells, max |r|", flip.abs().to_numpy().max(), "0.17")
    wa = sum(c in WITHIN_ANISO for _, c in flip.index)
    claim("sign changes mostly within-anisotropy shape descriptors", wa > len(flip) / 2,
          f"{wa} of {len(flip)}: {[f'{c}/{r}' for r, c in flip.index]}")
    for roi in ("CR_all", "SCR"):
        for col in INVARIANT:
            claim(f"primary descriptor {col} {roi} keeps its sign", np.sign(w.loc[(roi, col), 1500]) == np.sign(w.loc[(roi, col), 3000]))
    dw = w[3000] - w[1500]
    prim = dw.loc[[(r, c) for r in ("CR_all", "SCR") for c in INVARIANT]].abs().max()
    claim("primary descriptors CR_all/SCR change by < 0.02 between shells", prim < 0.02, f"max {prim:.3f}")
    wa = dw[dw.index.get_level_values("col").isin(WITHIN_ANISO)]
    cr = wa[wa.index.get_level_values("ROI").isin(["CR_all", "ACR", "SCR", "PCR"])]
    claim("within-anisotropy descriptors more positive at b3000 in the corona radiata", bool((cr > 0).all()),
          f"min change {cr.min():.3f}")
    num("within-anisotropy descriptors, largest change", wa.max(), "0.23")
    claim("largest within-anisotropy change is H_aniso in CR_all", wa.idxmax() == ("CR_all", "H_aniso_bp"), str(wa.idxmax()))
    for shell, q in [(1500, "10"), (3000, "20")]:
        pct(f"l>=4 share of anisotropic power CR_all, b{shell} (%)",
            bands[(bands.shell == shell) & (bands.ROI == "CR_all")].Ege4_frac_mean.iloc[0], q)

    section("Sex differences (Results, Sex)")
    for shell, q in [(1500, 16), (3000, 12)]:
        k = int((sex[sex.shell == shell].q < 0.05).sum())
        claim(f"b{shell}: {q} of 63 cells dimorphic", k == q, f"computed {k}")
        d = sex[(sex.shell == shell) & (sex.q < 0.05)]
        o = d[np.sign(d.rM) != np.sign(d.rF)]
        weak = np.minimum(o.rM.abs(), o.rF.abs())
        claim(f"b{shell}: every opposite-sign dimorphic cell has |r| <= 0.06 in one sex",
              bool((weak.round(2) <= 0.06).all()), f"{len(o)} cells, weaker |r| {weak.round(3).tolist()}")

    section("Benjamini-Yekutieli sensitivity (SI S3, PLAN_by_sensitivity_v1)")
    by = pd.read_csv(BASE / "reference_outputs" / PS.name("by_sensitivity_v1.csv"))
    for fam, shell, nbh, nby in [("grid", 1500, 59, 56), ("grid", 3000, 60, 54), ("cond", 1500, 40, 38),
                                 ("cond", 3000, 47, 44), ("sex", 1500, 16, 12), ("sex", 3000, 12, 5)]:
        d = by[(by.family == fam) & (by.shell == shell)]
        k = (int(d.pass_bh.sum()), int(d.pass_by.sum()))
        claim(f"{fam} b{shell}: {nby} of {nbh} BH cells pass BY", k == (nbh, nby), f"computed {k[1]} of {k[0]}")
    claim("BY cells are a subset of BH cells", bool((~by.pass_by | by.pass_bh).all()))
    lost = by[by.pass_bh & ~by.pass_by & by.family.isin(["grid", "cond"])]
    num("age cells lost under BY, max |r|", lost.r.abs().max(), "0.072", 3)
    m_by = 7 * (7 + len(PS.SCALES))
    num(f"BY factor c({m_by})", float(np.sum(1.0 / np.arange(1, m_by + 1))), "4.73")

    if PS.MEASURE == "K":
        section("Choice of B (Methods, SI S2, Table S1)")
        # rows as c5-work/scripts/c5_bsweep_table.py formats them, each must appear verbatim in the SI source
        bs = pd.read_csv(BASE / "reference_outputs" / PS.name("bsweep_synthetic_v1.csv"))
        rr = bs[bs.quantity.isin(["rho", "rho_lo", "rho_hi"])].pivot_table(index="candidate", columns=["shell", "quantity"],
                                                                            values="value")
        si = Path(os.environ.get("MODELLIGHT_SI_TEX", BASE.parent.parent / "paper-diffusion-model-light" /
                                 "nmrbiomed_submission" / "supporting_information.tex"))
        si_txt = si.read_text(encoding="utf-8") if si.exists() else None
        if si_txt is None:
            print(f"  (SI source not found: {si})"); FAILS.append("SI source missing")
        else:
            for c in ["B2", "B2.25", "B2.5", "B2.75", "B3", "B3.5", "B4", "B4.5", "B5", "B6", "B8", "U"]:
                lab = "single window" if c == "U" else "$" + c[1:] + "$"
                cells = [f"{rr.loc[c, (sh, 'rho')]:.3f} ({rr.loc[c, (sh, 'rho_lo')]:.3f} to {rr.loc[c, (sh, 'rho_hi')]:.3f})"
                         for sh in (1500, 3000)]
                row = f"{lab} & " + " & ".join(cells) + r" \\"
                if c == "B2.5":
                    row = r"\textbf{" + lab + "} & " + " & ".join(r"\textbf{" + x + "}" for x in cells) + r" \\"
                claim(f"Table S1 row {c} in the SI", row in si_txt, row)
        r15 = rr.xs(1500, axis=1, level="shell")["rho"]
        best = r15.drop("D", errors="ignore")
        num("rho of B2.5 at b1500 (Methods)", best["B2.5"], "0.89")
        claim("B2.5 has the highest rho at b1500", best.idxmax() == "B2.5")
        tie = sorted(best[best >= best.max() - 0.01].index)
        claim("tie set within 0.01 is B2.25, B2.5, B6", tie == ["B2.25", "B2.5", "B6"], str(tie))
        sc = pd.read_csv(BASE / "reference_outputs" / PS.name("bsweep_screen_summary_v1.csv"))
        sc = sc[(sc.quantity == "r_lin_nonlin") & sc.candidate.isin(["B2.25", "B2.5", "B6"])]
        mean = sc.groupby(["shell", "candidate"]).value.mean()
        for sh, qs in ((1500, ("0.650", "0.633", "0.616")), (3000, ("0.677", "0.668", "0.642"))):
            for cand, q in zip(("B2.5", "B6", "B2.25"), qs):
                num(f"tie-break score {cand}, b{sh}", mean[(sh, cand)], q, 3)
        w15 = sc[sc.shell == 1500].pivot_table(index="region", columns="candidate", values="value")
        claim("B2.5 scores highest in six of the seven regions at b1500", int((w15.idxmax(axis=1) == "B2.5").sum()) == 6,
              f"{int((w15.idxmax(axis=1) == 'B2.5').sum())} of {len(w15)}")

    if PS.MEASURE == "K":
        section("NK and other rotation invariants (Results, SI Table S4)")
        # invariant_compare_v1.py (PLAN_invariant_compare_v1 89e6662a), always read from analysis/reference_outputs/
        ic = pd.read_csv(BASE / "reference_outputs" / "invariant_compare_v1.csv")

        def IC(roi, test, col="gain", shell=1500):
            return float(ic[(ic.shell == shell) & (ic.ROI == roi) & (ic.test == test)][col].iloc[0])
        num("invariants added to NK, CR", IC("CR_all", "Z | base+K"), "0.068", 3)
        num("invariants added to NK, SCR", IC("SCR", "Z | base+K"), "0.086", 3)
        num("NK added to the invariants, CR", IC("CR_all", "K | base+Z"), "0.007", 3)
        num("NK added to the invariants, SCR", IC("SCR", "K | base+Z"), "0.0006", 4)
        num("NK added to the invariants, SCR p", IC("SCR", "K | base+Z", "p"), "0.029", 3)
        claim("NK added to the invariants misses the pre-set 0.0125 in SCR", IC("SCR", "K | base+Z", "p") >= 0.0125)
        claim("NK added to the invariants passes in CR", IC("CR_all", "K | base+Z", "p") < 0.0125 and IC("CR_all", "K | base+Z") > 0)
        pval("NK added to the invariants, CR p (SI)", IC("CR_all", "K | base+Z", "p"), "1.0e-7")
        for t in ("Z | base+K", "K | base+S", "S | base+K"):
            claim(f"{t} adds in both primary cells (p < 0.0125, gain > 0)",
                  all(IC(r, t, "p") < 0.0125 and IC(r, t) > 0 for r in ("CR_all", "SCR")))
        import invariant_compare_table_v1 as ICT
        si4 = Path(os.environ.get("MODELLIGHT_SI_TEX", BASE.parent.parent / "paper-diffusion-model-light" /
                                  "nmrbiomed_submission" / "supporting_information.tex"))
        si4_txt = si4.read_text(encoding="utf-8") if si4.exists() else None
        if si4_txt is None:
            print(f"  (SI source not found: {si4})"); FAILS.append("SI source missing")
        else:
            for row in ICT.rows(ic):
                claim("Table S4 row in the SI", row in si4_txt, row)
        # invariant_split_v1.py (PLAN_invariant_split_v2 67817463, choice B), always read from analysis/reference_outputs/
        sp = pd.read_csv(BASE / "reference_outputs" / "invariant_split_v1.csv")

        def SP(roi, test, col="gain", shell=1500):
            return float(sp[(sp.shell == shell) & (sp.ROI == roi) & (sp.test == test)][col].iloc[0])

        def adds(roi, test):
            return SP(roi, test, "p") < 0.0125 and SP(roi, test) > 0
        num("NK added to the 21 arrangement invariants (H), CR", SP("CR_all", "K | base+H"), "0.014", 3)
        num("NK added to H, SCR", SP("SCR", "K | base+H"), "0.003", 3)
        num("H added to NK, CR", SP("CR_all", "H | base+K"), "0.064", 3)
        num("H added to NK, SCR", SP("SCR", "H | base+K"), "0.079", 3)
        num("NK added to the band powers (P), SCR", SP("SCR", "K | base+P"), "-0.001", 3)
        num("NK added to P, SCR p", SP("SCR", "K | base+P", "p"), "0.89", 2)
        for t in ("K | base+H", "H | base+K", "P | base+K"):
            claim(f"{t} adds in both primary cells (p < 0.0125, gain > 0)", all(adds(r, t) for r in ("CR_all", "SCR")))
        claim("K | base+P adds in CR but not in SCR", adds("CR_all", "K | base+P") and not adds("SCR", "K | base+P"))
        num("NK added to P, SCR b3000", SP("SCR", "K | base+P", shell=3000), "0.014", 3)
        claim("at b3000 NK adds at most 0.002 to either full set in CR and SCR",
              all(round(IC(r_, t_, shell=3000), 3) <= 0.002 for r_ in ("CR_all", "SCR") for t_ in ("K | base+Z", "K | base+S")))
        import invariant_split_table_v1 as IST
        if si4_txt is not None:
            for row in IST.rows(sp):
                claim("Table S4 split row in the SI", row in si4_txt, row)

    try:  # C4-PENDING
        simulations()
    except FileNotFoundError as e:  # C4-PENDING
        print(f"\n(SKIPPED, input missing: {Path(e.filename).name})")
        FAILS.append('skipped block')
    cohort_extras(H)

    try:  # C4-PENDING
        section("Spectrum-matched null, deep white matter (Supporting Information S3, Results)")
        # arrangement_null_v1.py (PLAN_arrangement_null_v1, job 798). keep_default_na: the part label "null" is not NaN.
        an = pd.read_csv(BASE / "reference_outputs" / (PS.name("arrangement_null_age.csv") if PS.MEASURE == "K" else
                         "arrangement_null_age_v2.csv" if PS.TAG == "v2" else "arrangement_null_age_v1.csv"), keep_default_na=False)
        asum = pd.read_csv(BASE / "reference_outputs" / (PS.name("arrangement_null_summary.csv") if PS.MEASURE == "K" else
                           "arrangement_null_summary_v2.csv" if PS.TAG == "v2" else "arrangement_null_summary_v1.csv"))

        def AN(shell, desc, part, adj, col="r"):
            return float(an[(an.shell == shell) & (an.desc == desc) & (an.part == part) & (an.adjust == adj)][col].iloc[0])

        # v2 text (C5, 8 Dec, after job 1832): scales 1 and 2 only, so "both scales"; the medium scale no longer
        # sits above its null at b3000 (v1 text), so that claim is gone and the b3000 tensor-adjusted split is checked.
        s15 = asum[(asum.shell == 1500) & (asum.desc == "gamma_inv")].iloc[0]
        num("median gamma_avg, deep WM b1500", s15.obs_med, "2.042", 3)
        num("median spectrum-matched null, deep WM b1500", s15.null_med, "2.227", 3)
        claim("delta < 0 in every participant, both scales and both shells", bool((asum.share_delta_pos == 0).all()))
        claim("below the null at both scales and both shells (medians)", bool((asum.obs_med < asum.null_med).all()))
        ratio = asum.sd_null_montecarlo / asum.sd_null_between
        claim("Monte Carlo error an eighth to a fifth of the between-participant spread",
              bool(ratio.min() >= 0.12 and ratio.max() <= 0.22), f"{ratio.min():.3f} to {ratio.max():.3f}")
        for part, adj, q in [("gamma", "covariates", "-0.51"), ("delta", "covariates", "-0.47"), ("delta", "noise", "-0.43"),
                             ("null", "covariates", "-0.30"), ("null", "noise", "-0.17"), ("gamma", "tensor2", "-0.09"),
                             ("delta", "tensor2", "-0.04")]:
            num(f"null analysis b1500 gamma_avg {part} | {adj}", AN(1500, "gamma_inv", part, adj), q)
        num("null analysis gamma_avg | tensor2 p", AN(1500, "gamma_inv", "gamma", "tensor2", "p"), "0.0014", 4)
        num("null analysis delta | tensor2 p", AN(1500, "gamma_inv", "delta", "tensor2", "p"), "0.17", 2)
        num("null analysis spectral part | tensor2, b1500", AN(1500, "gamma_inv", "null", "tensor2"), "-0.09")
        num("null analysis spectral part | tensor2 p", AN(1500, "gamma_inv", "null", "tensor2", "p"), "0.0012", 4)
        num("null analysis gamma_2 spectral part | tensor2, b1500", AN(1500, "gamma_inv_scale2", "null", "tensor2"), "-0.17")
        num("null analysis gamma_2 | tensor2, b1500", AN(1500, "gamma_inv_scale2", "gamma", "tensor2"), "-0.20")
        num("null analysis delta_2 | tensor2, b1500", AN(1500, "gamma_inv_scale2", "delta", "tensor2"), "-0.19")
        claim("fine scale keeps the larger residual at b1500",
              abs(AN(1500, "gamma_inv_scale2", "gamma", "tensor2")) > max(abs(AN(1500, d, "gamma", "tensor2"))
                                                                      for d in ("gamma_inv", "gamma_inv_scale1")))
        for part, q in [("gamma", "-0.13"), ("delta", "-0.06"), ("null", "-0.16")]:
            num(f"null analysis b3000 gamma_avg {part} | tensor2", AN(3000, "gamma_inv", part, "tensor2"), q)
        num("null analysis gamma_2 | tensor2, b3000", AN(3000, "gamma_inv_scale2", "gamma", "tensor2"), "-0.08")
        for sh in (1500, 3000):
            claim(f"age association mostly in the arrangement part before adjustment, b{sh}",
                  abs(AN(sh, "gamma_inv", "delta", "covariates")) > abs(AN(sh, "gamma_inv", "null", "covariates")))
            claim(f"tensor accounts for most of the arrangement's association, b{sh}",
                  abs(AN(sh, "gamma_inv", "delta", "tensor2")) < 0.5 * abs(AN(sh, "gamma_inv", "delta", "covariates")))

    except FileNotFoundError as e:  # C4-PENDING
        print(f"\n(SKIPPED, input missing: {Path(e.filename).name})")
        FAILS.append('skipped block')
    reg = H / PS.name("v1_regions_b1500.csv")
    if reg.exists():
        section("Cohort and participant-level numbers (Methods, Results, Discussion)")
        import robustness_motion_site as R
        D = pd.read_csv(reg)
        c = D[D.ROI == "CR_all"]
        claim("N = 1,370", len(c) == 1370, f"computed {len(c)}")
        claim("ages 36-90", (c.age.min(), c.age.max()) == (36, 90), f"computed {c.age.min()}-{c.age.max()}")
        num("mean age", c.age.mean(), "61.5", 1)
        pct("female (%)", (c.sexn == 0).mean(), "57")
        num("r(gamma, R_aniso) CR_all", np.corrcoef(c.gamma_inv, c.R_aniso)[0, 1], "-0.71")
        num("median b0 SNR CR_all", c.tsnr_b0.median(), "31", 0)
        num("noise power vs age CR_all", np.corrcoef(c.noisepow, c.age)[0, 1], "-0.47")
        mx = 0.0
        for shell in (1500, 3000):
            E = pd.read_csv(H / PS.name(f"v1_regions_b{shell}.csv")).rename(columns={"age": "Age"})
            for _, s in E.groupby("ROI"):
                for col in g.col.unique():
                    mx = max(mx, abs(np.corrcoef(s[col], s.Age)[0, 1] - R.partial_r(s, col, ["sexn"])[0]))
        claim("adjusting for sex changes every age r by < 0.03", mx < 0.03, f"max {mx:.3f}")
        E = pd.read_csv(reg)
        num("region-mean gamma across the cohort, min over 7 regions", E.gamma_inv.min(), "1.61")
        num("region-mean gamma across the cohort, max over 7 regions", E.gamma_inv.max(), "2.34")
        par, coh = H / "v2_followup_parity.csv", H / "v2_cohort.csv"
        if par.exists() and coh.exists():   # job 2088's rerun of five first visits, as v2_followup.parity_compare
            new, ref = pd.read_csv(par), pd.read_csv(coh)
            keys = ["Subject_ID", "reg", "shell", "label"]
            skip = {"Subject_ID", "visit", "age", "sexn", "reg", "reg_method", "shell", "label", "scan_sec"}
            ref = ref[ref.Subject_ID.astype(str).isin(set(new.Subject_ID.astype(str))) & (ref.reg == "nonlin")]
            m = ref.merge(new, on=keys, how="left", suffixes=("", "_new"), indicator=True)
            worst = 0.0
            for col in [c for c in ref.columns if c not in skip and c in new.columns]:
                x = pd.to_numeric(m[col + "_new"], errors="coerce").to_numpy(float)
                y = pd.to_numeric(m[col], errors="coerce").to_numpy(float)
                rel = np.where(np.isnan(x) & np.isnan(y), 0.0, np.abs(x - y) / np.maximum(np.abs(y), 1e-300))
                worst = max(worst, float(np.nan_to_num(rel, nan=np.inf).max()) if rel.size else 0.0)
            claim("rerun of five first visits reproduces every value (Methods)",
                  new.Subject_ID.nunique() == 5 and int((m._merge == "both").sum()) == len(ref) > 0 and worst <= 1e-10,
                  f"{len(ref)} rows, largest relative difference {worst:.1e}")
        else:
            print("  (parity files not present: five-scan rerun check skipped)")
    else:
        print(f"\n(participant-level tables not in {H}: cohort checks skipped)")

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else f'{len(FAILS)} CHECK(S) FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
