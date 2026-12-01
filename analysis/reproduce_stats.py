"""Self-test: every number the model-light manuscript quotes, checked against the script outputs.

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
FAILS = []
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
SCREEN_NAME = {"Genu": "GCC", "Body": "BCC", "Splenium": "SCC"}
INVARIANT = ["R_aniso", "H_SH_bp", "gamma_inv"]
WITHIN_ANISO = {"H_aniso_bp", "PR_aniso_bp", "CDCI_bp"}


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
    s = pd.read_csv(REF / "synthetic_needlet.csv").set_index(["b", "case"])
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
    num("lobe count, strong single fiber", S(1500, "single fiber, strong", "n_lobes_eff"), "1.8", 1)
    cross = [S(1500, c, "n_lobes_eff") for c in ("crossing 60 deg", "crossing 90 deg", "three-way crossing")]
    num("lobe count, crossings min", min(cross), "2.3", 1)
    num("lobe count, crossings max", max(cross), "2.4", 1)
    num("lobe count, planar", S(1500, "planar (oblate)", "n_lobes_eff"), "2.5", 1)
    an = s.loc[1500].dropna(subset=["n_lobes_eff"])
    claim("planar voxel has the highest lobe count", an.n_lobes_eff.idxmax() == "planar (oblate)")
    claim("strong single fiber has the lowest lobe count", an.n_lobes_eff.idxmin() == "single fiber, strong")
    dev = (s.gamma_inv - (1 - 1 / s.n_lobes_eff)).abs().max()
    claim("gamma = 1 - 1/N_lobes on every voxel", dev < 1e-6, f"max deviation {dev:.1e}")
    num("gamma, strong single fiber", S(1500, "single fiber, strong", "gamma_inv"), "0.45")
    num("gamma, planar", S(1500, "planar (oblate)", "gamma_inv"), "0.61")
    g = [S(1500, c, "gamma_inv") for c in ("crossing 60 deg", "crossing 90 deg", "three-way crossing")]
    num("gamma, crossings min", min(g), "0.56"); num("gamma, crossings max", max(g), "0.58")
    dfa, cfa = S(1500, "dispersed fiber", "FA"), S(1500, "crossing 90 deg", "FA")
    claim("dispersed fiber has the 90-degree crossing's FA", abs(dfa - cfa) < 0.005, f"{dfa:.3f} vs {cfa:.3f}")
    num("dispersed fiber CV_D", S(1500, "dispersed fiber", "CV_D"), "0.23")
    num("90-degree crossing CV_D", S(1500, "crossing 90 deg", "CV_D"), "0.25")
    num("dispersed fiber l>=4 share", S(1500, "dispersed fiber", "Ege4_frac"), "0.00")
    num("90-degree crossing l>=4 share", S(1500, "crossing 90 deg", "Ege4_frac"), "0.14")
    num("gamma, dispersed fiber", S(1500, "dispersed fiber", "gamma_inv"), "0.50")
    for b in (1500, 3000):
        st = S(b, "single fiber, strong", "Ege4_frac"); lt = S(b, "single fiber, strong", "n_lobes_eff")
        claim(f"b{b}: l>=4 share and lobe count exceed the strong single fiber's on the 90-degree and three-way crossings",
              all(S(b, c, "Ege4_frac") > st and S(b, c, "n_lobes_eff") > lt for c in ("crossing 90 deg", "three-way crossing")))
    rise = (s.loc[3000].Ege4_frac - s.loc[1500].Ege4_frac).dropna().drop("three-way crossing")   # saturated at 1
    claim("l>=4 share rises from b1500 to b3000 on every anisotropic voxel", bool((rise > 0).all()),
          f"min rise {rise.min():.3f}; three-way crossing is 1.00 at both shells")

    section("Dispersion sweep (Section 2.6 text)")
    sw = {k: pd.read_csv(REF / f"dispersion_sim_{k}.csv") for k in ("disp", "aniso", "cross")}
    for k, d in sw.items():
        claim(f"{k}: FA falls monotonically", bool((np.diff(d.FA) < 0).all()), f"{d.FA.iloc[0]:.2f} -> {d.FA.iloc[-1]:.2f}")
    claim("second fiber: l>=4 share rises monotonically", bool((np.diff(sw["cross"].Ege4_frac) > 0).all()))
    for k in ("disp", "aniso"):
        d = sw[k]
        claim(f"{k}: l>=4 share falls monotonically toward zero",
              bool((np.diff(d.Ege4_frac) < 0).all()) and d.Ege4_frac.iloc[-1] < 0.005, f"end {d.Ege4_frac.iloc[-1]:.3f}")
    for k, fa_end, g_end in (("disp", "0.14", "0.52"), ("aniso", "0.30", "0.51"), ("cross", "0.41", "0.58")):
        d = sw[k]
        num(f"{k}: FA at the start of the sweep", d.FA.iloc[0], "0.80")
        num(f"{k}: FA at the end of the sweep", d.FA.iloc[-1], fa_end)
        num(f"{k}: gamma at the start of the sweep", d.gamma_inv.iloc[0], "0.45")
        num(f"{k}: gamma at the end of the sweep", d.gamma_inv.iloc[-1], g_end)
        claim(f"{k}: gamma ends above its start (rises over the sweep)", d.gamma_inv.iloc[-1] > d.gamma_inv.iloc[0])

    section("Needlet windows (Section 2.4)")
    sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
    from sh_needlet_core import needlet_window_function as w
    W = {(j, l): w(l, j) for j in range(3) for l in (0, 2, 4, 6)}
    claim("windows: coarse l2=1, l4=0.3; medium l2=0.3, l4=1, l6=0.3; fine l4=0.3, l6=1; l0 excluded",
          [[W[j, l] for l in (0, 2, 4, 6)] for j in range(3)] == [[0, 1, .3, 0], [0, .3, 1, .3], [0, 0, .3, 1]])
    for l, q in ((2, "1.09"), (4, "1.18"), (6, "1.09")):
        num(f"sum of squared windows, l={l}", sum(W[j, l] ** 2 for j in range(3)), q)

    section("Fixed power spectrum (Section 2.6, Figure 3)")
    f = pd.read_csv(REF / "gamma_fixed_spectrum.csv")
    for c in ("R_aniso", "GFA", "Ege4_frac", "H_SH"):
        claim(f"{c} constant across the family", f[c].std() < 1e-9, f"sd {f[c].std():.1e}")
    claim("family of 4,000 non-negative profiles (none rejected)", len(f) == 4000, f"{len(f)} kept")
    num("gamma min across the family", f.gamma.min(), "0.46")
    num("gamma max across the family", f.gamma.max(), "0.65")

    section("Schwab et al. eigenvalue features at the fixed spectrum (Discussion)")
    e = pd.read_csv(REF / "schwab_eigen_fixed_spectrum.csv")
    rel = lambda c: np.ptp(e[c]) / abs(e[c].mean())
    claim("eigenvalue variance fixed by the band powers", rel("lam_var") < 1e-9, f"relative spread {rel('lam_var'):.1e}")
    claim("extreme eigenvalues and higher moments vary with the arrangement",
          min(rel(c) for c in ("lam_min", "lam_max", "lam_kurt")) > 1e-3,
          f"relative spreads {rel('lam_min'):.2f}, {rel('lam_max'):.2f}, {rel('lam_kurt'):.2f}")

    section("Crossing count (Section 2.6, Figure S2)")
    K = pd.read_csv(REF / "crossing_count_sim.csv")
    K = K[(K.arrangement != "spread") & (K.b == 1500)]
    g0, gn = K[K.noise == "none"].groupby("K"), K[K.noise == "SNR30"].groupby("K")
    ga, sd = g0.gamma_avg.mean(), g0.gamma_avg.std()
    num("gamma_avg, one population", ga.loc[1], "0.45")
    num("gamma_avg, two or more, lowest", ga.loc[2:].min(), "0.55")
    num("gamma_avg, two or more, highest", ga.loc[2:].max(), "0.57")
    claim("spread across arrangements exceeds the differences between two and six",
          ga.loc[2:].max() - ga.loc[2:].min() < sd.loc[2:].median(),
          f"range {ga.loc[2:].max() - ga.loc[2:].min():.3f}, median SD {sd.loc[2:].median():.3f}")
    g2 = g0.gamma_2.mean()
    num("gamma_2 noise-free, one population", g2.loc[1], "0.34")
    num("gamma_2 noise-free, five populations", g2.loc[5], "0.63")
    num("gamma_2 noise-free, six populations", g2.loc[6], "0.63")
    claim("gamma_2 noise-free rises up to five populations", bool((np.diff(g2.loc[1:5].values) > 0).all()))
    g2n = gn.gamma_2.mean()
    num("gamma_2 at SNR 30, one population", g2n.loc[1], "0.57")
    claim("noise removes the gamma_2 gradient beyond two populations",
          g2n.loc[2:].max() - g2n.loc[2:].min() < 0.01, f"range {g2n.loc[2:].max() - g2n.loc[2:].min():.3f}")
    fa = g0.FA.mean()
    claim("FA falls steadily with the number of populations", bool((np.diff(fa.values) < 0).all()))
    num("FA, one population", fa.loc[1], "0.80"); num("FA, six populations", fa.loc[6], "0.14")

    section("Simulated aging mechanisms (Results, Figure 8, Discussion, Limitations)")
    J = pd.read_csv(REF / "aging_sim_jacobian.csv")
    J = J[(J.arch == "region") & (J.desc == "gamma_avg")]
    rel = lambda b, c, n="SNR30": float(100 * J[(J.b == b) & (J.change == c) & (J.noise == n)].eval("delta / base").iloc[0])  # noqa: E731
    num("gamma per unit secondary-fiber loss, b1500 (%)", rel(1500, "crossing loss"), "-2.6", 1)
    num("gamma per unit secondary-fiber loss, b3000 (%)", rel(3000, "crossing loss"), "-3.5", 1)
    others = [abs(rel(b, c)) for b in (1500, 3000) for c in ("diffusivity", "radial", "axial", "dispersion", "free water")]
    claim("no other change moves gamma by more than 0.3%", max(others) <= 0.3, f"max {max(others):.3f}%")
    fw = J[(J.noise == "none") & (J.change == "free water")].delta.abs().max()
    claim("free water leaves gamma unchanged without noise", fw < 1e-6, f"max |delta| {fw:.1e}")
    claim("dispersion, radial, and axial changes raise gamma slightly",
          all(rel(b, c) > 0 for b in (1500, 3000) for c in ("dispersion", "radial", "axial")))
    F = pd.read_csv(REF / "aging_sim_fit.csv")
    T = ["FA", "MD", "R_aniso", "H_SH", "gamma_avg"]
    full = F[(F.noise == "SNR30") & (F.without == "-") & F.ROI.isin(["CR_all", "SCR", "PCR"])]
    dev = lambda x, ts: max(abs(r[f"fit_{t}"] / r[f"obs_{t}"] - 1) for _, r in x.iterrows() for t in ts)  # noqa: E731
    claim("fit reproduces all five trends within 10% at b1500", dev(full[full.b == 1500], T) <= 0.10, f"max {dev(full[full.b == 1500], T):.3f}")
    claim("fit within 30% at b3000", dev(full[full.b == 3000], T) <= 0.30, f"max {dev(full[full.b == 3000], T):.3f}")
    claim("gamma matched within 5% at b3000", dev(full[full.b == 3000], ["gamma_avg"]) <= 0.05)
    f15 = full[full.b == 1500]
    num("diffusivity rise per decade, lowest (%)", 5 * f15.w_diffusivity.min(), "4", 0)
    num("diffusivity rise per decade, highest (%)", 5 * f15.w_diffusivity.max(), "5", 0)
    num("secondary-share fall per decade, lowest (points)", 5 * f15["w_crossing loss"].min(), "0.8", 1)
    num("secondary-share fall per decade, highest (points)", 5 * f15["w_crossing loss"].max(), "1.4", 1)
    claim("the fit uses an FA-lowering change in every region",
          bool((full[["w_radial", "w_axial", "w_dispersion", "w_free water"]].sum(axis=1) > 0).all()))
    wo = F[(F.noise == "SNR30") & (F.without == "crossing loss") & F.ROI.isin(["CR_all", "SCR", "PCR"])]
    claim("without secondary-fiber loss the fit reaches at most 10% of gamma's decline",
          F[(F.without == "crossing loss") & F.ROI.isin(["CR_all", "SCR", "PCR"])].gamma_explained.max() <= 0.10)
    claim("without secondary-fiber loss the other four trends are still matched (within 35%)",
          dev(wo, ["FA", "MD", "R_aniso", "H_SH"]) <= 0.35, f"max {dev(wo, ['FA', 'MD', 'R_aniso', 'H_SH']):.3f}")
    acr = F[(F.ROI == "ACR") & (F.without == "-")]
    claim("ACR fit uses almost no secondary-fiber loss (< 0.05 points per decade)", (5 * acr["w_crossing loss"]).max() < 0.05)
    Cc = pd.read_csv(REF / "aging_sim_combined_check.csv").set_index(["b", "desc"])
    ratio = Cc.direct_rel_change_pct / Cc.linear_fit_pct
    claim("direct simulation within 15% of the linear prediction for gamma, FA, MD",
          bool(((ratio.xs("gamma_avg", level="desc") - 1).abs().max() <= 0.15) and
               ((ratio.xs("FA", level="desc") - 1).abs().max() <= 0.15) and ((ratio.xs("MD", level="desc") - 1).abs().max() <= 0.15)))
    rb = pd.concat([ratio.xs("R_aniso", level="desc"), ratio.xs("H_SH", level="desc")])
    pct("direct / linear for R_aniso and H_SH, lowest (%)", rb.min(), "57")
    pct("direct / linear for R_aniso and H_SH, highest (%)", rb.max(), "77")
    S = pd.read_csv(REF / "aging_sim_slopes.csv")
    reg = S[(S.arch == "region") & (S.b == 1500)]
    sl_g = -reg.slope_gamma_avg
    num("simulated gamma slope on MD, b1500, all noise levels, lowest", sl_g.min(), "0.014", 3)
    num("simulated gamma slope on MD, b1500, all noise levels, highest", sl_g.max(), "0.015", 3)
    num("simulated R_aniso slope on MD, b1500, noise-free", reg[reg.snr.astype(str) == "none"].slope_R_aniso.iloc[0], "0.20")

    section("Rotation sweep (Methods)")
    r = pd.read_csv(REF / "rotation_invariance_sim.csv")
    swing = {c: 100 * (r[c].max() - r[c].min()) / r[c].mean() for c in ("gamma_inv", "R_aniso", "H_SH")}
    claim("invariant descriptors flat to within 0.05% of their mean", max(swing.values()) < 0.05,
          ", ".join(f"{c} {v:.3f}%" for c, v in swing.items()))


def cohort_extras(H):
    """Symmetric comparison, gamma-MD coupling, SNR trend, and the phenotype screen (Results, Tables S2 and S3)."""
    section("Symmetric comparison (Results, Table S2)")
    P = pd.read_csv(H / "v1_partition.csv").set_index(["shell", "ROI"])
    for sh, roi, col, q in [(1500, "SCR", "alone_gamma_avg", "0.24"), (1500, "PCR", "alone_gamma_avg", "0.27"),
                            (1500, "SCR", "alone_FA", "0.09"), (1500, "PCR", "alone_FA", "0.09"),
                            (3000, "SCR", "alone_gamma_avg", "0.24"), (3000, "PCR", "alone_gamma_avg", "0.29"),
                            (3000, "SCR", "alone_FA", "0.05"), (3000, "PCR", "alone_FA", "0.04"),
                            (1500, "CR_all", "alone_gamma_avg", "0.19"), (1500, "CR_all", "alone_FA", "0.21")]:
        num(f"b{sh} {roi} {col}", P.loc[(sh, roi), col], q)
    claim("MD alone leads in every region and shell",
          bool((P.alone_MD >= P[["alone_FA", "alone_gamma_avg"]].max(axis=1)).all()))
    cr = P[P.index.get_level_values("ROI").isin(["CR_all", "SCR", "PCR"])]
    md15 = cr.xs(1500, level="shell").alone_MD
    num("MD alone in the corona radiata at b1500, lowest", md15.min(), "0.45")
    num("MD alone in the corona radiata at b1500, highest", md15.max(), "0.50")
    share = cr.marginal_gamma / cr.marginal_tensor
    pct("coherence family as share of the tensor family, lowest (%)", share.min(), "62")
    pct("coherence family as share of the tensor family, highest (%)", share.max(), "88")
    num("unique coherence in the corona radiata, lowest", cr.unique_gamma.min(), "0.03")
    num("unique coherence in the corona radiata, highest", cr.unique_gamma.max(), "0.06")
    low = P[P.index.get_level_values("ROI").isin(["ACR", "Genu", "Body"])].alone_gamma_avg.max()
    claim("gamma alone in ACR, genu, and body adds less than 0.03", low < 0.03, f"max {low:.4f}")

    section("gamma-MD coupling and the SNR trend (Results, Methods)")
    cond = pd.read_csv(H / "v1_condition.csv")
    g = cond[(cond.shell == 1500) & (cond.ROI == "CR_all") & (cond.col == "gamma_inv")].iloc[0]
    num("gamma vs MD at fixed FA, r", g.r_vs_MD_given_FA, "-0.81")
    num("gamma vs MD at fixed FA and age, r", g.r_vs_MD_given_FA_age, "-0.72")
    num("gamma slope on MD at fixed FA (per 1e-3)", -g.beta_MD_given_FA, "0.11")
    num("gamma slope on MD at fixed FA and age (per 1e-3)", -g.beta_MD_given_FA_age, "0.11")
    ra = cond[(cond.shell == 1500) & (cond.ROI == "CR_all") & (cond.col == "R_aniso")].iloc[0]
    num("R_aniso slope on MD at fixed FA (per 1e-3)", ra.beta_MD_given_FA, "0.10")
    sl = pd.read_csv(H / "v1_age_slopes.csv")
    t = sl[(sl.shell == 1500) & (sl.ROI == "CR_all") & (sl.metric == "tsnr_b0")].iloc[0]
    num("b0 SNR rise per decade in CR_all (%)", 100 * t.slope_per_decade / t["mean"], "4.2", 1)

    section("Exploratory phenotype screen (Results, Table S3)")
    ph = pd.read_csv(H / "v1_phenotype_screen.csv")
    ph = ph[~ph.plasma]
    allg = ph[["alone_FA", "alone_MD", "alone_gamma_avg", "marginal_tensor", "marginal_gamma", "both"]].max().max()
    num("largest gain of any metric or family", allg, "0.024", 3)
    for sh in (1500, 3000):
        s = ph[ph.shell == sh]
        claim(f"b{sh}: FA alone significant in 43 of 56 cells", (int((s.q_alone_FA < 0.05).sum()), len(s)) == (43, 56))
    s15, s30 = ph[ph.shell == 1500], ph[ph.shell == 3000]
    num("FA alone, largest gain b1500", s15.alone_FA.max(), "0.020", 3)
    num("MD alone, largest gain", ph.alone_MD.max(), "0.024", 3)
    num("gamma alone, largest gain", ph.alone_gamma_avg.max(), "0.007", 3)
    claim("gamma alone significant in 3 of 56 cells at b1500 and none at b3000",
          (int((s15.q_alone_gamma_avg < 0.05).sum()), int((s30.q_alone_gamma_avg < 0.05).sum())) == (3, 0))
    claim("coherence family entered last significant in 0 cells at b1500 and 4 at b3000",
          (int((s15.q_unique_gamma < 0.05).sum()), int((s30.q_unique_gamma < 0.05).sum())) == (0, 4))
    claim("plasma markers available for 126 participants", int(pd.read_csv(H / "v1_phenotype_screen.csv").query("plasma").n.max()) == 126)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"))
    ap.add_argument("--reference", action="store_true", help="use analysis/reference_outputs/")
    a = ap.parse_args()
    H = BASE / "reference_outputs" if a.reference else Path(a.dir)
    print(f"reading {H}")

    g = pd.read_csv(H / "v1_grid.csv")
    cond = pd.read_csv(H / "v1_condition.csv")
    inc = pd.read_csv(H / "v1_incremental.csv")
    bands = pd.read_csv(H / "v1_bands.csv")
    sex = pd.read_csv(H / "v1_sex.csv")
    scr = pd.read_csv(H / "v1_screen.csv").set_index("tract")

    def G(shell, roi, col):
        return g[(g.shell == shell) & (g.ROI == roi) & (g.col == col)].iloc[0]

    def C(shell, roi, col="gamma_inv"):
        return cond[(cond.shell == shell) & (cond.ROI == roi) & (cond.col == col)].iloc[0]

    def I(shell, roi):
        return inc[(inc.shell == shell) & (inc.ROI == roi)].iloc[0]

    section("Primary tests, b=1500 (Results, abstract, Figure 5)")
    for col, roi, r_q, p_q, pb_q in [("R_aniso", "CR_all", "+0.243", "9.3e-20", "3.7e-19"),
                                     ("H_SH_bp", "CR_all", "+0.178", "3.5e-11", "1.4e-10"),
                                     ("gamma_inv", "CR_all", "-0.447", "6.3e-68", "2.5e-67"),
                                     ("gamma_inv", "SCR", "-0.493", "1.9e-84", "7.5e-84")]:
        x = G(1500, roi, col)
        num(f"{col} {roi} r", x.r, r_q, 3, sign=True)
        pval(f"{col} {roi} p", x.p, p_q)
        pval(f"{col} {roi} Bonferroni p", min(1.0, 4 * x.p), pb_q)
    num("abstract R_aniso CR_all", G(1500, "CR_all", "R_aniso").r, "+0.24", sign=True)
    num("abstract H_SH CR_all", G(1500, "CR_all", "H_SH_bp").r, "+0.18", sign=True)
    num("abstract gamma CR_all", G(1500, "CR_all", "gamma_inv").r, "-0.45")
    num("abstract gamma SCR", G(1500, "SCR", "gamma_inv").r, "-0.49")
    prim = [G(1500, r, c).p for c, r in [("R_aniso", "CR_all"), ("H_SH_bp", "CR_all"),
                                          ("gamma_inv", "CR_all"), ("gamma_inv", "SCR")]]
    claim("all four primaries p < 1e-10", max(prim) < 1e-10, f"max p {max(prim):.1e}")

    section("FA dissociation in SCR (Results, Figure 6, Discussion)")
    x = G(1500, "SCR", "FA"); num("FA SCR r", x.r, "-0.265", 3); pval("FA SCR p", x.p, "2.6e-23")
    num("gamma_0 SCR r", G(1500, "SCR", "gamma_inv_scale0").r, "-0.477", 3)
    num("gamma_1 SCR r", G(1500, "SCR", "gamma_inv_scale1").r, "-0.525", 3)
    x = G(1500, "SCR", "R_aniso"); num("R_aniso SCR r", x.r, "+0.269", 3, sign=True); pval("R_aniso SCR p", x.p, "5.8e-24")
    x = G(1500, "SCR", "H_SH_bp"); num("H_SH SCR r", x.r, "+0.235", 3, sign=True); pval("H_SH SCR p", x.p, "1.5e-18")
    for col, q in [("gamma_inv", "-0.49"), ("gamma_inv_scale0", "-0.48"), ("gamma_inv_scale1", "-0.53"),
                   ("FA", "-0.26"), ("R_aniso", "+0.27"), ("H_SH_bp", "+0.23")]:
        num(f"Figure 6 caption {col} SCR", G(1500, "SCR", col).r, q, sign=q.startswith("+"))
    claim("Figure 6 caption R_aniso, H_SH SCR p < 1e-17",
          max(G(1500, "SCR", "R_aniso").p, G(1500, "SCR", "H_SH_bp").p) < 1e-17)
    num("Discussion FA CR_all", G(1500, "CR_all", "FA").r, "-0.47")
    num("Discussion FA ACR", G(1500, "ACR", "FA").r, "-0.61")
    cc = max(abs(G(1500, r, c).r) for r in ("Genu", "Body", "Splenium") for c in ("R_aniso", "H_SH_bp"))
    num("Discussion: R_aniso and H_SH in the callosum at b1500, max |r|", cc, "0.11")

    section("Covariate sensitivity (Methods)")
    d = (g.r - g.r_sexonly).abs().max()
    claim("sex-only vs full model |dr| <= 0.03, all cells both shells", round(d, 2) <= 0.03, f"max {d:.3f}")

    section("Registration reliability (Table 2, Methods, Results, Discussion)")
    table = {"CR_all": (6953, "0.91", "0.93", "0.92", "0.94"), "ACR": (2738, "0.92", "0.79", "0.78", "0.74"),
             "SCR": (2857, "0.89", "0.97", "0.96", "0.97"), "PCR": (1428, "0.77", "0.80", "0.79", "0.62"),
             "Genu": (1506, "0.91", "0.56", "0.55", "0.43"), "Body": (2600, "0.81", "0.43", "0.44", "0.38"),
             "Splenium": (2042, "0.65", "0.21", "0.13", "0.10")}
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
    num("ACR and PCR invariants, min", inv(["ACR", "PCR"]).min(), "0.62")
    num("ACR and PCR invariants, max", inv(["ACR", "PCR"]).max(), "0.80")
    num("callosal invariants, min", inv(["GCC", "BCC", "SCC"]).min(), "0.10")
    num("callosal invariants, max", inv(["GCC", "BCC", "SCC"]).max(), "0.56")
    num("splenium invariants, max", inv(["SCC"]).max(), "0.21")

    section("Cohort, acquisition, and review-prompted checks (Methods, Results)")
    rv_cc = pd.read_csv(H / "v1_cohort_counts.csv").set_index("item").value
    for item, q in [("release_participants", 1396), ("with_diffusion", 1379), ("analyzed", 1370), ("study_HCA", 1178),
                    ("study_AABC", 192), ("site_WashU", 424), ("site_UMinn", 327), ("site_UCLA", 321), ("site_MGH", 298),
                    ("shortened", 16), ("shortened_46dirs", 11), ("shortened_min_dirs", 46), ("shortened_max_dirs", 85)]:
        claim(f"{item} = {q}", int(rv_cc[item]) == q, f"computed {int(rv_cc[item])}")
    rv_rc = pd.read_csv(H / "v1_review_checks.csv")
    report("standard direction sets: max departure (%), one decimal", f"{100 * rv_rc.aniso_dirs_standard_max.max():.1f}", "2.5")
    num("SH order-6 condition number, standard max", rv_rc.cond_sh6_standard_max.max(), "1.44")
    num("SH order-6 condition number, shortened max", rv_rc.cond_sh6_nonstandard_max.max(), "2.22")
    rv_c15 = rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI == "CR_all")].iloc[0]
    num("r(gamma, FA) across participants, CR b1500", rv_c15.r_gamma_inv_FA, "-0.05")
    num("r(gamma, MD) across participants, CR b1500", rv_c15.r_gamma_inv_MD, "-0.56")
    num("r(R_aniso, FA) across participants, CR b1500", rv_c15.r_R_aniso_FA, "0.41")
    num("r(R_aniso, MD) across participants, CR b1500", rv_c15.r_R_aniso_MD, "0.38")
    num("conditioned gamma with noise power covariate, CR b1500", rv_c15.rT_gamma_noisecov, "-0.17")
    num("  ... min over CR/SCR/PCR and shells", rv_rc.rT_gamma_noisecov.min(), "-0.21")
    num("  ... max over CR/SCR/PCR and shells", rv_rc.rT_gamma_noisecov.max(), "-0.15")
    rv_pri = max(abs(rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI.isin(["CR_all", "SCR"]))][f"r_{c}_all"] -
                  rv_rc[(rv_rc.shell == 1500) & (rv_rc.ROI.isin(["CR_all", "SCR"]))][f"r_{c}_standard"]).max()
              for c in ("gamma_inv", "R_aniso", "H_SH_bp"))
    rv_cond = (rv_rc.rT_gamma_all - rv_rc.rT_gamma_standard).abs().max()
    claim("shortened scans: pre-specified tests and conditioned gamma in CR change by <= 0.006",
          round(max(rv_pri, rv_cond), 3) <= 0.006, f"max {max(rv_pri, rv_cond):.4f}")
    claim("shortened scans: every age correlation changes by <= 0.03", round(rv_rc.max_dr_grid_standard.iloc[0], 2) <= 0.03,
          f"max {rv_rc.max_dr_grid_standard.iloc[0]:.4f}")

    section("Noise power as a covariate (Results sensitivity analyses, Limitations)")
    for roi, col, q0, q1 in [("CR_all", "gamma_inv", "-0.45", "-0.28"), ("SCR", "gamma_inv", "-0.49", "-0.37"),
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
    for col, rq, pq in [("R_aniso", "+0.11", "3.4e-5"), ("H_SH_bp", "+0.09", "9.9e-4")]:
        num(f"{col} SCR r with SNR covariate", G(1500, "SCR", col).r_noise, rq, sign=True)
        pval(f"{col} SCR p with SNR covariate (paper rounds to 1 figure)", G(1500, "SCR", col).p_noise, pq)
    shrink = [1 - G(1500, roi, "gamma_inv").r_noise / G(1500, roi, "gamma_inv").r for roi in ("CR_all", "SCR")]
    claim("gamma in CR and SCR weakens by a quarter to a third with the SNR covariate",
          all(0.22 <= s <= 0.40 for s in shrink), f"{shrink[0]:.2f}, {shrink[1]:.2f}")

    section("H_SH is mostly the binary entropy of R_aniso (Results, Abstract, Discussion)")
    es = pd.read_csv(H / "v1_entropy_share.csv")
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
        es[es.ROI.isin(["CR_all", "SCR"])].r_Raniso_Haniso.abs().max(), "0.37")
    num("max |r(R_aniso, H_aniso)| over every region and shell", es.r_Raniso_Haniso.abs().max(), "0.60")

    section("After adjusting for the tensor and the band-power summaries (Table 3, Results, Methods)")
    # r_BP and the cross-validated interval come from review_checks_v1.py (PLAN_review_checks_v1, 2026-11-28)
    bp = pd.read_csv(BASE / "reference_outputs" / "review_spectral_baseline_v1.csv")
    cvg = pd.read_csv(BASE / "reference_outputs" / "review_cv_gain_v1.csv")

    def BP(shell, roi, desc="gamma_inv"):
        return bp[(bp.shell == shell) & (bp.ROI == roi) & (bp.desc == desc)].iloc[0]

    def CVG(shell, roi):
        return cvg[(cvg.shell == shell) & (cvg.ROI == roi)].iloc[0]

    t3 = {1500: {"CR_all": ("-0.45", "-0.17", "-0.27", "0.024"), "ACR": ("+0.09", "-0.10", "+0.04", "0.016"),
                 "SCR": ("-0.49", "-0.15", "-0.33", "0.023"), "PCR": ("-0.53", "-0.14", "-0.27", "0.012"),
                 "Genu": ("+0.09", "-0.00", "-0.09", "0.003"), "Body": ("-0.06", "-0.06", "+0.07", "0.010"),
                 "Splenium": ("-0.41", "-0.26", "-0.52", "0.061")},
          3000: {"CR_all": ("-0.45", "-0.18", "-0.36", "0.022"), "ACR": ("+0.13", "-0.10", "+0.02", "0.007"),
                 "SCR": ("-0.49", "-0.19", "-0.41", "0.034"), "PCR": ("-0.55", "-0.17", "-0.27", "0.033"),
                 "Genu": ("-0.06", "-0.05", "-0.19", "0.001"), "Body": ("-0.13", "-0.12", "+0.01", "0.024"),
                 "Splenium": ("-0.45", "-0.22", "-0.48", "0.053")}}
    for shell, rows in t3.items():
        for roi, (r_q, rc_q, rr_q, d_q) in rows.items():
            sg = lambda q: q.startswith("+")
            num(f"b{shell} {roi} r", G(shell, roi, "gamma_inv").r, r_q, sign=sg(r_q))
            num(f"b{shell} {roi} r_T (second-order tensor)", C(shell, roi).r_cond, rc_q, sign=sg(rc_q))
            num(f"b{shell} {roi} r_BP (three band-power summaries, second order)", BP(shell, roi).r_S3, rr_q, sign=sg(rr_q))
            num(f"b{shell} {roi} dR2_cv", I(shell, roi).d, d_q, 3)
    po = inc.p_tensor_order2.max()
    claim("second-order tensor terms improve age prediction, every region and shell (p < 1e-6)", po < 1e-6, f"max p {po:.1e}")
    for roi, rq, pq in [("CR_all", "-0.27", "2.9e-23"), ("SCR", "-0.33", "3.7e-35"), ("PCR", "-0.27", "2.8e-23")]:
        num(f"band powers {roi} r", BP(1500, roi).r_S3, rq); pval(f"band powers {roi} p", BP(1500, roi).p_S3, pq)
    for roi, rq in [("CR_all", "-0.36"), ("SCR", "-0.41"), ("PCR", "-0.27")]:
        num(f"band powers {roi} r, b3000", BP(3000, roi).r_S3, rq)
    num("all six band-power summaries, CR_all r", BP(1500, "CR_all").r_S6, "+0.04", sign=True)
    num("all six band-power summaries, CR_all p", BP(1500, "CR_all").p_S6, "0.19")
    num("all six band-power summaries, CR_all r, b3000", BP(3000, "CR_all").r_S6, "-0.005", 3)
    num("all six band-power summaries, SCR r", BP(1500, "SCR").r_S6, "-0.14"); pval("all six, SCR p", BP(1500, "SCR").p_S6, "6.7e-7")
    num("all six band-power summaries, gamma_2 CR_all r", BP(1500, "CR_all", "gamma_inv_scale2").r_S6, "-0.11")
    pval("all six, gamma_2 CR_all p", BP(1500, "CR_all", "gamma_inv_scale2").p_S6, "4.0e-5")
    for (sh, roi), (lo_q, hi_q) in {(1500, "CR_all"): ("0.011", "0.038"), (1500, "SCR"): ("0.010", "0.036")}.items():
        num(f"cv gain {roi} b{sh}, interval low", CVG(sh, roi).d_r2_lo, lo_q, 3)
        num(f"cv gain {roi} b{sh}, interval high", CVG(sh, roi).d_r2_hi, hi_q, 3)
    claim("cv gain intervals exclude zero at b3000 (CR_all, SCR)", all(CVG(3000, r).d_r2_lo > 0 for r in ("CR_all", "SCR")))
    num("MAE base, CR_all b1500 (years)", CVG(1500, "CR_all").mae_base_years, "8.88")
    num("MAE with gamma_1, gamma_2, CR_all b1500 (years)", CVG(1500, "CR_all").mae_aug_years, "8.70")
    num("MAE fall, CR_all b1500 (years)", -CVG(1500, "CR_all").d_mae_years, "0.19")
    num("MAE fall interval low", -CVG(1500, "CR_all").d_mae_hi, "0.04")
    num("MAE fall interval high", -CVG(1500, "CR_all").d_mae_lo, "0.33")
    claim("cv gains here equal v1_incremental.csv (same folds)", all(abs(CVG(s, r).d_r2 - I(s, r).d) < 1e-9
                                                                   for s in (1500, 3000) for r in ("CR_all", "SCR")))
    rng = np.random.default_rng(0); u = rng.normal(size=(400000, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    g215 = []
    for _ in range(5):
        A_ = rng.normal(size=(3, 3)); A_ = A_ + A_.T; A_ -= np.trace(A_) / 3 * np.eye(3)
        beta = np.einsum("ni,ij,nj->n", u, A_, u)
        g215.append(1 - (beta ** 2).mean() ** 2 / (beta ** 4).mean())
    claim("a pure l=2 field has gamma = 8/15 (Monte Carlo, 5 random fields, within 0.005)",
          max(abs(g - 8 / 15) for g in g215) < 0.005, ", ".join(f"{g:.4f}" for g in g215))
    for roi, rq, pq in [("CR_all", "-0.17", "8.3e-10"), ("SCR", "-0.15", "4.5e-8"), ("PCR", "-0.14", "1.0e-7")]:
        num(f"conditioned {roi} r", C(1500, roi).r_cond, rq); pval(f"conditioned {roi} p", C(1500, roi).p_cond, pq)
    for roi, rq in [("CR_all", "-0.18"), ("SCR", "-0.19"), ("PCR", "-0.17")]:
        num(f"conditioned {roi} r, b3000", C(3000, roi).r_cond, rq)
    cub = max(abs(C(s, r).r_cond_cubic - C(s, r).r_cond) for s in (1500, 3000) for r in ("CR_all", "SCR", "PCR"))
    claim("adding cubic tensor terms changes gamma_avg in CR_all/SCR/PCR by at most 0.03", round(cub, 2) <= 0.03, f"max {cub:.3f}")
    num("abstract: conditioned gamma across CR regions, weakest", max(C(s, r).r_cond for s in (1500, 3000) for r in ("CR_all", "SCR", "PCR")), "-0.14")
    num("abstract: conditioned gamma across CR regions, strongest", min(C(s, r).r_cond for s in (1500, 3000) for r in ("CR_all", "SCR", "PCR")), "-0.19")
    g1 = [C(1500, roi, "gamma_inv_scale1").r_cond for roi in ["CR_all", "SCR", "PCR", "Splenium"]]
    num("gamma_1 conditioned, weakest of CR_all/SCR/PCR/splenium", max(g1), "-0.19")
    num("gamma_1 conditioned, strongest", min(g1), "-0.33")
    g2 = {roi: C(1500, roi, "gamma_inv_scale2") for roi in ["CR_all", "SCR", "PCR", "Splenium"]}
    claim("fine scale adds outside SCR (SCR n.s., the others negative and significant)",
          g2["SCR"].p_cond > 0.05 and all(g2[r].r_cond < 0 and g2[r].p_cond < 0.05 for r in ("CR_all", "PCR", "Splenium")))
    g0 = {roi: C(1500, roi, "gamma_inv_scale0").r_cond for roi in ("CR_all", "SCR")}
    num("gamma_0 conditioned CR_all", g0["CR_all"], "-0.12")
    num("gamma_0 conditioned SCR", g0["SCR"], "-0.10")
    claim("coarse scale contributes less than the medium scale (CR_all, SCR)",
          all(abs(g0[r]) < abs(C(1500, r, "gamma_inv_scale1").r_cond) for r in ("CR_all", "SCR")))
    ra, hsh = C(1500, "CR_all", "R_aniso"), C(1500, "CR_all", "H_SH_bp")
    num("R_aniso CR_all raw r", G(1500, "CR_all", "R_aniso").r, "+0.24", sign=True)
    num("R_aniso CR_all tensor-adjusted", ra.r_cond, "-0.19")
    num("H_SH CR_all raw r", G(1500, "CR_all", "H_SH_bp").r, "+0.18", sign=True)
    pct("tensor explains R_aniso variance (%)", ra.r2_tensor, "98")
    pct("tensor explains H_SH variance (%)", hsh.r2_tensor, "96")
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
        if shell == 1500:   # coarse window weights l=4 by 0.3, so its l=2 energy share is at least E2 / (E2 + 0.09 (1 - E2))
            m = b.E2_frac_mean
            num("coarse-scale l=2 energy share, lower bound, CR_all b1500", m / (m + 0.09 * (1 - m)), "0.99")
    pval("nested F CR_all, b1500", I(1500, "CR_all").p, "9.4e-18")
    pval("nested F SCR, b1500", I(1500, "SCR").p, "6.6e-16")
    num("dR2_cv CR_all, b3000", I(3000, "CR_all").d, "0.022", 3)
    num("dR2_cv SCR, b3000", I(3000, "SCR").d, "0.034", 3)
    num("Discussion dR2_cv SCR", I(1500, "SCR").d, "0.02")
    num("Discussion dR2_cv CR_all", I(1500, "CR_all").d, "0.02")

    section("Noise bias, averaged-Rician injection avg5 (Results, abstract, conclusion, Limitations, SI S2)")
    # the processed data are averaged Rician magnitudes, so the primary injection is avg5 (mean of five Rician images),
    # with the single-Rician and 4-channel noncentral chi runs as bounds (noise_injection_summary_v2/_v3)
    ninj = pd.concat([pd.read_csv(H / "noise_injection_summary_v2.csv"), pd.read_csv(H / "noise_injection_summary_v3.csv")])

    def NS(shell, roi, col, model="avg5"):
        return ninj[(ninj.model == model) & (ninj.shell == shell) & (ninj.region == roi) & (ninj.descriptor == col)].iloc[0]

    pct("gamma CR_all share, b1500 (%)", NS(1500, "CR_all", "gamma_inv").share, "15")
    pct("gamma CR_all share lower 95%", NS(1500, "CR_all", "gamma_inv").share_lo, "13")
    pct("gamma CR_all share upper 95%", NS(1500, "CR_all", "gamma_inv").share_hi, "16")
    pct("gamma SCR share, b1500", NS(1500, "SCR", "gamma_inv").share, "7")
    pct("gamma CR_all share, b3000", NS(3000, "CR_all", "gamma_inv").share, "19")
    pct("gamma SCR share, b3000", NS(3000, "SCR", "gamma_inv").share, "10")
    pct("R_aniso CR_all share, b1500 (abstract, Results)", NS(1500, "CR_all", "R_aniso").share, "41")
    pct("H_SH CR_all share, b1500 (abstract, Results)", NS(1500, "CR_all", "H_SH_bp").share, "31")
    pct("FA CR_all share, b1500", NS(1500, "CR_all", "FA").share, "-8")
    claim("gamma share at most 1/6.5 of the slope in CR_all at b1500 (point estimate)",
          NS(1500, "CR_all", "gamma_inv").share <= 1 / 6.5, f"{100 * NS(1500, 'CR_all', 'gamma_inv').share:.1f}%")
    for col, lo, hi in [("gamma_inv", "14", "15"), ("R_aniso", "-7", "57"), ("H_SH_bp", "-35", "53")]:
        pct(f"SI bound: {col} CR_all share b1500, single Rician", NS(1500, "CR_all", col, "rician").share, lo)
        pct(f"SI bound: {col} CR_all share b1500, noncentral chi", NS(1500, "CR_all", col, "chi4").share, hi)
    # noise_model_check.py and noise_model_calibration.py write to reference_outputs/ in every mode
    nmc = pd.read_csv(BASE / "reference_outputs" / "noise_model_check.csv")

    def NM(shell, roi, desc, c="r_nc"):
        return float(nmc[(nmc.model == "avg5") & (nmc.shell == shell) & (nmc.ROI == roi) & (nmc.desc == desc)][c].iloc[0])

    for shell, roi, desc, q in [(1500, "CR_all", "R_aniso", "+0.15"), (1500, "CR_all", "H_SH_bp", "+0.13"),
                                (1500, "SCR", "R_aniso", "+0.22"), (1500, "SCR", "H_SH_bp", "+0.21"),
                                (1500, "CR_all", "FA", "-0.49"), (1500, "SCR", "FA", "-0.29"),
                                (3000, "CR_all", "FA", "-0.48"), (3000, "SCR", "FA", "-0.28"),
                                (1500, "CR_all", "gamma_inv", "-0.40"), (3000, "CR_all", "gamma_inv", "-0.39"),
                                (3000, "CR_all", "R_aniso", "-0.04"), (3000, "CR_all", "H_SH_bp", "-0.06"),
                                (3000, "SCR", "R_aniso", "+0.11"), (3000, "SCR", "H_SH_bp", "+0.11"),
                                (1500, "CR_all", "gamma_inv | tensor", "-0.18")]:
        num(f"bias-removed r, {desc} {roi} b{shell}", NM(shell, roi, desc), q, sign=q.startswith("+"))
    gT = nmc[(nmc.model == "avg5") & (nmc.desc == "gamma_inv | tensor")].r_nc
    num("bias-removed conditioned gamma, min over CR/SCR/PCR and shells", gT.min(), "-0.26")
    num("bias-removed conditioned gamma, max over CR/SCR/PCR and shells", gT.max(), "-0.15")
    shifts = {d: NM(3000, "CR_all", d) - NM(1500, "CR_all", d) for d in ("H_aniso_bp", "PR_aniso_bp", "CDCI_bp")}
    claim("shape descriptors: bias-removed shell shifts in CR shrink to about 0.1 (0.05 to 0.15 in size)",
          all(0.05 <= abs(v) <= 0.15 for v in shifts.values()), ", ".join(f"{k} {v:+.3f}" for k, v in shifts.items()))
    cal = pd.read_csv(BASE / "reference_outputs" / "noise_model_calibration.csv")
    cal = cal[(cal.arch == "region") & (cal.model == "avg5")]
    tri = cal[cal.desc.isin(["FA", "R_aniso", "H_SH"])].ratio
    num("calibration: avg5 over true sensitivity, FA/R_aniso/H_SH, lowest", tri.min(), "0.75")
    num("calibration: avg5 over true sensitivity, FA/R_aniso/H_SH, highest", tri.max(), "1.18")
    gc = cal[cal.desc == "gamma_avg"].set_index(["b", "true_n"]).ratio
    num("calibration: gamma b1500, lowest", min(gc[(1500, 4)], gc[(1500, 5)]), "1.13")
    num("calibration: gamma b1500, highest", max(gc[(1500, 4)], gc[(1500, 5)]), "1.42")
    num("calibration: gamma b3000, lowest", min(gc[(3000, 4)], gc[(3000, 5)]), "0.81")
    num("calibration: gamma b3000, highest", max(gc[(3000, 4)], gc[(3000, 5)]), "0.91")

    section("Exploratory grid (Results, Figure 7)")
    for shell, q in [(1500, 64), (3000, 67)]:
        k = int((g[g.shell == shell].q < 0.05).sum()); n = int((g.shell == shell).sum())
        claim(f"b{shell}: {q} of 70 cells BH-FDR significant", (k, n) == (q, 70), f"computed {k} of {n}")
    g2 = g[(g.shell == 1500) & (g.col == "gamma_inv_scale2")]
    claim("gamma_2 falls with age in every region, b1500", bool((g2.r < 0).all()))
    x = G(1500, "PCR", "gamma_inv_scale2"); num("gamma_2 PCR r", x.r, "-0.538", 3); pval("gamma_2 PCR p", x.p, "5.6e-103")
    num("gamma_2 splenium r", G(1500, "Splenium", "gamma_inv_scale2").r, "-0.498", 3)
    num("gamma_2 genu r", G(1500, "Genu", "gamma_inv_scale2").r, "-0.495", 3)
    for roi, col, q in [("PCR", "R_aniso", "+0.408"), ("PCR", "H_SH_bp", "+0.367"), ("ACR", "R_aniso", "-0.156"),
                        ("ACR", "H_SH_bp", "-0.225"), ("ACR", "CDCI_bp", "-0.346")]:
        num(f"{col} {roi} r", G(1500, roi, col).r, q, 3, sign=q.startswith("+"))

    section("High-b replication (Results, Figure S3, Discussion)")
    for roi, col, q in [("CR_all", "gamma_inv", "-0.448"), ("CR_all", "R_aniso", "+0.233"), ("CR_all", "H_SH_bp", "+0.175"),
                        ("SCR", "gamma_inv", "-0.494"), ("PCR", "gamma_inv", "-0.545"), ("CR_all", "FA", "-0.382"),
                        ("SCR", "FA", "-0.160")]:
        num(f"b3000 {col} {roi} r", G(3000, roi, col).r, q, 3, sign=q.startswith("+"))
    num("b1500 gamma PCR r", G(1500, "PCR", "gamma_inv").r, "-0.532", 3)
    num("b1500 FA CR_all r", G(1500, "CR_all", "FA").r, "-0.466", 3)
    w = g.pivot_table(index=["ROI", "col"], columns="shell", values="r")
    flip = w[np.sign(w[1500]) != np.sign(w[3000])]
    claim("5 of 70 cells change sign between shells", len(flip) == 5, f"computed {len(flip)}")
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

    section("Sex differences (Results, Table S4)")
    for shell, q in [(1500, 17), (3000, 9)]:
        k = int((sex[sex.shell == shell].q < 0.05).sum())
        claim(f"b{shell}: {q} of 70 cells dimorphic", k == q, f"computed {k}")
    s15 = sex[(sex.shell == 1500) & (sex.q < 0.05)]
    same = s15[np.sign(s15.rM) == np.sign(s15.rF)]
    other = s15[np.sign(s15.rM) != np.sign(s15.rF)]
    claim("13 same-sign dimorphic cells in the table", len(same) == 13, f"computed {len(same)}")
    claim("the other 4 dimorphic cells have |r| <= 0.06 in one sex",
          len(other) == 4 and bool((np.minimum(other.rM.abs(), other.rF.abs()).round(2) <= 0.06).all()),
          f"{len(other)} cells, min|r| {np.minimum(other.rM.abs(), other.rF.abs()).round(3).tolist()}")
    t4 = [("PR_aniso", "PCR", "+0.46", "+0.35", "2e-5"), ("gamma_1", "Body", "-0.09", "-0.27", "2e-3"),
          ("H_aniso", "PCR", "+0.33", "+0.20", "7e-3"), ("FA", "SCR", "-0.18", "-0.35", "7e-3"),
          ("CDCI", "PCR", "+0.45", "+0.34", "1e-2"), ("gamma_1", "Splenium", "-0.50", "-0.56", "1e-2"),
          ("gamma_avg", "Splenium", "-0.34", "-0.46", "1e-2"), ("PR_aniso", "CR_all", "+0.16", "+0.01", "2e-2"),
          ("H_SH", "SCR", "+0.31", "+0.18", "2e-2"), ("R_aniso", "SCR", "+0.33", "+0.22", "2e-2"),
          ("FA", "CR_all", "-0.42", "-0.52", "2e-2"), ("gamma_0", "Splenium", "-0.26", "-0.38", "3e-2"),
          ("gamma_avg", "Genu", "+0.19", "+0.04", "4e-2")]
    listed = set()
    for met, roi, rm, rf, qq in t4:
        x = sex[(sex.shell == 1500) & (sex.ROI == roi) & (sex.metric == met)].iloc[0]
        listed.add((roi, met))
        num(f"{met} {roi} r_M", x.rM, rm, sign=rm.startswith("+")); num(f"{met} {roi} r_F", x.rF, rf, sign=rf.startswith("+"))
        report(f"{met} {roi} q", f"{x.q:.0e}".replace("e-0", "e-"), qq)
    claim("Table S4 lists exactly the same-sign dimorphic cells", listed == set(zip(same.ROI, same.metric)))
    claim("largest dimorphic cell is PR_aniso in PCR", tuple(s15.sort_values("q").iloc[0][["metric", "ROI"]]) == ("PR_aniso", "PCR"))
    for met, roi, rm, rf in [("PR_aniso", "PCR", "+0.52", "+0.42"), ("CDCI", "SCR", "+0.27", "+0.12")]:
        x = sex[(sex.shell == 3000) & (sex.ROI == roi) & (sex.metric == met)].iloc[0]
        num(f"b3000 {met} {roi} r_M", x.rM, rm, sign=True); num(f"b3000 {met} {roi} r_F", x.rF, rf, sign=True)
    x = sex[(sex.shell == 1500)].iloc[0]
    claim("n = 586 men, 784 women", (int(x.nM), int(x.nF)) == (586, 784), f"computed {int(x.nM)}, {int(x.nF)}")

    simulations()
    cohort_extras(H)

    section("Spectrum-matched null, deep white matter (Supporting Information S3, Results)")
    # arrangement_null_v1.py (PLAN_arrangement_null_v1, job 798). keep_default_na: the part label "null" is not NaN.
    an = pd.read_csv(BASE / "reference_outputs" / "arrangement_null_age_v1.csv", keep_default_na=False)
    asum = pd.read_csv(BASE / "reference_outputs" / "arrangement_null_summary_v1.csv")

    def AN(shell, desc, part, adj, col="r"):
        return float(an[(an.shell == shell) & (an.desc == desc) & (an.part == part) & (an.adjust == adj)][col].iloc[0])

    s15 = asum[(asum.shell == 1500) & (asum.desc == "gamma_inv")].iloc[0]
    num("median gamma_avg, deep WM b1500", s15.obs_med, "0.528", 3)
    num("median spectrum-matched null, deep WM b1500", s15.null_med, "0.546", 3)
    claim("delta < 0 in every participant (gamma_avg, b1500)", s15.share_delta_pos == 0)
    b15 = asum[asum.shell == 1500]
    claim("below the null at every scale at b1500 (medians)", bool((b15.obs_med < b15.null_med).all()))
    m30 = asum[(asum.shell == 3000) & (asum.desc == "gamma_inv_scale1")].iloc[0]
    claim("medium scale at b3000 sits above its null", m30.obs_med > m30.null_med and m30.share_delta_pos > 0.5)
    ratio = s15.sd_null_montecarlo / s15.sd_null_between
    claim("Monte Carlo error about a tenth of the between-participant spread", 0.05 <= ratio <= 0.15, f"{ratio:.3f}")
    for part, adj, q in [("gamma", "covariates", "-0.50"), ("delta", "covariates", "-0.45"), ("delta", "noise", "-0.41"),
                         ("null", "covariates", "-0.30"), ("null", "noise", "-0.16"), ("gamma", "tensor2", "-0.06"),
                         ("delta", "tensor2", "-0.01")]:
        num(f"null analysis b1500 gamma_avg {part} | {adj}", AN(1500, "gamma_inv", part, adj), q)
    num("null analysis gamma_avg | tensor2 p", AN(1500, "gamma_inv", "gamma", "tensor2", "p"), "0.017", 3)
    num("null analysis delta | tensor2 p", AN(1500, "gamma_inv", "delta", "tensor2", "p"), "0.68")
    num("null analysis gamma_2 | tensor2, b1500", AN(1500, "gamma_inv_scale2", "gamma", "tensor2"), "-0.29")
    num("null analysis delta_2 | tensor2, b1500", AN(1500, "gamma_inv_scale2", "delta", "tensor2"), "-0.24")
    num("null analysis gamma_2 | tensor2, b3000", AN(3000, "gamma_inv_scale2", "gamma", "tensor2"), "-0.08")

    reg = H / "v1_regions_b1500.csv"
    if reg.exists():
        section("Cohort and participant-level numbers (Methods, Results, Discussion)")
        import robustness_motion_site as R
        D = pd.read_csv(reg)
        c = D[D.ROI == "CR_all"]
        claim("N = 1,370", len(c) == 1370, f"computed {len(c)}")
        claim("ages 36-90", (c.age.min(), c.age.max()) == (36, 90), f"computed {c.age.min()}-{c.age.max()}")
        num("mean age", c.age.mean(), "61.5", 1)
        pct("female (%)", (c.sexn == 0).mean(), "57")
        num("r(gamma, R_aniso) CR_all", np.corrcoef(c.gamma_inv, c.R_aniso)[0, 1], "-0.73")
        num("median coarse-scale gamma CR_all b1500", c.gamma_inv_scale0.median(), "0.517", 3)
        num("median b0 SNR CR_all", c.tsnr_b0.median(), "31", 0)
        num("noise power vs age CR_all", np.corrcoef(c.noisepow, c.age)[0, 1], "-0.47")
        mx = 0.0
        for shell in (1500, 3000):
            E = pd.read_csv(H / f"v1_regions_b{shell}.csv").rename(columns={"age": "Age"})
            for _, s in E.groupby("ROI"):
                for col in g.col.unique():
                    mx = max(mx, abs(np.corrcoef(s[col], s.Age)[0, 1] - R.partial_r(s, col, ["sexn"])[0]))
        claim("adjusting for sex changes every age r by < 0.03", mx < 0.03, f"max {mx:.3f}")
        E = pd.read_csv(reg)
        num("region-mean gamma across the cohort, min over 7 regions", E.gamma_inv.min(), "0.46")
        num("region-mean gamma across the cohort, max over 7 regions", E.gamma_inv.max(), "0.56")
    else:
        print(f"\n(participant-level tables not in {H}: cohort checks skipped)")

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else f'{len(FAILS)} CHECK(S) FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
