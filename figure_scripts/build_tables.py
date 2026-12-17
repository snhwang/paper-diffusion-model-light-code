"""Generate the manuscript's numeric tables from the analysis outputs and check them against main.tex.

  Table 1  synthetic voxels           analysis/reference_outputs/synthetic_needlet.csv (synthetic_needlet.py)
  Table 2  registration reliability   v1_screen.csv                     (analysis/v1_analysis.py)
  Table 3  gamma after the tensor and band powers  v1_grid.csv, v1_condition.csv, v1_incremental.csv (v1_analysis.py), review_spectral_baseline_v1.csv (review_checks_v1.py)
  Table S1 every descriptor adjusted for the second-order tensor, v1_condition.csv (supporting_information.tex)
  Table S2 symmetric comparison for age, v1_partition.csv (supporting_information.tex)
The cognition screen and sex-stratified tables left the paper and this repository on 2026-12-05.

Each table body (the rows between \\midrule and \\bottomrule) is written to $MODELLIGHT_TABLES/<label>.tex
(default: tables/ in this repository). If the manuscript is found ($MODELLIGHT_TEX, default the sibling
paper-diffusion-model-light/nmrbiomed_submission/main.tex), every generated row is compared with the
manuscript row, ignoring whitespace, and the script exits non-zero on any difference.

Usage:
    MODELLIGHT_DATA=<dir holding HCP/> python figure_scripts/build_tables.py
    python figure_scripts/build_tables.py --reference    # the committed aggregate outputs
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): input names and the gamma scales come from
paper_setting.py. MODELLIGHT_COHORT=v2 (default) reads the v2_ files (standard needlets at B = 2.5, gamma_1 and
gamma_2 only, since scale 0 holds l = 2 alone) and writes the table bodies to tables/v2/. MODELLIGHT_COHORT=v1 reads
the v1 files and writes to tables/, as before.
K mode (MODELLIGHT_MEASURE=K, PLAN_kurtosis_v1.md step 8, sha256 908ffa32, approved by Scott 2026-12-10, D1 = NK):
the inputs are the v2k_ files, whose gamma columns hold the needlet kurtosis, the row labels are NK, NK_1 and NK_2,
and the bodies go to tables/v2k/. Table 1's last column (n_lobes_eff = 1/(1 - gamma_avg)) is already NK.
2026-12-15: SI Table S5 (tab:S5_b1500, tab:S5_b3000), the within-person rates of PLAN_longitudinal_nk_v1 (59bcff47,
jobs 2088 and 2161), read from analysis/reference_outputs/longitudinal_nk_v1_rates.csv (aggregates).
2026-12-16: SI Table S6 (tab:S6_age, tab:S6_spline), the checks on the age term of the within-person rate and the
spline rates of PLAN_within_person_age_v1 (a83a95ae, job 2253), read from
analysis/reference_outputs/within_person_age_v1_checks.csv and within_person_age_v1_shape.csv (aggregates).
2026-12-17: SI Table S6 part (c) (tab:S6_diff), the differences of the spline's yearly rate between 45, 60 and 75
with simultaneous 95% intervals, and the curvature p, under each check and with three and five knots, from
PLAN_within_person_age_v2 (1702169c, job 2269), read from analysis/reference_outputs/within_person_age_v2_contrasts.csv
(aggregates). Parts (a) and (b) are unchanged: the v2 main fit reproduces v1's spline exactly (job 2269, check 6)."""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402  (Stage C step C4: file names and gamma scales)
REF = REPO / "analysis" / "reference_outputs"
TEX = Path(os.environ.get("MODELLIGHT_TEX", REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / "main.tex"))
SI = Path(os.environ.get("MODELLIGHT_SI", TEX.with_name("supporting_information.tex")))
OUTDIR = Path(os.environ.get("MODELLIGHT_TABLES", REPO / "tables" if PS.TAG == "v1" else
                             REPO / "tables" / ("v2k" if PS.MEASURE == "K" else "v2")))
KMODE = PS.MEASURE == "K"
G_SUM = r"$\mathrm{NK}$" if KMODE else r"$\gamma_{\mathrm{avg}}$"


def g_scale(j):
    return rf"$\mathrm{{NK}}_{{{j}}}$" if KMODE else rf"$\gamma_{j}$"
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
ROI_TEX = {r: ("CR" if r == "CR_all" else r) for r in ROIS}   # CR = whole corona radiata
SCREEN_NAME = {"Genu": "GCC", "Body": "BCC", "Splenium": "SCC"}
METRIC_TEX = {"FA": "FA", "R_aniso": r"$R_{\mathrm{aniso}}$", "H_SH": r"$H_{\mathrm{SH}}$",
              "H_aniso": r"$H_{\mathrm{aniso}}$", "CDCI": r"$\CDCISH$", "PR_aniso": r"$\mathrm{PR}_{\mathrm{aniso}}$",
              "gamma_avg": G_SUM, "gamma_0": g_scale(0), "gamma_1": g_scale(1), "gamma_2": g_scale(2)}
SYNTH = [("isotropic", "isotropic"), ("single fiber, weak", "single fiber (weak)"),
         ("single fiber, strong", "single fiber (strong)"), ("dispersed fiber", "dispersed fiber"),
         ("planar (oblate)", "planar (oblate)"),
         ("crossing 60 deg", r"crossing $60^\circ$"), ("crossing 90 deg", r"crossing $90^\circ$"),
         ("three-way crossing", "three-way crossing")]


def row(*cells):
    return " & ".join(cells) + r" \\"


def r2(x):
    return f"${x:+.2f}$"


def table_synthvox():
    s = pd.read_csv(REF / PS.name("synthetic_needlet.csv")).set_index(["b", "case"])
    out = []
    for case, label in SYNTH:
        a, b = s.loc[(1500, case)], s.loc[(3000, case)]
        if np.isnan(a.Ege4_frac):
            out.append(row(label, f"{a.FA:.2f}", f"{a.CV_D:.2f}", "--", "--", "--"))
        else:
            out.append(row(label, f"{a.FA:.2f}", f"{a.CV_D:.2f}", f"{a.Ege4_frac:.2f}", f"{b.Ege4_frac:.2f}",
                           f"{a.n_lobes_eff:.1f}"))
    return out


def table_reliability(H):
    s = pd.read_csv(H / PS.name("v1_screen.csv")).set_index("tract")
    out = []
    for roi in ROIS:
        x = s.loc[SCREEN_NAME.get(roi, roi)]
        nv = f"{int(round(x.nvox_median)):,}".replace(",", "{,}")
        out.append(row(ROI_TEX[roi], nv, *[f"${x[f'r_{c}']:.2f}$" for c in ("FA", "R_aniso", "H_SH_bp", "gamma_inv")]))
    return out


def table_beyondspread(H):
    g = pd.read_csv(H / PS.name("v1_grid.csv")); c = pd.read_csv(H / PS.name("v1_condition.csv")); i = pd.read_csv(H / PS.name("v1_incremental.csv"))
    # r_BP: three band-power summaries to second order (analysis/review_checks_v1.py, PLAN_review_checks_v1, 2026-11-28).
    # It replaced r_RISH (R_aniso and H_SH only). The output is aggregate, so it is read from reference_outputs in both modes.
    b = pd.read_csv(REF / PS.name("review_spectral_baseline_v1.csv"))
    out = []
    for roi in ROIS:
        cells = [ROI_TEX[roi]]
        for shell in (1500, 3000):
            gr = g[(g.shell == shell) & (g.ROI == roi) & (g.col == "gamma_inv")].iloc[0]
            cr = c[(c.shell == shell) & (c.ROI == roi) & (c.col == "gamma_inv")].iloc[0]
            br = b[(b.shell == shell) & (b.ROI == roi) & (b.desc == "gamma_inv")].iloc[0]
            ir = i[(i.shell == shell) & (i.ROI == roi)].iloc[0]
            cells += [r2(gr.r), r2(cr.r_cond), r2(br.r_S3), f"${ir.d:.3f}$"]
        out.append(row(*cells))
    return out


COND_ORDER = [("R_aniso", r"$R_{\mathrm{aniso}}$"), ("H_SH_bp", r"$H_{\mathrm{SH}}$"),
              ("H_aniso_bp", r"$H_{\mathrm{aniso}}$"), ("CDCI_bp", r"$\CDCISH$"),
              ("PR_aniso_bp", r"$\mathrm{PR}_{\mathrm{aniso}}$"), ("gamma_inv", G_SUM),
              ] + [(f"gamma_inv_scale{j}", g_scale(j)) for j in PS.SCALES] + [
              ("Ege4_frac", r"$E_{\ell\geq4}/E_{\mathrm{aniso}}$")]


def table_condgrid(H, shell):
    """Table S1: every descriptor's age partial r after adjusting for the second-order tensor. * BH-FDR q < 0.05."""
    c = pd.read_csv(H / PS.name("v1_condition.csv"))
    c = c[c.shell == shell]
    out = []
    for col, label in COND_ORDER:
        cells = []
        for roi in ROIS:
            x = c[(c.ROI == roi) & (c.col == col)].iloc[0]
            cells.append(f"${x.r_cond:+.2f}" + ("^{*}$" if x.q_cond < 0.05 else "$"))
        out.append(row(label, *cells))
    return out


def f3(x):
    s = f"{x:.3f}"
    return "0.000" if s == "-0.000" else s


def table_partition(H, shell):
    """Table S2: symmetric comparison for age (cross-validated R^2 gained over the covariates)."""
    p = pd.read_csv(H / PS.name("v1_partition.csv"))
    p = p[p.shell == shell].set_index("ROI")
    cols = ["alone_FA", "alone_MD", "alone_gamma_avg", "marginal_tensor", "marginal_gamma", "shared",
            "unique_tensor", "unique_gamma"]
    return [row(ROI_TEX[r], *[f"${f3(p.loc[r, c])}$" for c in cols]) for r in ROIS]


WP_ORDER = [("NK", G_SUM), ("NK1", g_scale(1)), ("NK2", g_scale(2)), ("FA", "FA"), ("MD", "MD"),
            ("R_aniso", METRIC_TEX["R_aniso"]), ("H_SH", METRIC_TEX["H_SH"])]


def table_within(shell):
    """SI Table S5: within-person rate (model A), cross-sectional slope, their ratio, and the rate with each visit's
    tensor terms (model T, NK measures only), in percent of the first-visit mean per year."""
    L = pd.read_csv(REF / "longitudinal_nk_v1_rates.csv")
    L = L[L.shell == shell]

    def ci(a, lo, hi, f):
        return f"${a:{f}}$ [${lo:{f}}$, ${hi:{f}}$]"
    out = []
    for roi in ("SCR", "CR_all"):
        for m, lab in WP_ORDER:
            a = L[(L.ROI == roi) & (L.metric == m) & (L.model == "A")].iloc[0]
            t = L[(L.ROI == roi) & (L.metric == m) & (L.model == "T")]
            tcell = ci(t.rate_pct.iloc[0], t.ci_lo_pct.iloc[0], t.ci_hi_pct.iloc[0], "+.3f") if len(t) else "--"
            out.append(row(ROI_TEX[roi], lab, ci(a.rate_pct, a.ci_lo_pct, a.ci_hi_pct, "+.3f"), f"${a.cross_pct:+.3f}$",
                           ci(a.ratio, a.ratio_lo, a.ratio_hi, ".2f"), tcell))
    return out


WA_CHECKS = [("0 model B", "All visits"), ("1 era", "Protocol indicator"), ("2 HCP-A only", "HCP-Aging visits only"),
             ("3 site", "Time by site"), ("4 noise", "Noise power"), ("5 scanner unchanged", "Scanner unchanged")]


def ptex(p):
    """A p value as the paper writes it, two significant figures, with a power of ten below 0.001."""
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"${p:.2g}$"


def ci3(a, lo, hi):
    return f"${a:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"


def table_within_age():
    """SI Table S6, SCR at b = 1500. (a) The straight-line age term of the within-person rate (percent of the
    first-visit mean per year, per decade of age at the first visit) under each check. (b) The rates at 45, 60 and 75
    along the spline (model S) and the Wald p of the spline against the straight line."""
    C = pd.read_csv(REF / "within_person_age_v1_checks.csv", float_precision="round_trip")
    S = pd.read_csv(REF / "within_person_age_v1_shape.csv", float_precision="round_trip")
    assert set(C.shell) == {1500} and set(C.ROI) == {"SCR"} and set(S.shell) == {1500} and set(S.ROI) == {"SCR"}
    a, b = [], []
    for m, lab in (("NK", G_SUM), ("FA", "FA")):
        for key, name in WA_CHECKS:
            r = C[(C.metric == m) & (C.check == key)].iloc[0]
            a.append(row(lab, name, str(int(r.n_participants)), ci3(r.age_term_pct, r.age_lo_pct, r.age_hi_pct),
                         ptex(r.age_p), ptex(r.p_sites_differ) if key == "3 site" else "--"))
        s = S[(S.metric == m) & (S.model == "S")].set_index("age")
        b.append(row(lab, *[ci3(s.loc[x, "rate_pct"], s.loc[x, "ci_lo_pct"], s.loc[x, "ci_hi_pct"])
                            for x in (45.0, 60.0, 75.0)], ptex(s.p_nonlin.iloc[0])))
    return a, b


WD_FITS = [("main", "All visits"), ("1 era", "Protocol indicator"), ("2 HCP-A only", "HCP-Aging visits only"),
           ("3 site", "Time by site"), ("4 noise", "Noise power"), ("5 scanner unchanged", "Scanner unchanged"),
           ("3 knots", "Three knots"), ("5 knots", "Five knots")]


def table_within_age_diff():
    """SI Table S6 (c), SCR at b = 1500. The spline's yearly rate at 60 minus 45, 75 minus 60 and 75 minus 45
    (percent of the first-visit mean per year), with 95% intervals that hold jointly for the three (single-step
    max-|z|), and the Wald p of the spline against the straight line, under each check and knot count."""
    D = pd.read_csv(REF / "within_person_age_v2_contrasts.csv", float_precision="round_trip")
    assert set(D.shell) == {1500} and set(D.ROI) == {"SCR"} and len(D) == 16
    out = []
    for m, lab in (("NK", G_SUM), ("FA", "FA")):
        for key, name in WD_FITS:
            r = D[(D.metric == m) & (D.fit == key)].iloc[0]
            out.append(row(lab, name, str(int(r.n_participants)),
                           *[ci3(r[f"{d}_pct"], r[f"{d}_lo_pct"], r[f"{d}_hi_pct"]) for d in ("d60_45", "d75_60", "d75_45")],
                           ptex(r.p_nonlin)))
    return out


def manuscript_rows(tex, label):
    i = tex.index(f"\\label{{{label}}}")
    a = tex.index("\\midrule", i) + len("\\midrule"); b = tex.index("\\bottomrule", a)
    return [ln.strip() for ln in tex[a:b].strip().splitlines() if ln.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"))
    ap.add_argument("--reference", action="store_true", help="use analysis/reference_outputs/")
    a = ap.parse_args()
    H = REF if a.reference else Path(a.dir)
    tables = {"tab:synthvox": table_synthvox(), "tab:reliability": table_reliability(H),
              "tab:beyondspread": table_beyondspread(H),
              "tab:S1_b1500": table_condgrid(H, 1500), "tab:S1_b3000": table_condgrid(H, 3000),
              "tab:S2_b1500": table_partition(H, 1500), "tab:S2_b3000": table_partition(H, 3000),
              "tab:S5_b1500": table_within(1500), "tab:S5_b3000": table_within(3000)}
    tables["tab:S6_age"], tables["tab:S6_spline"] = table_within_age()
    tables["tab:S6_diff"] = table_within_age_diff()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for label, rows in tables.items():
        (OUTDIR / f"{label.split(':')[1]}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {len(tables)} table bodies to {OUTDIR}")
    if not TEX.exists():
        print(f"(manuscript not found at {TEX}: comparison skipped)")
        return
    docs = [TEX.read_text(encoding="utf-8")] + ([SI.read_text(encoding="utf-8")] if SI.exists() else [])
    bad = 0
    for label, rows in tables.items():
        found = [d for d in docs if "\\label{" + label + "}" in d]
        if not found:
            print(f"  [MISS] {label}: not found in the manuscript or supporting information")
            bad += 1
            continue
        ms = manuscript_rows(found[0], label)
        diffs = [(k, g, m) for k, (g, m) in enumerate(zip(rows, ms)) if norm(g) != norm(m)]
        if len(rows) != len(ms):
            diffs.append((-1, f"{len(rows)} generated rows", f"{len(ms)} manuscript rows"))
        print(f"  [{' OK ' if not diffs else 'DIFF'}] {label}: {len(rows)} rows")
        for k, g, m in diffs:
            print(f"      row {k}\n        generated:  {g}\n        manuscript: {m}")
        bad += len(diffs)
    print("ALL TABLES MATCH" if not bad else f"{bad} ROW(S) DIFFER")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
