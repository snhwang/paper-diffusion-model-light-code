"""Generate the manuscript's numeric tables from the analysis outputs and check them against main.tex.

  Table 1  synthetic voxels           analysis/reference_outputs/synthetic_needlet.csv (synthetic_needlet.py)
  Table 2  registration reliability   v1_screen.csv                     (analysis/v1_analysis.py)
  Table 3  gamma after the tensor and band powers  v1_grid.csv, v1_condition.csv, v1_incremental.csv (v1_analysis.py), review_spectral_baseline_v1.csv (review_checks_v1.py)
  Table S4 sex dimorphism             v1_sex.csv                        (v1_analysis.py)
  Table S1 every descriptor adjusted for the second-order tensor, v1_condition.csv (supporting_information.tex)
  Table S2 symmetric comparison for age, v1_partition.csv (supporting_information.tex)
  Table S3 exploratory cognition screen, v1_phenotype_screen.csv (analysis/v1_phenotype_screen.py)

Each table body (the rows between \\midrule and \\bottomrule) is written to $MODELLIGHT_TABLES/<label>.tex
(default: tables/ in this repository). If the manuscript is found ($MODELLIGHT_TEX, default the sibling
paper-diffusion-model-light/nmrbiomed_submission/main.tex), every generated row is compared with the
manuscript row, ignoring whitespace, and the script exits non-zero on any difference.

Usage:
    MODELLIGHT_DATA=<dir holding HCP/> python figure_scripts/build_tables.py
    python figure_scripts/build_tables.py --reference    # the committed aggregate outputs
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
REF = REPO / "analysis" / "reference_outputs"
TEX = Path(os.environ.get("MODELLIGHT_TEX", REPO.parent / "paper-diffusion-model-light" / "nmrbiomed_submission" / "main.tex"))
SI = Path(os.environ.get("MODELLIGHT_SI", TEX.with_name("supporting_information.tex")))
OUTDIR = Path(os.environ.get("MODELLIGHT_TABLES", REPO / "tables"))
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
ROI_TEX = {r: ("CR" if r == "CR_all" else r) for r in ROIS}   # CR = whole corona radiata
SCREEN_NAME = {"Genu": "GCC", "Body": "BCC", "Splenium": "SCC"}
METRIC_TEX = {"FA": "FA", "R_aniso": r"$R_{\mathrm{aniso}}$", "H_SH": r"$H_{\mathrm{SH}}$",
              "H_aniso": r"$H_{\mathrm{aniso}}$", "CDCI": r"$\CDCISH$", "PR_aniso": r"$\mathrm{PR}_{\mathrm{aniso}}$",
              "gamma_avg": r"$\gamma_{\mathrm{avg}}$", "gamma_0": r"$\gamma_0$", "gamma_1": r"$\gamma_1$",
              "gamma_2": r"$\gamma_2$"}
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
    s = pd.read_csv(REF / "synthetic_needlet.csv").set_index(["b", "case"])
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
    s = pd.read_csv(H / "v1_screen.csv").set_index("tract")
    out = []
    for roi in ROIS:
        x = s.loc[SCREEN_NAME.get(roi, roi)]
        nv = f"{int(round(x.nvox_median)):,}".replace(",", "{,}")
        out.append(row(ROI_TEX[roi], nv, *[f"${x[f'r_{c}']:.2f}$" for c in ("FA", "R_aniso", "H_SH_bp", "gamma_inv")]))
    return out


def table_beyondspread(H):
    g = pd.read_csv(H / "v1_grid.csv"); c = pd.read_csv(H / "v1_condition.csv"); i = pd.read_csv(H / "v1_incremental.csv")
    # r_BP: three band-power summaries to second order (analysis/review_checks_v1.py, PLAN_review_checks_v1, 2026-11-28).
    # It replaced r_RISH (R_aniso and H_SH only). The output is aggregate, so it is read from reference_outputs in both modes.
    b = pd.read_csv(REF / "review_spectral_baseline_v1.csv")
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
              ("PR_aniso_bp", r"$\mathrm{PR}_{\mathrm{aniso}}$"), ("gamma_inv", r"$\gamma_{\mathrm{avg}}$"),
              ("gamma_inv_scale0", r"$\gamma_0$"), ("gamma_inv_scale1", r"$\gamma_1$"),
              ("gamma_inv_scale2", r"$\gamma_2$"), ("Ege4_frac", r"$E_{\ell\geq4}/E_{\mathrm{aniso}}$")]


def table_condgrid(H, shell):
    """Table S1: every descriptor's age partial r after adjusting for the second-order tensor. * BH-FDR q < 0.05."""
    c = pd.read_csv(H / "v1_condition.csv")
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
    p = pd.read_csv(H / "v1_partition.csv")
    p = p[p.shell == shell].set_index("ROI")
    cols = ["alone_FA", "alone_MD", "alone_gamma_avg", "marginal_tensor", "marginal_gamma", "shared",
            "unique_tensor", "unique_gamma"]
    return [row(ROI_TEX[r], *[f"${f3(p.loc[r, c])}$" for c in cols]) for r in ROIS]


PHENO_ORDER = ["Tlbx total", "Tlbx fluid", "Tlbx crystallized", "Tlbx processing speed", "Tlbx working memory",
               "MoCA", "RAVLT immediate", "log Trail B"]
PHENO_TEX = {"Tlbx total": "NIH Toolbox total", "Tlbx fluid": "NIH Toolbox fluid",
             "Tlbx crystallized": "NIH Toolbox crystallized", "Tlbx processing speed": "Processing speed",
             "Tlbx working memory": "Working memory", "MoCA": "MoCA", "RAVLT immediate": "RAVLT immediate",
             "log Trail B": "Trail Making B (log)"}


def table_pheno(H):
    """Table S3: exploratory cognition screen at b = 1500. Largest gain over the seven regions, and the number
    of regions with BH-FDR q < 0.05."""
    s = pd.read_csv(H / "v1_phenotype_screen.csv")
    s = s[(s.shell == 1500) & ~s.plasma]
    out = []
    for o in PHENO_ORDER:
        x = s[s.outcome == o]
        cells = [f"{int(x.n.max()):,}".replace(",", "{,}")]
        for col, q in (("alone_FA", "q_alone_FA"), ("alone_MD", None), ("alone_gamma_avg", "q_alone_gamma_avg"),
                       ("unique_gamma", "q_unique_gamma")):
            cells.append(f"${f3(x[col].max())}$")
            if q:
                cells.append(f"{int((x[q] < 0.05).sum())}")
        out.append(row(PHENO_TEX[o], *cells))
    return out


def qtex(q):
    m, e = f"{q:.0e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def table_sex(H):
    s = pd.read_csv(H / "v1_sex.csv")
    s = s[(s.shell == 1500) & (s.q < 0.05)]
    s = s[np.sign(s.rM) == np.sign(s.rF)].sort_values(["q", "metric", "ROI"])
    return [row(METRIC_TEX[x.metric], ROI_TEX[x.ROI], r2(x.rM), r2(x.rF), qtex(x.q)) for x in s.itertuples()]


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
              "tab:beyondspread": table_beyondspread(H), "tab:sex_dimorphism": table_sex(H),
              "tab:S1_b1500": table_condgrid(H, 1500), "tab:S1_b3000": table_condgrid(H, 3000),
              "tab:S2_b1500": table_partition(H, 1500), "tab:S2_b3000": table_partition(H, 3000),
              "tab:S3": table_pheno(H)}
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
