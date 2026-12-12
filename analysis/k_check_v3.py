"""Checks (b) and (c) of PLAN_kurtosis_v1.md (paper repo, sha256 908ffa32, approved by Scott 2026-12-10) over every
output of the K-mode run (MODELLIGHT_MEASURE=K, needlet kurtosis NK = 1/(1 - gamma)).

(b) Each v2k_ output is paired with its stored gamma-mode file. Rows are matched on the key columns. Every cell that
    does not involve gamma must equal the stored value (relative 1e-12, NaN equal to NaN), and the two files must hold
    the same keys. A cell involves gamma when its row names a gamma column (gamma_inv, gamma_inv_scale1/2, gamma_avg,
    gamma_1, gamma_2, gamma, or a label that starts with one of these), when its column name holds "gamma", or when
    its column is listed for that file (columns computed from gamma together with other measures, such as a
    cross-validated gain with gamma in the model, or q values that BH computes over a family holding gamma cells).
    Any other difference stops the script (exit 3).
(c) Reported, not a stop: the four pre-specified primaries and each per-scale age r, NK beside gamma.

Reads only aggregate outputs (reference_outputs/ and the three aggregate files in diffusion/HCP). Writes
reference_outputs/v2k_vs_v2_check_v3.csv (one row per file: rows, cells compared, cells allowed to differ, largest
relative difference among the checked cells, status). Prints no participant IDs (the inputs hold none).
v3 (2026-12-11, Work PM DECISIONS_LOG 12/11 00:53) differs from v2 in three ways, all after v2 stopped the run:
  - aging_sim_combined_check may move in every row (it simulates the fitted weights that aging_sim_fit may move)
  - noise_injection_summary is tested at 1e-10 relative, not 1e-12. diag_noise_rerun_v1 (ec3ad43d, 12/11 01:07)
    found that a gamma-mode rerun at f222a4d equals the v2k file in every cell outside gamma and differs from the
    stored v2 file by up to 1.7e-12, so the stored values are not reproduced to 1e-12 by the same computation
  - every cell let through by these two changes (above 1e-12 and outside gamma) is listed in
    reference_outputs/v2k_vs_v2_check_v3_cells.csv and printed, with both values and the reason
Usage: MODELLIGHT_DATA=<dir holding HCP/> python k_check_v3.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REF = BASE / "reference_outputs"
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
OUT = REF / "v2k_vs_v2_check_v3.csv"
GAMMA = ("gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2", "gamma_avg", "gamma_1", "gamma_2", "gamma")
TOL = 1e-12
TOL_FILE = {"noise_injection_summary": 1e-10}               # v3, see the docstring
V3_EXTRA = {"aging_sim_combined_check": ["direct_rel_change_pct", "linear_fit_pct"]}
CELLS_OUT = REF / "v2k_vs_v2_check_v3_cells.csv"
LET = []                                                    # cells let through by the v3 changes
QCOLS = ["q", "q_cond", "q_bh", "q_by", "pass_bh", "pass_by"]

# file stem -> (where, stored gamma-mode name, K-mode name, key columns, extra columns allowed to differ in every row)
F = [
    ("grid", REF, "v2_grid.csv", "v2k_grid.csv", ["shell", "ROI", "metric", "col"], ["q"]),
    ("condition", REF, "v2_condition.csv", "v2k_condition.csv", ["shell", "ROI", "col"], ["q_cond"]),
    ("incremental", REF, "v2_incremental.csv", "v2k_incremental.csv", ["shell", "ROI"], ["cvR2_org", "d", "p"]),
    ("partition", REF, "v2_partition.csv", "v2k_partition.csv", ["shell", "ROI"],
     ["both", "unique_tensor", "shared"]),
    ("bands", REF, "v2_bands.csv", "v2k_bands.csv", ["shell", "ROI"], []),
    ("age_slopes", REF, "v2_age_slopes.csv", "v2k_age_slopes.csv", ["shell", "ROI", "metric"], []),
    ("sex", REF, "v2_sex.csv", "v2k_sex.csv", ["shell", "ROI", "metric"], ["q"]),
    ("screen", REF, "v2_screen.csv", "v2k_screen.csv", ["tract"], []),
    ("entropy_share", REF, "v2_entropy_share.csv", "v2k_entropy_share.csv", ["shell", "ROI"], []),
    ("by_sensitivity", REF, "v2_by_sensitivity_v1.csv", "v2k_by_sensitivity_v1.csv",
     ["shell", "family", "ROI", "metric"], QCOLS),
    ("check_partial_p_ols", REF, "v2_check_partial_p_ols.csv", "v2k_check_partial_p_ols.csv",
     ["shell", "ROI", "col", "design"], []),
    ("review_cv_gain", REF, "v2_review_cv_gain_v1.csv", "v2k_review_cv_gain_v1.csv", ["shell", "ROI"],
     ["cv_r2_aug", "d_r2", "d_r2_lo", "d_r2_hi", "mae_aug_years", "d_mae_years", "d_mae_lo", "d_mae_hi"]),
    ("review_spectral_baseline", REF, "v2_review_spectral_baseline_v1.csv", "v2k_review_spectral_baseline_v1.csv",
     ["shell", "ROI", "desc"], []),
    ("noise_injection_summary", HCP, "v2_noise_injection_summary.csv", "v2k_noise_injection_summary.csv",
     ["model", "shell", "region", "descriptor"], []),
    ("review_checks", HCP, "v2_review_checks.csv", "v2k_review_checks.csv", ["shell", "ROI"],
     ["rT_gamma_all", "rT_gamma_standard", "rT_gamma_noisecov", "rT_gamma_noisecorr"]),
    ("cohort_counts", HCP, "v2_cohort_counts.csv", "v2k_cohort_counts.csv", ["item"], []),
    ("noise_model_check", REF, "v2_noise_model_check.csv", "v2k_noise_model_check.csv",
     ["model", "shell", "ROI", "desc"], []),
    ("noise_model_calibration", REF, "v2_noise_model_calibration.csv", "v2k_noise_model_calibration.csv",
     ["b", "arch", "true_n", "model", "desc"], []),
    ("arrangement_null_summary", REF, "arrangement_null_summary_v2.csv", "v2k_arrangement_null_summary.csv",
     ["shell", "desc"], []),
    ("arrangement_null_age", REF, "arrangement_null_age_v2.csv", "v2k_arrangement_null_age.csv",
     ["shell", "desc", "part", "adjust"], []),
    ("bsweep_synthetic", REF, "bsweep_synthetic_v1.csv", "v2k_bsweep_synthetic_v1.csv",
     ["shell", "candidate", "quantity"], ["value"]),
    ("bsweep_screen_summary", REF, "bsweep_screen_summary_v1.csv", "v2k_bsweep_screen_summary_v1.csv",
     ["shell", "candidate", "region", "quantity"], ["value"]),
    ("synthetic_needlet", REF, "v2_synthetic_needlet.csv", "v2k_synthetic_needlet.csv", ["b", "case"], []),
    ("dispersion_sim_aniso", REF, "v2_dispersion_sim_aniso.csv", "v2k_dispersion_sim_aniso.csv", ["param"], []),
    ("dispersion_sim_cross", REF, "v2_dispersion_sim_cross.csv", "v2k_dispersion_sim_cross.csv", ["param"], []),
    ("dispersion_sim_disp", REF, "v2_dispersion_sim_disp.csv", "v2k_dispersion_sim_disp.csv", ["param"], []),
    ("gamma_fixed_spectrum", REF, "v2_gamma_fixed_spectrum.csv", "v2k_gamma_fixed_spectrum.csv", ["rank"], []),
    ("crossing_count_sim", REF, "v2_crossing_count_sim.csv", "v2k_crossing_count_sim.csv",
     ["b", "K", "arrangement", "noise", "rep"], []),
    ("rotation_invariance_sim", REF, "v2_rotation_invariance_sim.csv", "v2k_rotation_invariance_sim.csv", ["deg"], []),
    ("schwab_eigen_fixed_spectrum", REF, "v2_schwab_eigen_fixed_spectrum.csv", "v2k_schwab_eigen_fixed_spectrum.csv",
     ["rank"], []),
    ("aging_sim_diffusivity", REF, "v2_aging_sim_diffusivity.csv", "v2k_aging_sim_diffusivity.csv",
     ["b", "arch", "snr", "c"], []),
    ("aging_sim_slopes", REF, "v2_aging_sim_slopes.csv", "v2k_aging_sim_slopes.csv", ["b", "arch", "snr"], []),
    ("aging_sim_jacobian", REF, "v2_aging_sim_jacobian.csv", "v2k_aging_sim_jacobian.csv",
     ["b", "noise", "arch", "change", "desc"], []),
    # the mechanism fit uses every descriptor's slope at once, so every fitted value and weight may move
    ("aging_sim_fit", REF, "v2_aging_sim_fit.csv", "v2k_aging_sim_fit.csv", ["b", "ROI", "noise", "without"],
     ["fit_FA", "fit_MD", "fit_R_aniso", "fit_H_SH", "rms_rel_error", "w_diffusivity", "w_radial", "w_axial",
      "w_dispersion", "w_free water", "w_crossing loss", "w_SNR rise (fixed)"]),
    # v3 (2026-12-11): the combined check simulates the fitted weights above, so every one of its cells may move too.
    # v2 listed nothing here and stopped on the FA, MD, R_aniso and H_SH rows (run_kurtosis_v1, 00:49:12).
    ("aging_sim_combined_check", REF, "v2_aging_sim_combined_check.csv", "v2k_aging_sim_combined_check.csv",
     ["b", "desc"], ["direct_rel_change_pct", "linear_fit_pct"]),
]
# The three files above whose rows are keyed by a fixed-spectrum rank keep the same ranks under NK, a monotone map.


def gamma_label(v):
    s = str(v)
    return any(s == g or s.startswith(g + " ") or s.startswith(g + "|") for g in GAMMA)


def compare(stem, where, old, new, keys, extra):
    a, b = where / old, where / new
    if not b.exists():
        return dict(file=stem, status="MISSING v2k", rows=0, cells=0, allowed=0, max_rel=np.nan)
    A = pd.read_csv(a, low_memory=False)
    Bf = pd.read_csv(b, low_memory=False)
    for k in keys:                                        # string keys so 1500 and 1500.0 match
        A[k] = A[k].astype(str)
        Bf[k] = Bf[k].astype(str)
    if A.duplicated(keys).any() or Bf.duplicated(keys).any():
        return dict(file=stem, status="DUPLICATE KEYS", rows=len(A), cells=0, allowed=0, max_rel=np.nan)
    if list(A.columns) != list(Bf.columns):
        return dict(file=stem, status="COLUMNS DIFFER", rows=len(A), cells=0, allowed=0, max_rel=np.nan)
    ka, kb = set(map(tuple, A[keys].values)), set(map(tuple, Bf[keys].values))
    if ka != kb:
        if extra == ["value"]:                            # B sweep files: every value comes from gamma, the
            return dict(file=stem, status="OK (keys differ, every cell from gamma)", rows=len(Bf), cells=0,
                        allowed=len(Bf), max_rel=np.nan)  # tie set may change its rows
        return dict(file=stem, status="KEYS DIFFER", rows=len(A), cells=0, allowed=0, max_rel=np.nan)
    M = A.merge(Bf, on=keys, suffixes=("_a", "_b"))
    grow = M[keys].apply(lambda r: any(gamma_label(v) for v in r), axis=1).to_numpy()
    worst, cells, allowed, bad = 0.0, 0, 0, []
    tol = TOL_FILE.get(stem, TOL)
    v3cols = V3_EXTRA.get(stem, [])
    for c in [c for c in A.columns if c not in keys]:
        x, y = M[f"{c}_a"], M[f"{c}_b"]
        ok_col = ("gamma" in c) or (c in extra)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            rel = np.where(both_nan, 0.0, np.abs(xv - yv) / np.maximum(np.abs(xv), 1e-300))
            rel = np.where(np.isnan(rel), np.inf, rel)
            diff = rel > tol
        else:
            rel = np.zeros(len(M))
            diff = (x.astype(str) != y.astype(str)).to_numpy()
        free = grow | ok_col
        cells += int((~free).sum())
        allowed += int(free.sum())
        if (~free).any():
            worst = max(worst, float(np.max(rel[~free])) if np.isfinite(rel[~free]).all() else np.inf)
        if (diff & ~free).any():
            bad.append(f"{c} ({int((diff & ~free).sum())} cells)")
        old_free = grow | ("gamma" in c) | ((c in extra) and (c not in v3cols))      # the v2 rules
        let = (rel > TOL) & ~old_free & ~(diff & ~free)
        for i in np.flatnonzero(let):
            LET.append(dict(file=stem, key="; ".join(f"{k}={M[k].iloc[i]}" for k in keys), column=c,
                            v2=x.iloc[i], v2k=y.iloc[i], rel=float(rel[i]),
                            reason="v3 allowance: simulates the fitted weights" if c in v3cols
                            else f"tolerance {tol:g}: run-to-run floating point (diag 12/11 01:07)"))
    return dict(file=stem, status="OK" if not bad else "DIFF: " + ", ".join(bad), rows=len(M), cells=cells,
                allowed=allowed, max_rel=worst)


def report_c():
    """Check (c): primaries and per-scale age r, NK beside gamma (reported only)."""
    g, k = pd.read_csv(REF / "v2_grid.csv"), pd.read_csv(REF / "v2k_grid.csv")
    m = g.merge(k, on=["shell", "ROI", "metric", "col"], suffixes=("_gamma", "_NK"))
    prim = [("R_aniso", "CR_all"), ("H_SH_bp", "CR_all"), ("gamma_inv", "CR_all"), ("gamma_inv", "SCR")]
    print("\ncheck (c), the four primaries at b=1500, full covariates (reported, not a stop)")
    for col, roi in prim:
        x = m[(m.shell == 1500) & (m.col == col) & (m.ROI == roi)].iloc[0]
        print(f"  {col:12s} {roi:7s} r gamma-mode {x.r_gamma:+.4f}  K-mode {x.r_NK:+.4f}  p K-mode {x.p_NK:.2e} "
              f"(Bonferroni {min(1, 4 * x.p_NK):.1e})")
    s = m[m.col.isin(["gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2"])]
    d = (s.r_NK - s.r_gamma)
    print(f"  {len(s)} gamma cells: largest |r_NK - r_gamma| {d.abs().max():.4f}, sign changes "
          f"{int((np.sign(s.r_NK) != np.sign(s.r_gamma)).sum())}, q<0.05 gamma-mode {int((s.q_gamma < 0.05).sum())}, "
          f"K-mode {int((s.q_NK < 0.05).sum())}")
    for shell in (1500, 3000):
        t = s[s.shell == shell].pivot_table(index="col", columns="ROI", values="r_NK")
        print(f"  b{shell} age r, K mode (rows summary, scale 1, scale 2)")
        print(t.round(3).to_string())


def main():
    rows = [compare(*f) for f in F]
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(out.to_string(index=False))
    L = pd.DataFrame(LET, columns=["file", "key", "column", "v2", "v2k", "rel", "reason"])
    L.to_csv(CELLS_OUT, index=False)
    print(f"\ncells let through by the v3 changes ({len(L)}), also in {CELLS_OUT.name}:")
    if len(L):
        print(L.to_string(index=False))
    if (REF / "v2k_grid.csv").exists():
        report_c()
    bad = out[~out.status.str.startswith("OK")]
    print(f"\nwrote {OUT.name}: {len(out)} files, {int(out.status.str.startswith('OK').sum())} OK")
    if len(bad):
        print("CHECK (b) FAILED:", ", ".join(bad.file))
        sys.exit(3)
    print("CHECK (b) PASSED")


if __name__ == "__main__":
    main()
