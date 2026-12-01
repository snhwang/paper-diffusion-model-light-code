# Supplement: non-invariant descriptor forms (archival comparison)

This paper reports **rotation-invariant** descriptor forms — the SH entropies/participation
ratios built from per-degree **band powers** (RISH features), and the needlet positional
coherence built from an **integral** estimator. Earlier drafts used the "naive" forms: SH
entropies over **individual coefficients** and needlet coherence over a **fixed Fibonacci
cubature grid**. Those naive forms are rotation-*robust* but not exactly rotation-invariant,
so their group-level age associations depend partly on how each subject is registered.

We do **not** report the naive forms as findings, because their group associations are
partly registration artifacts. We retain them here for the record and to justify the
invariant reformulation. This file documents where the non-invariant analysis lives and
summarizes the head-to-head comparison.

## Where the non-invariant analysis lives (nothing deleted)
- **Descriptor definitions / code:** `sh_needlet_computation/sh_needlet_core.py`
  (`compute_sh_entropy_metrics` -> coefficient-based `H_SH`, `H_aniso`, `CDCI`;
  `compute_needlet_entropy_metrics` -> cubature `gamma_avg`, `gamma_scale0..2`, `PR_pos_avg`).
  The invariant forms are in `sh_needlet_computation/invariant_needlet.py`.
- **Values (both forms, same subjects, side by side):** the recompute CSVs
  `HCP/invariant_cohort_b{1500,3000}.csv` carry BOTH the naive columns (`gamma_avg`, `H_SH`,
  `H_aniso`, `CDCI`, `PR_pos_avg`) and the invariant columns (`gamma_inv`, `H_SH_bp`,
  `H_aniso_bp`, `CDCI_bp`, `PR_aniso_bp`, `gamma_inv_scale0..2`). The published cohort table
  `HCP/cr_metrics_long_b{1500,3000}_n1379.csv` holds the original naive-form values.
- **Reproducibility test (naive vs invariant):** `analysis/reproducibility_check.py` ->
  `HCP/reproducibility_check.csv` (two independent registrations per subject).
- **Comparison table below:** `HCP/noninvariant_vs_invariant_comparison.csv`
  (regenerate with `analysis/invariant_results.py` + the recompute CSVs).

## Head-to-head (CR_all, b=1500, n=1374, sex+site+motion+outlier adjusted)

| descriptor | naive-form age r | invariant-form age r | naive reproducibility r(A,B) | invariant reproducibility r(A,B) |
|---|---|---|---|---|
| gamma (coherence) | **-0.03** | **-0.48** | 0.77 | 0.89 |
| H_SH (SH entropy) | +0.23 | +0.25 | 0.95 (already robust) | -- (exactly invariant) |
| H_aniso | -0.20 | -0.11 | -- | -- |
| CDCI | +0.17 | +0.11 | -- | -- |

**Takeaway.** The needlet coherence is the descriptor most affected. Its published cubature-form
age association (about -0.45 in earlier drafts) collapses to -0.03 when recomputed with a clean
canonical ROI pipeline, and it reproduces across two registrations at only r=0.77 -- i.e. that
apparent signal was largely orientation/registration-dependent. The integral-form invariant
coherence instead gives -0.48 and reproduces at 0.89. The SH entropies were already
rotation-robust (H_SH reproduces at 0.95), so the band-power reformulation changes them only
slightly; we adopt it because it makes them *exactly* invariant. This is the empirical reason the
paper reports the band-power SH descriptors and the integral-form needlet coherence throughout.
