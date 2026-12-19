# Legacy scripts (superseded, not used by the manuscript)

Nothing in this folder produces a number in the current manuscript. The files are kept so that
earlier drafts and reviewer correspondence can be traced. They are not maintained, and their
relative imports and data paths were written for the old layout, so most will not run from here
without adjustment.

## Why they were retired

**Mixed visits.** The earlier cohort pipeline (`analysis/recompute_invariant_cohort.py` and the
`cr_metrics_long_b*_n1379.csv` tables it built on) took the first DiffusionRecommended zip found
for each participant. On the exFAT source drives that meant a follow-up visit for most
participants, while ages and covariates came from other visits. The current pipeline
(`analysis/v1_cohort.py`) reads the baseline (V1) scan explicitly and takes every quantity from
that one scan. Every script below that reads the old tables is superseded by
`analysis/v1_analysis.py`.

**TBSS dropped.** The manuscript no longer uses TBSS. The skeleton projection is not a true
voxelwise analysis, and the registration it depends on is unreliable in thin and curved tracts.
The paper uses the seven pre-specified regions with a two-registration reliability check instead.

**Cubature coherence bug and an uninformative test.** `sh_needlet_core.compute_needlet_coefficients`
rebuilt each voxel's profile with a real-SH convention that differs from the dipy basis of the SH fit,
and (with scipy 1.15 or later) passed the azimuth where the polar angle belongs. Both distorted the
cubature coherence. It was fixed on 2026-10-01. The two-registration comparison of the cubature and
integral coherence (`reproducibility_check.py`, `v1_cubature_reliability.py`) was also dropped from the
paper on design grounds: both registrations use the same scan, so the test varies only which voxels
fall in a region and cannot show orientation sensitivity. Orientation sensitivity is shown by the
synthetic rotation sweep (`figure_scripts/rotation_invariance_sim.py`). Any older table column computed
with the cubature code (`gamma_avg`, `PR_pos_avg`, `H_W`, `H_scale`, `H_pos` in the
`cr_metrics_long_*` tables built by `sh_needlet_computation/batch_cr_metrics_hcp.py`) carries the bug.

**Unstandardized predictors.** `incremental_r2.py`, `identity_increment.py`, and
`conditioning_sensitivity.py` fit mean diffusivity and its centred square unscaled. The centred
square is about 1e-8, and the least-squares solver can silently drop that column, which inflated
the cross-validated R^2 increment roughly twofold. `analysis/v1_analysis.py` z-scores every
predictor. `reference_outputs/incremental_r2_b*.csv` hold the inflated values and must not be cited.

**Basis figure dropped (2026-12-19).** `build_basis_figure.py` drew the former Figure 1, the spherical
harmonics and needlet kernels as glyphs. Scott dropped it because at order 6 the needlets look much like
the harmonics and the figure conveyed little.

## Inventory

| File | Superseded by / reason |
|---|---|
| `analysis/reproduce_stats_mixedvisit.py` | old self-test against hard-coded mixed-visit numbers; replaced by `analysis/reproduce_stats.py` |
| `analysis/recompute_invariant_cohort.py` | mixed-visit cohort pipeline; replaced by `analysis/v1_cohort.py` |
| `analysis/invariant_results.py`, `roi_age_fullmodel.py`, `reconcile_modellight.py` | mixed-visit ROI statistics; replaced by `v1_analysis.py` (grid, primaries) |
| `analysis/beyond_rish.py` | replaced by the beyond-RISH section of `v1_analysis.py` |
| `analysis/conditioning_sensitivity.py`, `incremental_r2.py`, `identity_increment.py` | unstandardized fits (see above); replaced by `v1_analysis.py` (condition, incr) |
| `analysis/bandpower_ge4_split.py`, `identity_ge4_analysis.py` | replaced by the bands section of `v1_analysis.py` |
| `analysis/sex_dimorphism_invariant.py`, `stratify_sex_dimorphism.py` | replaced by the sex section of `v1_analysis.py` |
| `analysis/extract_motion_rms.py`, `motion_site_robustness.py` | motion and outliers now come from the same V1 zip in `v1_cohort.py` |
| `analysis/beyondtensor_roi.py`, `skelroi_analysis.py`, `tbss_extents_agesex.py` | TBSS skeleton analyses (dropped) |
| `analysis/reproducibility_check.py`, `analysis/v1_cubature_reliability.py` | two-registration cubature-versus-integral comparison, computed with the buggy cubature code and dropped from the paper (see above) |
| `analysis/needlet_noise_probe.py` | exploratory comparison of grid-based positional entropies, which the paper does not report |
| `analysis/SUPPLEMENT_noninvariant_comparison.md` | non-invariant descriptor forms, no longer in the paper |
| `figure_scripts/build_hcpaging_figs.py` | mixed-visit cohort figures; replaced by `figure_scripts/build_invariant_figs.py` |
| `figure_scripts/build_tbss_figures.py`, `build_beyondtensor_tbss.py` | TBSS figures (dropped) |
| `figure_scripts/build_basis_figure.py` | former Figure 1, spherical harmonics and needlet kernels, dropped from the paper (see above) |
| `figure_scripts/plot_paper_param_maps.py` | multi-paper parameter maps; the paper's map is `figure_scripts/build_invariant_param_maps.py` |
| `tbss_pipeline/` | TBSS and randomise pipeline (dropped) |
| `reference_outputs/` | aggregate outputs of the scripts above |
