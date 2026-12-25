# Code for "Needlet Kurtosis"

Computation, figure, and statistics code for *Needlet Kurtosis and Spherical-Harmonic
Band Powers: Rotation-Invariant Measures of the Diffusion Signal's Angular Energy, Tested
in White Matter Aging* (Hwang, Maffie, Kanekar).

The measure is the needlet kurtosis NK. An order-6 spherical harmonic (SH) fit of
the diffusion signal is split into needlet scales. For scale j, NK_j is the
kurtosis of that scale's profile over the sphere, the mean of |beta_j|^4 divided by
the square of the mean of |beta_j|^2. It is a fourth-order rotation invariant. It
is high when the scale's energy sits in a few directions and low when it is spread
evenly. The code computes the coherence gamma_j = 1 - 1/NK_j first, so
NK_j = 1/(1 - gamma_j), and the two are related one to one.

- **Needlets.** Standard needlets with dilation B = 2.5. At order 6 the scales are
  j = 0 (l = 2 alone), j = 1 (l = 2, 4, 6), and j = 2 (l = 4, 6). A scale that holds
  l = 2 alone has gamma = 8/15 in every voxel, so it is left out. The reported NK is
  the energy-weighted harmonic mean of NK_1 and NK_2. In the code these are
  `gamma_inv`, `gamma_inv_scale1`, and `gamma_inv_scale2`, converted to NK by
  `sh_needlet_computation/paper_setting.py`.
- **Spherical harmonic comparators.** Functions of the per-degree band powers (the
  RISH features), so exactly rotation-invariant. `R_aniso` (anisotropic energy
  fraction, GFA_SH squared), `H_SH` (band-power entropy), `H_aniso`
  (within-anisotropy entropy), `PR_aniso` (within-anisotropy participation
  ratio), and `CDCI_SH` (chain-rule composite, `R_aniso * H_aniso`). In the code
  the band-power forms carry a `_bp` suffix (`H_SH_bp`, `CDCI_bp`, ...), and
  `CDCI_SH` is `CDCI`.
- **Other invariants of the same fit.** Zucchelli et al.'s 25 independent
  invariants and Schwab et al.'s eigenvalue features, for the comparison in the
  Discussion and Table S4 (`analysis/invariant_blocks.py`).

No tensor or multi-compartment model is fit for the descriptors. Tensor FA, MD,
AD, and RD are computed only as comparators and covariates.

## The paper's setting

Two environment variables select the construction. `paper_setting.py` reads them.

| Variable | Paper value | Meaning |
|---|---|---|
| `MODELLIGHT_COHORT` | `v2` (the default) | cohort table `HCP/v2_cohort.csv` and standard needlets with B = 2.5 |
| `MODELLIGHT_MEASURE` | `K` (the default is `gamma`) | report NK = 1/(1 - gamma) in place of gamma |

**Set `MODELLIGHT_MEASURE=K` to reproduce the paper.** Outputs then carry a `v2k_`
prefix (`v1_grid.csv` becomes `v2k_grid.csv`). With `gamma` they carry `v2_`.
Region values are formed from voxel-weighted means of gamma and converted once, so
a region's NK is the harmonic mean of its voxel NK.

`MODELLIGHT_COHORT=v1` gives the earlier construction, with hand-set needlet
windows (`needlet_window_function` in `sh_needlet_core.py`) and the cohort table
`HCP/v1_cohort.csv`, kept for the record. Its outputs keep their `v1_` names. The
regions, shell, thresholds and tests are the same in both. B was chosen by a rule
that reads no outcome (Supporting Information, Table S1). A synthetic
sweep (`analysis/bsweep_synthetic_v1.py`) scored each B by how much of NK's spread
reflects the arrangement of the signal rather than noise, and the candidates it
left tied were separated by registration agreement on 50 screen scans
(`analysis/bsweep_screen_v1.py`). The comparisons that came before it are
`analysis/real_needlet_synthetic_v1.py` and `analysis/real_needlet_compare_v1.py`.

## Repository layout
```
sh_needlet_computation/  numeric core: SH fit, band-power invariants, needlet
                         kurtosis and coherence (invariant_needlet.py), the paper's
                         setting (paper_setting.py), atlas registration (sh_needlet_core.py)
analysis/                cohort passes, statistics, noise-injection test, invariant
                         comparison, and the self-test (reference_outputs/ holds
                         aggregate results)
figure_scripts/          one script per manuscript figure, plus build_tables.py
tables/                  generated table bodies. tables/v2k/ is the paper's NK version,
                         tables/v2/ the gamma version, and the top level the v1 record
legacy/                  superseded scripts (earlier mixed-visit pipeline, TBSS), kept for
                         the record only (see legacy/README.md)
```

## Setup

### 1. Get the code
```bash
git clone https://github.com/snhwang/paper-diffusion-model-light-code.git
cd paper-diffusion-model-light-code
```

### 2. Python environment
Python 3.11 or later. `requirements.txt` pins the package versions that produced
the manuscript's results.
```bash
uv venv ~/venvs/modellight                                       # or: python -m venv ~/venvs/modellight
uv pip install --python ~/venvs/modellight/bin/python -r requirements.txt
source ~/venvs/modellight/bin/activate                          # Windows: ~\venvs\modellight\Scripts\activate
```

### 3. FSL (atlas registration)
Atlas registration uses **FSL** FLIRT and FNIRT. Install it from
<https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation> and confirm that `flirt`,
`fnirt`, `applywarp`, `invwarp`, and `convert_xfm` are on `PATH` and that `FSLDIR`
is set. On Windows, install FSL inside WSL. The code then calls it through
`wsl bash -lc` automatically. Only the scripts that read raw scans need FSL. The
statistics, figures, tables, and self-test do not.

### 4. Reference images
The registration needs three images. They are not redistributed here.

| File | Where it is read from | Used for |
|---|---|---|
| `JHU-ICBM-FA-1mm.nii.gz` | `$ATLAS_DIR` | JHU FA template, warped with the labels |
| `JHU-ICBM-labels-1mm.nii.gz` | `$ATLAS_DIR` | the **48-label** ICBM-DTI-81 white-matter labels |
| `FMRIB58_FA_1mm.nii.gz` | `$FMRIB58_FA`, else `sh_needlet_computation/atlases/`, else `$FSLDIR/data/standard/` | FLIRT and FNIRT target |

SHA-256 of the files used for the paper (check yours with `sha256sum`):
```
8edecc457c42ba39d4e18d32f0333b3933cdc37c218de956fdfbb452defe1882  JHU-ICBM-FA-1mm.nii.gz
fac584ec75ff2a8631710d3345df96733ed87d9bde3387f5b462f8d22914ed69  JHU-ICBM-labels-1mm.nii.gz
1268fd84b658451c9a85799a636688bc1f6947fdf8de2d9cf7f62320de1b3837  FMRIB58_FA_1mm.nii.gz
```

The JHU files ship with FSL in `$FSLDIR/data/atlases/JHU/`, and FMRIB58 in
`$FSLDIR/data/standard/`. **Check the label file.** The one in FSL 6.0.7 has 50
labels. Its labels 1 to 44 match the 48-label file, but 45 to 50 are renumbered.
The seven regions in the paper (labels 3 to 5 and 23 to 28) are the same in both.
The 48-tract registration screen is not, so `analysis/v1_cohort.py` stops if the
label file goes above 48. Use a 48-label copy whose hash matches the one above.

### 5. Data (HCP-A, access-restricted)
The Lifespan Human Connectome Project in Aging (HCP-A) data are **not**
redistributed here. Register with the AABC Consortium, agree to the AABC Data Use
Terms, and download from BALSA (<https://balsa.wustl.edu>):
- the minimally preprocessed diffusion data of each participant's baseline visit,
  `<Subject_ID>_V1_MR_DiffusionRecommended.zip`,
- the per-visit demographics and assessments `AABC2_subjects_<date>.csv`. The
  cohort uses `id_event`, `age_open`, and `site`.

## Data Use Terms and what is shared here
Under the AABC Data Use Terms, participant-ID-linked derived values are not
redistributed. The pipeline writes participant-level tables (`HCP/v1_cohort.csv`,
`HCP/v1_regions_b{1500,3000}.csv`, `HCP/noise_injection.csv`, `HCP/v1_acquisition.csv`,
`HCP/followup_cohort.csv`, `HCP/followup_acquisition.csv`). These stay on your machine and
are excluded by `.gitignore`. This repository ships only aggregate results with no
participant IDs, in `analysis/reference_outputs/`.

## Configure paths

The scripts find everything through environment variables. The paths below are
placeholders. Replace each with your own location.

```
/home/me/paper-diffusion-model-light-code/      this repository (run every command from here)
/home/me/venvs/modellight/                      Python environment (Setup step 2)
/data/hcpa_zips/                                RAWDWI_ROOT: the raw HCP-A downloads
    HCAxxxxxxx_V1_MR_DiffusionRecommended.zip       one zip per participant, baseline visit
    ...
/data/modellight/                               MODELLIGHT_DATA: analysis tables
    HCP/
        manifest_n1379_b1500.tsv                    you provide: cohort list (subject_id, sex)
        AABC2_subjects_<date>.csv                   you provide: AABC demographics
        v1_cohort.csv, v1_*.csv, ...                written by the scripts
/data/atlases/                                  ATLAS_DIR: JHU-ICBM-FA-1mm.nii.gz and the
                                                48-label JHU-ICBM-labels-1mm.nii.gz
/scratch/                                       SCRATCH_DIR: temporary unzip space on a fast local
                                                disk, several GB per worker, emptied after each scan
/home/me/paper-diffusion-model-light/nmrbiomed_submission/
    figures/                                    MODELLIGHT_FIGS: where figures are written
    main.tex                                    MODELLIGHT_TEX: manuscript the table check reads
```

Set them once per terminal session.

**Linux, macOS, or WSL (bash):**
```bash
cd /home/me/paper-diffusion-model-light-code
source /home/me/venvs/modellight/bin/activate
export MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K    # the paper's setting
export MODELLIGHT_DATA=/data/modellight          # folder that contains HCP/ (inputs and all outputs)
export RAWDWI_ROOT=/data/hcpa_zips               # folder of <Subject_ID>_V1_MR_DiffusionRecommended.zip
export ATLAS_DIR=/data/atlases                   # JHU FA template + 48-label JHU labels
export SCRATCH_DIR=/scratch                      # optional, default is the system temp folder
export MODELLIGHT_FIGS=/home/me/paper-diffusion-model-light/nmrbiomed_submission/figures   # optional
export MODELLIGHT_TEX=/home/me/paper-diffusion-model-light/nmrbiomed_submission/main.tex   # optional
```
In WSL, Windows drives appear under `/mnt/<drive letter>/`, for example
`RAWDWI_ROOT=/mnt/e/hcpa_zips`. Leave `SCRATCH_DIR` on the Linux side (the
default `/tmp` is fine), because temporary files on `/mnt/...` are slow.

**Windows (PowerShell, with FSL in WSL):**
```powershell
cd C:\Users\me\paper-diffusion-model-light-code
~\venvs\modellight\Scripts\Activate.ps1
$env:MODELLIGHT_COHORT = "v2"; $env:MODELLIGHT_MEASURE = "K"   # the paper's setting
$env:MODELLIGHT_DATA = "D:\modellight"           # folder that contains HCP\
$env:RAWDWI_ROOT     = "E:\hcpa_zips"            # folder of the V1 zips
$env:ATLAS_DIR       = "D:\atlases"              # JHU FA template + 48-label JHU labels
$env:FMRIB58_FA      = "D:\atlases\FMRIB58_FA_1mm.nii.gz"   # FSLDIR is not visible from Windows
```

If `MODELLIGHT_FIGS` and `MODELLIGHT_TEX` are unset, the scripts look for a
manuscript checkout next to this repository
(`../paper-diffusion-model-light/nmrbiomed_submission/`).

## Run order

Steps 2 to 5 read the raw scans and need FSL. Step 6 reads only the tables they
write. Every command runs from the repository root.

| Step | Command | Needs | Time (4 workers) |
|---|---|---|---|
| 1 | provide `HCP/manifest_n1379_b1500.tsv` and `HCP/AABC2_subjects_<date>.csv` | | |
| 2 | `python analysis/v1_cohort.py all 4` | raw zips, FSL | about 17 h for 1,370 scans |
| 3 | `python analysis/bsweep_synthetic_v1.py`, then `python analysis/bsweep_screen_v1.py run all 4` | step 2 (the 50 screen scans), raw zips, FSL | |
| 4 | `python analysis/v2_cohort.py run all 4`, then `python analysis/v2_cohort.py check` | steps 2 and 3, raw zips, FSL | |
| 5a | `python analysis/noise_injection.py 4 --models rician chi4 avg4 avg5` | step 4, raw zips | |
| 5b | `python analysis/arrangement_null_v2.py run 4` | step 5a, raw zips | |
| 5c | `python analysis/invariant_cohort_v1.py run all 4`, then `python analysis/invariant_cohort_v1.py check` | step 4, raw zips, FSL | about 12 h |
| 6 | the NK run below, with `MODELLIGHT_MEASURE=K` | steps 2 to 5 | under an hour |

The cohort passes and the noise injection are resumable. Rerun the same command
after an interruption and finished participants are skipped. Each FNIRT call needs several GB of RAM, so keep
the worker count modest.

**Step 6, the NK run.** This is the order the paper's numbers were made in.
```bash
export MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K
python analysis/test_needlet_kurtosis.py
python analysis/bsweep_synthetic_v1.py
python analysis/bsweep_screen_v1.py analyze
python analysis/v1_analysis.py
python analysis/v1_entropy_share.py
# copy v2k_{grid,condition,incremental,partition,bands,age_slopes,sex,screen,entropy_share}.csv
# from $MODELLIGHT_DATA/HCP/ to analysis/reference_outputs/ (the simulations read them there)
python analysis/noise_injection_summary.py
python analysis/v1_review_checks.py
python analysis/review_checks_v1.py
python analysis/check_partial_p_ols.py
python analysis/by_sensitivity_v1.py
STUDY_OUT=analysis/reference_outputs python analysis/study_check_v1.py
python analysis/noise_model_check.py
python analysis/noise_model_calibration.py
python analysis/arrangement_null_v2.py analyze
python figure_scripts/synthetic_needlet.py
python figure_scripts/dispersion_sim.py
python figure_scripts/gamma_fixed_spectrum.py
python figure_scripts/crossing_count_sim.py
python figure_scripts/aging_mechanism_sim.py
python figure_scripts/rotation_invariance_sim.py
python figure_scripts/schwab_eigen_fixed_spectrum.py
python figure_scripts/build_invariant_figs.py
python figure_scripts/build_invariant_param_maps.py
python figure_scripts/build_mechanism_figs.py
python figure_scripts/build_graphical_abstract.py
python figure_scripts/build_tables.py
python analysis/invariant_compare_v1.py
python analysis/invariant_compare_table_v1.py
python analysis/reproduce_stats.py
```

Without the restricted data you can still run the synthetic simulations and both
checks against the committed aggregate outputs:
```bash
export MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K
python figure_scripts/build_tables.py --reference
python analysis/reproduce_stats.py --reference
```

Scripts in `analysis/` that the steps above do not name are tests (`test_*.py`), the
invariant module (`invariant_blocks.py`), and the checks and comparisons of earlier
stages, kept with their outputs in `analysis/reference_outputs/`.

## Steps in detail

### Step 1: Cohort manifest
`analysis/v1_cohort.py` reads the list of participants and their sex from
`$MODELLIGHT_DATA/HCP/manifest_n1379_b1500.tsv` (tab-separated, columns
`subject_id` and `sex`). The authors built it with
`sh_needlet_computation/build_n1379_manifest.py` (the 1,379 participants with
diffusion data in the AABC2 release), but any table with those two columns works.
V1 ages come from `AABC2_subjects_<date>.csv`. Participants without a usable V1
zip (larger than 100 MB) or a V1 age are excluded, which leaves N = 1,370.

### Steps 2 and 4: Per-scan descriptors
```bash
python analysis/v1_cohort.py all 4          # -> HCP/v1_cohort.csv (participant-level)
python analysis/v2_cohort.py run all 4      # -> HCP/v2_cohort.csv (participant-level)
python analysis/v2_cohort.py check          # -> analysis/reference_outputs/v2_cohort_check_v1.csv
```
For each V1 scan, the cohort pass:
1. reads head motion (mean of `eddy_restricted_movement_rms`, relative to the
   previous volume) and the eddy outlier fraction from the same zip,
2. registers the JHU labels to the scan once (scan FA to `FMRIB58_FA_1mm` with
   FLIRT then FNIRT, labels carried back through the inverse warp), and for 50
   age-stratified screen participants a second time with FLIRT alone,
3. for each shell (b = 1500 and 3000 s/mm^2) fits order-6 SH to S/S0 and computes
   the band-power invariants, the ell=2 and ell>=4 shares of anisotropic power, the
   needlet coherence and its scales, tensor FA/MD/AD/RD (DIPY WLS), and the b0
   temporal SNR,
4. writes the mean of every map in each of the 48 JHU labels (within the brain
   mask, no FA threshold) with its voxel count, so region means are exact
   voxel-weighted means.

`v1_cohort.py` uses the hand-set windows. `v2_cohort.py` repeats the same per-scan
steps by import and adds the coherence of several standard-needlet constructions,
including the chosen B = 2.5. Its check stops unless it has the same 1,370 scans as
`v1_cohort.csv` and its FA, MD, `R_aniso` and hand-set-window gamma agree with it
(r >= 0.99 in the seven core regions).

### Step 3: The needlet dilation B
`bsweep_synthetic_v1.py` needs no participant data. It scores each B by the
reliability of NK on the fixed-spectrum family of Figure 2, with noise at the
cohort's b0 SNR. `bsweep_screen_v1.py` breaks the tie among the candidates within
0.01 of the best by the agreement of the two registrations on the 50 screen scans.
It reads no age or other outcome. Both write their summaries to
`analysis/reference_outputs/` (Table S1).

### Step 5: Noise injection, the spectrum-matched null, and the comparator invariants
- `noise_injection.py` adds noise to the 50 screen scans at three levels under four
  noise models and refits the descriptors in deep white matter. The processed data
  are averaged Rician magnitudes, so the mean of five Rician images (avg5) is the
  primary model, and single-Rician and four-channel noncentral chi injections bound
  it (`noise_model_calibration.py` checks each model against a simulated truth).
  `noise_injection_summary.py` turns the sensitivities into the share of the
  observed age slope that the noise bias alone could produce.
- `arrangement_null_v2.py` is the spectrum-matched null in native deep white matter.
  It keeps each voxel's band powers and randomizes the arrangement of its
  coefficients.
- `invariant_cohort_v1.py` processes every scan again to save Zucchelli's 25
  invariants and Schwab's eigenvalue features as region means
  (`HCP/inv_cohort_v1.csv`, participant-level). Its check compares FA, MD and the
  gamma of scales 1 and 2 with `v2_cohort.csv` row by row, and the scan list too.
  `invariant_compare_v1.py` then asks whether NK adds age information to each set
  after the second-order tensor, and the reverse (Table S4).

### Step 6: Statistics, figures and tables
`v1_analysis.py` writes the aggregate tables (`v2k_{screen,grid,condition,incremental,partition,bands,sex,age_slopes}.csv`)
and the participant-level region tables `HCP/v2k_regions_b{1500,3000}.csv`. Sections:
- **screen**: FLIRT-only versus FLIRT+FNIRT agreement of every region mean
  (Table 2). A non-core tract would join the analysis if FA and `R_aniso` both
  reproduce at r >= 0.9. None does.
- **grid**: age partial correlations for 10 descriptors x 7 regions x 2 shells,
  the four primary tests (Bonferroni), and BH-FDR over the grid.
- **condition and incremental**: NK conditioned on the tensor modeled to second
  order (FA, AD, and RD with their squares and pairwise products, since MD is a
  linear function of AD and RD), or on `R_aniso` and `H_SH`, and the cross-validated
  R^2 gain from adding NK_1 and NK_2 to the second-order tensor base (Table 3).
- **partition**: the symmetric comparison of the tensor and NK for age (Table S3).
- **bands**: the ell=2 and ell>=4 shares of anisotropic power.
- **sex**: age x sex interaction per cell and sex-stratified correlations.
- **slopes**: the per-decade age slope of each region mean, and the coupling of each
  descriptor to MD at fixed FA, which the simulations use.

`v1_review_checks.py` (needs `RAWDWI_ROOT`) counts each scan's volumes, checks its
direction set, and repeats the key analyses without the 16 shortened acquisitions.
`v1_entropy_share.py` writes how much of `H_SH` is the binary entropy of `R_aniso`.

The synthetic simulations need no data and write their values to
`analysis/reference_outputs/`. `aging_mechanism_sim.py` also reads the cohort's
aggregate outputs from there, which is why they are copied in after
`v1_entropy_share.py`. `build_invariant_figs.py` and `build_graphical_abstract.py`
read the region tables. `build_invariant_param_maps.py` reads one V1 zip and takes
an optional `Subject_ID`. Without one it uses the median-age participant among
those aged 50 to 60. It shows voxels with FA above 0.15 and scales each map from
its 1st to its 99th percentile. It prints the participant ID to the console only.
Do not publish the ID.

`build_tables.py` writes the table bodies to `tables/` (`tables/v2k/` in this
setting). If the manuscript and supporting information are found
(`MODELLIGHT_TEX`, `MODELLIGHT_SI`), every generated row is compared with the
manuscript row, and the script exits non-zero on any difference. Expected last
line: `ALL TABLES MATCH`.

`reproduce_stats.py` checks every number the manuscript quotes against the output
files. It formats each value at the precision the paper quotes, prints `[ OK ]` or
`[FAIL]`, and exits non-zero if anything disagrees. If it finds the supporting
information (`MODELLIGHT_SI_TEX`), it also checks the Table S1 tie-break and every
row of Table S4 there. Expected last line:
`ALL CHECKS PASSED`.

### Within-person change (Results, Table S5, abstract and Conclusion)
```bash
python analysis/v2_followup.py parity 5 4   # reruns 5 first-visit scans, stops with exit 3 unless they match v2_cohort.csv
python analysis/v2_followup.py run all 4    # -> HCP/v2_followup.csv (participant-level, every V2 to V4 visit)
python analysis/test_longitudinal_nk_v1.py  # made-up-data test of the models
python analysis/longitudinal_nk_v1.py 4     # -> longitudinal_nk_v1_{cohort,rates,checks,attrition}.csv (aggregate)
```
`v2_followup.py` runs the per-scan code of `v2_cohort.py` (the paper's first-visit
cohort, with the nonlinear registration) on every later visit of the same
participants. `longitudinal_nk_v1.py` fits the mixed models of within-person change
(random intercept, age at the first visit and time since it) and the checks for the
protocol change, HCP-A visits alone, site, noise power and scanner change. It first
checks that the first-visit region values reproduce the paper's. Aggregate copies of
the outputs are in `analysis/reference_outputs/`. Plan PLAN_longitudinal_nk_v1 (paper
repo, sha256 59bcff47), jobs 2088 and 2161.

The earlier scripts `followup_cohort.py`, `longitudinal.py` and
`longitudinal_checks.py` (October 2026) use the hand-set windows and the earlier
cohort. They are kept for the record and are not reported in the manuscript.

### Within-person change by age at the first visit (Figure 6, Table S6)
```bash
python analysis/test_within_person_age_v1.py   # made-up-data test
python analysis/within_person_age_v1.py        # -> within_person_age_v1_{checks,shape,repro}.csv (aggregate)
python analysis/test_within_person_age_v2.py   # made-up-data test
python analysis/within_person_age_v2.py        # -> within_person_age_v2_{contrasts,shape,repro}.csv (aggregate)
python analysis/test_within_person_fig_v2.py   # made-up-data test
WPF2_V1_CURVES=analysis/reference_outputs/within_person_fig_v1_curves.csv \
python analysis/within_person_fig_v2.py        # -> within_person_fig_v2_{paths,repro}.csv (aggregate)
python analysis/test_within_person_fig_v3.py   # made-up-data test
WPF2_V1_CURVES=analysis/reference_outputs/within_person_fig_v1_curves.csv \
python analysis/within_person_fig_v3.py        # -> within_person_fig_v3_check4.csv (aggregate) and Figure 6
```
`within_person_age_v1.py` fits the within-person rate as a straight line in age at the
first visit (model B) and as a restricted cubic spline with four knots (model S), each
under the checks of `longitudinal_nk_v1.py`. `within_person_age_v2.py` adds a
simultaneous 95% band for the spline's rate (Hothorn, Bretz and Westfall 2008), the
differences of the rate between first-visit ages 45, 60 and 75 with simultaneous
intervals and adjusted p values (Table S6), and refits under each check and with three
and five knots. Each script first reproduces the stored outputs of the earlier jobs
and stops with exit 3 if they differ. `within_person_fig_v1.py` holds the drawing code
both use. `within_person_age_v2.py` also writes a four-panel figure with the spline,
`within_person_fig_v3.png`, which is not in the paper. The differences between ages are in
Table S6 (b).
`within_person_fig_v2.py` draws the segments as `within_person_fig_v4.png`. Each black
segment is model B's mean path over 10 years from a first visit at 45, 60 or 75, with
its pointwise 95% interval. It fits no new model. It first reproduces the region values,
the stored rates and the curves of job 2252 (`within_person_fig_v1_curves.csv`) and stops
with exit 3 if they differ. `within_person_fig_v3.py` draws Figure 6 as
`within_person_fig_v5.png`. It runs `within_person_fig_v2.py` with both panels on one
vertical range and each segment labeled with its first-visit age, after checking that the
paths and bands equal `within_person_fig_v2_paths.csv`.
Plans PLAN_within_person_fig_v1 (sha256 8153ac7a), PLAN_within_person_age_v1
(a83a95ae), PLAN_within_person_age_v2 (1702169c), PLAN_within_person_fig_v2
(ce9cc192) and PLAN_within_person_fig_v3 (4fe62041) in the paper repo, jobs 2252, 2253,
2269, 2280 and 2344.

## Where each result comes from
All outputs below are from the NK run (`MODELLIGHT_MEASURE=K`). Aggregate copies
are in `analysis/reference_outputs/` under their `v2k_` names.

| Manuscript item | Script | Output |
|---|---|---|
| Figure 1 | `figure_scripts/synthetic_glyphs.py` | `synthetic_glyphs.png` |
| Table 1 | `figure_scripts/synthetic_needlet.py` (also draws `synthetic_needlet.png`, which is not in the paper) | `v2k_synthetic_needlet.csv` |
| Dispersion sweep (text) | `figure_scripts/dispersion_sim.py` | `v2k_dispersion_sim_*.csv` |
| Figure 2 | `figure_scripts/gamma_fixed_spectrum.py` (reads `v2k_synthetic_needlet.csv` for the gray band, so run `synthetic_needlet.py` first) | `gamma_fixed_spectrum.png`, `v2k_gamma_fixed_spectrum.csv` |
| Schwab et al. features at a fixed spectrum (Discussion, Table 4) | `figure_scripts/schwab_eigen_fixed_spectrum.py` | `v2k_schwab_eigen_fixed_spectrum.csv` |
| Figure 3 | `figure_scripts/build_invariant_param_maps.py` | `param_maps.png` |
| Cohort description, primaries, grid, conditioning, high-b, sex, Tables 2 and 3 | `analysis/v2_cohort.py`, then `analysis/v1_analysis.py` | `v2k_*.csv` |
| Figures 4, 5 and S2 | `figure_scripts/build_invariant_figs.py` (also draws `hcpaging_fig1.png`, which is not in the paper) | `hcpaging_fig3.png`, `hcpaging_fig2.png`, `hcpaging_fig4.png` |
| Figure 4 and the shape of the age trend (Methods, Results, Discussion) | `analysis/age_shape_v2.py`, `age_shape_v3.py`, `age_shape_v4.py`, then `figure_scripts/build_invariant_figs.py` | `age_shape_v4_cells.csv`, `age_shape_v4_curves.csv`, `age_shape_v4_vsFA.csv`, `hcpaging_fig3.png` |
| Table S6, within-person change by age at the first visit | `analysis/within_person_age_v1.py`, then `analysis/within_person_age_v2.py` | `within_person_age_v1_checks.csv`, `within_person_age_v2_contrasts.csv` |
| Figure 6, within-person change | `analysis/within_person_fig_v2.py`, then `analysis/within_person_fig_v3.py` (drawing code in `analysis/within_person_fig_v1.py`) | `within_person_fig_v2_paths.csv`, `within_person_fig_v3_check4.csv`, `within_person_fig_v5.png` |
| Figure 7, aging mechanisms | `figure_scripts/aging_mechanism_sim.py`, then `build_mechanism_figs.py` | `aging_mechanisms.png`, `v2k_aging_sim_*.csv` |
| Figure S1, crossing count | `figure_scripts/crossing_count_sim.py`, then `build_mechanism_figs.py` | `crossing_count.png`, `v2k_crossing_count_sim.csv` |
| Rotation sweep (Methods, no figure) | `figure_scripts/rotation_invariance_sim.py` | `v2k_rotation_invariance_sim.csv` |
| Noise bias | `analysis/noise_injection.py`, then `analysis/noise_injection_summary.py` | `v2k_noise_injection_summary.csv` |
| Spectrum-matched null | `analysis/arrangement_null_v2.py` | `v2k_arrangement_null_summary.csv`, `v2k_arrangement_null_age.csv` |
| Table S1, choice of B | `analysis/bsweep_synthetic_v1.py`, `analysis/bsweep_screen_v1.py` | `v2k_bsweep_synthetic_v1.csv`, `v2k_bsweep_screen_summary_v1.csv` |
| Table S2, every descriptor after adjusting for the tensor | `analysis/v1_analysis.py` | `v2k_condition.csv` |
| Table S3, symmetric comparison | `analysis/v1_analysis.py` | `v2k_partition.csv` |
| Table S4, NK against Zucchelli's and Schwab's invariants | `analysis/invariant_cohort_v1.py`, `analysis/invariant_compare_v1.py`, `analysis/invariant_compare_table_v1.py` | `invariant_compare_v1.csv` |
| Split of Zucchelli's invariants into band powers and arrangement (Results, Discussion, Table S4) | `analysis/invariant_split_v1.py` | `invariant_split_v1.csv` |
| Within-person change (Results, Table S5, abstract, Conclusion, Discussion) | `analysis/v2_followup.py`, then `analysis/longitudinal_nk_v1.py` | `longitudinal_nk_v1_rates.csv`, `longitudinal_nk_v1_checks.csv`, `longitudinal_nk_v1_cohort.csv`, `longitudinal_nk_v1_attrition.csv` |
| Graphical abstract | `figure_scripts/build_graphical_abstract.py` | `graphical_abstract.png` |
| Typeset tables | `figure_scripts/build_tables.py` | `tables/v2k/*.tex` |
| Every quoted number | `analysis/reproduce_stats.py` | pass/fail report |

Figure numbers in script docstrings, comments and checker section labels were written before two figures were dropped (the basis figure on 2026-12-19 and the primary-test figure on 2026-12-25) and are not kept in step with the paper. Use the table above for the current numbers.

## Environment variables
| Variable | Default | What it points to |
|---|---|---|
| `MODELLIGHT_COHORT` | `v2` | the construction (see The paper's setting) |
| `MODELLIGHT_MEASURE` | `gamma` | `K` reports NK, as in the paper |
| `MODELLIGHT_DATA` | `.` | folder that contains `HCP/`, which holds the inputs and every output table |
| `RAWDWI_ROOT` | `.` | folder of the raw `<Subject_ID>_V1_MR_DiffusionRecommended.zip` files |
| `ATLAS_DIR` | `$FSLDIR/data/atlases/JHU` | folder of `JHU-ICBM-FA-1mm.nii.gz` and the 48-label `JHU-ICBM-labels-1mm.nii.gz` |
| `FMRIB58_FA` | see Reference images | path of `FMRIB58_FA_1mm.nii.gz`, the registration target |
| `SCRATCH_DIR` | system temp | temporary unzip space |
| `MODELLIGHT_FIGS` | `../paper-diffusion-model-light/nmrbiomed_submission/figures` | where figures are written |
| `MODELLIGHT_TABLES` | `tables/` | where `build_tables.py` writes the table bodies |
| `MODELLIGHT_TEX` | `../paper-diffusion-model-light/nmrbiomed_submission/main.tex` | manuscript that `build_tables.py` and `reproduce_stats.py` compare against |
| `MODELLIGHT_SI` | `supporting_information.tex` next to `MODELLIGHT_TEX` | supporting information that `build_tables.py` compares against |
| `MODELLIGHT_SI_TEX` | `../paper-diffusion-model-light/nmrbiomed_submission/supporting_information.tex` | supporting information that `reproduce_stats.py` checks |
| `V1_N_SCREEN` | `50` | number of participants in the two-registration screen |
| `SCREEN_R` | `0.9` | screen threshold in `v1_analysis.py` |

Nothing imports from another repository.

## Statistical conventions
- One scan per participant (V1). Every quantity, including the covariates, comes
  from that scan. Participants recorded as "90 or older" are coded as 90.
- Age associations are partial correlations adjusted for sex, imaging site, head
  motion, and eddy-outlier fraction. Head motion is the mean of
  `eddy_restricted_movement_rms` relative to the previous volume.
- The four primary tests are Bonferroni-corrected (0.05/4). The
  exploratory descriptor x region grid uses BH-FDR (q < 0.05).
- "After adjusting for the tensor" means after the tensor modeled to second order.
  Age is not linear in the tensor metrics, so a linear tensor model is
  misspecified, and partial correlations from it can move in either direction.
- All continuous predictors in the conditioning and prediction models are
  z-scored. Squared terms such as the centered MD^2 are about 1e-8 in raw units,
  and least-squares solvers can silently drop a column at that scale, which
  inflates the cross-validated increment.
- The primary tests lie in CR_all and SCR, whose region means reproduce
  well across registrations. The other five regions are exploratory.

## Notes
`sh_needlet_core.py` was extracted from the lab processing service, so the
numeric methods match what was run. The one change since extraction is how it
finds the FMRIB58 template. It now searches the locations listed under Reference
images and stops with a clear error if none exists. The template and every
numeric step are unchanged.

`compute_needlet_coefficients`, the grid-based (cubature) needlet coefficients, was
fixed on 2026-10-01. It had rebuilt each profile with a real-SH convention that differs
from the basis of the SH fit, and with scipy 1.15 or later it also swapped the polar
and azimuthal angles. The paper's descriptors do not use this function. Only the
cubature comparator of the rotation sweep does, and it was regenerated after the fix. Older
tables built with it are listed in `legacy/README.md`.

## License
Released under the MIT License. See [LICENSE](LICENSE). The HCP-A and AABC input
data are not redistributed and remain under the AABC Data Use Terms.
