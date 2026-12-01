# Code for "Spherical and Needlet Decomposition of Directional Diffusion"

Computation, figure, and statistics code for *Spherical and Needlet
Decomposition of Directional Diffusion: Model-Light Microstructural
White-Matter Markers of Aging*.

The framework treats the energy of the directional diffusion signal in a
coefficient representation as a distribution, normalizes it to a probability,
and summarizes it with entropy, participation ratios, and Shannon's chain rule.
It works in two coefficient domains:

- **Spherical harmonics (SH).** The descriptors are functions of the per-degree
  band powers (the RISH features), so they are exactly rotation-invariant:
  `R_aniso` (anisotropic energy fraction, GFA_SH squared), `H_SH` (band-power
  entropy), `H_aniso` (within-anisotropy entropy), `PR_aniso` (within-anisotropy
  participation ratio), and `CDCI_SH` (chain-rule composite, `R_aniso * H_aniso`).
  In the code the band-power forms carry a `_bp` suffix (`H_SH_bp`, `CDCI_bp`, ...),
  and `CDCI_SH` is `CDCI`.
- **Needlets.** A localized, multiscale representation on the sphere. The
  positional coherence `gamma_j` of each scale (j = 0, 1, 2) is a fourth-order
  invariant computed from integrals over the sphere, and `gamma_avg` is their
  energy-weighted average. In the code these are `gamma_inv` and
  `gamma_inv_scale{0,1,2}`. An order-6 fit has only degrees 2, 4, and 6 above
  the isotropic term, so the three scales use discrete windows
  (`needlet_window_function` in `sh_needlet_core.py`): coarse weights l=2 by 1 and
  l=4 by 0.3, medium weights l=4 by 1 and l=2 and l=6 by 0.3, fine weights l=6 by 1
  and l=4 by 0.3. All exclude l=0. They are close to, but not exactly, a tight
  frame (the squared weights sum to 1.09 to 1.18), which the coherence does not need.

No tensor or multi-compartment model is fit. The descriptors come from an order-6
SH fit and the needlet transform of its coefficients. Tensor FA, MD, AD, and RD
are computed only as comparators.

## Repository layout
```
sh_needlet_computation/  numeric core: SH fit, band-power invariants, integral needlet
                         coherence (invariant_needlet.py), atlas registration (sh_needlet_core.py)
analysis/                V1 cohort pipeline, statistics, noise-injection test, and the
                         self-test (reference_outputs/ holds aggregate results)
figure_scripts/          one script per manuscript figure, plus build_tables.py
tables/                  generated table bodies (Tables 1 to 3, Supporting Tables S1 to S4)
legacy/                  superseded scripts (earlier mixed-visit pipeline, TBSS), kept for
                         the record only; see legacy/README.md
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
  `<Subject_ID>_V1_MR_DiffusionRecommended.zip`;
- the per-visit demographics and assessments `AABC2_subjects_<date>.csv`. The
  cohort uses `id_event`, `age_open`, and `site`. The phenotype screen also uses
  the NIH Toolbox scores (`tlbx_*_uncorrected_standard_score`), `moca_sum`,
  `ravlt_immediate_recall`, `trail2`, the plasma markers (`NfL_Conc_pg_ml`,
  `GFAP_Conc_pg_ml`), and years of education (`moca_edu`).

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
export MODELLIGHT_DATA=/data/modellight          # folder that contains HCP/ (inputs and all outputs)
export RAWDWI_ROOT=/data/hcpa_zips               # folder of <Subject_ID>_V1_MR_DiffusionRecommended.zip
export ATLAS_DIR=/data/atlases                   # JHU FA template + 48-label JHU labels
export SCRATCH_DIR=/scratch                      # optional; default is the system temp folder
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
$env:MODELLIGHT_DATA = "D:\modellight"           # folder that contains HCP\
$env:RAWDWI_ROOT     = "E:\hcpa_zips"            # folder of the V1 zips
$env:ATLAS_DIR       = "D:\atlases"              # JHU FA template + 48-label JHU labels
$env:FMRIB58_FA      = "D:\atlases\FMRIB58_FA_1mm.nii.gz"   # FSLDIR is not visible from Windows
```

If `MODELLIGHT_FIGS` and `MODELLIGHT_TEX` are unset, the scripts look for a
manuscript checkout next to this repository
(`../paper-diffusion-model-light/nmrbiomed_submission/`).

## Run order

| Step | Command | Needs | Time (4 workers) |
|---|---|---|---|
| 1 | provide `HCP/manifest_n1379_b1500.tsv` and `HCP/AABC2_subjects_<date>.csv` | | |
| 2 | `python analysis/v1_cohort.py all 4` | raw zips, FSL | about 17 h for 1,370 scans |
| 3 | `python analysis/v1_analysis.py`, then `v1_entropy_share.py` and `v1_review_checks.py` | step 2 (and the raw zips for the acquisition check) | minutes |
| 4 | `python analysis/noise_injection.py 4`, then `python analysis/noise_injection_summary.py` | raw zips, step 2 | |
| 5 | `python analysis/v1_phenotype_screen.py` | step 3 | minutes |
| 6 | simulations, then figure scripts (below) | step 3, one raw zip for Figure 4 | simulations about 30 min, figures seconds |
| 7 | `python figure_scripts/build_tables.py` | steps 3 and 5 | seconds |
| 8 | `python analysis/reproduce_stats.py` | steps 3 to 6 | seconds |
| 9 | `python analysis/followup_cohort.py all 4`, then `longitudinal.py`, `longitudinal_checks.py`, and `phenotype_biomarkers.py` | raw zips of visits V2 to V4, FSL, step 3 | about 12 h for 1,362 scans |

Steps 2, 4, and 9 are resumable. Rerun the same command after an interruption and
finished participants are skipped. Each FNIRT call needs several GB of RAM, so keep
the worker count modest.

Without the restricted data you can still run the simulation figures and both
checks against the committed aggregate outputs:
```bash
python figure_scripts/build_tables.py --reference
python analysis/reproduce_stats.py --reference
```

## Steps in detail

### Step 1: Cohort manifest
`analysis/v1_cohort.py` reads the list of participants and their sex from
`$MODELLIGHT_DATA/HCP/manifest_n1379_b1500.tsv` (tab-separated, columns
`subject_id` and `sex`). The authors built it with
`sh_needlet_computation/build_n1379_manifest.py` (the 1,379 participants with
diffusion data in the AABC2 release), but any table with those two columns works.
V1 ages come from `AABC2_subjects_<date>.csv`. Participants without a usable V1
zip (larger than 100 MB) or a V1 age are excluded, which leaves N = 1,370.

### Step 2: Per-scan descriptors
```bash
python analysis/v1_cohort.py all 4          # -> HCP/v1_cohort.csv (participant-level)
```
For each V1 scan, `v1_cohort.py`:
1. reads head motion (mean of `eddy_restricted_movement_rms`, relative to the
   previous volume) and the eddy outlier fraction from the same zip;
2. registers the JHU labels to the scan once (scan FA to `FMRIB58_FA_1mm` with
   FLIRT then FNIRT, labels carried back through the inverse warp), and for 50
   age-stratified screen participants a second time with FLIRT alone;
3. for each shell (b = 1500 and 3000 s/mm^2) fits order-6 SH to S/S0 and computes
   the band-power invariants, the ell=2 and ell>=4 shares of anisotropic power, the
   integral needlet coherence and its three scales, tensor FA/MD/AD/RD, and the b0
   temporal SNR;
4. writes the mean of every map in each of the 48 JHU labels (within the brain
   mask, no FA threshold) with its voxel count, so region means are exact
   voxel-weighted means.

The first argument limits the number of participants (`all` for every one), and
the second sets the number of workers.

### Step 3: Statistics
```bash
python analysis/v1_analysis.py
```
Writes the aggregate tables `HCP/v1_{screen,grid,condition,incremental,partition,bands,sex,age_slopes}.csv`
and the participant-level region tables `HCP/v1_regions_b{1500,3000}.csv`. Sections:
- **screen**: FLIRT-only versus FLIRT+FNIRT agreement of every region mean
  (Table 2). A non-core tract would join the analysis if FA and `R_aniso` both
  reproduce at r >= 0.9. None does.
- **grid**: age partial correlations for 10 descriptors x 7 regions x 2 shells,
  the four pre-specified primaries (Bonferroni), and BH-FDR over the grid.
- **condition / beyond-RISH / incremental**: the needlet coherence conditioned on
  the tensor modeled to second order (FA, AD, and RD with their squares and
  pairwise products; MD is a linear function of AD and RD), or on `R_aniso` and
  `H_SH`, and the cross-validated R^2 gain from adding `gamma_1` and `gamma_2`
  to the second-order tensor base (Table 3). Also reported: a cubic sensitivity
  version, the earlier MD, MD^2, FA set, and a nested F test showing that age
  needs the second-order terms in every region.
- **partition**: the symmetric comparison for age (Table S2). FA, MD, and
  `gamma_avg` each alone with its square, and the tensor and coherence families
  (each three metrics to second order) alone, together, and entered last.
- **bands**: the ell=2 and ell>=4 shares of anisotropic power.
- **sex**: age x sex interaction per cell and sex-stratified correlations (Supporting Table S4).
- **slopes**: the per-decade age slope of each region mean, and the coupling of each
  descriptor to MD at fixed FA (with and without age), which the simulations use.

Then `v1_review_checks.py` (needs `RAWDWI_ROOT`) counts each scan's volumes and checks its direction set, and
repeats the key analyses without the 16 shortened acquisitions and with noise removed from the tensor-adjusted test.
Its per-scan table `HCP/v1_acquisition.csv` is participant-level. `v1_entropy_share.py` reads the region tables and writes `HCP/v1_entropy_share.csv`: how much of
`H_SH` is the binary entropy of `R_aniso` (the chain rule gives `H_SH = h(R_aniso) + CDCI_SH` exactly),
and the correlation of `H_SH` with `R_aniso` across participants.

### Step 4: Noise-injection test
```bash
python analysis/noise_injection.py 4        # -> HCP/noise_injection.csv (participant-level)
python analysis/noise_injection_summary.py  # -> HCP/noise_injection_summary.csv
```
Complex Gaussian noise is added to the 50 screen scans at three levels. The
descriptors are refit in deep white matter, and the slope of each descriptor on
the normalized noise power is multiplied by the cohort's age trend in noise
power. The result is the share of the observed age slope that the noise bias
alone could produce, with a bootstrap interval.

```bash
python analysis/noise_injection.py 4 --models rician chi4 --out "$MODELLIGHT_DATA/HCP/noise_injection_v2.csv"
python analysis/noise_injection_summary.py --in noise_injection_v2.csv --out noise_injection_summary_v2.csv
python analysis/noise_model_check.py        # -> analysis/reference_outputs/noise_model_check.csv
```
The second run repeats the test under a heavier noise model (a 4-channel
noncentral chi) that matches the b = 3000 floor in the processed data.
`noise_model_check.py` compares the two models. Both outputs are aggregate, and
copies are in `analysis/reference_outputs/`.

```bash
python analysis/noise_injection.py 4 --models avg4 avg5 --out "$MODELLIGHT_DATA/HCP/noise_injection_v3.csv"
python analysis/noise_injection_summary.py --in noise_injection_v3.csv --out noise_injection_summary_v3.csv
python analysis/noise_model_check.py        # reads the v2 and v3 summaries
python analysis/noise_model_calibration.py  # -> analysis/reference_outputs/noise_model_calibration.csv (about 14 min)
```
The processed HCP-A data are averages of Rician images (AP/PA averaging plus
resampling, an effective count of 4.2 to 4.5 from the cohort floor). The third run
injects noise as the mean of 4 or 5 Rician images. Their noise cannot be raised
exactly from the magnitude alone, so `noise_model_calibration.py` checks each
injection against a simulated truth (averaged Rician voxels at b0 SNR 30). It
reports the injected sensitivity over the true sensitivity per descriptor. The
5-image injection (avg5) came closest, so it is the primary noise test, with the
Rician and chi4 runs as bounds. The calibration is synthetic, with no
participant data.

### Step 5: Phenotype screen
```bash
python analysis/v1_phenotype_screen.py      # -> HCP/v1_phenotype_screen.csv (aggregate)
```
Exploratory. Cognition at the scan's visit against FA, MD, and `gamma_avg` alone and
the symmetric family comparison, beyond age, its square, sex, site, motion,
outliers, and education (Table S3).

### Step 9: Within-person change (longitudinal)
```bash
python analysis/followup_cohort.py all 4    # -> HCP/followup_cohort.csv (participant-level)
python analysis/longitudinal.py             # -> HCP/longitudinal.csv (aggregate)
```
`followup_cohort.py` runs the per-scan code of `v1_cohort.py` unchanged on every later visit
(V2 to V4) of the first-visit cohort, with age at each visit from the AABC records.
`longitudinal.py` keeps standard acquisitions, needs two or more visits per participant, and fits
a linear mixed-effects model with a random intercept per participant: descriptor ~ age at the
first visit + time since the first visit (exact, from `days_from_V1`) + sex + site + motion +
outlier fraction. The time coefficient is the within-person rate. Each model is fitted to the
measured descriptor, to the descriptor with its noise bias removed (noise-injection
sensitivities), and with the concurrent second-order tensor added. Rates are compared with the
cross-sectional age slope of the same participants' first visits, with the same adjustment.

```bash
python analysis/longitudinal_checks.py      # -> HCP/longitudinal_checks.csv (aggregate)
python analysis/phenotype_biomarkers.py     # -> HCP/phenotype_biomarkers.csv (aggregate)
```
`longitudinal_checks.py` asks whether the within-person change is aging or drift. It
reports the within-person change of the b0 SNR, the tensor-adjusted rate with the
time-varying noise power added and with the tensor split into person mean and deviation,
the rate per site, the rate at ages 45 and 75 beside the cross-sectional derivative, and
the rate within the HCP-A era alone and with a step for the AABC era (`study` in the AABC
records). `phenotype_biomarkers.py` is an exploratory screen of plasma, vascular-metabolic,
genetic, sleep, and physical biomarkers against the descriptors at the same visit, beyond
age, its square, sex, site, motion, and outliers, with the tensor and the noise power as
further adjustments. Step 9 is not yet reported in the manuscript. Aggregate copies of the
three outputs are in `analysis/reference_outputs/`.

### Step 6: Simulations and figures
```bash
python figure_scripts/crossing_count_sim.py          # Figure S2 values: gamma against the number of fiber populations
python figure_scripts/aging_mechanism_sim.py         # Figure 8 values: which tissue changes move each descriptor
python figure_scripts/build_mechanism_figs.py        # Figure 8 and Figure S2
python figure_scripts/build_basis_figure.py          # Figure 1: SH and needlet basis glyphs
python figure_scripts/synthetic_needlet.py           # Figure S1 and Table 1 values: synthetic voxels
python figure_scripts/synthetic_glyphs.py            # Figure 2: the synthetic voxels' components and signal
python figure_scripts/gamma_fixed_spectrum.py        # Figure 3: coherence at a fixed power spectrum
python figure_scripts/schwab_eigen_fixed_spectrum.py # Schwab et al. eigenvalue features on the same family (Discussion, no figure)
python figure_scripts/dispersion_sim.py              # values for the dispersion sweep in the text
python figure_scripts/build_invariant_param_maps.py  # Figure 4: one participant's maps (reads one V1 zip)
python figure_scripts/build_invariant_figs.py        # Figures 5-7 and S3: primaries, SCR scatter, grids at both shells
python figure_scripts/rotation_invariance_sim.py     # rotation sweep (the 0.05% invariance check in the Methods, no figure)
python figure_scripts/build_graphical_abstract.py    # graphical abstract
```
The synthetic simulations need no data and write their values to
`analysis/reference_outputs/`. `aging_mechanism_sim.py` also reads the cohort's
aggregate outputs (`v1_age_slopes.csv`, `v1_condition.csv`, `v1_grid.csv`) from there,
so copy them in after Step 3. `build_invariant_figs.py` and
`build_graphical_abstract.py` read `HCP/v1_regions_b{1500,3000}.csv`.
`build_invariant_param_maps.py` takes an optional `Subject_ID`. Without one it
uses the median-age participant among those aged 50 to 60. It shows voxels with
FA above 0.15 and scales each map from its 1st to its 99th percentile. It prints
the participant ID to the console only. Do not publish the ID.

### Step 7: Tables
```bash
python figure_scripts/build_tables.py               # reads $MODELLIGHT_DATA/HCP/
python figure_scripts/build_tables.py --reference   # reads analysis/reference_outputs/
```
Generates the bodies of Tables 1 to 3 and Supporting Information Tables S1 to S4
from the CSVs above and writes them to `tables/`. If the manuscript and supporting information are found (`MODELLIGHT_TEX`,
`MODELLIGHT_SI`), every generated row is compared with the manuscript row,
and the script exits non-zero on any difference. Expected last line:
`ALL TABLES MATCH`.

### Step 8: Self-test
```bash
python analysis/reproduce_stats.py               # reads $MODELLIGHT_DATA/HCP/
python analysis/reproduce_stats.py --reference   # reads analysis/reference_outputs/ (no data needed)
```
`reproduce_stats.py` checks every number the manuscript quotes: the cohort
results (primaries, the FA dissociation, reliability, conditioning, noise bias,
grid, high-b replication, sex differences, symmetric comparison, phenotype screen)
and the simulation results (synthetic voxels, dispersion sweep, crossing count,
fixed spectrum, aging mechanisms, rotation sweep). It formats each value
at the precision the paper quotes and compares the two, printing `[ OK ]` or
`[FAIL]`, and exits non-zero if anything disagrees. With the participant-level
region tables present it also checks the cohort description. Expected last line:
`ALL CHECKS PASSED`.

## Where each result comes from
| Manuscript item | Script | Output |
|---|---|---|
| Figure 1 | `figure_scripts/build_basis_figure.py` | `sh_needlet_basis.png` |
| Figure 2 | `figure_scripts/synthetic_glyphs.py` | `synthetic_glyphs.png` |
| Table 1, Figure S1, synthetic-voxel text | `figure_scripts/synthetic_needlet.py` | `synthetic_needlet.png`, `reference_outputs/synthetic_needlet.csv` |
| Dispersion sweep (text) | `figure_scripts/dispersion_sim.py` | `reference_outputs/dispersion_sim_*.csv` |
| Figure 3 | `figure_scripts/gamma_fixed_spectrum.py` | `gamma_fixed_spectrum.png`, `reference_outputs/gamma_fixed_spectrum.csv` |
| Schwab et al. eigenvalue features at a fixed spectrum (Discussion, Table 4) | `figure_scripts/schwab_eigen_fixed_spectrum.py` (after `gamma_fixed_spectrum.py`) | `reference_outputs/schwab_eigen_fixed_spectrum.csv` |
| Figure 4 | `figure_scripts/build_invariant_param_maps.py` | `param_maps.png` |
| Cohort description, primaries, grid, conditioning, high-b, sex, Tables 2 and 3, Table S4 | `analysis/v1_cohort.py`, then `analysis/v1_analysis.py` | `HCP/v1_*.csv` |
| Table S1, every descriptor after adjusting for the tensor | `analysis/v1_analysis.py` | `HCP/v1_condition.csv` |
| H_SH as the binary entropy of R_aniso (Results, Discussion) | `analysis/v1_entropy_share.py` | `HCP/v1_entropy_share.csv` |
| Release and cohort counts, shortened acquisitions, direction-set uniformity, relation to FA and MD, noise and the tensor-adjusted residual, sensitivity to the shortened scans | `analysis/v1_review_checks.py` | `HCP/v1_cohort_counts.csv`, `HCP/v1_review_checks.csv` |
| Figures 5 to 7 and S3 | `figure_scripts/build_invariant_figs.py` | `hcpaging_fig1.png` to `hcpaging_fig4.png` |
| Noise bias | `analysis/noise_injection.py`, then `analysis/noise_injection_summary.py` | `HCP/noise_injection_summary.csv` |
| Table S2, symmetric comparison | `analysis/v1_analysis.py` | `HCP/v1_partition.csv` |
| Table S3, phenotype screen | `analysis/v1_phenotype_screen.py` | `HCP/v1_phenotype_screen.csv` |
| Figure S2, crossing count | `figure_scripts/crossing_count_sim.py`, then `build_mechanism_figs.py` | `crossing_count.png`, `reference_outputs/crossing_count_sim.csv` |
| Figure 8, aging mechanisms, diffusivity sweep | `figure_scripts/aging_mechanism_sim.py`, then `build_mechanism_figs.py` | `aging_mechanisms.png`, `reference_outputs/aging_sim_*.csv` |
| Rotation sweep, the 0.05% invariance check in the Methods (no figure) | `figure_scripts/rotation_invariance_sim.py` | `rotation_invariance.png`, `reference_outputs/rotation_invariance_sim.csv` |
| Graphical abstract | `figure_scripts/build_graphical_abstract.py` | `graphical_abstract.png` |
| Typeset tables | `figure_scripts/build_tables.py` | `tables/*.tex` |
| Every quoted number | `analysis/reproduce_stats.py` | pass/fail report |

## Environment variables
| Variable | Default | What it points to |
|---|---|---|
| `MODELLIGHT_DATA` | `.` | folder that contains `HCP/`, which holds the inputs and every output table |
| `RAWDWI_ROOT` | `.` | folder of the raw `<Subject_ID>_V1_MR_DiffusionRecommended.zip` files |
| `ATLAS_DIR` | `$FSLDIR/data/atlases/JHU` | folder of `JHU-ICBM-FA-1mm.nii.gz` and the 48-label `JHU-ICBM-labels-1mm.nii.gz` |
| `FMRIB58_FA` | see Reference images | path of `FMRIB58_FA_1mm.nii.gz`, the registration target |
| `SCRATCH_DIR` | system temp | temporary unzip space |
| `MODELLIGHT_FIGS` | `../paper-diffusion-model-light/nmrbiomed_submission/figures` | where figures are written |
| `MODELLIGHT_TABLES` | `tables/` | where `build_tables.py` writes the table bodies |
| `MODELLIGHT_TEX` | `../paper-diffusion-model-light/nmrbiomed_submission/main.tex` | manuscript that `build_tables.py` compares against |
| `MODELLIGHT_SI` | `supporting_information.tex` next to `MODELLIGHT_TEX` | supporting information that `build_tables.py` compares against |
| `V1_N_SCREEN` | `50` | number of participants in the two-registration screen |
| `SCREEN_R` | `0.9` | screen threshold in `v1_analysis.py` |

Nothing imports from another repository.

## Statistical conventions
- One scan per participant (V1). Every quantity, including the covariates, comes
  from that scan. Participants recorded as "90 or older" are coded as 90.
- Age associations are partial correlations adjusted for sex, imaging site, head
  motion, and eddy-outlier fraction. Head motion is the mean of
  `eddy_restricted_movement_rms` relative to the previous volume. Using sex as the
  only covariate changes every estimate by |dr| <= 0.03.
- The four pre-specified primaries are Bonferroni-corrected (0.05/4). The
  exploratory descriptor x region grid uses BH-FDR (q < 0.05).
- "Tensor-adjusted" means adjusted for the tensor modeled to second order. Age is
  not linear in the tensor metrics, so a linear tensor model is misspecified,
  and partial correlations from it can move in either direction.
- All continuous predictors in the conditioning and prediction models are
  z-scored. Squared terms such as the centred MD^2 are about 1e-8 in raw units,
  and least-squares solvers can silently drop a column at that scale, which
  inflates the cross-validated increment.
- The pre-specified tests lie in CR_all and SCR, whose region means reproduce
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
