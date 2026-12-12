"""One setting for the paper's gamma construction and cohort build (Stage C, PLAN_stage_c_needlets_v1.md in the paper
repo, sha256 05ebd32b, approved by Scott 2026-12-06 21:22, step C4, written 2026-12-07).

MODELLIGHT_COHORT=v2 (the default from C4 on). The cohort is HCP/v2_cohort.csv (C3, job 1725) and gamma uses standard
  needlets with B = 2.5 (chosen in C2, job 1709). At B = 2.5 and order 6 the scales are j = 0 (l = 2 alone),
  j = 1 (l = 2, 4, 6) and j = 2 (l = 4, 6). The gamma of a scale that holds l = 2 alone is 8/15 in every voxel,
  so the summary leaves scale 0 out (gamma_inv_excl_l2only) and the per-scale analyses use scales 1 and 2.
MODELLIGHT_MEASURE=K (v2 only; default gamma). The needlet kurtosis NK = 1/(1 - gamma) in place of gamma
  (PLAN_kurtosis_v1.md in the paper repo, sha256 908ffa32, approved by Scott 2026-12-10, symbols NK_1, NK_2 and NK).
  read_cohort returns gamma (the per-label means of the voxel gamma) in both modes. A script converts once it has a
  region's voxel-weighted mean of gamma, with region_measure (a frame) or to_measure (values), so a region value is
  1/(1 - region mean of gamma), the harmonic mean of the voxel NK over all the region's voxels (plan section 1), and
  the summary is the energy-weighted harmonic mean of NK_1 and NK_2. (Until 2026-12-11 read_cohort converted each
  label before regions were formed. The K check of 2026-12-10, v2k_vs_v2_check_v1.csv, ran that way.) Columns keep
  their gamma names, and outputs carry a v2k_ prefix. gamma_maps still returns gamma in every mode, because a script that averages voxels must average gamma
  (equivalently 1/NK) and convert the mean with to_measure. A script that reports single voxels converts each one.
  sym() gives the axis and table label of the measure in either mode.
MODELLIGHT_COHORT=v1. The earlier record: HCP/v1_cohort.csv and the hand-set windows (discrete, scales 0 to 2). Every
  output keeps its v1 name, so a v1 run reproduces the stored v1 files.

Every script reads gamma under the v1 names: gamma_inv is the summary and gamma_inv_scale<j> is scale j. Outputs of a
v2 run carry a v2_ prefix (v1_grid.csv becomes v2_grid.csv, noise_injection.csv becomes v2_noise_injection.csv), so
the v1 outputs stay on disk unchanged. The default of invariant_needlet_descriptors stays the hand-set windows, so
other projects that call it are not changed.
"""
import os
from pathlib import Path

TAG = os.environ.get("MODELLIGHT_COHORT", "v2")
if TAG not in ("v1", "v2"):
    raise SystemExit(f"MODELLIGHT_COHORT must be v1 or v2, not {TAG!r}")
MEASURE = os.environ.get("MODELLIGHT_MEASURE", "gamma")
if MEASURE not in ("gamma", "K") or (MEASURE == "K" and TAG != "v2"):
    raise SystemExit(f"MODELLIGHT_MEASURE must be gamma, or K with MODELLIGHT_COHORT=v2, not {MEASURE!r}")

ORDER = 6
if TAG == "v2":
    WINDOWS = dict(windows="standard", B=2.5)
    SCALES = [1, 2]
    V2_TAG = "B2p5"                       # the v2_cohort.csv column tag of this construction
else:
    WINDOWS = dict(windows="discrete")
    SCALES = [0, 1, 2]
    V2_TAG = None
SCALE_COLS = [f"gamma_inv_scale{j}" for j in SCALES]
GAMMA_COLS = ["gamma_inv"] + SCALE_COLS
LABEL = "standard needlets, B = 2.5 (scales 1 and 2)" if TAG == "v2" else "hand-set windows (scales 0 to 2)"


def name(f):
    """The file name of an output (or of an input another C4 script wrote) for this cohort."""
    f = str(f)
    if TAG == "v1":
        return f
    pre = "v2k_" if MEASURE == "K" else "v2_"
    return pre + (f[3:] if f.startswith("v1_") else f)


def cohort_file(hcp):
    return Path(hcp) / f"{TAG}_cohort.csv"


def _v2_map():
    m = {f"gamma_{V2_TAG}": "gamma_inv"}
    m.update({f"gamma_{V2_TAG}_s{j}": f"gamma_inv_scale{j}" for j in SCALES})
    return m


def read_cohort(hcp, usecols=None, **kw):
    """The cohort table, with gamma under the v1 names. In v2 the other constructions (B = 3, U, D) and the l = 2-only
    scale are dropped."""
    import pandas as pd
    if TAG == "v1":
        return pd.read_csv(cohort_file(hcp), usecols=usecols, **kw)
    m = _v2_map()
    back = {v: k for k, v in m.items()}
    cols = None if usecols is None else [back.get(c, c) for c in usecols]
    V = pd.read_csv(cohort_file(hcp), usecols=cols, **kw).rename(columns=m)
    drop = [c for c in V.columns if c.startswith("gamma_") and c not in GAMMA_COLS]
    return V.drop(columns=drop)


def check_scales():
    """Stop unless the construction's scales are as this module assumes (scale 0 alone holds l = 2 alone)."""
    import invariant_needlet as inv
    if WINDOWS["windows"] != "standard":
        return
    _, info = inv.standard_needlet_windows(ORDER, WINDOWS["B"])
    only = [d["j"] for d in info if d["l2_only"]]
    if [d["j"] for d in info] != [0, 1, 2] or only != [0]:
        raise SystemExit(f"paper_setting: unexpected scales for B = {WINDOWS['B']}: {info}")


def gamma_maps(sh, mask, **kw):
    """gamma maps for this construction, under the v1 names: gamma_inv (the summary) and gamma_inv_scale<j>."""
    import invariant_needlet as inv
    ni = inv.invariant_needlet_descriptors(sh, mask=mask, order=ORDER, **WINDOWS, **kw)
    out = {"gamma_inv": ni["gamma_inv_excl_l2only"] if WINDOWS["windows"] == "standard" else ni["gamma_inv"]}
    out.update({c: ni[c] for c in SCALE_COLS})
    return out


def region_measure(df):
    """A region-level frame (voxel-weighted means over each region) with its gamma columns in the reported measure:
    unchanged in gamma mode (the same object), a copy with NK = 1/(1 - gamma) in K mode."""
    if MEASURE != "K":
        return df
    df = df.copy()
    for c in GAMMA_COLS:
        if c in df.columns:
            df[c] = to_measure(df[c])
    return df


def to_measure(g):
    """gamma (one voxel, or a mean of gamma over voxels or participants' regions) in the reported measure: unchanged
    in gamma mode, NK = 1/(1 - gamma) in K mode. Works on floats, numpy arrays and pandas objects."""
    if MEASURE != "K":
        return g
    import numpy as np
    a = np.asarray(g, dtype=float)
    if np.any(a[np.isfinite(a)] >= 1):
        raise SystemExit("paper_setting.to_measure: a gamma of 1 or more has no NK")
    return 1.0 / (1.0 - g)


def from_measure(v):
    """The inverse of to_measure: gamma = 1 - 1/NK in K mode, unchanged in gamma mode."""
    if MEASURE != "K":
        return v
    return 1.0 - 1.0 / v


def mean_sd(df, by, cols):
    """Group means and SDs of per-voxel (or per-profile) values, by the plan's rule. For columns named gamma*, K mode
    averages gamma and converts the mean (the NK of the mean gamma, which is the harmonic mean of the voxel NK), and
    moves the SD of gamma by the delta method at that mean (dNK/dgamma = NK^2). Other columns, and gamma mode, are the
    plain group mean and SD. Returns (mean, sd) DataFrames indexed by the groups."""
    x = df[list(by) + list(cols)].copy()
    gc = [c for c in cols if c.startswith("gamma")]
    if MEASURE == "K" and gc:
        x[gc] = from_measure(x[gc])
    grp = x.groupby(list(by))[list(cols)]
    m, s = grp.mean(), grp.std()
    if MEASURE == "K" and gc:
        m[gc] = to_measure(m[gc])
        s[gc] = s[gc] * m[gc] ** 2
    return m, s


def sym(j=None, tex=True):
    r"""Label of the measure. j: None for the summary, or a scale number. tex=True gives matplotlib mathtext
    ($\gamma_1$ or $\mathrm{NK}_1$), tex=False plain text (gamma_1 or NK_1)."""
    base = (r"\mathrm{NK}" if tex else "NK") if MEASURE == "K" else (r"\gamma" if tex else "gamma")
    if j is None:
        return f"${base}$" if tex else base
    return f"${base}_{{{j}}}$" if tex else f"{base}_{j}"
