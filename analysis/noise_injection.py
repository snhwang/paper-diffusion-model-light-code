"""Noise-injection test: how much of each descriptor's age association could the noise bias produce?

Regressing on a per-subject SNR is not interpretable here, because b0 SNR rises with age (white-matter
T2 lengthens), so SNR is collinear with age-linked tissue change. Instead we measure the causal
sensitivity of each descriptor to noise directly: add known complex Gaussian noise to each subject's
magnitude data (all volumes), refit, and record the shift per unit of normalized noise power
(sigma^2 / S0^2). Multiplying that slope by the cohort's age trend in noise power gives the age slope
the noise bias alone would produce, to compare with the observed age slope.

Subjects: the 50 age-stratified screen subjects of the V1 rerun (HCP/v1_cohort.csv, reg == "lin").
Region: deep white matter (brain mask eroded 3 voxels, FA > 0.3), no registration needed.
Noise levels: added variance k * sigma0^2 with k in {0, 0.25, 0.5, 1}, sigma0 = median b0 temporal SD
in deep WM. Slopes use k in {0, 0.25, 0.5} (the local derivative that between-subject SNR spans).

Noise models (--models, added 5 Nov 2026):
  rician  one complex channel: |M + a| with a ~ N(0, sa^2) in each of 2 components (the original test).
  chi4    a 4-channel noncentral chi: 8 components. The HCP-A b = 3000 CSF floor is 2.72 sigma with
          mean/SD 3.97, against 1.25 and 1.91 for one Rician image and 2.74 and 3.94 for this model
          (paper-profile-noise-floor/NOTE_b3000_floor_2026-11-04.md). Adding an isotropic Gaussian to an
          8-vector gives a length whose law depends on the vector only through its length M, so
          sqrt((M + a1)^2 + a2^2 + ... + a8^2) raises the noise of such data exactly, from M alone.
  avg4, avg5  the mean of 4 or 5 Rician images, each with sa^2 * n per component, so the added high-SNR
          variance is sa^2 as in the others (added 5 Nov 2026). The floor ladder on the unprocessed HCP-A runs
          (paper-profile-noise-floor/analysis/b3000_step_ladder_summary.csv, 5 sessions) found single raw runs
          Rician (CSF mean/SD 1.93 to 2.00) and the processed data averaged magnitudes (3.82 to 4.17, so
          n_eff = 0.2732 (mean/SD)^2 = 4.0 to 4.75). The heavy floor is the AP/PA combination and resampling,
          not coil channels. Averaged magnitudes cannot be raised exactly from M alone: this injection is exact
          at high SNR (rectification bias n sa^2 / 2A, against sa^2 / 2A for rician and 7 sa^2 / 2A for chi4) and
          raises the zero-signal floor less than the true model does.
  The noise power sigma^2 / S0^2 is the added high-SNR variance in every model, so the sensitivities are in the
  same units. The k = 0 row is the same data for every model. Each model has its own seeded draws.

Tensor (19 Nov 2026, PLAN_noise_tensor_adrd_v2): the WLS tensor fit of each noisy copy also gives MD, AD and RD,
  from the same fit as FA. --tensor-only skips the SH and needlet steps. It draws the same noise, because each
  model keeps its own stream and add_noise is called in the same order. --first N runs the first N screen scans.

Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): gamma comes from paper_setting.py. By default
  (MODELLIGHT_COHORT=v2) that is standard needlets with B = 2.5, summary and scales 1 and 2, the screen scans come
  from HCP/v2_cohort.csv (the same 50), and the default output is HCP/v2_noise_injection.csv. MODELLIGHT_COHORT=v1
  gives the earlier hand-set windows and names. Each model keeps its own seeded stream, so a run with all four models
  draws the same noise as the earlier rician/chi4 (v2) and avg4/avg5 (v3) runs.

Output: HCP/noise_injection.csv (subject x shell x k, with a model column), printed slopes.
Usage: python noise_injection.py [n_workers] [--models rician chi4 avg4 avg5] [--out HCP/noise_injection_v2.csv]
       [--tensor-only] [--first N]
Env: MODELLIGHT_DATA, RAWDWI_ROOT, SCRATCH_DIR. Output is participant-level: keep it out of any public repo.
"""
import argparse
import os
import sys
import zlib
import shutil
import tempfile
import zipfile
import warnings
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent                      # analysis/
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))  # sh_needlet_core, invariant_needlet
# Data root (see README): MODELLIGHT_DATA/HCP holds the cohort CSVs. Raw DiffusionRecommended zips
# are read from RAWDWI_ROOT. JHU atlases come from ATLAS_DIR (default = FSL's JHU atlas dir).
import paper_setting as PS  # noqa: E402  (gamma construction and file names, Stage C step C4)
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ATLAS_DIR = Path(os.environ.get("ATLAS_DIR", str(Path(os.environ.get("FSLDIR", "/usr/share/fsl")) / "data" / "atlases" / "JHU")))
ZIPROOT = Path(os.environ.get("RAWDWI_ROOT", "."))
SCRATCH = os.environ.get("SCRATCH_DIR") or None
OUT = HCP / PS.name("noise_injection.csv")
KS = [0.0, 0.25, 0.5, 1.0]
SHELLS, TOL, ORDER = (1500, 3000), 150, 6
WANT = {"data.nii.gz": "T1w/Diffusion/data.nii.gz", "bvals": "T1w/Diffusion/bvals",
        "bvecs": "T1w/Diffusion/bvecs", "mask.nii.gz": "T1w/Diffusion/nodif_brain_mask.nii.gz"}
DESC = ["FA", "R_aniso", "H_SH_bp"] + PS.GAMMA_COLS + [
        "H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "E2_frac", "Ege4_frac",     # shape descriptors added 5 Nov 2026
        "MD", "AD", "RD"]                                                    # tensor diffusivities added 19 Nov 2026
# Gaussian components behind each image, and images averaged. Key order fixes each model's seed stream
NOISE = {"rician": (2, 1), "chi4": (8, 1), "avg4": (2, 4), "avg5": (2, 5)}


def peak_gb():
    """This process's peak working set (Windows) or max RSS (Linux), in GB, for booking the next run."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                           [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                            "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            c = PMC(); c.cb = ctypes.sizeof(c)
            k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE      # a 64-bit pseudo-handle, not a C int
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return float("nan")
            return c.PeakWorkingSetSize / 1e9
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except Exception:
        return float("nan")


def add_noise(dd, sa, ncomp, nimg, rng):
    """The mean of nimg images |y + a|, for |y| = dd, y in R^ncomp and a ~ N(0, nimg sa^2 I).

    With nimg = 1 this is exact from dd alone (see the header), and its draws are those of the first run.
    """
    s = sa * np.sqrt(nimg)
    out = 0
    for _ in range(nimg):
        m = (dd + rng.normal(0, s, dd.shape).astype(np.float32)) ** 2
        for _ in range(ncomp - 1):
            m += rng.normal(0, s, dd.shape).astype(np.float32) ** 2
        out = out + np.sqrt(m)
    return out / nimg


def extract(zp, tmp):
    out = {}
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        for key, suffix in WANT.items():
            m = [n for n in names if n.endswith(suffix)]
            if not m:
                return None
            dest = Path(tmp) / key
            with z.open(m[0]) as src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
            out[key] = dest
    return out


def fa_of(d, bv, bvec, mask, method="WLS"):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    return np.nan_to_num(TensorModel(gradient_table(bv, bvecs=bvec.T), fit_method=method).fit(d, mask=mask).fa)


def tensor_of(d, bv, bvec, mask, method="WLS"):
    """FA, MD, AD and RD from one tensor fit. FA is the same call as fa_of."""
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    fit = TensorModel(gradient_table(bv, bvecs=bvec.T), fit_method=method).fit(d, mask=mask)
    return {k: np.nan_to_num(getattr(fit, k)) for k in ("fa", "md", "ad", "rd")}


def one(args):
    sid, age, models, tensor_only = args
    import nibabel as nib
    from scipy.ndimage import binary_erosion
    if not tensor_only:
        import sh_needlet_core as core
        import invariant_needlet as inv
        from v1_cohort import band_fracs
    tmp = tempfile.mkdtemp(prefix=f"ni_{sid}_", dir=SCRATCH)
    # str hash() is salted per process, so the first run's draws cannot be repeated. crc32 is fixed
    rngs = {m: np.random.default_rng([zlib.crc32(sid.encode()), i]) for i, m in enumerate(NOISE) if m in models}
    try:
        f = extract(ZIPROOT / f"{sid}_V1_MR_DiffusionRecommended.zip", tmp)
        if f is None:
            return []
        dwi = np.asarray(nib.load(str(f["data.nii.gz"])).dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        b0 = bvals < 50
        s15 = b0 | (np.abs(bvals - 1500) <= TOL)
        fa = fa_of(dwi[..., s15], bvals[s15], bvecs[:, s15], mask, "OLS")
        wm = binary_erosion(mask, iterations=3) & (fa > 0.3)
        xs, ys, zs = np.where(wm)
        sl = tuple(slice(max(0, v.min() - 1), v.max() + 2) for v in (xs, ys, zs))
        d0 = np.ascontiguousarray(dwi[sl]); wm_c = wm[sl]; del dwi
        s0 = d0[..., b0].mean(-1); sd0 = d0[..., b0].std(-1, ddof=1)
        sigma0 = float(np.median(sd0[wm_c]))
        rows = []
        for shell in SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= TOL)
            bv, bvec = bvals[sel], bvecs[:, sel]
            for k in KS:
                sa = np.sqrt(k) * sigma0
                for i, model in enumerate(models):
                    if k == 0 and i > 0:                     # the unchanged data, the same for every model
                        rows.append(dict(rows[-1], model=model))
                        continue
                    dd = add_noise(d0[..., sel], sa, *NOISE[model], rngs[model]) if k > 0 else d0[..., sel]
                    s0k = dd[..., bv < 50].mean(-1)
                    npow = float(np.median((sd0[wm_c] ** 2 + sa ** 2) / np.maximum(s0k[wm_c], 1e-6) ** 2))
                    ten = tensor_of(dd, bv, bvec, wm_c)
                    maps = {"FA": ten["fa"]}
                    if not tensor_only:
                        sh, _ = core.compute_spherical_harmonics_decomposition(dd, bv, bvec, wm_c, ORDER)
                        bp = inv.sh_bandpower_invariants(sh, mask=wm_c)
                        e2f, eg4 = band_fracs(sh)
                        maps.update({"R_aniso": bp["R_aniso"], "H_SH_bp": bp["H_SH_bp"]})
                        maps.update(PS.gamma_maps(sh, wm_c))
                        maps.update({"H_aniso_bp": bp["H_aniso_bp"],
                                     "PR_aniso_bp": bp["PR_aniso_bp"], "CDCI_bp": bp["CDCI_bp"],
                                     "E2_frac": e2f, "Ege4_frac": eg4})
                    maps.update({"MD": ten["md"], "AD": ten["ad"], "RD": ten["rd"]})
                    row = dict(Subject_ID=sid, age=age, model=model, shell=shell, k=k, noisepow=npow,
                               sigma0=sigma0, nvox=int(wm_c.sum()))
                    for m, arr in maps.items():
                        row[m] = float(arr[wm_c].mean())
                    rows.append(row)
        print(f"worker {os.getpid()}: peak working set {peak_gb():.1f} GB", flush=True)
        return rows
    except Exception as e:
        print(f"{sid}: {type(e).__name__}: {e}", flush=True)
        return []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", nargs="?", type=int, default=4)
    ap.add_argument("--models", nargs="+", choices=list(NOISE), default=["rician"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tensor-only", action="store_true", help="FA, MD, AD and RD only (no SH or needlet steps)")
    ap.add_argument("--first", type=int, default=None, help="run only the first N screen scans (pilot)")
    a = ap.parse_args()
    out = a.out
    PS.check_scales()
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}", flush=True)
    V = PS.read_cohort(HCP, usecols=["Subject_ID", "age", "reg"])
    scr = V[V.reg == "lin"].drop_duplicates("Subject_ID")[["Subject_ID", "age"]]
    if a.first:
        scr = scr.head(a.first)
    done = set(pd.read_csv(out, usecols=["Subject_ID"]).Subject_ID) if out.exists() else set()
    jobs = [(r.Subject_ID, r.age, a.models, a.tensor_only) for r in scr.itertuples() if r.Subject_ID not in done]
    print(f"screen subjects {len(scr)}, todo {len(jobs)}, workers {a.workers}, models {a.models}, "
          f"tensor only {a.tensor_only}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            rows = fu.result()
            if rows:
                pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            if i % 5 == 0:
                print(f"[{i}/{len(jobs)}]", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
