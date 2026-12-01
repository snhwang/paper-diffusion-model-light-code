"""Noise-floor-corrected anisotropy (CV_D^2) at every scan of the yearly-change analysis (ASNR abstract 39, F0).

NOT USED. F0 was cancelled in SPEC_39 v3 (29 Oct 2026), because the within-person change of floor-corrected
CV_D^2 is ISMRM 26's result. It never wrote output. Kept because its label check reproduces v1_cohort exactly.

Written 29 October 2026 for SPEC_39 v2, at Scott's request (floor-corrected anisotropy as a secondary metric).
The scans are those of yearly_change.py: every standard-protocol scan of the participants with two or more
(longitudinal_checks.table(), CR_all, b = 1500). The per-scan steps are those of v1_cohort.one() up to the
labels, so the JHU labels are the ones the other metrics used:
  zip          RAWDWI_ROOT/<id>_<visit>_MR_DiffusionRecommended.zip, extracted by v1_cohort.extract()
  labels       v1_cohort's OLS b0 + b1500 FA, then sh_needlet_core.register_atlas_to_subject (FLIRT + FNIRT)
  voxels       the seven core regions of v1_analysis.CORE, inside the brain mask
Per voxel and shell, as abstract 35 (ASNR2027/sleep/r1_floor.py) and the noise-floor paper
(paper-profile-noise-floor/analysis/hcp_floor_single_shell.py):
  window       b0 > 0, b0 SD > 0, FA of the b0 + b1500 WLS tensor finite and below 0.999, shell mean D
               0.4 to 1.5e-3 (b = 1500) or 0.25 to 1.2e-3 (b = 3000)
  profile      D_i = max(-ln(S_i/S0)/b, 1e-5) over the shell's directions
  raw          CV_D^2 = var(D)/mean(D)^2
  floor        F = (1 - 1/N) s^2/Dbar^2, s^2 the residual variance of an l <= 4 fit (K = 15)
  corrected    raw - F
Per region and shell: the median over window voxels (primary, as 35 and the TN abstract), and the mean.
A label check is written with each scan, the voxel-weighted mean FA of the shell's WLS tensor in the region,
which must reproduce the FA of the long table (yearly_change_floor.py --check).

Output HCP/yearly_change_floor.csv, one row per scan x region x shell. Participant level, resumable, never
committed (AABC data use terms). Prints counts only.
Usage (WSL, ~/venvs/modellight, FSLDIR set):
  python yearly_change_floor.py [n_scans|all] [n_workers]     (defaults all, 4)
  python yearly_change_floor.py --check                       FA agreement with the long table
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_cohort as C  # noqa: E402
from v1_analysis import CORE  # noqa: E402

HCP = C.HCP
OUT = HCP / "yearly_change_floor.csv"
K = 15
WINDOW = {1500: (0.4e-3, 1.5e-3), 3000: (0.25e-3, 1.2e-3)}


def sh_basis(G, lmax=4):
    """Real symmetric SH basis, as paper-profile-noise-floor/analysis/hcp_floor_group.sh_basis."""
    from scipy.special import sph_harm_y
    x, y, z = G.T
    theta, phi = np.arccos(np.clip(z, -1, 1)), np.arctan2(y, x)
    cols = []
    for l in range(0, lmax + 1, 2):
        for m in range(-l, l + 1):
            Y = sph_harm_y(l, abs(m), theta, phi)
            cols.append(np.sqrt(2) * Y.imag if m < 0 else (Y.real if m == 0 else np.sqrt(2) * Y.real))
    return np.column_stack(cols)


def profile_floor(V, bval, bvec, fa, shell):
    """Raw CV_D^2, floor and corrected value per window voxel, for voxel rows V (nvox x nvol)."""
    b0s = V[:, bval < 50]
    b0, sd0 = b0s.mean(1), b0s.std(1, ddof=1)
    sh = np.abs(bval - shell) < 100
    md = -np.log(np.maximum(V[:, sh].mean(1), 1e-6) / np.maximum(b0, 1e-6)) / shell
    lo, hi = WINDOW[shell]
    ok = (b0 > 0) & (sd0 > 0) & np.isfinite(fa) & (fa < 0.999) & (md > lo) & (md < hi)
    S, S0 = V[ok][:, sh], b0[ok][:, None]
    G = bvec[:, sh].T
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    n = G.shape[0]
    Y = sh_basis(G)
    P = Y @ np.linalg.pinv(Y)
    D = np.maximum(-np.log(np.maximum(S, 1e-6) / np.maximum(S0, 1e-6)) / shell, 1e-5)
    Db = D.mean(1)
    raw = D.var(1) / Db ** 2
    floor = (1 - 1 / n) * (((D - D @ P.T) ** 2).sum(1) / (n - K)) / Db ** 2
    return ok, raw, floor, raw - floor


def scans():
    """The scans of yearly_change.py: standard scans of participants with two or more."""
    import longitudinal_checks as LC
    s = LC.prep(LC.table(), 1500, "CR_all")
    return sorted(zip(s.Subject_ID.astype(str), s.visit))


def one(args):
    sid, visit = args
    import nibabel as nib
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="ycf_", dir=C.SCRATCH)
    try:
        f = C.extract(C.ZIPROOT / f"{sid}_{visit}_MR_DiffusionRecommended.zip", tmp)
        if f is None:
            return [dict(Subject_ID=sid, visit=visit, error="extract")]
        img = nib.load(str(f["data.nii.gz"]))
        dwi = np.asarray(img.dataobj, np.float32)
        bval = np.loadtxt(f["bvals"])
        bvec = np.loadtxt(f["bvecs"])
        bvec = bvec if bvec.shape[0] == 3 else bvec.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        s15 = (bval < 50) | (np.abs(bval - 1500) <= C.TOL)
        fa_reg = C.tensor_maps(dwi[..., s15], bval[s15], bvec[:, s15], mask, method="OLS")["fa"]  # as v1_cohort
        fap, mp = Path(tmp) / "fa.nii.gz", Path(tmp) / "m.nii.gz"
        nib.save(nib.Nifti1Image(fa_reg.astype(np.float32), img.affine, img.header), str(fap))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))
        reg = core.register_atlas_to_subject(fap, C.ATLAS_FA, C.ATLAS_LAB, Path(tmp) / "atlas_nonlin",
                                             use_nonlinear=True, brain_mask_path=mp)
        lab = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
        core_vox = np.isin(lab, sorted({x for v in CORE.values() for x in v})) & mask
        V = dwi[core_vox].astype(np.float64)
        labv = lab[core_vox]
        del dwi
        # window FA, as r1_floor.b1500_fa: the WLS tensor of b0 + b1500, used at both shells
        win_fa = C.tensor_maps(V[:, s15][:, None, None, :], bval[s15], bvec[:, s15], None)["fa"][:, 0, 0]
        rows = []
        for shell in C.SHELLS:
            sel = (bval < 50) | (np.abs(bval - shell) <= C.TOL)
            fa_shell = C.tensor_maps(V[:, sel][:, None, None, :], bval[sel], bvec[:, sel], None)["fa"][:, 0, 0]
            ok, raw, floor, corr = profile_floor(V, bval, bvec, win_fa, shell)
            okl = labv[ok]
            for roi, labs in CORE.items():
                inr = np.isin(okl, labs)
                rec = dict(Subject_ID=sid, visit=visit, ROI=roi, shell=shell, nvox=int(np.isin(labv, labs).sum()),
                           n_ok=int(inr.sum()), fa_check=float(fa_shell[np.isin(labv, labs)].mean()))
                if inr.sum() >= 10:
                    rec.update(raw_med=float(np.median(raw[inr])), floor_med=float(np.median(floor[inr])),
                               corr_med=float(np.median(corr[inr])), corr_mean=float(corr[inr].mean()),
                               share_med=float(np.median(floor[inr] / raw[inr])))
                rows.append(rec)
        for r in rows:
            r["seconds"] = round(time.time() - t0, 1)
        return rows
    except Exception as e:
        return [dict(Subject_ID=sid, visit=visit, error=f"{type(e).__name__}: {str(e)[:200]}")]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(n, workers):
    C.check_atlas()
    todo = scans()
    print(f"{len(todo)} scans in the yearly-change set", flush=True)
    if OUT.exists():
        d = pd.read_csv(OUT, usecols=["Subject_ID", "visit"])
        done = set(zip(d.Subject_ID.astype(str), d.visit))
        todo = [j for j in todo if j not in done]
    todo = todo[:n] if n else todo
    print(f"{len(todo)} to run on {workers} workers", flush=True)
    t0, nerr = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            rows = fu.result()
            if "error" in rows[0]:
                nerr += 1
                print(f"  scan {k}: failed ({rows[0]['error'][:120]})", flush=True)
                continue
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False, float_format="%.8g")
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)} scans, {el / 60:.0f} min, ETA {el / k * (len(todo) - k) / 60:.0f} min, "
                      f"{nerr} failed", flush=True)


def check():
    """The labels must be v1_cohort's: region FA here against the long table's FA, per region and shell."""
    import longitudinal as L
    F = pd.read_csv(OUT)
    F = F[F.n_ok.notna()]
    R = L.region_table()[["Subject_ID", "visit", "ROI", "shell", "FA"]]
    M = F.merge(R, on=["Subject_ID", "visit", "ROI", "shell"])
    out = M.groupby(["shell", "ROI"]).apply(lambda g: pd.Series(dict(
        n=len(g), r=np.corrcoef(g.fa_check, g.FA)[0, 1], max_abs_diff=(g.fa_check - g.FA).abs().max())))
    print(f"{F[['Subject_ID', 'visit']].drop_duplicates().shape[0]} scans in {OUT.name}")
    print(out.round(5).to_string())
    print("median seconds per scan", F.drop_duplicates(["Subject_ID", "visit"]).seconds.median())


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        run(int(a[0]) if a and a[0] != "all" else 0, int(a[1]) if len(a) > 1 else 4)
