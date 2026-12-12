"""Spectrum-matched null for the needlet coherence, v2: the windows of paper_setting.py (Stage C, written 2026-12-07).

PLAN_arrangement_null_v1.md (sha256 f5686bdd, approved 2026-11-28) with one change, from PLAN_stage_c_needlets_v1.md
(sha256 05ebd32b, approved by Scott 2026-12-06 21:22, step C4): gamma comes from paper_setting.py, standard needlets
with B = 2.5, the summary without the l = 2-only scale and scales 1 and 2 (MODELLIGHT_COHORT=v2, required here). The
mixing draws use v1's seeds, so the null coefficients are the same as in job 798. Check (c) asks for gamma_avg and
gamma_1 = 8/15 for pure l = 2 fields (scale 2 holds only l = 4 and 6). Check (a) compares the observed gamma with the
C4 noise injection (HCP/v2_noise_injection.csv, avg4, k = 0), which therefore runs first. Mode "check" repeats checks
(a) and (b) on a finished run. Outputs carry _v2 in place of _v1.

The rest of this docstring is v1's.

In each deep-white-matter voxel and each degree l = 2, 4, 6, the SH coefficient vector is replaced by one of the
same norm in a uniformly random direction (c_l <- |c_l| g / |g|, g ~ N(0, I)). The basis is orthonormal on the sphere
(checked 2026-11-28, Gram matrix = I), so this keeps every per-degree power exactly and removes any arrangement within
a degree and any alignment across degrees. l = 0 is kept. gamma_null is the coherence of the mixed coefficients, and
the arrangement excess is gamma - gamma_null. Two independent draws per voxel. Participant value = deep-WM mean.

Region: deep white matter in each scan's own space (brain mask eroded 3 voxels, OLS FA > 0.3 at b1500), the mask
and code path of noise_injection.py at k = 0. Each scan also records deep-WM FA, MD, AD, RD (DIPY WLS per shell) and
the b0 noise power.

Checks (exit 3 on failure):
  (c) before any scan, coefficients with only l = 0 and l = 2 give gamma_1 = gamma_avg = 8/15 within 1e-3
  (b) in every scan and shell, the per-degree power of the mixed coefficients equals the original within 1e-12
  (a) after the run, gamma_avg, gamma_1 and gamma_2 of every screen scan equal v2_noise_injection.csv (avg4) at k = 0
      within a relative 1e-9, with nvox equal
  Any scan that fails to run also gives exit 3 (the results already written are kept).

Usage (WSL, Slurm):
  python arrangement_null_v2.py run W [--screen-first N] [--out HCP/arrangement_null_v2.csv] [--inj FILE]
  python arrangement_null_v2.py check     (checks (a) and (b) on a finished run)
  python arrangement_null_v2.py analyze   -> reference_outputs/arrangement_null_summary_v2.csv, arrangement_null_age_v2.csv
Env: MODELLIGHT_DATA, RAWDWI_ROOT, SCRATCH_DIR (as noise_injection.py). The run output is participant level: local only.

K mode (MODELLIGHT_MEASURE=K, analyze only, PLAN_kurtosis_v1.md step 6, sha256 908ffa32, approved by Scott
2026-12-10). The stored run output of job 1832 (gamma) is read, and each scan's deep-WM mean gamma, observed and each
null draw, is converted to the needlet kurtosis NK = 1/(1 - gamma) before any summary, so a scan's value is the
harmonic mean of its voxel NK. The null is the mean of the two draws' NK, and the excess is NK - NK_null. Outputs
v2k_arrangement_null_summary.csv and v2k_arrangement_null_age.csv. The part label "gamma" keeps its name.
"""
import argparse
import os
import shutil
import sys
import tempfile
import zlib
import warnings
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
import noise_injection as NI  # noqa: E402
import paper_setting as PS  # noqa: E402
if PS.TAG != "v2":
    raise SystemExit("arrangement_null_v2.py runs with MODELLIGHT_COHORT=v2 (the v1 windows are arrangement_null_v1.py)")

HCP = NI.HCP
OUT = HCP / "arrangement_null_v2.csv"
REF = BASE / "reference_outputs"
GCOLS = PS.GAMMA_COLS
BLOCKS = {2: (1, 6), 4: (6, 15), 6: (15, 28)}     # contiguous real-SH blocks of the order-6 fit (l = 0 is [0, 1))
NDRAW = 2
TOL_BP, TOL_A, TOL_C = 1e-12, 1e-9, 1e-3


def mix(c, rng):
    """Haar-random within-degree arrangement with the same per-degree power. c: (n, 28) float64."""
    out = c.copy()
    for ell, (s, e) in BLOCKS.items():
        nrm = np.linalg.norm(c[:, s:e], axis=1)
        g = rng.normal(size=(len(c), e - s))
        out[:, s:e] = (nrm / np.linalg.norm(g, axis=1))[:, None] * g
    return out


def bandpow(c):
    return np.column_stack([(c[:, s:e] ** 2).sum(1) for s, e in BLOCKS.values()])


def check_c():
    PS.check_scales()
    rng = np.random.default_rng(7)
    sh = np.zeros((20, 1, 1, 28), np.float32)
    sh[..., 0] = 1.0
    sh[:, 0, 0, 1:6] = rng.normal(size=(20, 5)) * 0.1
    ni = PS.gamma_maps(sh, np.ones((20, 1, 1), bool))
    dev = max(float(np.abs(ni[k] - 8 / 15).max()) for k in ("gamma_inv_scale1", "gamma_inv"))
    print(f"check (c): pure l=2 fields, max |gamma - 8/15| = {dev:.2e} (limit {TOL_C})", flush=True)
    return dev <= TOL_C


def one(args):
    sid, = args
    import nibabel as nib
    from scipy.ndimage import binary_erosion
    import sh_needlet_core as core
    rng = np.random.default_rng([zlib.crc32(sid.encode()), 99])
    tmp = tempfile.mkdtemp(prefix=f"an_{sid}_", dir=NI.SCRATCH)
    try:
        f = NI.extract(NI.ZIPROOT / f"{sid}_V1_MR_DiffusionRecommended.zip", tmp)
        if f is None:
            return [], f"{sid}: zip incomplete"
        dwi = np.asarray(nib.load(str(f["data.nii.gz"])).dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        b0 = bvals < 50
        s15 = b0 | (np.abs(bvals - 1500) <= NI.TOL)
        fa = NI.fa_of(dwi[..., s15], bvals[s15], bvecs[:, s15], mask, "OLS")
        wm = binary_erosion(mask, iterations=3) & (fa > 0.3)
        xs, ys, zs = np.where(wm)
        sl = tuple(slice(max(0, v.min() - 1), v.max() + 2) for v in (xs, ys, zs))
        d0 = np.ascontiguousarray(dwi[sl]); wm_c = wm[sl]; del dwi
        s0 = d0[..., b0].mean(-1); sd0 = d0[..., b0].std(-1, ddof=1)
        sigma0 = float(np.median(sd0[wm_c]))
        npow = float(np.median(sd0[wm_c] ** 2 / np.maximum(s0[wm_c], 1e-6) ** 2))
        rows, bp_worst = [], 0.0
        for shell in NI.SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= NI.TOL)
            bv, bvec, dd = bvals[sel], bvecs[:, sel], d0[..., sel]
            sh, _ = core.compute_spherical_harmonics_decomposition(dd, bv, bvec, wm_c, NI.ORDER)
            ni = PS.gamma_maps(sh, wm_c)
            ten = NI.tensor_of(dd, bv, bvec, wm_c)
            row = dict(Subject_ID=sid, shell=shell, nvox=int(wm_c.sum()), sigma0=sigma0, noisepow=npow,
                       FA=float(ten["fa"][wm_c].mean()), MD=float(ten["md"][wm_c].mean()),
                       AD=float(ten["ad"][wm_c].mean()), RD=float(ten["rd"][wm_c].mean()))
            for g in GCOLS:
                row[g] = float(ni[g][wm_c].mean())
            c = sh[wm_c].astype(np.float64)
            for k in range(1, NDRAW + 1):
                m = mix(c, rng)
                bp_worst = max(bp_worst, float((np.abs(bandpow(m) - bandpow(c)) / np.maximum(bandpow(c), 1e-300)).max()))
                shm = np.zeros_like(sh)
                shm[wm_c] = m.astype(np.float32)
                nn = PS.gamma_maps(shm, wm_c)
                for g in GCOLS:
                    row[f"{g}_null{k}"] = float(nn[g][wm_c].mean())
            rows.append(row)
        for r in rows:
            r["bp_check_maxrel"] = bp_worst
        print(f"worker {os.getpid()}: peak working set {NI.peak_gb():.1f} GB", flush=True)
        return rows, None
    except Exception as e:
        return [], f"{sid}: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(a):
    if not check_c():
        print("CHECK (c) FAILED: stop and report (plan)")
        return 3
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}", flush=True)
    V = PS.read_cohort(HCP, usecols=["Subject_ID", "reg"])
    screen = list(V[V.reg == "lin"].drop_duplicates("Subject_ID").Subject_ID)
    allids = list(V[V.reg == "nonlin"].drop_duplicates("Subject_ID").Subject_ID)
    ids = screen[:a.screen_first] if a.screen_first else screen + [s for s in allids if s not in set(screen)]
    out = a.out
    # Planned stop (model-server, 2026-11-28): touch <out stem>.STOP to cancel the queued scans, finish the ones in
    # progress, and exit 3. Each scan's rows are written only when it completes, so the output resumes cleanly.
    stop_file = out.with_name(out.stem + ".STOP")
    if stop_file.exists():
        print(f"{stop_file.name} exists: remove it before starting (planned stop left over)", flush=True)
        return 3
    done = set(pd.read_csv(out, usecols=["Subject_ID"]).Subject_ID) if out.exists() else set()
    todo = [s for s in ids if s not in done]
    print(f"scans {len(ids)}, todo {len(todo)}, workers {a.workers}, stop file {stop_file}", flush=True)
    errors, stopped = [], False
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, (s,)) for s in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            if fu.cancelled():
                continue
            rows, err = fu.result()
            if rows:
                pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            if err:
                errors.append(err); print(err, flush=True)
            if i % 25 == 0:
                print(f"[{i}/{len(todo)}]", flush=True)
            if not stopped and stop_file.exists():
                stopped = True
                n = sum(f.cancel() for f in futs)
                print(f"STOP file found: {n} queued scans cancelled, finishing the scans in progress", flush=True)
    if stopped:
        n_done = pd.read_csv(out, usecols=["Subject_ID"]).Subject_ID.nunique() if out.exists() else 0
        print(f"PLANNED STOP: {n_done} of {len(ids)} scans have results. Remove the STOP file and resubmit to resume.")
        return 3
    return checks(out, len(ids), errors, a.inj, min(50, len(ids)))


def checks(out, n_expected, errors, inj, n_screen):
    R = pd.read_csv(out)
    ok = True
    bp = float(R.bp_check_maxrel.max())
    print(f"check (b): band power kept, max relative difference {bp:.2e} (limit {TOL_BP})")
    ok &= bp <= TOL_BP
    if not Path(inj).exists():
        print(f"check (a): {Path(inj).name} not found (the C4 injection has not finished). PLANNED STOP: the run's "
              f"output is kept, run 'arrangement_null_v2.py check' once the injection is done.")
        return 3
    v3 = pd.read_csv(inj)
    v3 = v3[(v3.k == 0) & (v3.model == "avg4")]
    m = R.merge(v3[["Subject_ID", "shell", "nvox"] + GCOLS], on=["Subject_ID", "shell"], suffixes=("", "_v3"))
    worst = max(float((np.abs(m[g] - m[f"{g}_v3"]) / np.abs(m[f"{g}_v3"])).max()) for g in GCOLS) if len(m) else np.inf
    nv = int((m.nvox != m.nvox_v3).sum()) if len(m) else -1
    print(f"check (a): {m.Subject_ID.nunique()} screen scans vs {Path(inj).name} k=0, "
          f"max relative difference {worst:.2e} (limit {TOL_A}), nvox mismatches {nv}")
    ok &= (worst <= TOL_A) and nv == 0 and m.Subject_ID.nunique() == n_screen
    print(f"scans with results {R.Subject_ID.nunique()} of {n_expected}, failures this run {len(errors)}")
    ok &= len(errors) == 0
    if not ok:
        print("CHECK FAILED: stop and report to Scott before using any output (plan)")
        return 3
    print("ALL CHECKS PASS")
    return 0


def analyze(a):
    import v1_analysis as A
    import robustness_motion_site as RMS
    R = pd.read_csv(a.out)
    if PS.MEASURE == "K":                       # NK per scan, observed and each null draw
        for g in GCOLS:
            for c in [g] + [f"{g}_null{k}" for k in range(1, NDRAW + 1)]:
                R[c] = PS.to_measure(R[c])
    V = PS.read_cohort(HCP, usecols=["Subject_ID", "reg", "age", "sexn", "motion_rel", "outlier_frac"])
    V = V[V.reg == "nonlin"].groupby("Subject_ID")[["age", "sexn", "motion_rel", "outlier_frac"]].first().reset_index()
    site = RMS.load_site()[["Subject_ID", "site"]]
    sum_rows, age_rows = [], []
    for shell in (1500, 3000):
        s = R[R.shell == shell].merge(V, on="Subject_ID").merge(site, on="Subject_ID", how="left")
        s = s.dropna(subset=["age", "sexn", "site", "motion_rel", "outlier_frac"]).reset_index(drop=True)
        Cm = A.covmat(s)
        ag = s.age.to_numpy(float)
        Xt = np.column_stack([Cm, A.tensor_block(s, 2)])
        Xn = np.column_stack([Cm, A.ctr(s.noisepow)])
        for g in GCOLS:
            obs = s[g].to_numpy(float)
            nul = s[[f"{g}_null{k}" for k in range(1, NDRAW + 1)]].mean(1).to_numpy(float)
            dlt = obs - nul
            mc = float(np.std(s[f"{g}_null1"] - s[f"{g}_null2"], ddof=1) / np.sqrt(2))
            q = lambda x: np.percentile(x, [25, 50, 75])
            sum_rows.append(dict(shell=shell, desc=g, n=len(s),
                                 obs_q25=q(obs)[0], obs_med=q(obs)[1], obs_q75=q(obs)[2],
                                 null_q25=q(nul)[0], null_med=q(nul)[1], null_q75=q(nul)[2],
                                 delta_q25=q(dlt)[0], delta_med=q(dlt)[1], delta_q75=q(dlt)[2],
                                 share_delta_pos=float((dlt > 0).mean()), sd_null_between=float(np.std(nul, ddof=1)),
                                 sd_null_montecarlo=mc))
            for part, y in (("gamma", obs), ("null", nul), ("delta", dlt)):
                for adj, X in (("covariates", Cm), ("tensor2", Xt), ("noise", Xn)):
                    r, p = A.partial(y, ag, X)
                    age_rows.append(dict(shell=shell, desc=g, part=part, adjust=adj, n=len(s), k=X.shape[1], r=r, p=p))
    S, G = pd.DataFrame(sum_rows), pd.DataFrame(age_rows)
    kn = PS.MEASURE == "K"
    S.to_csv(REF / ("v2k_arrangement_null_summary.csv" if kn else "arrangement_null_summary_v2.csv"), index=False)
    G.to_csv(REF / ("v2k_arrangement_null_age.csv" if kn else "arrangement_null_age_v2.csv"), index=False)
    pd.set_option("display.width", 220)
    print(S.round(4).to_string(index=False))
    print(G.pivot_table(index=["shell", "desc", "part"], columns="adjust", values="r").round(3).to_string())
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "check", "analyze"])
    ap.add_argument("workers", nargs="?", type=int, default=1)
    ap.add_argument("--screen-first", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--inj", type=Path, default=HCP / "v2_noise_injection.csv", help="C4 injection, for check (a)")
    a = ap.parse_args()
    if PS.MEASURE == "K" and a.mode != "analyze":
        raise SystemExit("K mode summarizes the stored run only (analyze)")
    if a.mode == "check":
        n = a.screen_first or 1370
        return checks(a.out, n, [], a.inj, min(50, n))
    return run(a) if a.mode == "run" else analyze(a)


if __name__ == "__main__":
    sys.exit(main())
