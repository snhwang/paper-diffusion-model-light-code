"""Stage B of PLAN_real_needlets_v1 (sha256 2a01c4fd, approved by Scott 2026-12-05 02:21, "yes").

The coherence computed four ways from the same order-6 SH fit, in native deep white matter of every V1 scan:
  D   the hand-set windows the paper uses (reference)
  N2  standard needlets, B = 2
  N3  standard needlets, B = 3
  U   no filter (every l >= 2 at weight 1)
For N2 and N3 the summary is the energy-weighted average without the scale that holds l=2 alone. The all-scale
average and each scale are also kept. For each of N2, N3 and U the scan also records the voxelwise correlation of its
summary with D's summary across the deep-WM voxels.

Region and code path: arrangement_null_v1.py (brain mask eroded 3 voxels, OLS FA > 0.3 at b1500, the same crop,
SH fit and tensor), so no registration is needed. Each scan records deep-WM FA, MD, AD, RD and the b0 noise power.

Checks (exit 3 on failure):
  (b) before any scan, analysis/test_standard_needlets.py passes
  (a) after the run, D's gamma (average and scales 0-2) equals arrangement_null_v1.csv for every scan within a
      relative 1e-9, with nvox equal
  (c) after the run, the deep-WM FA, MD, AD and RD equal arrangement_null_v1.csv within a relative 1e-9
  Any scan that fails to run also gives exit 3 (the results already written are kept).

Usage (WSL, Slurm):
  python real_needlet_compare_v1.py run W [--screen-first N] [--out HCP/real_needlet_compare_v1.csv]
  python real_needlet_compare_v1.py analyze   -> reference_outputs/real_needlet_compare_summary_v1.csv, _age_v1.csv
Env: MODELLIGHT_DATA, RAWDWI_ROOT, SCRATCH_DIR (as noise_injection.py). The run output is participant level: local only.
Planned stop: touch <out stem>.STOP to cancel queued scans, finish those in progress and exit 3 (resumes cleanly).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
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

HCP = NI.HCP
OUT = HCP / "real_needlet_compare_v1.csv"
NULLCSV = HCP / "arrangement_null_v1.csv"
REF = BASE / "reference_outputs"
CONS = {"D": dict(windows="discrete"), "N2": dict(windows="standard", B=2.0),
        "N3": dict(windows="standard", B=3.0), "U": dict(windows="unfiltered")}
DCOLS = {"D_avg_all_scales": "gamma_inv", "D_scale0": "gamma_inv_scale0", "D_scale1": "gamma_inv_scale1",
         "D_scale2": "gamma_inv_scale2"}
TOL_A = 1e-9


def quantities(d):
    """Summary, all-scale average and per-scale maps of one construction's output dict."""
    q = {"summary": d.get("gamma_inv_excl_l2only", d["gamma_inv"]), "avg_all_scales": d["gamma_inv"]}
    for k in sorted(x for x in d if x.startswith("gamma_inv_scale")):
        q["scale" + k[-1]] = d[k]
    return q


def one(args):
    sid, = args
    import nibabel as nib
    from scipy.ndimage import binary_erosion
    import sh_needlet_core as core
    import invariant_needlet as inv
    tmp = tempfile.mkdtemp(prefix=f"rn_{sid}_", dir=NI.SCRATCH)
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
        rows = []
        for shell in NI.SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= NI.TOL)
            bv, bvec, dd = bvals[sel], bvecs[:, sel], d0[..., sel]
            sh, _ = core.compute_spherical_harmonics_decomposition(dd, bv, bvec, wm_c, NI.ORDER)
            ten = NI.tensor_of(dd, bv, bvec, wm_c)
            row = dict(Subject_ID=sid, shell=shell, nvox=int(wm_c.sum()), sigma0=sigma0, noisepow=npow,
                       FA=float(ten["fa"][wm_c].mean()), MD=float(ten["md"][wm_c].mean()),
                       AD=float(ten["ad"][wm_c].mean()), RD=float(ten["rd"][wm_c].mean()))
            vox = {}
            for name, kw in CONS.items():
                q = quantities(inv.invariant_needlet_descriptors(sh, mask=wm_c, **kw))
                for k, m in q.items():
                    row[f"{name}_{k}"] = float(m[wm_c].mean())
                vox[name] = q["summary"][wm_c].astype(np.float64)
            for name in ("N2", "N3", "U"):
                row[f"{name}_vox_r_vs_D"] = float(np.corrcoef(vox[name], vox["D"])[0, 1])
            rows.append(row)
        print(f"worker {os.getpid()}: peak working set {NI.peak_gb():.1f} GB", flush=True)
        return rows, None
    except Exception as e:
        return [], f"{sid}: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(a):
    t = subprocess.run([sys.executable, str(BASE / "test_standard_needlets.py")], capture_output=True, text=True)
    print(f"check (b): test_standard_needlets.py exit {t.returncode}, {t.stdout.strip().splitlines()[-1]}", flush=True)
    if t.returncode != 0:
        print("CHECK (b) FAILED: stop and report (plan)")
        return 3
    V = pd.read_csv(HCP / "v1_cohort.csv", usecols=["Subject_ID", "reg"])
    screen = list(V[V.reg == "lin"].drop_duplicates("Subject_ID").Subject_ID)
    allids = list(V[V.reg == "nonlin"].drop_duplicates("Subject_ID").Subject_ID)
    ids = screen[:a.screen_first] if a.screen_first else screen + [s for s in allids if s not in set(screen)]
    out = a.out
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
    R = pd.read_csv(out)
    ok = True
    N = pd.read_csv(NULLCSV, usecols=["Subject_ID", "shell", "nvox", "FA", "MD", "AD", "RD"] + list(DCOLS.values()))
    m = R.merge(N, on=["Subject_ID", "shell"], suffixes=("", "_null"))
    wa = max(float((np.abs(m[c] - m[g]) / np.abs(m[g])).max()) for c, g in DCOLS.items()) if len(m) else np.inf
    nv = int((m.nvox != m.nvox_null).sum()) if len(m) else -1
    print(f"check (a): {m.Subject_ID.nunique()} scans vs arrangement_null_v1, D max relative difference {wa:.2e} "
          f"(limit {TOL_A}), nvox mismatches {nv}")
    ok &= (wa <= TOL_A) and nv == 0 and m.Subject_ID.nunique() == R.Subject_ID.nunique()
    wc = max(float((np.abs(m[c] - m[f"{c}_null"]) / np.abs(m[f"{c}_null"])).max()) for c in ("FA", "MD", "AD", "RD")) \
        if len(m) else np.inf
    print(f"check (c): tensor means vs arrangement_null_v1, max relative difference {wc:.2e} (limit {TOL_A})")
    ok &= wc <= TOL_A
    print(f"scans with results {R.Subject_ID.nunique()} of {len(ids)}, failures this run {len(errors)}")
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
    V = pd.read_csv(HCP / "v1_cohort.csv")
    V = V[V.reg == "nonlin"].groupby("Subject_ID")[["age", "sexn", "motion_rel", "outlier_frac"]].first().reset_index()
    import invariant_needlet as inv
    site = RMS.load_site()[["Subject_ID", "site"]]
    gcols = [c for c in R.columns if c.split("_")[0] in CONS and not c.endswith("_vox_r_vs_D")]
    # scales that hold l=2 alone: coherence 8/15 in every voxel up to the dense-grid error, so no age test
    l2only = {f"{n}_scale{k}" for n, kw in CONS.items() if kw["windows"] == "standard"
              for k, d in enumerate(inv.standard_needlet_windows(order=6, B=kw["B"])[1]) if d["l2_only"]}
    sum_rows, age_rows = [], []
    for shell in (1500, 3000):
        s = R[R.shell == shell].merge(V, on="Subject_ID").merge(site, on="Subject_ID", how="left")
        s = s.dropna(subset=["age", "sexn", "site", "motion_rel", "outlier_frac"]).reset_index(drop=True)
        Cm = A.covmat(s)
        ag = s.age.to_numpy(float)
        Xt = np.column_stack([Cm, A.tensor_block(s, 2)])
        for g in gcols:
            y = s[g].to_numpy(float)
            name = g.split("_")[0]
            q = np.percentile(y, [25, 50, 75])
            vr = s[f"{name}_vox_r_vs_D"] if f"{name}_vox_r_vs_D" in s and g == f"{name}_summary" else None
            flat = g in l2only or np.std(y) == 0
            sum_rows.append(dict(shell=shell, construction=name, quantity=g[len(name) + 1:], l2_only=g in l2only,
                                 n=len(s), q25=q[0], median=q[1], q75=q[2], sd=float(np.std(y, ddof=1)),
                                 r_across_participants_vs_D=np.nan if flat
                                 else float(np.corrcoef(y, s["D_summary"])[0, 1]),
                                 median_voxel_r_vs_D=float(vr.median()) if vr is not None else np.nan))
            if flat:
                continue
            for adj, X in (("covariates", Cm), ("tensor2", Xt)):
                r, p = A.partial(y, ag, X)
                age_rows.append(dict(shell=shell, construction=name, quantity=g[len(name) + 1:], adjust=adj,
                                     n=len(s), k=X.shape[1], r=r, p=p))
    S, G = pd.DataFrame(sum_rows), pd.DataFrame(age_rows)
    S.to_csv(REF / "real_needlet_compare_summary_v1.csv", index=False)
    G.to_csv(REF / "real_needlet_compare_age_v1.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(4).to_string(index=False))
    print(G.pivot_table(index=["shell", "construction", "quantity"], columns="adjust", values="r").round(3).to_string())
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyze"])
    ap.add_argument("workers", nargs="?", type=int, default=1)
    ap.add_argument("--screen-first", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    return run(a) if a.mode == "run" else analyze(a)


if __name__ == "__main__":
    sys.exit(main())
