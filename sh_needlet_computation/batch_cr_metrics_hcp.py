"""
Extract corona-radiata ROI-mean model-free diffusion metrics for HCP-A subjects.

For each subject in HCP/alps_results_2026-02-22.csv:
  - Load JHU registered labels, build a CR mask (labels 23..28).
  - Load DWI, filter to b=0 + b=1500 shell (HCP-A protocol).
  - Compute SH order-6, derive R_aniso / H_SH / H_aniso / CDCI / AC.
  - Compute needlet metrics (H_W, H_scale, gamma_avg, gamma_scale0/1/2, PR_pos_avg).
  - Compute model-free means (ADC_lin, ADC_geo, J_dir).
  - Compute angular entropy.
  - Reuse precomputed FA/MD/AD/RD from session.
  - Compute ROI mean within CR mask for each metric.

Output: HCP/cr_metrics_results.csv
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

BASE = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
except ImportError:
    pass
sys.path.insert(0, str(BASE))
import sh_needlet_core as fdp

OUTPUT_DIR = Path(os.environ.get("DTI_OUTPUT_DIR", str(BASE / "dti_output")))
ALPS_CSV = BASE / "HCP" / "alps_results_2026-02-22.csv"
# Default b-value and output paths (overridden by CLI args)
TARGET_BVAL = 1500
OUT_CSV = BASE / "HCP" / "cr_metrics_long.csv"
CACHE_SUBDIR = "cr_metric_cache"

CR_LABELS = [23, 24, 25, 26, 27, 28]   # JHU ICBM-DTI-81 corona radiata (ant/sup/post × R/L)

# ROI definitions.
# JHU ICBM-DTI-81 atlas labels.
# Anatomy of rows 1-15 matches the snhwang/perfusion paper's 15-ROI set
# exactly (label numbers identical) so cross-modal diffusion-vs-perfusion
# comparison is one-to-one.  Diffusion uses the original uppercase
# CR/Genu/Body/Splenium abbreviations from prior drafts; perfusion uses
# lowercase acr/scr/pcr/cc_genu/cc_body/cc_splenium.  These are different
# names for identical voxel masks.
# Row 16 (CR_all) is diffusion-only: the bilateral whole-corona-radiata
# anchor used by the pre-specified primary tests in the two theory papers.
ROI_DEFS = [
    # Corona radiata sub-regions (bilateral)
    ("CR_all",      [23, 24, 25, 26, 27, 28]),  # diffusion-only primary anchor
    ("ACR",         [23, 24]),                  # = perfusion 'acr'
    ("SCR",         [25, 26]),                  # = perfusion 'scr'
    ("PCR",         [27, 28]),                  # = perfusion 'pcr'
    # Corpus callosum sub-regions (anterior-to-posterior gradient)
    ("Genu",        [3]),                       # = perfusion 'cc_genu'
    ("Body",        [4]),                       # = perfusion 'cc_body'
    ("Splenium",    [5]),                       # = perfusion 'cc_splenium'
    # Internal capsule (anterior, posterior, retrolenticular limbs — bilateral)
    ("alic",        [17, 18]),
    ("plic",        [19, 20]),
    ("rlic",        [21, 22]),
    # External capsule + major association/projection tracts (bilateral)
    ("ec",          [33, 34]),
    ("slf",         [41, 42]),
    ("ptr",         [29, 30]),
    ("ss",          [31, 32]),
    ("cingulum_cc", [35, 36]),
    ("tapetum",     [47, 48]),
]


def _disk_session_lookup():
    """Map 'HCAxxxx_Vy' -> latest session_id on disk."""
    import glob
    mapping = {}
    for mf in sorted(glob.glob(str(OUTPUT_DIR / "*" / "metadata.json"))):
        try:
            with open(mf) as f:
                m = json.load(f)
        except Exception:
            continue
        name = (m.get("name", "") or "").strip()
        if "HCA" not in name:
            continue
        sid = m.get("session_id") or Path(mf).parent.name
        mapping.setdefault(name, []).append(sid)
    # Keep latest (sorted by id == sorted by timestamp)
    return {k: sorted(v)[-1] for k, v in mapping.items()}


def load_subjects(include_failed: bool = False):
    """Load subjects from the ALPS results CSV.

    By default returns only Include=1 rows.  With include_failed=True, also
    includes Include=0 rows (subjects whose original ALPS auto-ROI step
    failed but whose DTI processing is intact).  Always falls back to the
    latest session-on-disk for the (subject, visit) when Session_ID is
    blank in the CSV.
    """
    disk_map = _disk_session_lookup()
    subjects = []
    seen_keys = set()
    with open(ALPS_CSV, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            inc = row.get("Include?", "").strip()
            if inc != "1" and not (include_failed and inc == "0"):
                continue
            sid = row["Subject_ID"].strip()
            visit = row["Visit"].strip()
            key = (sid, visit)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            session = row["Session_ID"].strip()
            if not session:
                session = disk_map.get(f"{sid}_{visit}", "")
            else:
                # If a "newer" session for the same subject_visit exists on disk
                # (from re-processing), prefer it.
                latest_on_disk = disk_map.get(f"{sid}_{visit}", "")
                if latest_on_disk and latest_on_disk > session:
                    session = latest_on_disk
            subjects.append({
                "Subject_ID": sid,
                "Visit": visit,
                "Age": row["Age"].strip(),
                "Sex": row["Sex"].strip(),
                "Session_ID": session,
                "_OriginalInclude": inc,
            })
    return subjects


def roi_stats(metric_arr, roi_mask):
    """Mean / SD / N within ROI mask, ignoring NaN/inf and zeros from masked-out voxels."""
    if metric_arr.shape != roi_mask.shape:
        return None, None, 0
    vals = metric_arr[roi_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals)), int(vals.size)


# List of metric names that we cache as NIfTI maps per session.
CACHED_METRICS = ["FA","MD","AD","RD","ADC_lin","ADC_geo","J_dir","H_ang_norm",
                  "R_aniso","H_SH","H_aniso","CDCI","CDCI_norm",
                  "H_W","H_scale","gamma_avg","gamma_scale0","gamma_scale1","gamma_scale2","PR_pos_avg"]


def _load_cached_maps(cache_dir):
    """Return {metric_name: 3D array} if all CACHED_METRICS files exist, else None."""
    if not cache_dir.exists():
        return None
    out = {}
    for m in CACHED_METRICS:
        p = cache_dir / f"{m}.nii.gz"
        if not p.exists():
            return None
        out[m] = nib.load(p).get_fdata().astype(np.float32)
    return out


def _save_cached_maps(cache_dir, metrics, affine, header):
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = header.copy() if header is not None else nib.Nifti1Header()
    h.set_data_dtype(np.float32)
    for name, arr in metrics.items():
        if name not in CACHED_METRICS:
            continue
        img = nib.Nifti1Image(arr.astype(np.float32), affine, h)
        nib.save(img, cache_dir / f"{name}.nii.gz")


def compute_for_session(session_id):
    """Compute all CR-mean metrics for one session. Returns dict (or None on failure)."""
    proc = OUTPUT_DIR / session_id / "processed"
    inputs = OUTPUT_DIR / session_id / "inputs"
    if not proc.exists():
        return None, "session_dir missing"

    # 1. Build CR mask from JHU labels intersected with brain mask
    labels_path = proc / "atlas" / "jhu_labels_registered.nii.gz"
    mask_path = proc / "mask.nii.gz"
    if not mask_path.exists():
        return None, "mask missing"
    if not labels_path.exists():
        # Auto-register JHU atlas if missing
        atlas_fa = BASE / "atlases" / "JHU-ICBM-FA-1mm.nii.gz"
        atlas_lbl = BASE / "atlases" / "JHU-ICBM-labels-1mm.nii.gz"
        fa_path = proc / "fa.nii.gz"
        if not (atlas_fa.exists() and atlas_lbl.exists() and fa_path.exists()):
            return None, "atlas templates or subject FA missing"
        try:
            how = "FNIRT" if fdp.FSL_FNIRT_CONFIG_OK else "FLIRT affine only, FNIRT config not found"
            print(f"   registering JHU atlas ({how})...", flush=True)
            fdp.register_atlas_to_subject(
                subject_fa_path=fa_path,
                atlas_fa_path=atlas_fa,
                atlas_labels_path=atlas_lbl,
                output_dir=proc / "atlas",
                use_nonlinear=True,
                brain_mask_path=mask_path,
                fnirt_preset="standard",
            )
        except Exception as e:
            return None, f"atlas registration failed: {e}"
        if not labels_path.exists():
            return None, "atlas registration produced no labels file"
    labels = nib.load(labels_path).get_fdata().astype(int)
    brain_mask = nib.load(mask_path).get_fdata().astype(bool)
    # Build all ROI sub-masks at once
    roi_masks = {name: np.isin(labels, lbls) & brain_mask for name, lbls in ROI_DEFS}
    n_cr_all = int(roi_masks["CR_all"].sum())
    if n_cr_all < 50:
        return None, f"CR_all mask too small ({n_cr_all} voxels)"

    # Fast path: if all metric maps were cached on a previous run, skip SH/needlet
    cache_dir = proc / CACHE_SUBDIR
    cached = _load_cached_maps(cache_dir)
    if cached is not None:
        # Need shell_bval for the row, recover from bvals
        try:
            bvals_q = np.loadtxt(inputs / "dwi.bval").astype(float)
            shells_q = fdp.cluster_bvals_into_shells(bvals_q)
            nominal_b = float(min(shells_q, key=lambda s: abs(s[0] - TARGET_BVAL))[0]) if shells_q else float("nan")
        except Exception:
            nominal_b = float("nan")
        rows = []
        for roi_name, _ in ROI_DEFS:
            roi_mask = roi_masks[roi_name]
            row = {"ROI": roi_name, "shell_bval": nominal_b, "n_voxels": int(roi_mask.sum())}
            for mname, arr in cached.items():
                m, s, _ = roi_stats(arr, roi_mask)
                row[f"{mname}_mean"] = m
                row[f"{mname}_sd"] = s
            rows.append(row)
        return rows, None

    # 2. Load DWI + bvals/bvecs
    dwi_path = proc / "dwi_raw.nii.gz"
    bvec_path = proc / "dwi_raw.bvec"
    bval_path = inputs / "dwi.bval"
    if not (dwi_path.exists() and bvec_path.exists() and bval_path.exists()):
        return None, "DWI/bval/bvec missing"

    dwi_img = nib.load(dwi_path)
    dwi = dwi_img.get_fdata().astype(np.float32)
    bvals = np.loadtxt(bval_path).astype(float)
    bvecs = np.loadtxt(bvec_path).astype(float)
    if bvecs.shape[0] != 3:
        bvecs = bvecs.T

    n_vol = dwi.shape[-1]
    if bvals.size != n_vol:
        return None, f"DWI/bval mismatch: {n_vol} vs {bvals.size}"
    # bvec sometimes has more columns than DWI volumes (e.g. AP+PA concatenated).
    # Truncate to match (the leading n_vol columns correspond to the saved DWI).
    if bvecs.shape[1] != n_vol:
        if bvecs.shape[1] > n_vol:
            bvecs = bvecs[:, :n_vol]
        else:
            return None, f"DWI/bvec mismatch: {n_vol} vs {bvecs.shape[1]}"

    # 3. Pick the b=1500 shell (closest to TARGET_BVAL)
    shells = fdp.cluster_bvals_into_shells(bvals)
    if not shells:
        return None, "no diffusion shells"
    best = min(shells, key=lambda s: abs(s[0] - TARGET_BVAL))
    nominal_b, shell_mask = best
    b0_mask = bvals < 50
    keep = b0_mask | shell_mask
    dwi_s = dwi[..., keep]
    bvals_s = bvals[keep]
    bvecs_s = bvecs[:, keep]

    # 4. Mean B0
    b0_data = dwi_s[..., bvals_s < 50]
    b0_mean = np.mean(b0_data, axis=-1)

    # 5. Compute SH order-6
    sh_coeffs, n_coeffs = fdp.compute_spherical_harmonics_decomposition(
        dwi_s, bvals_s, bvecs_s, brain_mask, sh_order=6
    )

    # 6. SH-based metrics
    sh_metrics = fdp.compute_sh_entropy_metrics(sh_coeffs, n_coeffs, mask=brain_mask)
    R_aniso = fdp.compute_generalized_anisotropy(sh_coeffs, n_coeffs)

    # 7. Needlet metrics
    nd_coeffs, n_pts = fdp.compute_needlet_coefficients(sh_coeffs, sh_order=6, B=2.0, n_scales=3)
    nd_metrics = fdp.compute_needlet_entropy_metrics(nd_coeffs, n_pts, mask=brain_mask)

    # 8. Model-free means (ADC_lin, ADC_geo, J_dir) — direct compute
    # (bypassing fdp.compute_model_free_means: it picks shell via bvals==max, which
    #  drops to 1 direction when bvals jitter ±5, as in HCP-A.)
    shell_only = bvals_s >= 50
    S_prime = dwi_s[..., shell_only] / (b0_mean[..., np.newaxis] + 1e-10)
    S_prime = np.clip(S_prime, 1e-2, 1.0)
    shell_b = float(np.mean(bvals_s[shell_only]))
    S_lin = np.mean(S_prime, axis=-1)                          # ⟨S'⟩
    log_S = np.log(S_prime)
    mean_log_S = np.mean(log_S, axis=-1)                       # ⟨ln S'⟩
    ADC_lin_arr = - (1.0 / shell_b) * mean_log_S               # arithmetic mean of ADCs
    ADC_geo_arr = - (1.0 / shell_b) * np.log(S_lin + 1e-10)    # via geometric-mean signal
    J_dir_arr = np.maximum(np.log(S_lin + 1e-10) - mean_log_S, 0.0)
    ADC_lin_arr = np.clip(ADC_lin_arr, 0, 5e-3) * brain_mask
    ADC_geo_arr = np.clip(ADC_geo_arr, 0, 5e-3) * brain_mask
    J_dir_arr = J_dir_arr * brain_mask
    mf = {"ADC_lin": ADC_lin_arr, "ADC_geo": ADC_geo_arr, "J_dir": J_dir_arr}

    # 9. Angular entropy
    H_ang, H_ang_norm = fdp.compute_angular_entropy(
        dwi_s, bvals_s, bvecs_s, brain_mask, signal_floor=1e-2, b0_mean_provided=b0_mean
    )

    # 10. Per-shell tensor fit -> FA / MD / AD / RD at the selected b-value
    #     (Don't load the global fa.nii.gz: that was fit on whichever shell the
    #      original processing chose, and is identical regardless of TARGET_BVAL.)
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    gtab = gradient_table(bvals_s, bvecs=bvecs_s.T)
    tm = TensorModel(gtab)
    tf = tm.fit(dwi_s, mask=brain_mask)
    evals_s = tf.evals  # (X,Y,Z,3) sorted descending
    fa = tf.fa.astype(np.float32)
    fa = np.nan_to_num(fa, nan=0.0, posinf=0.0, neginf=0.0)
    md = np.mean(evals_s, axis=-1).astype(np.float32) * brain_mask
    ad = evals_s[..., 0].astype(np.float32) * brain_mask
    rd = np.mean(evals_s[..., 1:], axis=-1).astype(np.float32) * brain_mask

    metrics = {
        "FA": fa,
        "MD": md,
        "AD": ad,
        "RD": rd,
        "ADC_lin": mf["ADC_lin"],
        "ADC_geo": mf["ADC_geo"],
        "J_dir": mf["J_dir"],
        "H_ang_norm": H_ang_norm,
        "R_aniso": R_aniso,
        "H_SH": sh_metrics["H_SH"],
        "H_aniso": sh_metrics["H_aniso"],
        "CDCI": sh_metrics["CDCI"],
        "CDCI_norm": sh_metrics["CDCI_norm"],
        "H_W": nd_metrics["H_W"],
        "H_scale": nd_metrics["H_scale"],
        "gamma_avg": nd_metrics["gamma_avg"],
        "gamma_scale0": nd_metrics["gamma_scales"][0],
        "gamma_scale1": nd_metrics["gamma_scales"][1],
        "gamma_scale2": nd_metrics["gamma_scales"][2],
        "PR_pos_avg": nd_metrics["PR_pos_avg"],
    }

    # Cache full metric maps for future ROI explorations (saves SH/needlet recompute)
    try:
        _save_cached_maps(cache_dir, metrics, dwi_img.affine, dwi_img.header)
    except Exception as e:
        print(f"   warn: failed to cache metric maps: {e}")

    # Long-format: one entry per ROI per subject
    rows = []
    for roi_name, _ in ROI_DEFS:
        roi_mask = roi_masks[roi_name]
        n_vox = int(roi_mask.sum())
        row = {"ROI": roi_name, "shell_bval": float(nominal_b), "n_voxels": n_vox}
        for mname, arr in metrics.items():
            m, s, _ = roi_stats(arr, roi_mask)
            row[f"{mname}_mean"] = m
            row[f"{mname}_sd"] = s
        rows.append(row)
    return rows, None


def main(limit=None, include_failed=False):
    subjects = load_subjects(include_failed=include_failed)
    if limit:
        subjects = subjects[:limit]
    n_failed = sum(1 for s in subjects if s.get("_OriginalInclude") == "0")
    print(f"Processing {len(subjects)} HCP-A subjects "
          f"(including {n_failed} originally Include=0).")

    metric_names = ["FA","MD","AD","RD","ADC_lin","ADC_geo","J_dir","H_ang_norm",
                    "R_aniso","H_SH","H_aniso","CDCI","CDCI_norm",
                    "H_W","H_scale","gamma_avg","gamma_scale0","gamma_scale1","gamma_scale2","PR_pos_avg"]
    fieldnames = ["Subject_ID","Visit","Age","Sex","Session_ID","ROI","shell_bval","n_voxels","error"]
    for n in metric_names:
        fieldnames.append(f"{n}_mean")
        fieldnames.append(f"{n}_sd")

    write_header = not OUT_CSV.exists()
    done_keys = set()
    if OUT_CSV.exists():
        # In long format, a subject is "done" if all ROIs are present without errors.
        seen = {}
        with open(OUT_CSV) as f:
            for row in csv.DictReader(f):
                k = (row["Subject_ID"], row["Visit"])
                if row.get("error"):
                    seen.pop(k, None)
                    continue
                seen.setdefault(k, set()).add(row.get("ROI", ""))
        n_rois = len(ROI_DEFS)
        for k, rois in seen.items():
            if len(rois) >= n_rois:
                done_keys.add(k)
        print(f"  Resume: {len(done_keys)} subjects with all {n_rois} ROIs already done.")

    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for i, sub in enumerate(subjects):
            key = (sub["Subject_ID"], sub["Visit"])
            if key in done_keys:
                print(f"[{i+1}/{len(subjects)}] {sub['Subject_ID']}_{sub['Visit']} - skip (done)")
                continue

            t0 = time.time()
            print(f"[{i+1}/{len(subjects)}] {sub['Subject_ID']}_{sub['Visit']} (age {sub['Age']}) ...", flush=True)
            try:
                result, err = compute_for_session(sub["Session_ID"])
            except Exception as e:
                result, err = None, f"exception: {e}"

            if not result:
                # Single error row (no per-ROI breakdown possible)
                row = {k: v for k, v in sub.items() if not k.startswith("_")}
                row["ROI"] = ""
                row["shell_bval"] = ""
                row["n_voxels"] = ""
                row["error"] = err or ""
                for n in metric_names:
                    row[f"{n}_mean"] = ""
                    row[f"{n}_sd"] = ""
                writer.writerow(row)
                f.flush()
                print(f"   FAIL: {err}")
                continue

            for roi_row in result:
                row = {k: v for k, v in sub.items() if not k.startswith("_")}
                row["ROI"] = roi_row["ROI"]
                row["shell_bval"] = roi_row["shell_bval"]
                row["n_voxels"] = roi_row["n_voxels"]
                row["error"] = ""
                for n in metric_names:
                    v = roi_row.get(f"{n}_mean")
                    s = roi_row.get(f"{n}_sd")
                    row[f"{n}_mean"] = "" if v is None else f"{v:.6g}"
                    row[f"{n}_sd"] = "" if s is None else f"{s:.6g}"
                writer.writerow(row)
            f.flush()
            # Quick status from CR_all and SCR rows
            cr_all = next((r for r in result if r["ROI"] == "CR_all"), None)
            scr = next((r for r in result if r["ROI"] == "SCR"), None)
            if cr_all and scr:
                print(f"   ok ({time.time()-t0:.1f}s)  CR_all FA={cr_all['FA_mean']:.3f} R_aniso={cr_all['R_aniso_mean']:.4f} | SCR FA={scr['FA_mean']:.3f} R_aniso={scr['R_aniso_mean']:.4f}")

    print(f"Done. Results in {OUT_CSV}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="Process only first N subjects (testing)")
    p.add_argument("--bval", type=int, default=1500,
                   help="Target diffusion shell b-value (default 1500). HCP-A also has 3000.")
    p.add_argument("--out", type=str, default=None,
                   help="Override output CSV path (default: HCP/cr_metrics_long_b{bval}.csv).")
    p.add_argument("--include-failed", action="store_true",
                   help="Also process Include=0 subjects (originally ALPS-failed but DTI intact).")
    args = p.parse_args()

    # Wire CLI overrides into module-level globals used by compute_for_session
    TARGET_BVAL = args.bval
    CACHE_SUBDIR = f"cr_metric_cache_b{args.bval}"
    if args.out:
        OUT_CSV = Path(args.out)
    else:
        OUT_CSV = BASE / "HCP" / f"cr_metrics_long_b{args.bval}.csv"
    print(f"Config: b-value={TARGET_BVAL}  cache={CACHE_SUBDIR}  out={OUT_CSV}")

    main(limit=args.limit, include_failed=args.include_failed)
