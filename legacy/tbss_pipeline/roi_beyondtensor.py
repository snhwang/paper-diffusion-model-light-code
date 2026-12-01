"""ROI-aggregated beyond-tensor test (shared across the diffusion-paper suite).

Motivation
----------
TBSS's all-subjects skeleton intersection deletes deep/atrophied tracts at large
N (survival ~ p^N), so the voxelwise beyond-tensor test cannot cover genu,
internal capsule, etc. This does the same question at the ROI level with WHOLE-
TRACT coverage and no skeleton:

  1. In standard space (the *_to_target registered maps), at each voxel regress
     the metric across subjects on the voxelwise tensor [1,FA,MD,AD,RD] and keep
     the residual  (== the part of the metric the local tensor cannot explain).
  2. Average that residual within each JHU tract label.
  3. Sex-adjusted partial correlation of the ROI-mean residual with age, BH-FDR.

Why voxel-scale residualization (not ROI-scale): at ROI scale the gaps are
rho=0.99 collinear with FA, so ROI-mean-on-ROI-mean adjustment erases everything
(the earlier "suppression artifact", J_ln -0.47 -> +0.16). Residualizing per
voxel BEFORE averaging retains real structure. Same data, different scale.

Controls included (run with --controls):
  * shuffled-age null   -> expect ~0 (guards against procedural artifact)
  * per-voxel R^2 on the tensor -> how much of each metric is tensor-explained

KEY FINDING (b1500+b3000, gaps) -- read before claiming specificity
-------------------------------------------------------------------
The beyond-tensor effect is REAL: shuffled-age null ~0.02 vs +0.4/-0.3 real;
4-17% of ROI-mean residual variance survives; replicates b1500->b3000 (stronger
at b3000). BUT it is NOT distinctive to any one metric: a plain arithmetic-mean
directional ADC (ADC_lin ~ MD, 99.98% tensor-explained at ROI scale) shows a
COMPARABLE residual age effect (+0.5..+0.6). Per-voxel R^2 confirms every single-
shell directional scalar is only ~86-96% tensor-explained. So "carries age
information beyond the tensor" is a general property of single-shell directional
measures, NOT something a given construction confers. Report it as a real
beyond-tensor effect with the ADC comparison SHOWN (corroboration: multiple
directional measures agree that WM aging has a tensor-invisible component), and
rest metric distinctiveness on other grounds. This applies to the info-theory
and model-light metrics too -- run ADC_lin/ADC_geo as comparators.

Usage
-----
  python roi_beyondtensor.py <bval> [metric ...] [--controls]
  e.g. python roi_beyondtensor.py 1500 J_ln_D J_dir ADC_lin
       python roi_beyondtensor.py 3000 CDCI H_SH H_ang_norm ADC_lin --controls

Needs (on the host holding tbss_age_b<bval>_n1379/):
  FA/{sid}_FA_FA_to_target.nii.gz              (registered FA)
  FA/{sid}_FA_to_target_<metric>.nii.gz        (registered metric + FA,MD,AD,RD)
  ~/jlnd_order_b<bval>.txt, ~/manifest_n1379_b<bval>.tsv (subject_id,age,sex)
  $FSLDIR/data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz
A per-shell voxel cache (roi_bt_cache_b<bval>.npz) is written for the tensor
channels so repeat runs skip the ~10 min load.
"""
import sys
import os
import csv
import numpy as np
import nibabel as nib

TENSOR = ["FA", "MD", "AD", "RD"]
JHU_LABELS = "/JHU/JHU-ICBM-labels-1mm.nii.gz"
ROIS = {"Genu": [3], "Body CC": [4], "Splenium": [5], "ACR": [23, 24],
        "SCR": [25, 26], "PCR": [27, 28], "CR_all": [23, 24, 25, 26, 27, 28],
        "PTR": [29, 30], "SLF": [41, 42], "ALIC": [17, 18], "PLIC": [19, 20],
        "RLIC": [21, 22], "EC": [33, 34], "Cingulum": [35, 36], "SS": [31, 32]}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    controls = "--controls" in sys.argv
    B = args[0]
    metrics = args[1:] or ["J_ln_D", "J_dir"]
    home = os.path.expanduser("~")
    fsldir = os.environ.get("FSLDIR", home + "/fsl")
    D = f"{home}/tbss_age_b{B}_n1379"
    FA = D + "/FA"

    def path(s, m):
        return f"{FA}/{s}_FA_FA_to_target.nii.gz" if m == "FA" \
            else f"{FA}/{s}_FA_to_target_{m}.nii.gz"

    order = [l.strip() for l in open(f"{home}/jlnd_order_b{B}.txt") if l.strip()]
    ages, sexes = {}, {}
    with open(f"{home}/manifest_n1379_b{B}.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            s = row["subject_id"]
            try:
                ages[s] = float(str(row["age"]).replace("90 or older", "90"))
            except ValueError:
                pass
            sexes[s] = row.get("sex", "")

    need = sorted(set(metrics) | set(TENSOR))
    subs = [s for s in order if s in ages
            and all(os.path.exists(path(s, m)) for m in need)]
    N = len(subs)
    print(f"b{B}: N={N}, metrics={metrics}", flush=True)

    lab_img = nib.load(fsldir + "/data/atlases" + JHU_LABELS)
    jhu = np.asarray(lab_img.dataobj).astype(int)
    mask = jhu > 0
    idx = np.where(mask)
    V = int(mask.sum())
    lab = jhu[idx]

    # tensor channels cached (they dominate the load); metrics loaded fresh
    cache = f"{home}/roi_bt_cache_b{B}.npz"
    data = {}
    if os.path.exists(cache):
        z = np.load(cache)
        for m in TENSOR:
            data[m] = z[m]
        print("tensor cache hit", flush=True)
    else:
        for m in TENSOR:
            data[m] = np.empty((V, N), np.float32)
        for j, s in enumerate(subs):
            for m in TENSOR:
                data[m][:, j] = np.asarray(nib.load(path(s, m)).dataobj,
                                           dtype=np.float32)[idx]
            if (j + 1) % 400 == 0:
                print(f"  loaded tensor {j + 1}/{N}", flush=True)
        np.savez(cache, **{m: data[m] for m in TENSOR})
        print("tensor cached", flush=True)

    def load_metric(m):
        if m in data:
            return data[m]
        a = np.empty((V, N), np.float32)
        for j, s in enumerate(subs):
            a[:, j] = np.asarray(nib.load(path(s, m)).dataobj, dtype=np.float32)[idx]
        return a

    valid = (data["FA"] > 0).all(1)
    for m in TENSOR:
        valid &= np.isfinite(data[m]).all(1)
    print(f"voxels valid in every subject: {int(valid.sum()):,}/{V:,} "
          f"({100 * valid.sum() / V:.0f}%)", flush=True)

    age = np.array([ages[s] for s in subs])
    sex = np.array([sexes[s] for s in subs])
    sx = (sex == sex[0]).astype(float)
    Xc = np.column_stack([np.ones(N), sx])            # sex nuisance
    one = np.ones(N, np.float32)
    FAv, MDv, ADv, RDv = (data[m] for m in TENSOR)

    def residualize(g):
        """Per-voxel residual of g on [1,FA,MD,AD,RD]; small ridge for collinearity."""
        r = np.zeros_like(g)
        for s0 in range(0, V, 3000):
            e = min(s0 + 3000, V)
            c = e - s0
            Z = np.empty((c, N, 5), np.float32)
            Z[:, :, 0] = one
            Z[:, :, 1] = FAv[s0:e]; Z[:, :, 2] = MDv[s0:e]
            Z[:, :, 3] = ADv[s0:e]; Z[:, :, 4] = RDv[s0:e]
            ZtZ = np.einsum('cni,cnj->cij', Z, Z) + 1e-5 * np.eye(5, dtype=np.float32)[None]
            b = np.linalg.solve(ZtZ, np.einsum('cni,cn->ci', Z, g[s0:e])[..., None])[..., 0]
            r[s0:e] = g[s0:e] - np.einsum('cni,ci->cn', Z, b)
        return r

    def r2_per_voxel(g):
        out = np.zeros(V, np.float32)
        for s0 in range(0, V, 3000):
            e = min(s0 + 3000, V)
            c = e - s0
            Z = np.empty((c, N, 5), np.float32)
            Z[:, :, 0] = one
            Z[:, :, 1] = FAv[s0:e]; Z[:, :, 2] = MDv[s0:e]
            Z[:, :, 3] = ADv[s0:e]; Z[:, :, 4] = RDv[s0:e]
            ZtZ = np.einsum('cni,cnj->cij', Z, Z) + 1e-5 * np.eye(5, dtype=np.float32)[None]
            b = np.linalg.solve(ZtZ, np.einsum('cni,cn->ci', Z, g[s0:e])[..., None])[..., 0]
            res = g[s0:e] - np.einsum('cni,ci->cn', Z, b)
            out[s0:e] = 1 - res.var(1) / np.maximum(g[s0:e].var(1), 1e-30)
        return out

    from scipy import stats

    def partial(v, a):
        res = lambda y: y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
        rv, ra = res(v.astype(float)), res(a)
        r = float(np.corrcoef(rv, ra)[0, 1])
        df = N - 3
        t = r * np.sqrt(df / max(1 - r * r, 1e-12))
        return r, 2 * stats.t.sf(abs(t), df)

    # ---- main table: raw vs residualized ROI age correlation, BH-FDR ----
    rows = []
    perm = np.random.default_rng(0).permutation(N)
    for g in metrics:
        arr = load_metric(g)
        res = residualize(arr)
        r2 = r2_per_voxel(arr) if controls else None
        for nm, ids in ROIS.items():
            sel = np.isin(lab, ids) & valid
            nv = int(sel.sum())
            if nv < 30:
                continue
            raw_roi = arr[sel].mean(0)
            res_roi = res[sel].mean(0)
            r_raw, _ = partial(raw_roi, age)
            r_res, p_res = partial(res_roi, age)
            vfrac = float(np.var(res_roi) / max(np.var(raw_roi), 1e-30))
            entry = dict(gap=g, roi=nm, nv=nv, r_raw=r_raw, r_res=r_res, p=p_res,
                         vfrac=vfrac)
            if controls:
                entry["r_null"] = partial(res_roi, age[perm])[0]
                entry["r2med"] = float(np.median(r2[sel]))
            rows.append(entry)

    ps = np.array([e["p"] for e in rows])
    o = np.argsort(ps)
    q = np.empty_like(ps)
    m = len(ps)
    run = 1.0
    for k in range(m - 1, -1, -1):
        run = min(run, ps[o[k]] * m / (k + 1))
        q[o[k]] = run
    hdr = f"\n{'metric':10s} {'ROI':9s} {'nvox':>7s} {'raw_r':>7s} {'resid_r':>8s} {'resid_var%':>10s} {'FDR_q':>9s}"
    if controls:
        hdr += f" {'null_r':>7s} {'R2_med':>7s}"
    print(hdr, flush=True)
    for e, qq in zip(rows, q):
        star = "***" if qq < 1e-3 else ("**" if qq < 1e-2 else ("*" if qq < .05 else "ns"))
        line = (f"{e['gap']:10s} {e['roi']:9s} {e['nv']:>7,} {e['r_raw']:>+7.3f} "
                f"{e['r_res']:>+8.3f} {100 * e['vfrac']:>9.1f}% {qq:>9.2e} {star}")
        if controls:
            line += f" {e['r_null']:>+7.3f} {e['r2med']:>7.3f}"
        print(line, flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
