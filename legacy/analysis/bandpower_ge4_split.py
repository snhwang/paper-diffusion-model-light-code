"""3a (b1500): separate the l=2 (tensor-band) SH power from l>=4, to quantify how much of
the SH band-power descriptors is the directional spread (GFA^2 = E_2) and how much is the
beyond-tensor-band content the value distribution cannot see.

Reuses the cached TBSS FA->target warps (no fresh FNIRT). Per subject: compute the per-degree
band-power maps E_0,E_2,E_4,E_6 in native space (parallel Python, no WSL), warp the 4D stack
to the FMRIB58 target with the subject's cached warp (a single applywarp, SERIALIZED so WSL
only ever runs one FSL process at a time), then average within the standard-space JHU ROIs.

Derived per-voxel (standard space): R_aniso=E_aniso/E_tot, H_SH_bp (entropy over {E0,E2,E4,E6}),
E2_frac=E_2/E_aniso, Ege4_frac=(E_4+E_6)/E_aniso, H_SH_ge4 (entropy over {E4,E6}).

Covers the ~1030 b1500 cohort subjects that have a local warp. Resumable (appends per subject).
Writes HCP/bandpower_ge4_b1500.csv. Usage: python bandpower_ge4_split.py [workers]
"""
import sys, os, tempfile, shutil, subprocess, glob, re, logging, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np, nibabel as nib, pandas as pd

warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent          # analysis/
REPO = BASE.parent                               # repo root
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
SHELL = int(sys.argv[2]) if len(sys.argv) > 2 else 1500   # shell: [workers] [1500|3000]
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))                    # for rotation_invariance_cohort
TBSS_FA = Path(os.environ.get("TBSS_WARP_DIR", str(DATA / f"tbss_age_b{SHELL}" / "FA")))
TARGET = TBSS_FA / "target.nii.gz"
ATLAS_DIR = Path(os.environ.get("ATLAS_DIR",
                 str(Path(os.environ.get("FSLDIR", "/usr/share/fsl")) / "data" / "atlases" / "JHU")))
JHU_LAB = ATLAS_DIR / "JHU-ICBM-labels-1mm.nii.gz"
OUT = DATA / "HCP" / f"bandpower_ge4_b{SHELL}.csv"
ROIS = {"Genu": [3], "Body": [4], "Splenium": [5], "ACR": [23, 24],
        "SCR": [25, 26], "PCR": [27, 28], "CR_all": [23, 24, 25, 26, 27, 28]}
TOL, ORDER = 150, 6
FSLDIR = os.environ.get("FSLDIR_WSL", "$HOME/fsl")   # expanded by bash -lc in WSL
SCRATCH = os.environ.get("SCRATCH_DIR") or None
_LOCK = None


def _init(lock):
    global _LOCK
    _LOCK = lock


def win2wsl(p):
    p = str(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def band_powers(sh):
    """per-degree band powers E_ell for degrees 0,2,4,6 -> stack (...,4)."""
    c2 = sh.astype(np.float64) ** 2
    out, s = [], 0
    for ell in range(0, ORDER + 1, 2):
        n = 2 * ell + 1
        out.append(c2[..., s:s + n].sum(-1)); s += n
    return np.stack(out, -1)


def one(args):
    sid, sess, warp, zpath = args
    import sh_needlet_core as core
    from rotation_invariance_cohort import extract, fa_map
    tmp = tempfile.mkdtemp(prefix=f"bp_{sid}_", dir=SCRATCH)
    try:
        f = extract(Path(zpath), tmp)
        if f is None:
            return {"error": f"{sid}: extract"}
        img = nib.load(str(f["data.nii.gz"])); dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["nodif_brain_mask.nii.gz"])).dataobj) > 0
        keep = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
        dwi, bvals, bvecs = dwi[..., keep], bvals[keep], bvecs[:, keep]
        fa = fa_map(dwi, bvals, bvecs, mask)
        wm = mask & (fa > 0.10)
        sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, wm, ORDER)
        E = band_powers(sh) * wm[..., None]                       # (X,Y,Z,4) native
        nat = Path(tmp) / "E.nii.gz"
        nib.save(nib.Nifti1Image(E.astype(np.float32), img.affine, img.header), str(nat))
        out4d = Path(tmp) / "E_std.nii.gz"
        cmd = (f"{FSLDIR}/share/fsl/bin/applywarp -i {win2wsl(nat)} -r {win2wsl(TARGET)} "
               f"-w {win2wsl(warp)} -o {win2wsl(out4d)} --interp=trilinear")
        with _LOCK:                                               # one FSL on WSL at a time
            r = subprocess.run(["wsl.exe", "-e", "bash", "-lc", cmd],
                               capture_output=True, text=True)
        if r.returncode != 0 or not out4d.exists():
            return {"error": f"{sid}: applywarp {r.stderr[:120]}"}
        Es = np.asarray(nib.load(str(out4d)).dataobj, np.float64)  # standard 4D
        E0, E2, E4, E6 = Es[..., 0], Es[..., 1], Es[..., 2], Es[..., 3]
        Etot = E0 + E2 + E4 + E6
        Eaniso = E2 + E4 + E6
        Ege4 = E4 + E6
        eps = 1e-20
        R_aniso = Eaniso / np.maximum(Etot, eps)

        def ent(bands):  # bands: list of arrays; entropy over normalized set (nats)
            st = np.stack(bands, -1); tot = np.maximum(st.sum(-1, keepdims=True), eps)
            q = st / tot; return -(q * np.log(np.maximum(q, eps))).sum(-1)
        H_SH_bp = ent([E0, E2, E4, E6])
        H_SH_ge4 = ent([E4, E6])
        E2_frac = E2 / np.maximum(Eaniso, eps)
        Ege4_frac = Ege4 / np.maximum(Eaniso, eps)
        maps = {"R_aniso": R_aniso, "H_SH_bp": H_SH_bp, "E2_frac": E2_frac,
                "Ege4_frac": Ege4_frac, "H_SH_ge4": H_SH_ge4}
        lab = np.asarray(nib.load(str(JHU_LAB)).dataobj).astype(int)
        sig = Etot > 1e-8
        rows = []
        for roi, ids in ROIS.items():
            sel = np.isin(lab, ids) & sig
            if sel.sum() < 50:
                continue
            row = dict(Subject_ID=sid, session=sess, ROI=roi, nvox=int(sel.sum()))
            for m, arr in maps.items():
                row[m] = float(arr[sel].mean())
            rows.append(row)
        return {"rows": rows}
    except Exception as e:
        return {"error": f"{sid}: {e}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_index():
    warps = {}
    for w in glob.glob(str(TBSS_FA / "*_FA_FA_to_target_warp.nii.gz")):
        m = re.match(r"([A-Z0-9]+)_(V\d+)_FA", os.path.basename(w))
        if m:
            warps[(m.group(1), m.group(2))] = w
    zips = {}
    for drv in ("H:/", "P:/", os.environ.get("RAWDWI_ROOT", "E:/hcpa_dwi/")):
        for z in glob.glob(drv + "*DiffusionRecommended.zip"):
            b = os.path.basename(z).split("_")
            zips[(b[0], b[1])] = z
    return warps, zips


def main():
    # 12 is safe for this extract pipeline when the raw data is on NVMe (E:) and WSL is
    # idle (16C/32T, 126 GB; applywarp is serialized so WSL stays light). Use fewer (~4)
    # if still reading zips from the USB drives, where more workers just thrash the bus.
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    if SCRATCH:
        Path(SCRATCH).mkdir(parents=True, exist_ok=True)
    coh = set(pd.read_csv(DATA / "HCP" / f"invariant_cohort_b{SHELL}.csv").Subject_ID.astype(str))
    meta = pd.read_csv(DATA / "HCP" / f"cr_metrics_long_b{SHELL}_n1379.csv")[["Subject_ID", "Age", "Sex"]].drop_duplicates("Subject_ID")
    meta["Subject_ID"] = meta.Subject_ID.astype(str)
    warps, zips = build_index()
    todo = []
    for sid in sorted(coh):
        sess = next((s for (su, s) in sorted(warps) if su == sid and (su, s) in zips), None)
        if sess:
            todo.append((sid, sess, warps[(sid, sess)], zips[(sid, sess)]))
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT).Subject_ID.astype(str))
        todo = [t for t in todo if t[0] not in done]
    print(f"b{SHELL} l>=4 split: {len(todo)} to do ({len(done)} already done), {workers} workers", flush=True)
    lock = mp.Manager().Lock()
    n = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(lock,)) as ex:
        for fut in as_completed({ex.submit(one, t): t for t in todo}):
            r = fut.result(); n += 1
            if "rows" in r and r["rows"]:
                df = pd.DataFrame(r["rows"]).merge(meta, "left", "Subject_ID")
                df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            elif "error" in r and n <= 20:
                print("  ERR", r["error"], flush=True)
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"done. wrote {OUT}")


if __name__ == "__main__":
    main()
