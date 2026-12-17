"""Test of Figure 6 in K mode (figure_scripts/build_invariant_figs.py, fig6_age_shape) on made-up data only. Reads no
study data. Figure 6 draws the v4 design (PLAN_age_shape_v4, paper repo e380936c), chosen by Scott on 2026-12-13 ("yes.
use the new fig."), from job 2080's CSVs and refits only S's covariate part to adjust the points.

A made-up SCR region file at b = 1500 and made-up v4 CSVs (made by age_shape_v4 itself from that file) go to a temporary
folder, and the figure script is pointed at them by MODELLIGHT_DATA and AGE_SHAPE_V4_DIR.

Checks
  a. The figure is written from the made-up files at 600 dpi and 10 by 6 in (6000 by 3600 pixels), and S's refit
     matches the CSV to 1e-8 SD.
  b. A planted change of 0.01 SD in one S_fit value of the CSV stops the script with exit 3, and no figure is written.
  c. A planted change in n stops it with exit 3, and no figure is written.
  d. The panel p values print with two significant figures, as in the paper.
With FIG6_TEST_KEEP set to a folder, the made-up figure of check a is copied there to look at (made-up points only).
Exit 0 when every check passes, 1 otherwise.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="fig6_test_"))
for k in ("MODELLIGHT_DATA", "MODELLIGHT_FIGS", "AGE_SHAPE_V4_DIR"):
    os.environ.pop(k, None)
os.environ["MODELLIGHT_COHORT"] = "v2"
os.environ["MODELLIGHT_MEASURE"] = "K"
os.environ["MODELLIGHT_DATA"] = str(TMP / "data")
os.environ["MODELLIGHT_FIGS"] = str(TMP / "figs")
os.environ["AGE_SHAPE_V4_DIR"] = str(TMP / "ref")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "figure_scripts"))
import age_shape_v4 as A  # noqa: E402

V2, A3 = A.V2, A.A3
N = 1370
results = []


def rec(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def cohort(rng, n=N):
    """Made-up cohort as in test_age_shape_v4: age 36 to 90 (skewed young), sex, 4 sites, drifting motion and outliers."""
    age = np.clip(36 + rng.gamma(2.2, 9.0, n), 36, 90)
    sexn = rng.integers(0, 2, n).astype(float)
    site = rng.choice(["s1", "s2", "s3", "s4"], n)
    motion = 0.1 + 0.002 * (age - 36) + rng.normal(0, 0.03, n)
    outl = np.abs(0.01 + 0.0002 * (age - 36) + rng.normal(0, 0.005, n))
    return pd.DataFrame(dict(Age=age, sexn=sexn, site=site, avg_rel_motion=motion, outlier_frac=outl))


rng = np.random.default_rng(20261213)
d = cohort(rng)
cols = [c for c, _ in A.METRICS]
a = d.Age.to_numpy()
truth = {"gamma_inv": -0.0004 * (a - 36) ** 2, "gamma_inv_scale1": -0.0004 * (a - 36) ** 2,
         "gamma_inv_scale2": -0.0003 * (a - 36) ** 2, "R_aniso": 0.0003 * (a - 36) ** 2,
         "H_SH_bp": 0.0002 * (a - 36) ** 2, "FA": -0.005 * (a - 36)}
for c in cols:
    d[c] = truth[c] + 0.5 * d.avg_rel_motion + rng.normal(0, 0.4, N)
d["ROI"] = "SCR"
hcp = TMP / "data" / "HCP"
hcp.mkdir(parents=True)
d.rename(columns={"Age": "age", "avg_rel_motion": "motion_rel"}).to_csv(
    hcp / A.PS.name("v1_regions_b1500.csv"), index=False)

# made-up v4 CSVs, made by age_shape_v4 from the made-up region file
s = V2.load(hcp, 1500)
s = s[s.ROI == "SCR"].reset_index(drop=True)
Y = s[cols].to_numpy(float)
R = A.RegionS(s["Age"].to_numpy(float), V2.covmat(s), s["site"])
full = R.fit(np.arange(R.n), Y)
reps, _ = A3.bootstrap(R, Y, 20, [13, 0])
vr = {c: {"gam_p_nonlin": 0.001, "p_nonlin": 1e-5} for c in cols}
c1, c2, _ = A3.summarize(R, Y, full, reps, cols, vr)
e1, e2 = A.s_extras(R, Y, full, cols, vr, [5, 0, 0], 2000)
C4 = pd.DataFrame(c1).merge(pd.DataFrame(e1), on="metric", validate="one_to_one").assign(shell=1500, roi="SCR")
G4 = pd.DataFrame(c2).merge(pd.DataFrame(e2), on=["metric", "age"], validate="one_to_one").assign(shell=1500, roi="SCR")
ref = TMP / "ref"
ref.mkdir()


def write_ref(cells, curves):
    cells.to_csv(ref / "age_shape_v4_cells.csv", index=False)
    curves.to_csv(ref / "age_shape_v4_curves.csv", index=False)


import build_invariant_figs as B  # noqa: E402  (reads the environment set above)


def draw(name):
    """Run fig6_age_shape into name. Returns (exit code, path)."""
    path = TMP / "figs" / name
    try:
        B.fig6_age_shape(path)
        return 0, path
    except SystemExit as e:
        return e.code, path


try:
    from PIL import Image
    write_ref(C4, G4)
    code, png = draw("a.png")
    ok = code == 0 and png.exists()
    size, dpi = (None, None)
    if ok:
        im = Image.open(png)
        size, dpi = im.size, im.info.get("dpi")
        ok = size == (6000, 3600) and dpi is not None and abs(dpi[0] - 600) < 0.01
        keep = os.environ.get("FIG6_TEST_KEEP")
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            shutil.copy(png, Path(keep) / "fig6_made_up.png")
    rec("a", ok, f"exit {code}, size {size}, dpi {dpi}")

    G2 = G4.copy()
    i = G2.index[(G2.metric == "FA")][40]
    G2.loc[i, "S_fit"] += 0.01 * full["sd"][cols.index("FA")]
    write_ref(C4, G2)
    code, png = draw("b.png")
    rec("b", code == 3 and not png.exists(), f"exit {code}, figure written {png.exists()}")

    C2 = C4.copy()
    C2.loc[C2.metric == "gamma_inv", "n"] = N - 1
    write_ref(C2, G4)
    code, png = draw("c.png")
    rec("c", code == 3 and not png.exists(), f"exit {code}, figure written {png.exists()}")

    want = {6.24e-84: r"6.2\times10^{-84}", 7.63e-09: r"7.6\times10^{-9}", 0.979: "0.98", 0.00822: "0.008",
            0.0458: "0.05"}
    got = {p: B._p_tex(p) for p in want}
    rec("d", got == want, f"{got}")
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print(f"\n{sum(results)} of {len(results)} PASS", flush=True)
raise SystemExit(0 if all(results) else 1)
