"""Made-up-data test for the redrawn fixed-spectrum figure (fig:gammaspec), K mode.

2026-12-19, Scott approved two fixes (relayed by Work PM): no twin axis (NK in its own panel above the flat
band-power lines), and no "NK spans" label (the family's range against the range over the anisotropic synthetic
voxels of Table 1, with the rounding of the sphere labels). This test uses made-up numbers only. It reads no study
data and no reference output. Exit 0 if every check passes, 1 otherwise.
Usage: python analysis/test_fixed_spectrum_panels.py
"""
import os
import sys
import tempfile
import importlib.util
from pathlib import Path

os.environ["MODELLIGHT_COHORT"] = "v2"
os.environ["MODELLIGHT_MEASURE"] = "K"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gfs", REPO / "figure_scripts" / "gamma_fixed_spectrum.py")
gfs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gfs)

fails = 0


def check(name, ok):
    global fails
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    fails += 0 if ok else 1


with tempfile.TemporaryDirectory() as td:
    # synth_range on a made-up Table 1: 8 voxels per b, the isotropic one without NK
    rows = []
    for b, scale in ((1500, 1.0), (3000, 1.2)):
        rows.append(dict(b=b, case="isotropic", gamma_inv=np.nan))
        for k, v in enumerate((1.4, 1.9, 2.1, 2.2, 2.5, 2.7, 3.1)):
            rows.append(dict(b=b, case=f"voxel {k}", gamma_inv=v * scale))
    f = Path(td) / "made_up_synthetic.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    lo, hi = gfs.synth_range(f, 1500.0)
    check("synth_range reads b=1500 only and skips the voxel without NK", (lo, hi) == (1.4, 3.1))
    pd.DataFrame(rows[:6]).to_csv(f, index=False)
    try:
        gfs.synth_range(f, 1500.0)
        check("synth_range stops when the voxel count is not 7", False)
    except SystemExit:
        check("synth_range stops when the voxel count is not 7", True)

    # the two panels on made-up values (rank counts the profiles, nk sorted ascending)
    nk = np.linspace(1.5984, 3.5946, 300)
    rank = np.arange(1, nk.size + 1)
    base = dict(R_aniso=0.0646, Ege4_frac=0.1446, H_SH=0.2668)
    fig = plt.figure(figsize=(6, 4.2))
    ax_nk = fig.add_subplot(2, 1, 1)
    ax_bp = fig.add_subplot(2, 1, 2, sharex=ax_nk)
    gfs.k_mode_panels(ax_nk, ax_bp, rank, nk, base, (1.5344, 2.9890))
    check("no twin axis (two axes in the figure)", len(fig.axes) == 2)
    check("the NK curve is on the NK panel", any(np.allclose(l.get_ydata(), nk) for l in ax_nk.lines))
    dots = [l for l in ax_nk.lines if l.get_marker() == "o" and l.get_linestyle() == "None"]
    check("a dot on each end of the curve", len(dots) == 1
          and np.allclose(dots[0].get_xdata(), [rank[0], rank[-1]]) and np.allclose(dots[0].get_ydata(), [nk[0], nk[-1]]))
    ys = sorted(float(l.get_ydata()[0]) for l in ax_bp.lines)
    check("three flat band-power lines at the given values",
          len(ax_bp.lines) == 3 and np.allclose(ys, sorted(base.values()))
          and all(np.ptp(np.asarray(l.get_ydata(), float)) == 0 for l in ax_bp.lines))
    check("no band-power line on the NK panel", not any(np.ptp(np.asarray(l.get_ydata(), float)) == 0
                                                         and len(l.get_ydata()) > 1 for l in ax_nk.lines))
    check("no arrow on the NK panel", all(getattr(t, "arrow_patch", None) is None for t in ax_nk.texts))
    texts = [t.get_text().replace("\n", " ") for t in ax_nk.texts]
    print("  NK panel text:", " | ".join(texts))
    check("end labels in the sphere labels' rounding", f"{nk.min():.2f}" in texts and f"{nk.max():.2f}" in texts
          and "1.60" in texts and "3.59" in texts)
    check("gray band labeled with the 7 voxel types and their range",
          any(t.startswith("7 synthetic voxel types,") and t.endswith("1.53 to 2.99") for t in texts))
    check("no 'spans' or 'this one spectrum' label", not any("spans" in t or "this one spectrum" in t for t in texts))
    xl = ax_bp.get_xlabel()
    print("  x label:", xl)
    check("x label counts the profiles and says what they share",
          xl.startswith("300 signal profiles with identical band powers, sorted by"))
    y0, y1 = ax_nk.get_ylim()
    check("NK axis holds both ranges", y0 < 1.5344 and y1 > 3.5946)
    b0, b1 = ax_bp.get_ylim()
    check("band-power axis holds the three values", b0 <= 0 and b1 > 0.2668)
    out = Path(td) / "made_up_panels.png"
    fig.savefig(out, dpi=100)                    # draws the figure, so the tick labels exist
    check("the panels draw to a PNG", out.stat().st_size > 1000)
    # get_xticklabels() returns only visible labels (matplotlib 3.10), so read each tick's label1 flag instead
    t_nk, t_bp = ax_nk.xaxis.get_major_ticks(), ax_bp.xaxis.get_major_ticks()
    check("NK panel x tick labels hidden", len(t_nk) > 0 and not any(t.label1.get_visible() for t in t_nk))
    check("band-power panel x tick labels shown", any(t.label1.get_visible() for t in t_bp))
    check("x axis ends past the last profile, so the curve's end is not clipped", ax_nk.get_xlim()[1] > rank[-1] * 1.01)
    check("x axis starts at 0 with a 0 tick label", ax_bp.get_xlim()[0] == 0
          and any(t.label1.get_visible() and t.label1.get_text() == "0" for t in t_bp))
    plt.close(fig)

print(f"{'ALL PASS' if fails == 0 else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
