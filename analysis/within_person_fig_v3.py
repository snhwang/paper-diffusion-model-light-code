"""Figure 8 with one vertical range for both panels and age labels on the segments (PLAN_within_person_fig_v3.md in
the paper repo, sha256 4fe62041, Scott 2026-12-19, "Redraw fig 8").

It runs within_person_fig_v2.main() (PLAN_within_person_fig_v2, ce9cc192, job 2280) with its own drawing function
and output folder, so v2's checks 1 to 3 run unchanged. within_person_fig_v1.py and within_person_fig_v2.py are
imported and not changed. It fits no new model and changes no number.

Changes to the drawing:
  - One vertical range. Each panel's limits come from v2's rule (0.5th and 99.5th percentiles of the plotted
    participant values, rounded out to a multiple of 5). Both panels then use the lowest lower limit and the highest
    upper limit.
  - Each black segment is labeled with its age at the first visit, just left of its start (x = a - 1, y = the
    segment's value at t = 0).
New check 4, before anything is drawn (exit 3 if it fails):
  the mean paths and bands (center, lo, hi, se in raw units, and the first-visit means) equal job 2280's
  within_person_fig_v2_paths.csv to REL_TOL relative.

Outputs (WPF3_OUT, default paper-diffusion-model-light-c5-work/within_person_fig_v3):
  within_person_fig_v5.png, within_person_fig_v3_check4.csv (aggregates), and v2's within_person_fig_v2_paths.csv and
  within_person_fig_v2_repro.csv (aggregates). The PNG shows individual participants and is opened on Scott's screen
  only.
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K RAWDWI_ROOT=<zips>
       WPF2_V1_CURVES=<within_person_fig_v1_curves.csv> WPF3_V2_PATHS=<within_person_fig_v2_paths.csv>
       python within_person_fig_v3.py
Exit 3 on a failed check.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as W1  # noqa: E402
import within_person_fig_v2 as W2  # noqa: E402

OUT = Path(os.environ.get("WPF3_OUT", str(W2.C5 / "within_person_fig_v3")))
V2_PATHS = Path(os.environ.get("WPF3_V2_PATHS", str(M.REF / "within_person_fig_v2_paths.csv")))
PNG_NAME = "within_person_fig_v5.png"
PATH_Q = ("center", "lo", "hi", "se")
LABEL_DX = 1.0


# ---------------------------------------------------------------- check 4, the stored paths of job 2280

def path_values(pa, name):
    """Map (metric, 'path', 'age0|t', quantity) to a value, from a paths frame. first_mean once per metric."""
    out = {}
    for r in pa.itertuples():
        for q in PATH_Q:
            out[(name, "path", f"{float(r.age0):g}|{float(r.t):g}", q)] = float(getattr(r, q))
    if "first_mean" in pa:
        out[(name, "path", "all", "first_mean")] = float(pa.first_mean.iloc[0])
    return out


def check4(panels, mus, stored):
    """panels in the order of W1.METRICS. Returns the comparison rows and the largest relative difference."""
    new, old = {}, {}
    for name, (_, _, _, pa, _), mu in zip(W1.METRICS, panels, mus):
        new.update(path_values(pa.assign(first_mean=mu), name))
        st = stored[(stored.shell == W1.CELL[0]) & (stored.ROI == W1.CELL[1]) & (stored.metric == name)]
        old.update(path_values(st, name))
    return W1.compare(new, old)


# ---------------------------------------------------------------- figure

def panel_limits(tr):
    """v2's rule for one panel."""
    return 5 * np.floor(np.percentile(tr.y, 0.5) / 5), 5 * np.ceil(np.percentile(tr.y, 99.5) / 5)


def shared_limits(panels):
    lims = [panel_limits(p[1]) for p in panels]
    return min(lo for lo, _ in lims), max(hi for _, hi in lims), lims


def draw(panels, out_png):
    """As within_person_fig_v2.draw, with one y range for all panels and an age label on each segment.
    Returns the participants with a point outside the shared range, the number of axes, of inset axes, the shared
    limits and the labels drawn per axis as (text, x, y)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    lo_y, hi_y, _ = shared_limits(panels)
    fig, axs = plt.subplots(1, len(panels), figsize=(7.0, 3.3))
    axs = np.atleast_1d(axs)
    clipped, labels = [], []
    for ax, (title, tr, cv, pa, ra) in zip(axs, panels):
        segs = [g.sort_values("x")[["x", "y"]].to_numpy(float) for _, g in tr.groupby("Subject_ID")]
        ax.add_collection(LineCollection(segs, colors=W1.LINE, linewidths=0.3, alpha=0.18, rasterized=True,
                                         zorder=2))
        out = tr.groupby("Subject_ID").y.agg(lambda v: bool(((v < lo_y) | (v > hi_y)).any()))
        clipped.append(int(out.sum()))
        lab = []
        for a in W1.SEG_AGES:
            p = pa[pa.age0 == a].sort_values("t")
            ax.fill_between(a + p.t, p.lo_pct, p.hi_pct, color=W1.BAND, alpha=W2.BAND_ALPHA, lw=0, zorder=3)
            ax.plot(a + p.t, p.center_pct, color="black", lw=1.4, solid_capstyle="round", zorder=4)
            x0, y0 = a - LABEL_DX, float(p.center_pct.iloc[0])
            ax.text(x0, y0, f"{a}", ha="right", va="center", fontsize=6.5, color="black", zorder=5,
                    bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=0.8))
            lab.append((f"{a}", x0, y0))
        labels.append(lab)
        ax.set_xlim(35, 100)
        ax.set_ylim(lo_y, hi_y)
        ax.axhline(0, color="0.8", lw=0.5, zorder=1)
        ax.set_xlabel("age (years)")
        ax.set_title(title, fontsize=8)
        p_int = float(cv.p_interaction.iloc[0])
        ax.text(0.03, 0.04, f"within person {ra[0]:+.3f}% per year [{ra[1]:+.3f}, {ra[2]:+.3f}]\n"
                f"rate depends on age at first visit, p = {W1.fmt_p(p_int)}",
                transform=ax.transAxes, fontsize=6.3, va="bottom",
                bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.2), zorder=5)
    axs[0].set_ylabel("% from the first-visit mean")
    fig.tight_layout()
    n_axes, n_inset = len(fig.axes), sum(len(ax.child_axes) for ax in fig.axes)
    ylims = [tuple(ax.get_ylim()) for ax in axs]
    fig.savefig(out_png, dpi=600)
    plt.close(fig)
    return clipped, n_axes, n_inset, ylims, labels


# ---------------------------------------------------------------- main

def main():
    stored = pd.read_csv(V2_PATHS)
    state = {}

    def draw_checked(panels, out_png):
        mus = [float(p[3].center.iloc[0] / (1 + p[3].center_pct.iloc[0] / 100)) for p in panels]
        rep4, worst4 = check4(panels, mus, stored)
        n_want = 2 * len(W1.SEG_AGES) * len(W2.T_GRID) * len(PATH_Q) + 2
        print(f"check 4, the stored paths of job 2280: {int(rep4.ok.sum())} of {len(rep4)} values within "
              f"{W1.REL_TOL:g}, largest relative difference {worst4:.3g}", flush=True)
        if len(rep4) != n_want or worst4 > W1.REL_TOL:
            print(rep4[~rep4.ok].to_string(index=False), flush=True)
            M.stop("the mean paths and bands do not reproduce within_person_fig_v2_paths.csv")
        rep4.to_csv(OUT / "within_person_fig_v3_check4.csv", index=False)
        lo_y, hi_y, lims = shared_limits(panels)
        for name, (lo, hi) in zip(W1.METRICS, lims):
            print(f"{name}: v2's limits {lo:g} to {hi:g}", flush=True)
        print(f"shared limits {lo_y:g} to {hi_y:g}", flush=True)
        clipped, n_axes, n_inset, ylims, labels = draw(panels, out_png)
        state.update(ylims=ylims, labels=labels)
        for name, lab in zip(W1.METRICS, labels):
            print(f"{name} labels: " + ", ".join(f"{t} at ({x:g}, {y:.3f})" for t, x, y in lab), flush=True)
        return clipped, n_axes, n_inset

    OUT.mkdir(parents=True, exist_ok=True)
    W2.OUT, W2.PNG_NAME, W2.draw = OUT, PNG_NAME, draw_checked
    W2.main()
    if len(set(state.get("ylims", []))) != 1:
        M.stop("the panels do not share one y range")
    print(f"both panels y {state['ylims'][0][0]:g} to {state['ylims'][0][1]:g}, wrote {OUT.name}/{PNG_NAME}, "
          f"within_person_fig_v3_check4.csv", flush=True)


if __name__ == "__main__":
    main()
