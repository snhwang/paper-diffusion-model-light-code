"""Stage A of PLAN_real_needlets_v1 (sha256 2a01c4fd, approved by Scott 2026-12-05 02:21, "yes").

Synthetic only, no participant data. Compares the coherence computed four ways from the same order-6 SH fit:
  D   the hand-set windows the paper uses (reference)
  N2  standard needlets, B = 2   (scales {l2}, {l4, l6 0.707}, {l6 0.707})
  N3  standard needlets, B = 3   (scales {l2 0.707}, {l2 0.707, l4 0.979, l6 0.707}, {l4 0.203, l6 0.707})
  U   no filter (every l >= 2 at weight 1)
For N2 and N3 the summary is the energy-weighted average without the scale that holds l=2 alone (its coherence
is 8/15 in every voxel). The average over all scales is also written.

A1  the synthetic voxels of Table synthvox (figure_scripts/synthetic_needlet.py), both shells.
A2  the 4,000-profile fixed-spectrum family of Figure 3 (figure_scripts/gamma_fixed_spectrum.py, same seed and
    generator). Range of each summary, and its Spearman correlation with D across the family. D must reproduce
    reference_outputs/gamma_fixed_spectrum.csv (check, exit 3).
A3  the elementary aging changes of figure_scripts/aging_mechanism_sim.py, noise-free, for the three archetypes
    and the "region" mixture, both shells. The change in each summary per unit change.

Writes analysis/reference_outputs/real_needlet_synthetic_v1.csv (long format).
Usage: python analysis/real_needlet_synthetic_v1.py
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(REPO / "figure_scripts"))
import sh_needlet_core as core  # noqa: E402
import invariant_needlet as inv  # noqa: E402
import synthetic_needlet as syn  # noqa: E402
import gamma_fixed_spectrum as gfs  # noqa: E402
import aging_mechanism_sim as ams  # noqa: E402

REF = REPO / "analysis" / "reference_outputs"
OUT = REF / "real_needlet_synthetic_v1.csv"
ORDER, NCOEF = 6, 28
CONS = {"D": dict(windows="discrete"), "N2": dict(windows="standard", B=2.0),
        "N3": dict(windows="standard", B=3.0), "U": dict(windows="unfiltered")}


def summaries(sh):
    """sh: (n,1,1,28). Returns {construction: DataFrame of summary, all-scale average and per-scale gammas}."""
    n = sh.shape[0]
    m = np.ones((n, 1, 1), bool)
    out = {}
    for name, kw in CONS.items():
        d = inv.invariant_needlet_descriptors(sh, mask=m, **kw)
        cols = {"summary": (d["gamma_inv_excl_l2only"] if "gamma_inv_excl_l2only" in d else d["gamma_inv"]).ravel(),
                "avg_all_scales": d["gamma_inv"].ravel()}
        for k in sorted(x for x in d if x.startswith("gamma_inv_scale")):
            cols["scale" + k[-1]] = d[k].ravel()
        out[name] = pd.DataFrame(cols)
    return out


def sh_of(S_list, b, n_b0=1):
    """Order-6 SH fit (the paper's code) of noise-free signals on the 93-direction scheme. S_list: (n, 93)."""
    S = np.atleast_2d(S_list)
    n = len(S)
    G = syn.fibonacci_sphere(syn.N)
    dwi = np.column_stack([np.ones((n, n_b0)), S])[:, None, None, :].astype(np.float32)
    bvals = np.r_[np.zeros(n_b0), np.full(syn.N, b)]
    bvecs = np.column_stack([np.tile([0.0, 0.0, 1.0], (n_b0, 1)).T, G.T])
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, np.ones((n, 1, 1), bool), ORDER)
    return sh


rows = []

# ---- A1: Table synthvox voxels
G = syn.fibonacci_sphere(syn.N)
cases = syn.build_cases()
for b in (1500.0, 3000.0):
    names = [k for k in cases if k != "isotropic"]
    S = np.stack([syn.signal(G, *cases[k], b) for k in names])
    res = summaries(sh_of(S, b))
    for name, df in res.items():
        for i, case in enumerate(names):
            for q, v in df.iloc[i].items():
                rows.append(dict(part="A1", b=int(b), item=case, change="", construction=name, quantity=q, value=v))
    print(f"\nA1 b={int(b)} summary gamma")
    print(pd.DataFrame({k: v["summary"].values for k, v in res.items()}, index=names).round(3).to_string())

# ---- A2: fixed-spectrum family (same generator and seed as Figure 3)
rng = np.random.default_rng(7)
Gf = gfs.fib(gfs.N)
c0 = gfs.crossing_sh(Gf)
Bd = inv._real_sh_basis(gfs.fib(2000), ORDER).astype(np.float64)
keep = []
for _ in range(4000):
    c = gfs.scramble(c0, rng)
    if (c @ Bd.T).min() < -0.01 * abs(c[0]):
        continue
    keep.append(c)
C = np.array(keep)
res = summaries(C.reshape(len(C), 1, 1, NCOEF))
ref = pd.read_csv(REF / "gamma_fixed_spectrum.csv")
dg = np.sort(res["D"]["avg_all_scales"].values)
err = np.max(np.abs(dg - np.sort(ref["gamma"].values)))
print(f"\nA2 check: D reproduces gamma_fixed_spectrum.csv, max abs diff {err:.2e} over {len(C)} profiles")
if len(C) != len(ref) or err > 1e-6:
    print("CHECK FAILED"); sys.exit(3)
print("A2 fixed-spectrum family: range of the summary, and Spearman rho with D")
for name, df in res.items():
    for q in df.columns:
        v = df[q].values
        rho = spearmanr(v, res["D"]["summary"].values).correlation if np.ptp(v) > 1e-12 else float("nan")
        for qq, val in (("min", v.min()), ("max", v.max()), ("range", np.ptp(v)), ("spearman_vs_D", rho)):
            rows.append(dict(part="A2", b=1500, item="fixed-spectrum family", change="", construction=name,
                             quantity=f"{q}_{qq}", value=val))
        if q == "summary":
            print(f"  {name:3s} {v.min():.3f} to {v.max():.3f} (range {np.ptp(v):.3f}), rho with D {rho:.3f}")

# ---- A3: elementary aging changes, noise-free
print("\nA3 change in the summary per unit change, region mixture")
for b in ams.SHELLS:
    base_S, pert_S, labels = [], [], []
    for arch in ams.ARCH:
        base = ams.voxel(arch, b)
        for k, kw in ams.CHANGES.items():   # crossing loss leaves the single fiber unchanged, as in the paper
            base_S.append(base); pert_S.append(ams.voxel(arch, b, **kw)); labels.append((arch, k))
    r0 = summaries(sh_of(np.array(base_S), b, ams.N_B0))
    r1 = summaries(sh_of(np.array(pert_S), b, ams.N_B0))
    J = []
    for name in CONS:
        d = r1[name] - r0[name]
        for i, (arch, k) in enumerate(labels):
            for q in d.columns:
                J.append(dict(construction=name, arch=arch, change=k, quantity=q,
                              base=r0[name][q].iloc[i], delta=d[q].iloc[i]))
    J = pd.DataFrame(J)
    mix = ams.MIX["region"]
    for (name, k, q), g in J.groupby(["construction", "change", "quantity"], sort=False):
        g = g.set_index("arch")
        J = pd.concat([J, pd.DataFrame([dict(construction=name, arch="region", change=k, quantity=q,
                                             base=sum(g.loc[a, "base"] * wt for a, wt in mix.items()),
                                             delta=sum(g.loc[a, "delta"] * wt for a, wt in mix.items()))])],
                      ignore_index=True)
    # check: D reproduces the paper's noise-free Jacobian of gamma_avg (aging_sim_jacobian.csv)
    pj = pd.read_csv(REF / "aging_sim_jacobian.csv")
    pj = pj[(pj.b == int(b)) & (pj.noise == "none") & (pj.desc == "gamma_avg")].set_index(["arch", "change"])
    dj = J[(J.construction == "D") & (J.quantity == "avg_all_scales")].set_index(["arch", "change"])
    common = pj.index.intersection(dj.index)
    jerr = max(abs(pj.loc[i, "delta"] - dj.loc[i, "delta"]) for i in common)
    print(f"  A3 check b={int(b)}: D against aging_sim_jacobian.csv, {len(common)} rows, max abs diff {jerr:.2e}")
    if len(common) < 20 or jerr > 1e-6:
        print("CHECK FAILED"); sys.exit(3)
    for _, r in J.iterrows():
        rows.append(dict(part="A3", b=int(b), item=r["arch"], change=r["change"], construction=r["construction"],
                         quantity=r["quantity"] + "_delta", value=r["delta"]))
        rows.append(dict(part="A3", b=int(b), item=r["arch"], change=r["change"], construction=r["construction"],
                         quantity=r["quantity"] + "_base", value=r["base"]))
    t = J[(J.arch == "region") & (J.quantity == "summary")].pivot(index="change", columns="construction", values="delta")
    print(f"  b={int(b)}")
    print((t[list(CONS)] * 1e3).round(2).to_string())

pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"\nwrote {OUT}")
