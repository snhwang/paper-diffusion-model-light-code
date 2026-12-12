"""How does the needlet coherence relate to the number of crossing fiber populations?

Voxels with K = 1..6 equal-fraction fiber populations (prolate tensors, lambda_par 1.7e-3, lambda_perp
0.3e-3 mm^2/s, as in the other simulations), sampled on the same 93 directions at b = 1500 and 3000.
For each K the fiber axes are drawn at random 200 times with every pair at least MIN_ANGLE apart, and
the maximally spread arrangement is also computed (K = 2 orthogonal, K = 3 orthogonal axes, K = 4 cube
diagonals, K = 6 icosahedron vertex axes; K = 5 has no regular arrangement and uses the best of 2,000
random draws). Each voxel is read noise-free and with Rician noise at b0 SNR = 30 (50 repeats), close
to the cohort's corona radiata b0 SNR.

Descriptors: gamma_avg and gamma_0..2 (integral, rotation-invariant), N_lobes = 1/(1 - gamma_avg),
FA (tensor fit), R_aniso, and the l>=4 share of anisotropic power.
Writes analysis/reference_outputs/crossing_count_sim.csv (one row per K x arrangement x shell x noise).
Usage: python figure_scripts/crossing_count_sim.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
import sh_needlet_core as core  # noqa: E402
import invariant_needlet as inv  # noqa: E402
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)
from rotation_invariance_sim import fibonacci_sphere, prolate, signal  # noqa: E402

CSVOUT = REPO / "analysis" / "reference_outputs" / PS.name("crossing_count_sim.csv")
N, ORDER = 93, 6
LPAR, LPERP = 1.7e-3, 0.3e-3
MIN_ANGLE = 45.0
N_CONFIG, N_NOISE, SNR = 200, 50, 30.0
RNG = np.random.default_rng(20261002)


def axis_angle(u, v):
    return np.degrees(np.arccos(min(1.0, abs(float(u @ v)))))


def random_axes(k):
    while True:
        a = RNG.normal(size=(k, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        if all(axis_angle(a[i], a[j]) >= MIN_ANGLE for i in range(k) for j in range(i + 1, k)):
            return a


def spread_axes(k):
    if k == 1:
        return np.array([[0, 0, 1.0]])
    if k == 2:
        return np.array([[1, 0, 0], [0, 1, 0.0]])
    if k == 3:
        return np.eye(3)
    if k == 4:
        return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]) / np.sqrt(3)
    if k == 6:
        p = (1 + 5 ** 0.5) / 2
        v = np.array([[0, 1, p], [0, -1, p], [1, p, 0], [-1, p, 0], [p, 0, 1], [p, 0, -1.0]])
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    best, score = None, -1.0                       # k = 5: maximize the smallest pairwise axis angle
    for _ in range(2000):
        a = RNG.normal(size=(k, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        m = min(axis_angle(a[i], a[j]) for i in range(k) for j in range(i + 1, k))
        if m > score:
            best, score = a, m
    return best


def descriptors(S, G, b):
    """S: (n, N) normalized signals. Returns a DataFrame of descriptors per voxel."""
    n = len(S)
    dwi = np.zeros((n, 1, 1, N + 1), np.float32); dwi[:, 0, 0, 0] = 1.0; dwi[:, 0, 0, 1:] = S
    bvals = np.r_[0.0, [b] * N]; bvecs = np.column_stack([[0, 0, 1.0], G.T])
    m = np.ones((n, 1, 1), bool)
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, m, ORDER)
    bp = inv.sh_bandpower_invariants(sh, mask=m)
    ni = PS.gamma_maps(sh, m)
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    fa = TensorModel(gradient_table(bvals, bvecs=bvecs.T)).fit(dwi.astype(np.float64)).fa
    c2 = sh.reshape(n, -1).astype(np.float64) ** 2
    E = np.stack([c2[:, 0], c2[:, 1:6].sum(1), c2[:, 6:15].sum(1), c2[:, 15:28].sum(1)], 1)
    g = ni["gamma_inv"].ravel()
    # one row per synthetic voxel, so K mode (needlet kurtosis) converts each voxel: NK = 1/(1 - gamma)
    return pd.DataFrame(dict(gamma_avg=PS.to_measure(g),
                             **{f"gamma_{j}": PS.to_measure(ni[f"gamma_inv_scale{j}"].ravel()) for j in PS.SCALES},
                             N_lobes=1 / (1 - g), FA=np.nan_to_num(fa.ravel()),
                             R_aniso=bp["R_aniso"].ravel(), Ege4_frac=(E[:, 2] + E[:, 3]) / np.maximum(E[:, 1:].sum(1), 1e-30)))


def main():
    G = fibonacci_sphere(N)
    out = []
    for b in (1500.0, 3000.0):
        for k in range(1, 7):
            configs = [("spread", spread_axes(k))] + [(f"random{i}", random_axes(k)) for i in range(N_CONFIG)]
            S = np.array([signal(G, [prolate(a, LPAR, LPERP) for a in ax], [1.0 / k] * k, b) for _, ax in configs])
            d = descriptors(S, G, b)
            d.insert(0, "arrangement", [c for c, _ in configs]); d.insert(0, "K", k); d.insert(0, "b", int(b))
            d.insert(3, "noise", "none"); d.insert(4, "rep", 0)
            out.append(d)
            # Rician noise at b0 SNR 30 on the spread arrangement and the first 20 random ones
            sub = S[:21]
            reps = np.repeat(sub, N_NOISE, axis=0)
            sig = 1.0 / SNR
            noisy = np.abs(reps + RNG.normal(0, sig, reps.shape) + 1j * RNG.normal(0, sig, reps.shape))
            dn = descriptors(noisy, G, b)
            names = [c for c, _ in configs[:21]]
            dn.insert(0, "arrangement", np.repeat(names, N_NOISE)); dn.insert(0, "K", k); dn.insert(0, "b", int(b))
            dn.insert(3, "noise", f"SNR{int(SNR)}"); dn.insert(4, "rep", np.tile(np.arange(N_NOISE), len(names)))
            out.append(dn)
            print(f"b={int(b)} K={k} done", flush=True)
    D = pd.concat(out, ignore_index=True)
    CSVOUT.parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(CSVOUT, index=False)
    cols = ["gamma_avg"] + [f"gamma_{j}" for j in PS.SCALES] + ["N_lobes", "FA", "R_aniso", "Ege4_frac"]
    pd.set_option("display.width", 220)
    for noise in ("none", f"SNR{int(SNR)}"):
        x = D[(D.noise == noise) & (D.arrangement != "spread")]
        print(f"\nrandom arrangements, noise = {noise}: mean (SD across arrangements and repeats)")
        mean, sd = PS.mean_sd(x, ["b", "K"], cols)      # K mode: NK of the mean gamma, SD by the delta method
        print((mean.round(3).astype(str) + " (" + sd.round(3).astype(str) + ")").to_string())
    sp = D[(D.noise == "none") & (D.arrangement == "spread")].set_index(["b", "K"])[cols]
    print("\nmaximally spread arrangement, noise-free:"); print(sp.round(3).to_string())
    print(f"\nwrote {CSVOUT}")


if __name__ == "__main__":
    main()
