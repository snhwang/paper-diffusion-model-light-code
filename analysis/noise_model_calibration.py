"""Which injection reproduces the noise of averaged magnitude data? A synthetic calibration.

The processed HCP-A data are averages of Rician images (n_eff 4.0 to 4.75, see the noise_injection.py
header). Their noise cannot be raised exactly from the magnitude alone, so the injections of
noise_injection.py are approximations for such data. Here the truth is known.
  - Voxels are made as the mean of n Rician images (n = 4 and 5) at b0 SNR 30, the median of the 50
    injection subjects (S0 / sigma0, the injection's sigma).
  - The true sensitivity of a descriptor is its slope on sigma^2 / S0^2 when the noise of every underlying
    image rises (k = 0, 0.25, 0.5, common random numbers).
  - Each injection of noise_injection.py (rician, chi4, avg4, avg5) is applied to the k = 0 data, as in the
    cohort run. Its slope is compared with the true one (ratio = injected / true).

Voxels are the archetypes and the region mixture of figure_scripts/aging_mechanism_sim.py (one fiber, two
fibers at 60 and 90 degrees), with the paper's acquisition (93 directions per shell, 14 b0) and noise on
every volume. Descriptors are computed as in that script.

Writes analysis/reference_outputs/noise_model_calibration.csv (synthetic, no participant data).
Usage: python analysis/noise_model_calibration.py [n_rep]

K mode (MODELLIGHT_MEASURE=K, PLAN_kurtosis_v1.md, sha256 908ffa32, approved by Scott 2026-12-10). The gamma_avg row
becomes the needlet kurtosis NK. At each noise level the voxels' mean gamma is converted, NK = 1/(1 - mean gamma)
(the harmonic mean of the voxel NK, as for a region), and the slope is taken on that. The SE of the paired shift is
the gamma SE times dNK/dgamma = NK^2 at k = 0. The region mixture's NK is 1/(1 - sum_a w_a gamma_a), so its slope is
NK_mix^2 sum_a w_a s_a / NK_a^2 to first order (s_a the archetype NK slope, NK_a and NK_mix at k = 0). Every other
row is unchanged. The output is v2k_noise_model_calibration.csv.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "figure_scripts"))
import aging_mechanism_sim as AM  # noqa: E402  (voxel(), archetypes, acquisition, region mixture)
from noise_injection import NOISE, add_noise  # noqa: E402

OUT = BASE / "reference_outputs" / AM.PS.name("noise_model_calibration.csv")
SNR, KS, TRUE_N = 30.0, (0.0, 0.25, 0.5), (4, 5)
DESC = ["FA", "R_aniso", "H_SH", "gamma_avg", "Ege4_frac"]
KMODE = AM.PS.MEASURE == "K"


def describe(sig, b):
    """Descriptors of magnitudes sig (n, N_B0 + N) with S0 = 1, as in aging_mechanism_sim.measure."""
    n = len(sig)
    dwi = sig[:, None, None, :].astype(np.float32)
    bvals = np.r_[np.zeros(AM.N_B0), np.full(AM.N, b)]
    bvecs = np.column_stack([np.tile([0.0, 0.0, 1.0], (AM.N_B0, 1)).T, AM.G.T])
    m = np.ones((n, 1, 1), bool)
    sh, _ = AM.core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, m, AM.ORDER)
    bp = AM.inv.sh_bandpower_invariants(sh, mask=m)
    ni = AM.PS.gamma_maps(sh, m)
    fit = AM.TensorModel(AM.gradient_table(bvals, bvecs=bvecs.T)).fit(dwi)
    c2 = sh.reshape(n, -1).astype(np.float64) ** 2
    E = np.stack([c2[:, 1:6].sum(1), c2[:, 6:15].sum(1), c2[:, 15:28].sum(1)], 1)
    return pd.DataFrame(dict(
        FA=np.nan_to_num(fit.fa.ravel()), R_aniso=bp["R_aniso"].ravel(), H_SH=bp["H_SH_bp"].ravel(),
        gamma_avg=ni["gamma_inv"].ravel(), Ege4_frac=(E[:, 1] + E[:, 2]) / np.maximum(E.sum(1), 1e-30)))


def slope(d):
    """d: {k: per-voxel descriptor table}. Slope on k / SNR^2 and the SE of the paired k = 0.5 shift."""
    x = np.array(KS) / SNR ** 2
    out = {}
    for c in DESC:
        y = [d[k][c].mean() for k in KS]
        diff = d[KS[-1]][c] - d[0.0][c]
        se = diff.std() / np.sqrt(len(diff)) / x[-1]
        if KMODE and c == "gamma_avg":
            y = [AM.PS.to_measure(v) for v in y]
            se = se * y[0] ** 2
        out[c] = (np.polyfit(x, y, 1)[0], se, d[0.0][c].mean())
    return out


def main():
    n_rep = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = np.random.default_rng(20261105)
    rows = []
    for b in AM.SHELLS:
        for arch in AM.ARCH:
            sig0 = np.r_[np.ones(AM.N_B0), AM.voxel(arch, b)].astype(np.float32)
            for n in TRUE_N:
                eps = rng.normal(size=(n, 2, n_rep, len(sig0))).astype(np.float32)
                def averaged(k):                  # the mean of n Rician images, each with n sigma^2 (1 + k)
                    s = np.sqrt(n * (1 + k)) / SNR
                    return np.mean([np.abs(sig0 + s * (e[0] + 1j * e[1])) for e in eps], 0).astype(np.float32)
                base = averaged(0.0)
                res = {"truth": slope({k: describe(averaged(k), b) for k in KS})}
                d0 = describe(base, b)
                for model in NOISE:
                    res[model] = slope({0.0: d0, **{k: describe(add_noise(base, np.sqrt(k) / SNR, *NOISE[model], rng), b)
                                                   for k in KS[1:]}})
                for model, r in res.items():
                    rows += [dict(b=int(b), arch=arch, true_n=n, model=model, desc=c, sens=r[c][0], se=r[c][1],
                                  **({"gamma_k0": r[c][2]} if KMODE and c == "gamma_avg" else {}))
                             for c in DESC]
            print(f"b={int(b)} {arch} done", flush=True)
    C = pd.DataFrame(rows)
    keys = ["b", "true_n", "model", "desc"]
    w = AM.MIX["region"]
    mix = C[C.arch.isin(list(w))].assign(wt=lambda d: d.arch.map(w))
    if KMODE:                                   # NK slopes back to gamma slopes, mixed, then to the mixture's NK
        g = mix.desc == "gamma_avg"
        f = (1.0 - mix.loc[g, "gamma_k0"]) ** 2
        mix.loc[g, "sens"] = mix.loc[g, "sens"] * f
        mix.loc[g, "se"] = mix.loc[g, "se"] * f
        gmix = mix[g].assign(gw=mix.loc[g, "gamma_k0"] * mix.loc[g, "wt"]).groupby(keys).gw.sum()
    mix = mix.assign(sens=mix.sens * mix.wt, se=(mix.se * mix.wt) ** 2).groupby(keys, as_index=False)[["sens", "se"]].sum()
    if KMODE:
        g = mix.desc == "gamma_avg"
        nk2 = AM.PS.to_measure(gmix.loc[list(zip(*[mix.loc[g, k] for k in keys]))].to_numpy()) ** 2
        mix.loc[g, "sens"] = mix.loc[g, "sens"].to_numpy() * nk2
        mix.loc[g, "se"] = mix.loc[g, "se"].to_numpy() * nk2 ** 2
        C = C.drop(columns="gamma_k0")
    C = pd.concat([C, mix.assign(arch="region", se=np.sqrt(mix.se))], ignore_index=True)
    truth = C[C.model == "truth"].set_index(["b", "arch", "true_n", "desc"]).sens
    C["ratio"] = C.sens.values / truth.loc[list(zip(C.b, C.arch, C.true_n, C.desc))].values
    C.to_csv(OUT, index=False)
    R = C[C.arch == "region"].pivot_table(index=["b", "true_n", "desc"], columns="model", values="ratio")
    print("injected / true sensitivity, region mixture")
    print(R[["rician", "avg4", "avg5", "chi4"]].round(2).to_string())


if __name__ == "__main__":
    main()
