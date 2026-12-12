"""Which tissue changes move the needlet coherence the way aging does?

Both parts use the paper's acquisition (93 directions per shell, b = 1500 and 3000 s/mm^2, 14 b0
volumes) and descriptors (order-6 SH fit of S/S0, integral needlet coherence, band powers, WLS tensor
FA and MD). Fibers are prolate tensors (lambda_par 1.7e-3, lambda_perp 0.3e-3 mm^2/s). Noise is
Rician, with sigma = S0 / SNR on every volume, b0 included.

Part A, diffusivity and noise. In the cohort the needlet coherence falls with mean diffusivity at fixed
FA. Scaling every eigenvalue by c leaves FA unchanged, so a sweep over c isolates diffusivity. The sweep
runs noise-free and at b0 SNR 50, 30, and 20, with common random numbers across c, to test whether noise
explains the coupling (the noise takes a larger share of the diffusion-weighted signal as diffusivity
rises). The simulated slope d gamma / d MD is compared with the cohort's slope at fixed FA
(v1_condition.csv, beta_MD_given_FA).

Voxel archetypes: one fiber, and two fibers at 60 and 90 degrees with shares 0.6 and 0.4. Every
population has a little dispersion (Watson kappa 64). Equal shares and zero dispersion are avoided on
purpose: at those symmetric points every descriptor's first-order response to the changes below is zero,
and a linear analysis fails.

Part B, aging mechanisms. Small elementary changes, each in its aging direction (one unit of each):
  diffusivity    all eigenvalues x1.05 (FA unchanged)
  radial         lambda_perp x1.10 (demyelination-like)
  axial          lambda_par x0.95 (axonal-loss-like)
  dispersion     1/kappa rises by 1/64 (kappa 64 -> 32)
  free water     5% isotropic compartment, D 3.0e-3 mm^2/s
  crossing loss  the secondary population's share falls by 0.05 (0.40 -> 0.35), crossing voxels only
  SNR rise       b0 SNR 30 -> 31.5 (the cohort's noise power falls with age), noisy condition only
They are applied to the archetypes and to region mixtures of them. The response of each descriptor (the Jacobian) is computed noise-free and at
SNR 30, the latter with 2,000 paired noise draws (common random numbers). The cohort's per-decade
relative age changes of FA, MD, R_aniso, H_SH, and gamma_avg (v1_age_slopes.csv) are then fitted with
non-negative amounts of the changes, each target weighted by its own relative error (the SNR change is
fixed at the cohort's observed b0 SNR trend, not fitted), and refitted
leaving each change out, to see which changes the observed decline of gamma requires. The fitted
combination is also simulated directly, to check the linear approximation.

K mode (MODELLIGHT_MEASURE=K, PLAN_kurtosis_v1): the needlet kurtosis NK = 1/(1 - gamma) is reported in place of
gamma. Every average (noise repeats, region mixtures) is taken over gamma, as now, and the mean is then converted, so a
simulated value is the harmonic mean of the voxel NK, as the cohort's region values are. Slopes, Jacobian deltas and
relative changes are computed on the converted values. The standard error of a Jacobian delta moves by the delta
method at the midpoint of the two means (dNK/dgamma = NK^2).

Writes analysis/reference_outputs/aging_sim_{diffusivity,slopes,jacobian,fit,combined_check}.csv.
Usage: python figure_scripts/aging_mechanism_sim.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
import sh_needlet_core as core  # noqa: E402
import invariant_needlet as inv  # noqa: E402
import paper_setting as PS  # noqa: E402  (Stage C step C4: gamma windows and file names)
from rotation_invariance_sim import fibonacci_sphere  # noqa: E402
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.reconst.dti import TensorModel  # noqa: E402

REF = REPO / "analysis" / "reference_outputs"
N, N_B0, ORDER = 93, 14, 6
LPAR, LPERP, DFREE = 1.7e-3, 0.3e-3, 3.0e-3
SHELLS = (1500.0, 3000.0)
N_REP_A, N_REP_B = 300, 2000
SNR0, SNR_UP = 30.0, 31.5
RNG = np.random.default_rng(20261003)
G = fibonacci_sphere(N)
DISP_DIRS = fibonacci_sphere(3000)
ARCH = {"single": ([np.array([0, 0, 1.0])], [1.0]),
        "cross60": ([np.array([0, 0, 1.0]), np.array([np.sin(np.pi / 3), 0, np.cos(np.pi / 3)])], [0.6, 0.4]),
        "cross90": ([np.array([0, 0, 1.0]), np.array([1.0, 0, 0])], [0.6, 0.4])}
KAPPA0 = 64.0            # baseline Watson concentration of every population
MIX = {"region": {"single": 0.30, "cross60": 0.35, "cross90": 0.35},
       "single-heavy": {"single": 0.60, "cross60": 0.20, "cross90": 0.20},
       "crossing-heavy": {"single": 0.10, "cross60": 0.45, "cross90": 0.45}}
CHANGES = {"diffusivity": dict(scale=1.05), "radial": dict(rad=1.10), "axial": dict(ax=0.95),
           "dispersion": dict(disp=1.0), "free water": dict(free=0.05), "crossing loss": dict(dshare=1.0)}
DESC = ["FA", "MD", "R_aniso", "H_SH", "gamma_avg"] + [f"gamma_{j}" for j in PS.SCALES] + ["Ege4_frac"]
TARGETS = ["FA", "MD", "R_aniso", "H_SH", "gamma_avg"]
GRID_COL = {"FA": "FA", "R_aniso": "R_aniso", "H_SH": "H_SH_bp", "gamma_avg": "gamma_inv"}
GDESC = ["gamma_avg"] + [f"gamma_{j}" for j in PS.SCALES]      # the columns K mode converts


def means_to_measure(df):
    """K mode: gamma means (over noise repeats or a region mixture) become NK = 1/(1 - mean gamma). Unchanged in
    gamma mode."""
    if PS.MEASURE != "K":
        return df
    df = df.copy()
    for c in GDESC:
        if c in df.columns:
            df[c] = PS.to_measure(df[c])
    return df


def jacobian_to_measure(J):
    """K mode: the base and delta of each gamma descriptor move to NK through the gamma means, and the standard error
    by the delta method at the midpoint of the two means. Unchanged in gamma mode."""
    if PS.MEASURE != "K":
        return J
    J = J.copy()
    g = J.desc.isin(GDESC)
    b0 = J.loc[g, "base"]
    b1 = b0 + J.loc[g, "delta"]
    J.loc[g, "se"] = J.loc[g, "se"] / (1.0 - (b0 + b1) / 2.0) ** 2
    J.loc[g, "delta"] = PS.to_measure(b1) - PS.to_measure(b0)
    J.loc[g, "base"] = PS.to_measure(b0)
    return J


def population(axis, lpar, lperp, b, kappa):
    w = np.exp(kappa * ((DISP_DIRS @ axis) ** 2 - 1.0)); w /= w.sum()
    return (np.exp(-b * (lperp + (lpar - lperp) * (G @ DISP_DIRS.T) ** 2)) * w).sum(1)


def voxel(arch, b, scale=1.0, rad=1.0, ax=1.0, disp=0.0, free=0.0, dshare=0.0):
    """Every argument is continuous, so any mix of the elementary changes can be simulated directly."""
    axes, fr = ARCH[arch]
    if len(fr) == 2:
        fr = [fr[0] + 0.05 * dshare, fr[1] - 0.05 * dshare]
    kappa = 1.0 / (1.0 / KAPPA0 + disp / 64.0)
    lpar, lperp = LPAR * scale * ax, LPERP * scale * rad
    S = sum(f * population(a, lpar, lperp, b, kappa) for a, f in zip(axes, fr))
    return (1 - free) * S + free * np.exp(-b * DFREE)


def measure(S, b, snr=None, noise=None):
    """S: (n, N) noise-free diffusion-weighted signal with S0 = 1. noise: (n, N_B0 + N, 2) standard normals."""
    n = len(S)
    sig = np.column_stack([np.ones((n, N_B0)), S])
    if snr is not None:
        s = 1.0 / snr
        sig = np.abs(sig + s * noise[..., 0] + 1j * s * noise[..., 1])
    dwi = sig[:, None, None, :]
    bvals = np.r_[np.zeros(N_B0), np.full(N, b)]
    bvecs = np.column_stack([np.tile([0.0, 0.0, 1.0], (N_B0, 1)).T, G.T])
    m = np.ones((n, 1, 1), bool)
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi.astype(np.float32), bvals, bvecs, m, ORDER)
    bp = inv.sh_bandpower_invariants(sh, mask=m)
    ni = PS.gamma_maps(sh, m)
    fit = TensorModel(gradient_table(bvals, bvecs=bvecs.T)).fit(dwi)
    c2 = sh.reshape(n, -1).astype(np.float64) ** 2
    E = np.stack([c2[:, 0], c2[:, 1:6].sum(1), c2[:, 6:15].sum(1), c2[:, 15:28].sum(1)], 1)
    return pd.DataFrame(dict(
        FA=np.nan_to_num(fit.fa.ravel()), MD=1e3 * fit.md.ravel(), R_aniso=bp["R_aniso"].ravel(),
        H_SH=bp["H_SH_bp"].ravel(), gamma_avg=ni["gamma_inv"].ravel(),
        **{f"gamma_{j}": ni[f"gamma_inv_scale{j}"].ravel() for j in PS.SCALES},
        Ege4_frac=(E[:, 2] + E[:, 3]) / np.maximum(E[:, 1:].sum(1), 1e-30)))


def part_a():
    cs = np.round(np.arange(0.85, 1.3001, 0.05), 2)
    rows = []
    for b in SHELLS:
        for arch in ARCH:
            S = np.array([voxel(arch, b, scale=c) for c in cs])
            for snr in (None, 50.0, 30.0, 20.0):
                reps = 1 if snr is None else N_REP_A
                noise = RNG.normal(size=(reps, N_B0 + N, 2))
                d = measure(np.repeat(S, reps, axis=0), b, snr, np.tile(noise, (len(cs), 1, 1)))
                d["c"] = np.repeat(cs, reps)
                mean = d.groupby("c")[DESC].mean().reset_index()
                mean.insert(0, "snr", "none" if snr is None else int(snr)); mean.insert(0, "arch", arch)
                mean.insert(0, "b", int(b))
                mean["MD_true"] = 1e3 * (LPAR + 2 * LPERP) / 3 * mean.c
                rows.append(mean)
        print(f"part A b={int(b)} done", flush=True)
    A = pd.concat(rows, ignore_index=True)
    # region mixture: voxel-weighted mean of the archetypes
    for mix, w in MIX.items():
        m = sum(A[A.arch == a].reset_index(drop=True)[DESC + ["MD_true"]] * wt for a, wt in w.items())
        keys = A[A.arch == "single"].reset_index(drop=True)[["b", "snr", "c"]]
        A = pd.concat([A, pd.concat([keys, m], axis=1).assign(arch=mix)], ignore_index=True)
    A = means_to_measure(A)                        # K mode: NK from the gamma means, before any slope
    A.to_csv(REF / PS.name("aging_sim_diffusivity.csv"), index=False)
    sl = []
    for (b, arch, snr), g in A.groupby(["b", "arch", "snr"], sort=False):
        sl.append(dict(b=b, arch=arch, snr=snr, **{f"slope_{d}": np.polyfit(g.MD_true, g[d], 1)[0]
                                                   for d in ("gamma_avg", "gamma_1", "gamma_2", "R_aniso", "FA")}))
    return A, pd.DataFrame(sl)


def part_b():
    rows = []
    for b in SHELLS:
        for arch in ARCH:
            base = voxel(arch, b)
            pert = {k: voxel(arch, b, **v) for k, v in CHANGES.items()}
            for cond in ("none", "SNR30"):
                if cond == "none":
                    d0 = measure(base[None], b).iloc[0]
                    for k, S in pert.items():
                        d1 = measure(S[None], b).iloc[0]
                        rows += [dict(b=int(b), noise=cond, arch=arch, change=k, desc=x, base=d0[x],
                                      delta=d1[x] - d0[x], se=0.0) for x in DESC]
                    continue
                noise = RNG.normal(size=(N_REP_B, N_B0 + N, 2))
                d0 = measure(np.repeat(base[None], N_REP_B, 0), b, SNR0, noise)
                runs = {k: measure(np.repeat(S[None], N_REP_B, 0), b, SNR0, noise) for k, S in pert.items()}
                runs["SNR rise"] = measure(np.repeat(base[None], N_REP_B, 0), b, SNR_UP, noise)
                for k, d1 in runs.items():
                    diff = d1[DESC] - d0[DESC]
                    rows += [dict(b=int(b), noise=cond, arch=arch, change=k, desc=x, base=d0[x].mean(),
                                  delta=diff[x].mean(), se=diff[x].std() / np.sqrt(N_REP_B)) for x in DESC]
            print(f"part B b={int(b)} {arch} done", flush=True)
    J = pd.DataFrame(rows)
    mixed = []
    for mix, w in MIX.items():
        for (b, cond, change, desc), g in J.groupby(["b", "noise", "change", "desc"], sort=False):
            g = g.set_index("arch")
            mixed.append(dict(b=b, noise=cond, arch=mix, change=change, desc=desc,
                              base=sum(g.loc[a, "base"] * wt for a, wt in w.items()),
                              delta=sum(g.loc[a, "delta"] * wt for a, wt in w.items()),
                              se=np.sqrt(sum((g.loc[a, "se"] * wt) ** 2 for a, wt in w.items()))))
    J = pd.concat([J, pd.DataFrame(mixed)], ignore_index=True)
    J = jacobian_to_measure(J)                     # K mode: after the region mixtures, which average gamma
    J.to_csv(REF / PS.name("aging_sim_jacobian.csv"), index=False)
    return J


SLOPE_NAME = {"FA": "FA", "MD": "MD", "R_aniso": "R_aniso", "H_SH": "H_SH_bp", "gamma_avg": "gamma_inv"}
# physical size of one unit of each elementary change, for reporting rates per decade
UNIT = {"diffusivity": "5% rise in all eigenvalues", "radial": "10% rise in lambda_perp",
        "axial": "5% fall in lambda_par", "dispersion": "1/kappa up by 1/64 (kappa 64 -> 32)",
        "free water": "5 points of free water", "crossing loss": "5-point fall in the secondary population's share",
        "SNR rise": "5% rise in b0 SNR"}


def nnls_fit(Jrel, y, allowed):
    """Non-negative w minimizing sum(((Jrel w - y) / |y|)^2): every target counts by its own relative error."""
    A = Jrel[:, allowed] / np.abs(y)[:, None]
    w_sub, _ = nnls(A, np.sign(y))
    w = np.zeros(Jrel.shape[1]); w[allowed] = w_sub
    return w


def magnitude_fit(J):
    """Fit the cohort's per-decade relative age changes of FA, MD, R_aniso, H_SH, gamma_avg (v1_age_slopes.csv)
    with non-negative amounts of the elementary changes (linear response from the Jacobian). Refit leaving
    each change out to see how much of gamma's decline the rest can reach."""
    sl = pd.read_csv(REF / PS.name("v1_age_slopes.csv"))
    out = []
    for b in (1500, 3000):
        for roi in ("CR_all", "SCR", "PCR", "ACR"):
            y = np.array([float(sl[(sl.shell == b) & (sl.ROI == roi) & (sl.metric == SLOPE_NAME[t])].eval(
                "slope_per_decade / mean").iloc[0]) for t in TARGETS])
            for cond in ("none", "SNR30"):
                g = J[(J.b == b) & (J.noise == cond) & (J.arch == "region")]
                M = g.pivot(index="desc", columns="change", values="delta")
                base = g.drop_duplicates("desc").set_index("desc").base
                changes = list(CHANGES)
                Jrel = (M.loc[TARGETS, changes].T / base.loc[TARGETS]).T.to_numpy()
                # the SNR change is not fitted: it is fixed at the cohort's observed b0 SNR trend
                w_snr, snr_part = 0.0, np.zeros(len(TARGETS))
                if "SNR rise" in M.columns:
                    t = sl[(sl.shell == b) & (sl.ROI == roi) & (sl.metric == "tsnr_b0")].iloc[0]
                    w_snr = (t.slope_per_decade / t["mean"]) / (SNR_UP / SNR0 - 1)
                    snr_part = (M.loc[TARGETS, "SNR rise"] / base.loc[TARGETS]).to_numpy() * w_snr
                for drop in [None] + changes:
                    allowed = [c != drop for c in changes]
                    w = nnls_fit(Jrel, y - snr_part, allowed)
                    fit = Jrel @ w + snr_part
                    out.append(dict(b=b, ROI=roi, noise=cond, without=drop or "-",
                                    **{f"obs_{t}": 100 * v for t, v in zip(TARGETS, y)},
                                    **{f"fit_{t}": 100 * v for t, v in zip(TARGETS, fit)},
                                    gamma_explained=fit[TARGETS.index("gamma_avg")] / y[TARGETS.index("gamma_avg")],
                                    rms_rel_error=float(np.sqrt(np.mean(((fit - y) / y) ** 2))),
                                    **{f"w_{c}": wv for c, wv in zip(changes, w)}, **{"w_SNR rise (fixed)": w_snr}))
    F = pd.DataFrame(out)
    F.to_csv(REF / PS.name("aging_sim_fit.csv"), index=False)
    return F


def combined_check(F):
    """Simulate the full fitted combination directly (all changes at once) and compare with the linear sum."""
    rows = []
    for b in (1500, 3000):
        f = F[(F.b == b) & (F.ROI == "CR_all") & (F.noise == "none") & (F.without == "-")].iloc[0]
        w = {c: f[f"w_{c}"] for c in CHANGES}
        kw = dict(scale=1 + 0.05 * w["diffusivity"], rad=1 + 0.10 * w["radial"], ax=1 - 0.05 * w["axial"],
                  disp=w["dispersion"], free=0.05 * w["free water"], dshare=w["crossing loss"])
        res = {}
        for mix_arch, wt in MIX["region"].items():
            base, comb = voxel(mix_arch, b), voxel(mix_arch, b, **kw)
            d0, d1 = measure(base[None], b).iloc[0], measure(comb[None], b).iloc[0]
            for t in TARGETS + ["gamma_1", "gamma_2"]:
                res.setdefault(t, [0.0, 0.0])
                res[t][0] += wt * d0[t]; res[t][1] += wt * d1[t]
        for t, (v0, v1) in res.items():
            if t in GDESC:                         # K mode: NK of the region's mean gamma (identity in gamma mode)
                v0, v1 = PS.to_measure(v0), PS.to_measure(v1)
            lin = f.get(f"fit_{t}", np.nan)
            rows.append(dict(b=b, desc=t, direct_rel_change_pct=100 * (v1 - v0) / v0, linear_fit_pct=lin))
    C = pd.DataFrame(rows)
    C.to_csv(REF / PS.name("aging_sim_combined_check.csv"), index=False)
    return C


def main():
    A, SL = part_a()
    cond = pd.read_csv(REF / PS.name("v1_condition.csv"))
    for roi in ("CR_all", "SCR"):
        for col, name in (("gamma_inv", "gamma_avg"), ("gamma_inv_scale1", "gamma_1"),
                          ("gamma_inv_scale2", "gamma_2"), ("R_aniso", "R_aniso")):
            for b in (1500, 3000):
                x = cond[(cond.shell == b) & (cond.ROI == roi) & (cond.col == col)].iloc[0]
                SL = pd.concat([SL, pd.DataFrame([dict(b=b, arch=f"cohort {roi}", snr="data",
                                                       **{f"slope_{name}": x.beta_MD_given_FA})]),
                                pd.DataFrame([dict(b=b, arch=f"cohort {roi}, fixed age", snr="data",
                                                   **{f"slope_{name}": x.beta_MD_given_FA_age})])], ignore_index=True)
    SL = SL.groupby(["b", "arch", "snr"], sort=False).first().reset_index()
    SL.to_csv(REF / PS.name("aging_sim_slopes.csv"), index=False)
    pd.set_option("display.width", 230, "display.max_rows", 300)
    print("\nPart A: slope per 1e-3 mm^2/s of MD at fixed FA (simulated mean response; cohort rows from v1_condition.csv)")
    print(SL[SL.arch.isin(["region", "single", "cross90"]) | SL.arch.str.startswith("cohort")].round(3).to_string(index=False))
    J = part_b()
    show = J[(J.arch == "region") & J.desc.isin(TARGETS + ["gamma_1", "gamma_2"])]
    for c in ("none", "SNR30"):
        print(f"\nPart B Jacobian, region mixture, noise={c} (delta per elementary change)")
        print(show[show.noise == c].pivot_table(index="change", columns=["desc", "b"], values="delta").round(4).to_string())
    F = magnitude_fit(J)
    cols = ["b", "ROI", "noise", "without", "gamma_explained", "rms_rel_error"] + [f"w_{c}" for c in CHANGES] + ["w_SNR rise (fixed)"]
    print("\nMagnitude fit to the cohort's per-decade changes (region mixture). gamma_explained = fitted / observed decline")
    print(F[cols].round(3).to_string(index=False))
    print("\nobserved vs fitted relative change per decade (%), all changes allowed")
    full = F[F.without == "-"]
    print(full[["b", "ROI", "noise"] + [f"{k}_{t}" for t in TARGETS for k in ("obs", "fit")]].round(2).to_string(index=False))
    print("\nDirect simulation of the fitted combination vs the linear sum (CR_all, noise-free)")
    print(combined_check(F).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
