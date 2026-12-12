"""Stage C, step C1: choose the needlet dilation B by a synthetic criterion that uses no outcome.

Plan: PLAN_stage_c_needlets_v1.md in the paper repo (sha256 05ebd32b, approved by Scott 2026-12-06 21:22 EST,
"yes proceed"). Synthetic only, no participant data.

Candidates: standard needlets with B in {2, 2.25, 2.5, 2.75, 3, 3.5, 4, 4.5, 5, 6, 8} and U (one window, every
l >= 2 at weight 1, the large-B limit). Each summary is the energy-weighted average over the scales that do not
hold l = 2 alone. D (the hand-set windows, gamma_avg) is computed as the reference only.

Profiles: the Figure 3 fixed-spectrum family (figure_scripts/gamma_fixed_spectrum.py, seed 7, 4,000 draws, a 90
degree crossing with every l >= 2 band mixed by a random orthogonal matrix, negative profiles dropped), built at
b = 1500 and at b = 3000. Every profile has the same band powers, so only the arrangement varies.

Noise: as the truth arm of analysis/noise_model_calibration.py. S0 = 1, 14 b0 and the 93 Fibonacci directions,
each volume the mean of 5 Rician images with per-image sigma = sqrt(5 (1 + k)) / 30 (b0 SNR 30 at k = 0). 20 draws
per profile. Seeds come from numpy SeedSequence [20261206, b, block]. The noisy volumes are fitted to order 6 by the
paper's code (sh_needlet_core.compute_spherical_harmonics_decomposition).

Criterion (per candidate and shell): rho = V_arr / (V_arr + V_noise). V_arr is the variance across profiles of the
noise-free gamma. V_noise is the mean over profiles of the variance (ddof 1) of gamma across the 20 draws at k = 0.
95% interval from 2,000 bootstrap resamples of the profiles.

Selection (b = 1500): rho_best is the highest rho among the standard candidates and U. The tie set is every such
candidate with rho >= rho_best - 0.01. A tie set of one is chosen. A larger tie set goes to C2. If D's rho exceeds
rho_best by more than 0.01, the stage stops for Scott.

Reported, not used to choose: rho at b = 3000, the noise-free range, the noise sensitivity (slope of the mean gamma
on sigma^2/S0^2 from k = 0, 0.25, 0.5 with common random numbers, divided by the noise-free SD across the family),
and the crossing-loss detectability (the noise-free change of the region-mixture gamma over the paper's
crossing-loss step, figure_scripts/aging_mechanism_sim.py, divided by the noise SD of a weighted set of one voxel per
archetype, sqrt(sum w_a^2 Var_a), from 2,000 noisy draws per archetype at SNR 30).

Checks (exit 3): (a) analysis/test_standard_needlets.py passes. (b) the b = 1500 noise-free statistics of D, B = 3
and U (min, max, range, Spearman with D) equal the A2 rows of real_needlet_synthetic_v1.csv within a relative 1e-9.
(c) the sorted noise-free D values at b = 1500 equal the 4,000 values of gamma_fixed_spectrum.csv within a relative
1e-9. Implementation guard (exit 3): a noise-free refit of the profiles returns their coefficients within 1e-4.

Writes analysis/reference_outputs/bsweep_synthetic_v1.csv (long: shell, candidate, quantity, value).
Usage: python analysis/bsweep_synthetic_v1.py

K mode (MODELLIGHT_MEASURE=K, PLAN_kurtosis_v1.md section 5, sha256 908ffa32, approved by Scott 2026-12-10). The same
profiles, seeds and noise, with the statistics on the needlet kurtosis NK = 1/(1 - gamma). Each profile is one voxel,
so rho, V_arr, V_noise, sd_arr, the range and the bootstrap use each voxel's NK. Means over voxels (mean_noise_free,
bias_k0 and the noise slope) average gamma and convert the mean, as paper_setting does for region values. The
crossing-loss step converts the two region mixtures of gamma, and its noise SD is the gamma SD times dNK/dgamma = NK^2
at the baseline mixture (delta method). Checks (b) and (c) still compare gamma with the stored gamma files. The output
is v2k_bsweep_synthetic_v1.csv, and the selection rule is the plan's: B stays 2.5 if it is in the NK tie set at
b = 1500, otherwise the script stops (exit 3) before any cohort step.
"""
import subprocess
import sys
import time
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
import gamma_fixed_spectrum as gfs  # noqa: E402
import aging_mechanism_sim as ams  # noqa: E402
import paper_setting as PS  # noqa: E402

KMODE = PS.MEASURE == "K"
REF = REPO / "analysis" / "reference_outputs"
OUT = REF / ("v2k_bsweep_synthetic_v1.csv" if KMODE else "bsweep_synthetic_v1.csv")
ORDER, NCOEF = 6, 28
BS = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0]
CANDS = {f"B{b:g}": dict(windows="standard", B=b) for b in BS}
CANDS["U"] = dict(windows="unfiltered")
REFC = {"D": dict(windows="discrete")}
ALL = {**CANDS, **REFC}
SNR, NAVG, NDRAW, KS = 30.0, 5, 20, (0.0, 0.25, 0.5)
BLOCK = 500                       # profiles per block (BLOCK * NDRAW voxels per fit)
TIE, NBOOT, SEED = 0.01, 2000, 20261206
TOL_REL = 1e-9
B_NOW = None                      # the shell being fitted, set in main()


def stop(msg):
    print("STOP:", msg)
    sys.exit(3)


def summary(sh, kw):
    """sh (n,1,1,28) -> summary gamma (n,)."""
    m = np.ones((sh.shape[0], 1, 1), bool)
    d = inv.invariant_needlet_descriptors(sh, mask=m, **kw)
    return (d["gamma_inv_excl_l2only"] if "gamma_inv_excl_l2only" in d else d["gamma_inv"]).ravel()


def all_summaries(sh):
    return {name: summary(sh, kw) for name, kw in ALL.items()}


def fit(sig):
    """sig (n, N_B0 + N) magnitudes with S0 = 1 -> order-6 SH (n,1,1,28), the paper's fit."""
    n = len(sig)
    dwi = sig[:, None, None, :].astype(np.float32)
    bvals = np.r_[np.zeros(ams.N_B0), np.full(ams.N, B_NOW)]
    bvecs = np.column_stack([np.tile([0.0, 0.0, 1.0], (ams.N_B0, 1)).T, ams.G.T])
    sh, _ = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, np.ones((n, 1, 1), bool), ORDER)
    return sh


def averaged(sig0, eps, k):
    """Mean of NAVG Rician images, each with sigma sqrt(NAVG (1 + k)) / SNR. eps (NAVG, 2, n, nvol)."""
    s = np.sqrt(NAVG * (1 + k)) / SNR
    return np.mean([np.abs(sig0 + s * (e[0] + 1j * e[1])) for e in eps], 0).astype(np.float32)


def family(b):
    """The Figure 3 fixed-spectrum family at shell b (same generator and seed as gamma_fixed_spectrum.py)."""
    gfs.B_VAL = float(b)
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
    gfs.B_VAL = 1500.0
    return np.array(keep)


def main():
    global B_NOW
    t0 = time.time()
    r = subprocess.run([sys.executable, str(REPO / "analysis" / "test_standard_needlets.py")], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        stop("check (a): test_standard_needlets.py failed")
    print("check (a): test_standard_needlets.py passed")
    if not np.allclose(gfs.fib(gfs.N), ams.G, atol=0):
        stop("the family's directions differ from aging_mechanism_sim.G")

    rows = []

    def add(shell, cand, q, v):
        rows.append(dict(shell=int(shell), candidate=cand, quantity=q, value=float(v)))

    Yg = inv._real_sh_basis(ams.G, ORDER).astype(np.float64)        # (93, 28), the core coefficient ordering
    for b in ams.SHELLS:
        B_NOW = float(b)
        C = family(b)
        P = len(C)
        print(f"\nb={int(b)}: {P} non-negative fixed-spectrum profiles")
        add(b, "all", "n_profiles", P)
        nf = all_summaries(C.reshape(P, 1, 1, NCOEF))                     # noise-free, from the coefficients
        # implementation guard: a noise-free refit returns the coefficients
        sig_nf = np.column_stack([np.ones((P, ams.N_B0)), C @ Yg.T])
        err = np.abs(fit(sig_nf).reshape(P, NCOEF) - C).max()
        print(f"  noise-free refit returns the coefficients, max abs diff {err:.1e}")
        if err > 1e-4:
            stop("noise-free refit does not return the profile coefficients")

        if int(b) == 1500:                                               # checks (b) and (c)
            ref = np.sort(pd.read_csv(REF / "gamma_fixed_spectrum.csv")["gamma"].values)
            dg = np.sort(nf["D"])
            rel = np.max(np.abs(dg - ref) / np.abs(ref)) if len(dg) == len(ref) else np.inf
            print(f"  check (c): D vs gamma_fixed_spectrum.csv, {len(dg)} vs {len(ref)} values, max rel diff {rel:.1e}")
            if rel > TOL_REL:
                stop("check (c) failed")
            A = pd.read_csv(REF / "real_needlet_synthetic_v1.csv")
            A = A[(A.part == "A2") & (A.b == 1500)].set_index(["construction", "quantity"]).value
            worst = 0.0
            for mine, theirs in (("D", "D"), ("B3", "N3"), ("U", "U")):
                v = nf[mine]
                rho = spearmanr(v, nf["D"]).correlation
                for q, val in (("min", v.min()), ("max", v.max()), ("range", np.ptp(v)), ("spearman_vs_D", rho)):
                    ref_v = A.loc[(theirs, f"summary_{q}")]
                    worst = max(worst, abs(val - ref_v) / max(abs(ref_v), 1e-300))
            print(f"  check (b): D, B3, U vs real_needlet_synthetic_v1.csv A2, max rel diff {worst:.1e}")
            if worst > TOL_REL:
                stop("check (b) failed")

        # noisy fits, three noise levels with common random numbers, in blocks of profiles
        noisy = {k: {name: np.zeros((P, NDRAW)) for name in ALL} for k in KS}
        for s in range(0, P, BLOCK):
            cb = C[s:s + BLOCK]
            nb = len(cb)
            sig0 = np.column_stack([np.ones((nb, ams.N_B0)), cb @ Yg.T])
            sig0 = np.repeat(sig0, NDRAW, axis=0).astype(np.float64)        # profile-major: (nb * NDRAW, nvol)
            rng = np.random.default_rng([SEED, int(b), s // BLOCK])
            eps = rng.standard_normal((NAVG, 2) + sig0.shape)
            for k in KS:
                g = all_summaries(fit(averaged(sig0, eps, k)))
                for name in ALL:
                    noisy[k][name][s:s + nb] = g[name].reshape(nb, NDRAW)
            print(f"  block {s // BLOCK + 1}/{-(-P // BLOCK)} done ({time.time() - t0:.0f} s)", flush=True)

        # crossing-loss detectability (reported only)
        mix = ams.MIX["region"]
        base = {a: ams.voxel(a, b) for a in ams.ARCH}
        pert = {a: ams.voxel(a, b, **ams.CHANGES["crossing loss"]) for a in ams.ARCH}
        sb = np.array([np.r_[np.ones(ams.N_B0), base[a]] for a in ams.ARCH])
        sp = np.array([np.r_[np.ones(ams.N_B0), pert[a]] for a in ams.ARCH])
        g0, g1 = all_summaries(fit(sb)), all_summaries(fit(sp))
        rng = np.random.default_rng([SEED, int(b), 999])
        ndet = 2000
        var_a = {}
        for i, a in enumerate(ams.ARCH):
            s0 = np.repeat(sb[i:i + 1], ndet, axis=0).astype(np.float64)
            eps = rng.standard_normal((NAVG, 2) + s0.shape)
            var_a[a] = all_summaries(fit(averaged(s0, eps, 0.0)))

        brng = np.random.default_rng([SEED, int(b), 777])
        bidx = brng.integers(0, P, size=(NBOOT, P))
        x = np.array(KS) / SNR ** 2
        T = PS.to_measure                                               # identity in gamma mode
        for name in ALL:
            gt = T(nf[name])
            v_arr = gt.var()
            pv = T(noisy[0.0][name]).var(axis=1, ddof=1)
            v_noise = pv.mean()
            rho = v_arr / (v_arr + v_noise)
            va_b = gt[bidx].var(axis=1)
            vn_b = pv[bidx].mean(axis=1)
            rb = va_b / (va_b + vn_b)
            slope = np.polyfit(x, [T(noisy[k][name].mean()) for k in KS], 1)[0]
            names = list(ams.ARCH)
            d_reg = sum(mix[a] * (g1[name][i] - g0[name][i]) for i, a in enumerate(names))
            sd_reg = np.sqrt(sum(mix[a] ** 2 * var_a[a][name].var(ddof=1) for a in names))
            mean_nf, bias = gt.mean(), noisy[0.0][name].mean() - gt.mean()
            if KMODE:
                m0 = sum(mix[a] * g0[name][i] for i, a in enumerate(names))
                m1 = sum(mix[a] * g1[name][i] for i, a in enumerate(names))
                d_reg = T(m1) - T(m0)
                sd_reg = sd_reg * T(m0) ** 2
                mean_nf = T(nf[name].mean())
                bias = T(noisy[0.0][name].mean()) - mean_nf
            for q, v in (("rho", rho), ("rho_lo", np.percentile(rb, 2.5)), ("rho_hi", np.percentile(rb, 97.5)),
                         ("V_arr", v_arr), ("V_noise", v_noise), ("sd_arr", np.sqrt(v_arr)),
                         ("range_noise_free", np.ptp(gt)), ("mean_noise_free", mean_nf),
                         ("bias_k0", bias),
                         ("noise_slope", slope), ("noise_slope_per_sd", slope / np.sqrt(v_arr)),
                         ("xloss_delta", d_reg), ("xloss_noise_sd", sd_reg), ("xloss_detect", d_reg / sd_reg)):
                add(b, name, q, v)

    D = pd.DataFrame(rows)
    # selection at b = 1500
    s = D[(D.shell == 1500) & (D.quantity == "rho")].set_index("candidate").value
    cand = s[list(CANDS)]
    best = cand.max()
    tie = list(cand[cand >= best - TIE].index)
    for name in CANDS:
        add(1500, name, "in_tie_set", name in tie)
    chosen = tie[0] if len(tie) == 1 else None
    for name in CANDS:
        add(1500, name, "chosen", name == chosen)
    d_beats = s["D"] > best + TIE
    add(1500, "D", "beats_best_by_more_than_tie", d_beats)
    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False)

    for b in ams.SHELLS:
        t = D[D.shell == int(b)].pivot_table(index="candidate", columns="quantity", values="value")
        t = t.reindex(list(ALL))
        print(f"\nb={int(b)}")
        print(t[["rho", "rho_lo", "rho_hi", "range_noise_free", "noise_slope_per_sd", "xloss_detect"]].round(4).to_string())
    print(f"\nselection at b=1500: rho_best {best:.4f} ({cand.idxmax()}), tie set (within {TIE}) {tie}")
    if d_beats:
        print(f"D's rho {s['D']:.4f} exceeds the best by more than {TIE}: STOP before C3, result to Scott")
    elif chosen:
        print(f"chosen: {chosen}")
    else:
        print("tie: C2 (registration reliability on the 50 screen scans) breaks it")
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    if KMODE and "B2.5" not in tie:
        stop("NK tie set at b=1500 does not hold B2.5 (PLAN_kurtosis_v1 section 5): result to Scott before any cohort step")
    if KMODE:
        print("PLAN_kurtosis_v1 section 5: B2.5 is in the NK tie set, so B stays 2.5")


if __name__ == "__main__":
    main()
