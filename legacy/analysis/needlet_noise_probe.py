"""Is the needlet positional ENTROPY H_pos a lower-variance sibling of the 4th-moment
coherence gamma? gamma_j = 1 - <beta^2>^2/<beta^4> is a 4th-to-2nd moment ratio, which is
dominated by the largest coefficients and hence noisy in voxelwise maps. H_pos^(j) reads the
SAME positional energy distribution p_k = beta_k^2 / sum(beta^2) with Shannon entropy, which is
log-weighted and much less tail-sensitive.

Test on canonical voxels (single fiber, 90-deg crossing, Watson-dispersed) with Rician noise:
(1) does H_pos preserve the localization contrast across configurations, and
(2) is its discrimination-to-noise ratio (contrast / within-config noise std) higher than gamma's?

Both descriptors are computed from the SAME noisy SH fits and the SAME needlet betas, so the
comparison is apples to apples. Usage: python needlet_noise_probe.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sh_needlet_computation"))
import numpy as np
import invariant_needlet as inv

RNG = np.random.default_rng(0)
N_MEAS, N_DENSE, ORDER, B, NSC = 93, 2000, 6, 2.0, 3
LPAR, LPERP = 1.7e-3, 0.3e-3


def multitensor_signal(G, dirs_fracs, bval):
    """G: (n,3) gradient dirs. dirs_fracs: list of (axis, frac). Returns S/S0."""
    S = np.zeros(len(G))
    for axis, f in dirs_fracs:
        a = axis / np.linalg.norm(axis)
        adc = LPERP + (LPAR - LPERP) * (G @ a) ** 2
        S += f * np.exp(-bval * adc)
    return S


def watson_signal(G, mu, kappa, bval, ndir=3000):
    d = inv._fib(ndir); mu = mu / np.linalg.norm(mu)
    w = np.exp(kappa * (d @ mu) ** 2); w /= w.sum()
    adc = LPERP + (LPAR - LPERP) * (G @ d.T) ** 2
    return (np.exp(-bval * adc) * w).sum(1)


def descriptors(sh_c, Bd, wins):
    """From one SH coeff vector, return (gamma_inv_ew, H_pos_ew) energy-weighted over scales."""
    Ej = np.zeros(NSC); prfrac = np.zeros(NSC); Hj = np.zeros(NSC)
    logN = np.log(N_DENSE)
    for j in range(NSC):
        beta = (sh_c * wins[j].astype(np.float64)) @ Bd.T
        b2 = beta ** 2
        e2 = b2.mean(); e4 = (beta ** 4).mean()
        Ej[j] = e2
        prfrac[j] = e2 ** 2 / e4 if e4 > 1e-30 else 1.0
        p = b2 / max(b2.sum(), 1e-30)
        nz = p > 0
        Hj[j] = -(p[nz] * np.log(p[nz])).sum() / logN     # normalized [0,1], high = diffuse
    p_sc = Ej / max(Ej.sum(), 1e-30)
    gamma = 1.0 - (p_sc * prfrac).sum()                   # high = localized/coherent
    Hpos = (p_sc * Hj).sum()                              # high = diffuse
    return gamma, Hpos


def main():
    for bval in (1500.0, 3000.0):
        G = inv._fib(N_MEAS)
        Bmeas = inv._real_sh_basis(G, ORDER)
        pinv = np.linalg.pinv(Bmeas)
        dense = inv._fib(N_DENSE)
        Bd = inv._real_sh_basis(dense, ORDER).astype(np.float64)
        wins = inv._windows(ORDER, B, NSC)

        z, x = np.array([0., 0., 1.]), np.array([1., 0., 0.])
        configs = {
            "single":    lambda: multitensor_signal(G, [(z, 1.0)], bval),
            "crossing90": lambda: multitensor_signal(G, [(z, 0.5), (x, 0.5)], bval),
            "dispersed":  lambda: watson_signal(G, z, 6.0, bval),
        }
        SNR = 20.0; sigma = 1.0 / SNR; nreal = 400
        print(f"\n================  b={bval:.0f}  SNR={SNR:.0f}  (Rician, {nreal} realizations)  ================")
        print(f"{'config':<12}{'gamma mean':>12}{'gamma std':>11}{'gamma CV':>10}"
              f"{'Hpos mean':>12}{'Hpos std':>11}{'Hpos CV':>10}")
        res = {}
        for name, gen in configs.items():
            S0 = gen()
            gs, hs = [], []
            for _ in range(nreal):
                n1 = RNG.normal(0, sigma, len(S0)); n2 = RNG.normal(0, sigma, len(S0))
                Sn = np.sqrt((S0 + n1) ** 2 + n2 ** 2)               # Rician magnitude
                c = pinv @ Sn
                g, h = descriptors(c, Bd, wins)
                gs.append(g); hs.append(h)
            gs, hs = np.array(gs), np.array(hs)
            res[name] = (gs, hs)
            print(f"{name:<12}{gs.mean():>12.4f}{gs.std():>11.4f}{gs.std()/abs(gs.mean()):>10.3f}"
                  f"{hs.mean():>12.4f}{hs.std():>11.4f}{hs.std()/abs(hs.mean()):>10.3f}")

        # discrimination-to-noise: contrast between configs / pooled within-config std
        print("  discrimination-to-noise ratio (|mean_A - mean_B| / pooled within-config std):")
        pairs = [("single", "crossing90"), ("single", "dispersed"), ("crossing90", "dispersed")]
        for a, b_ in pairs:
            ga, ha = res[a]; gb, hb = res[b_]
            gsd = np.sqrt((ga.var() + gb.var()) / 2); hsd = np.sqrt((ha.var() + hb.var()) / 2)
            dg = abs(ga.mean() - gb.mean()) / gsd; dh = abs(ha.mean() - hb.mean()) / hsd
            print(f"    {a:>11} vs {b_:<11}  gamma {dg:>6.2f}   Hpos {dh:>6.2f}")


if __name__ == "__main__":
    main()
