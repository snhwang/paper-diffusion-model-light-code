"""Reviewer check (no figure): Schwab et al. eigenvalue features on the fixed-power-spectrum family.

Schwab, Cetingul, Afsari, Yassa & Vidal (IPMI 2013, doi:10.1007/978-3-642-38868-2_59) build the
(L+1)^2 x (L+1)^2 Toeplitz-like matrix T_L(f)_{ij} = int Y_i^* f Y_j over all degrees 0..L, and use
functions of its eigenvalues as rotation-invariant features (minimum, maximum, range, variance, any
continuous function). As L grows the eigenvalues are distributed like the values of f on the sphere.

This script asks which of those features the SH power spectrum already fixes. It rebuilds the
family of gamma_fixed_spectrum.py (one 90-deg crossing, 4,000 within-band orthogonal mixings that
keep every band power E_l) and computes T_6 on each profile by exact Gauss-Legendre x uniform-phi
quadrature. Expected, and checked:
  - the eigenvalue mean and variance are constant across the family. The mean is the l=0 power.
    tr(T^2) integrates f(u) f(v) |K_L(u.v)|^2 with a zonal kernel, so by Funk-Hecke it is a fixed
    weighted sum of the band powers.
  - the extreme eigenvalues and the third and fourth moments vary, so they see the arrangement of
    the energy, as gamma does.
  - every feature is unchanged by a random rotation of the profile.

No cohort data needed. Writes analysis/reference_outputs/schwab_eigen_fixed_spectrum.csv.
Usage: python figure_scripts/schwab_eigen_fixed_spectrum.py [--check]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import sph_harm_y
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import gamma_fixed_spectrum as gfs             # the family, its seed, and the descriptor code
inv = gfs.inv

CSVOUT = gfs.REPO / "analysis" / "reference_outputs" / gfs.PS.name("schwab_eigen_fixed_spectrum.csv")
FIXED_REF = gfs.CSVOUT
L = gfs.ORDER                                  # T_L over degrees 0..6, size 49
FEATS = ["lam_mean", "lam_var", "lam_min", "lam_max", "lam_range", "lam_skew", "lam_kurt"]


def quadrature(nth=16, nph=32):
    """Gauss-Legendre in cos(theta) x uniform phi, exact for the degree-18 products Y_i^* f Y_j."""
    x, wx = np.polynomial.legendre.leggauss(nth)
    ph = 2 * np.pi * np.arange(nph) / nph
    th = np.arccos(x)
    T, P = np.meshgrid(th, ph, indexing="ij")
    w = np.outer(wx, np.full(nph, 2 * np.pi / nph)).ravel()
    dirs = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    return dirs, w


def complex_basis(dirs):
    th = np.arccos(np.clip(dirs[:, 2], -1, 1)); ph = np.arctan2(dirs[:, 1], dirs[:, 0])
    return np.column_stack([sph_harm_y(l, m, th, ph) for l in range(L + 1) for m in range(-l, l + 1)])


def eigen_features(fq, Y, w):
    lam = np.linalg.eigvalsh((Y.conj().T * (w * fq)) @ Y)
    mu, sd = lam.mean(), lam.std()
    z = (lam - mu) / sd
    return dict(lam_mean=mu, lam_var=sd ** 2, lam_min=lam[0], lam_max=lam[-1], lam_range=lam[-1] - lam[0],
                lam_skew=(z ** 3).mean(), lam_kurt=(z ** 4).mean())


def family():
    """Exactly the draws of gamma_fixed_spectrum.main(): same seed, same rejection rule, same order."""
    rng = np.random.default_rng(7)
    c0 = gfs.crossing_sh(gfs.fib(gfs.N))
    Bd = inv._real_sh_basis(gfs.fib(2000), gfs.ORDER).astype(np.float64)
    keep = []
    for _ in range(4000):
        c = gfs.scramble(c0, rng)
        if (c @ Bd.T).min() < -0.01 * abs(c[0]):
            continue
        keep.append(c)
    return keep


def main():
    dirs, w = quadrature()
    Y = complex_basis(dirs)
    assert np.abs((Y.conj().T * w) @ Y - np.eye(Y.shape[1])).max() < 1e-12, "quadrature not exact"
    Bq = inv._real_sh_basis(dirs, gfs.ORDER).astype(np.float64)

    rows = []
    for c in family():
        rows.append(dict(gamma=gfs.descriptors(c)["gamma"], **eigen_features(Bq @ c, Y, w), c=c))
    rows.sort(key=lambda r: r["gamma"])

    ref = pd.read_csv(FIXED_REF)
    gam = np.array([r["gamma"] for r in rows])
    assert len(gam) == len(ref) and np.allclose(gam, ref.gamma, atol=1e-9), "family differs from gamma_fixed_spectrum.csv"

    # rotation invariance: f_R(u) = f(Ru), evaluated through the real basis at the rotated nodes
    Rs = Rotation.random(5, random_state=11).as_matrix()
    err = 0.0
    for r in rows[::400]:
        base = np.array([r[k] for k in FEATS])
        for R in Rs:
            rot = eigen_features(inv._real_sh_basis(dirs @ R.T, gfs.ORDER).astype(np.float64) @ r["c"], Y, w)
            err = max(err, np.max(np.abs(np.array([rot[k] for k in FEATS]) - base) / np.abs(base)))
    print(f"rotation invariance: max relative change over 5 rotations x 10 profiles = {err:.1e}")

    df = pd.DataFrame([{k: r[k] for k in ["gamma"] + FEATS} for r in rows])
    df.insert(0, "rank", np.arange(len(df)))
    df.to_csv(CSVOUT, index=False)
    summarize(df)
    print(f"\nwrote {CSVOUT}")


def summarize(df):
    print(f"{'feature':<10} {'relative spread':>16} {'Spearman with ' + gfs.PS.sym(tex=False):>20}")   # NK in K mode
    for k in FEATS:
        v = df[k].to_numpy()
        rho = spearmanr(v, df.gamma).statistic if np.ptp(v) > 1e-9 * abs(v.mean()) else float("nan")
        print(f"{k:<10} {np.ptp(v) / abs(v.mean()):>16.2e} {rho:>20.2f}")


def check():
    """Read the CSV and test the claims in the docstring."""
    df = pd.read_csv(CSVOUT)
    spread = {k: np.ptp(df[k]) / abs(df[k].mean()) for k in FEATS}
    ok = [("eigenvalue mean fixed by the spectrum", spread["lam_mean"] < 1e-9),
          ("eigenvalue variance fixed by the spectrum", spread["lam_var"] < 1e-9),
          *[(f"{k} varies across the family", spread[k] > 1e-3) for k in ("lam_min", "lam_max", "lam_skew", "lam_kurt")],
          ("4,000 profiles", len(df) == 4000)]
    for name, passed in ok:
        print(f"[{' OK ' if passed else 'FAIL'}] {name}")
    summarize(df)
    sys.exit(0 if all(p for _, p in ok) else 1)


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
