"""Independent check of Table 1 from the equations printed in the paper.

Purpose. The number checker compares the text with saved CSVs. It cannot find a mismatch between the equations in the
paper and the code that wrote those CSVs. This script recomputes Table 1 from the printed equations alone. It imports
no project code and reads no file. The published values are typed in below from the manuscript.

Method. Each signal is evaluated on a product quadrature grid (Gauss-Legendre in z, even steps in azimuth). The part of
degree l is f_l(x) = (2l+1) * mean over y of P_l(x.y) f(y), so no spherical-harmonic basis or least-squares fit is used.
Then beta_j = sum_l b_j(l) f_l with the windows of Eq. (10) at B = 2.5, and NK follows from Eqs. (11) and (12).
The paper fits 93 directions instead, so values can differ by the small leakage from degrees above 6.

Run: python -E -B analysis/check_table1_independent.py        (made-up voxels only, a few seconds, under 1 GB)
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.integrate import quad

B, DEG = 2.5, (0, 2, 4, 6)

# voxel: FA, CV_D, share of l>=4 at b=1500 and b=3000, NK (Table 1), and NK to two decimals where the text gives it
TABLE = {
    "single fiber (weak)":   (0.21, 0.11, 0.00, 0.01, 1.9, None),
    "single fiber (strong)": (0.80, 0.54, 0.06, 0.17, 1.5, 1.53),
    "dispersed fiber":       (0.41, 0.23, 0.00, 0.01, 1.9, 1.90),
    "planar (oblate)":       (0.52, 0.30, 0.03, 0.11, 3.0, 2.99),
    "crossing 60":           (0.59, 0.36, 0.05, 0.15, 2.4, None),
    "crossing 90":           (0.41, 0.25, 0.14, 0.35, 2.7, 2.74),
    "three-way crossing":    (0.00, 0.09, 1.00, 1.00, 2.3, 2.27),
}


def grid(nz=40, naz=80):
    z, w = leggauss(nz)
    az = 2 * np.pi * np.arange(naz) / naz
    s = np.sqrt(1 - z ** 2)
    x = np.stack([np.outer(s, np.cos(az)), np.outer(s, np.sin(az)), np.outer(z, np.ones(naz))], -1).reshape(-1, 3)
    return x, np.repeat(w / 2 / naz, naz)          # weights add to 1 (unit-area sphere)


def phi(x):
    """1 up to 1/B, 0 from 1 on, smooth in between (the bump-function integral of Baldi et al. 2009)."""
    if x <= 1 / B:
        return 1.0
    if x >= 1:
        return 0.0
    f = lambda t: np.exp(-1 / (1 - t * t)) if abs(t) < 1 else 0.0  # noqa: E731
    u = 1 - 2 * B / (B - 1) * (x - 1 / B)
    return quad(f, -1, u)[0] / quad(f, -1, 1)[0]


def window(j, ell):
    x = ell / B ** j
    return np.sqrt(max(phi(x / B) - phi(x), 0.0))


def tensor(axis, along, across):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return across * np.eye(3) + (along - across) * np.outer(a, a)


def voxels(weak):
    one = lambda a: tensor(a, 1.7, 0.3)  # noqa: E731
    x, w = grid(24, 48)
    watson = w * np.exp(2.92 * x[:, 2] ** 2)
    c60 = [np.cos(np.pi / 3), np.sin(np.pi / 3), 0]
    return {
        "single fiber (weak)": ([weak], [1.0]),
        "single fiber (strong)": ([one([0, 0, 1])], [1.0]),
        "dispersed fiber": ([one(a) for a in x], watson / watson.sum()),
        "planar (oblate)": ([tensor([0, 0, 1], 0.3, 1.2)], [1.0]),
        "crossing 60": ([one([1, 0, 0]), one(c60)], [0.5, 0.5]),
        "crossing 90": ([one([1, 0, 0]), one([0, 1, 0])], [0.5, 0.5]),
        "three-way crossing": ([one([1, 0, 0]), one([0, 1, 0]), one([0, 0, 1])], [1 / 3] * 3),
    }


def main():
    from argparse import ArgumentParser
    ap = ArgumentParser()
    ap.add_argument("--weak", nargs=2, type=float, required=True, help="weak fiber: axial and radial diffusivity, 1e-3 mm2/s")
    a = ap.parse_args()
    x, w = grid()
    c = np.clip(x @ x.T, -1, 1)
    proj = {ell: (2 * ell + 1) * legval(c, [0] * ell + [1]) * w for ell in DEG}
    b = {j: {ell: window(j, ell) for ell in DEG[1:]} for j in (0, 1, 2)}
    print("windows", {j: {ell: round(float(v), 2) for ell, v in d.items()} for j, d in b.items()})
    bad = 0
    for name, (T, frac) in voxels(tensor([0, 0, 1], *a.weak)).items():
        q = np.einsum("ni,kij,nj->nk", x, np.array(T), x)
        out = {}
        for bval in (1.5, 3.0):                     # ms/um2, with diffusivities in um2/ms
            s = np.exp(-bval * q) @ np.asarray(frac)
            f = {ell: proj[ell] @ s for ell in DEG}
            E = {ell: float(w @ f[ell] ** 2) for ell in DEG}
            aniso = E[2] + E[4] + E[6]
            out["hi", bval] = (E[4] + E[6]) / aniso
            tot = sum(f.values())
            gfa2 = 1 - float(w @ tot) ** 2 / float(w @ tot ** 2)
            assert abs(gfa2 - aniso / (E[0] + aniso)) < 1e-9        # Eq. for R_aniso
            Ej, NKj = {}, {}
            for j in (0, 1, 2):
                beta = sum(b[j][ell] * f[ell] for ell in DEG[1:])
                Ej[j] = float(w @ beta ** 2)
                NKj[j] = float(w @ beta ** 4) / Ej[j] ** 2 if Ej[j] > 1e-20 else np.nan
            if bval == 1.5:
                p = {j: Ej[j] / (Ej[1] + Ej[2]) for j in (1, 2)}
                out["NK"] = 1 / sum(p[j] / NKj[j] for j in (1, 2))
                out["NKj"] = NKj
                D = -np.log(s) / bval
                out["CV"] = float(np.sqrt(w @ D ** 2 - (w @ D) ** 2) / (w @ D))
                # least-squares tensor on the log signal, no noise
                A = np.column_stack([x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2, 2 * x[:, 0] * x[:, 1],
                                     2 * x[:, 0] * x[:, 2], 2 * x[:, 1] * x[:, 2]])
                g = np.linalg.lstsq(A * np.sqrt(w)[:, None], D * np.sqrt(w), rcond=None)[0]
                lam = np.linalg.eigvalsh([[g[0], g[3], g[4]], [g[3], g[1], g[5]], [g[4], g[5], g[2]]])
                out["FA"] = float(np.sqrt(1.5 * ((lam - lam.mean()) ** 2).sum() / (lam ** 2).sum()))
        fa, cv, h15, h30, nk, nk2 = TABLE[name]
        got = (out["FA"], out["CV"], out["hi", 1.5], out["hi", 3.0], out["NK"])
        tol = (0.011, 0.011, 0.011, 0.011, 0.06)
        ok = all(abs(g - t) <= e for g, t, e in zip(got, (fa, cv, h15, h30, nk), tol))
        ok = ok and (nk2 is None or abs(out["NK"] - nk2) <= 0.03)
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name:22s} FA {got[0]:.3f} ({fa:.2f})  CV_D {got[1]:.3f} ({cv:.2f})  "
              f"l>=4 {got[2]:.3f} ({h15:.2f}), {got[3]:.3f} ({h30:.2f})  NK {got[4]:.3f} ({nk2 or nk})  "
              f"NK0 {out['NKj'][0]:.4f}  NK1 {out['NKj'][1]:.3f}  NK2 {out['NKj'][2]:.3f}")
    print(f"{len(TABLE) - bad} of {len(TABLE)} voxels agree. NK0 should be 15/7 = {15 / 7:.4f} wherever degree 2 has energy.")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
