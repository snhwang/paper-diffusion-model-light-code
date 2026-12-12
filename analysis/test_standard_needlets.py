"""Checks for the standard-needlet option in invariant_needlet.py (added 2026-12-05). No data, no results for the paper.

1. Tight frame: for B in 2, 2.5, 3, 4 the squared standard windows sum to 1 at every degree 2, 4, 6.
2. Scale layout at B=2 and B=3 (which degrees each scale holds), printed.
3. A field made only of degree-2 harmonics has coherence 8/15 at any scale that holds l=2 alone.
4. Rotation invariance: a 60-degree crossing and its rotated copy give the same coherence (within 0.1%).
5. The default windows are untouched: windows="discrete" equals the old call with no windows argument.

Usage: python analysis/test_standard_needlets.py   (exit 1 on any failure)
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import invariant_needlet as inv

ORDER, NCOEF = 6, 28
fails = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def fit_sh(G, S):
    Bm = inv._real_sh_basis(G, ORDER).astype(np.float64)
    return np.linalg.lstsq(Bm, S, rcond=None)[0]


def prolate(axis, lpar=1.7e-3, lperp=0.3e-3):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    return lperp * np.eye(3) + (lpar - lperp) * np.outer(a, a)


def signal(G, tensors, b=1500.0):
    return sum(np.exp(-b * np.einsum("ij,jk,ik->i", G, T, G)) for T in tensors) / len(tensors)


def gam(c, **kw):
    out = inv.invariant_needlet_descriptors(c.reshape(1, 1, 1, NCOEF), mask=np.ones((1, 1, 1), bool), **kw)
    return {k: float(v[0, 0, 0]) for k, v in out.items()}


print("1. tight frame")
for B in (2.0, 2.5, 3.0, 4.0):
    wins, info = inv.standard_needlet_windows(ORDER, B)
    for ell, off in ((2, 1), (4, 6), (6, 15)):
        s = sum(float(w[off]) ** 2 for w in wins)
        check(f"B={B} l={ell} sum of squares = 1", abs(s - 1) < 1e-6, f"({s:.6f})")

print("2. scale layout")
for B in (2.0, 3.0):
    _, info = inv.standard_needlet_windows(ORDER, B)
    for d in info:
        print(f"  B={B} j={d['j']}: " + ", ".join(f"l{l} {w:.3f}" for l, w in d["weights"].items())
              + ("  (l=2 alone)" if d["l2_only"] else ""))

print("3. pure l=2 field")
rng = np.random.default_rng(0)
for t in range(5):
    c = np.zeros(NCOEF); c[0] = 1.0; c[1:6] = rng.standard_normal(5)
    for B in (2.0, 3.0):
        _, info = inv.standard_needlet_windows(ORDER, B)
        g = gam(c, windows="standard", B=B)
        for k, d in enumerate(info):
            if d["l2_only"]:
                check(f"trial {t} B={B} scale {k} gamma = 8/15", abs(g[f"gamma_inv_scale{k}"] - 8 / 15) < 2e-3,
                      f"({g[f'gamma_inv_scale{k}']:.4f})")

print("4. rotation invariance")
G = inv._fib(400)
th = np.deg2rad(60)
c0 = fit_sh(G, signal(G, [prolate([1, 0, 0]), prolate([np.cos(th), np.sin(th), 0])]))
ax = np.array([0.3, 0.5, 0.8]); ax /= np.linalg.norm(ax); ang = 1.1
K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
c1 = fit_sh(G, signal(G, [prolate(R @ [1, 0, 0]), prolate(R @ [np.cos(th), np.sin(th), 0])]))
for kw in ({"windows": "discrete"}, {"windows": "standard", "B": 2.0}, {"windows": "standard", "B": 3.0},
           {"windows": "unfiltered"}):
    a, b = gam(c0, **kw)["gamma_inv"], gam(c1, **kw)["gamma_inv"]
    check(f"{kw} rotated crossing", abs(a - b) / a < 1e-3, f"({a:.4f} vs {b:.4f})")

print("5. default unchanged")
cs = rng.standard_normal((50, NCOEF)); cs[:, 0] += 3.0
old = inv.invariant_needlet_descriptors(cs.reshape(50, 1, 1, NCOEF), mask=np.ones((50, 1, 1), bool))
new = inv.invariant_needlet_descriptors(cs.reshape(50, 1, 1, NCOEF), mask=np.ones((50, 1, 1), bool), windows="discrete")
check("same keys", set(old) == set(new))
check("identical values", all(np.array_equal(old[k], new[k]) for k in old))

print("\nALL CHECKS PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
