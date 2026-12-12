"""Rotation-invariant needlet positional coherence.

The cubature-based gamma (sh_needlet_core.compute_needlet_entropy_metrics) is
rotation-robust but not invariant, because the fixed Fibonacci grid is not
rotationally symmetric. The positional participation ratio has an exact
rotation-invariant integral form,

    PR_pos^(j) = (integral |beta_j|^2 dOmega)^2 / integral |beta_j|^4 dOmega,

and integral |beta_j|^4 = sum |SH coefficients of |beta_j|^2|^2 (Parseval), which is
exactly rotation-invariant. We estimate the two integrals on a dense near-uniform
grid (default 2000 points, verified to give rotation CV ~ 0), define a per-scale
coherence gamma_inv_j = 1 - PRfrac_j with PRfrac_j = (mean|beta|^2)^2 / mean|beta|^4
in (0,1], and average over scales weighted by the (invariant) scale energies p_j.

Same window functions and scale weighting as the cubature version, so gamma_inv is
the invariant analogue of gamma_avg, discriminating single / crossing / dispersed
configurations while being independent of head orientation.
"""
import numpy as np

_WIN_ELLS = [0, 2, 4, 6]


def _fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.sin(phi) * np.cos(theta),
                            np.sin(phi) * np.sin(theta), np.cos(phi)])


def _real_sh_basis(dirs, order=6):
    from dipy.reconst.shm import real_sph_harm
    d = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
    theta = np.arccos(np.clip(d[:, 2], -1, 1))
    phi = np.arctan2(d[:, 1], d[:, 0])
    cols = [real_sph_harm(m, ell, theta, phi)
            for ell in range(0, order + 1, 2) for m in range(-ell, ell + 1)]
    return np.column_stack(cols)


def _windows(order=6, B=2.0, n_scales=3):
    from sh_needlet_core import needlet_window_function
    w = []
    for j in range(n_scales):
        row = np.array([needlet_window_function(ell, j, B)
                        for ell in _WIN_ELLS[:order // 2 + 1] for _ in range(2 * ell + 1)])
        w.append(row.astype(np.float32))
    return w


# --- Standard needlet windows (added 2026-12-05, Scott: "Can we add a real needlet to the code and see how it
# compares?"). The discrete windows above (l2 1, l4 0.3, ...) are hand-set and are not needlets. The standard
# construction (Narcowich, Petrushev and Ward 2006, in the form of Baldi et al. 2009 and Marinucci and Peccati 2011)
# uses one smooth window b, dilated by powers of B: b(x)^2 = phi(x/B) - phi(x), phi = 1 on [0, 1/B], 0 on [1, inf)
# and smooth in between. b is supported on (1/B, B) and sum_j b(l/B^j)^2 = 1 for every l >= 1 (a tight frame).
# Like the discrete windows, it only re-weights the degrees of the same SH fit.

def _mp_psi_table(n=20001):
    """psi(u) = int_{-1}^u f / int_{-1}^1 f with f(t) = exp(-1/(1-t^2)), tabulated on [-1, 1]."""
    t = np.linspace(-1.0, 1.0, n)
    f = np.zeros_like(t)
    inner = np.abs(t) < 1
    f[inner] = np.exp(-1.0 / (1.0 - t[inner] ** 2))
    c = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) * 0.5 * np.diff(t))])
    return t, c / c[-1]


_PSI_T, _PSI_C = _mp_psi_table()


def _mp_phi(t, B):
    if t <= 1.0 / B:
        return 1.0
    if t >= 1.0:
        return 0.0
    u = 1.0 - 2.0 * B / (B - 1.0) * (t - 1.0 / B)
    return float(np.interp(u, _PSI_T, _PSI_C))


def standard_needlet_window(x, B):
    """Standard needlet window b(x), supported on (1/B, B)."""
    return float(np.sqrt(max(_mp_phi(x / B, B) - _mp_phi(x, B), 0.0)))


def standard_needlet_windows(order=6, B=3.0, j_max=60):
    """Per-coefficient windows of every standard-needlet scale j that gives some weight to a degree 2..order.
    Returns (windows, info): windows is a list of (ncoef,) arrays, and info lists dicts with the scale j, the
    per-degree weights and l2_only (True when the scale holds l=2 alone, whose coherence is 8/15 in every voxel)."""
    ells = list(range(0, order + 1, 2))
    wins, info = [], []
    for j in range(j_max):
        wl = {ell: (standard_needlet_window(ell / B ** j, B) if ell > 0 else 0.0) for ell in ells}
        if max(wl[ell] for ell in ells if ell > 0) < 1e-6:
            continue
        wins.append(np.array([wl[ell] for ell in ells for _ in range(2 * ell + 1)], np.float32))
        nz = [ell for ell in ells if wl[ell] >= 1e-6]
        info.append({"j": j, "weights": {ell: wl[ell] for ell in nz}, "l2_only": nz == [2]})
    return wins, info


def unfiltered_window(order=6):
    """A single window that keeps every degree l >= 2 at weight 1 (the anisotropic part of the signal, unfiltered)."""
    ells = list(range(0, order + 1, 2))
    return [np.array([0.0 if ell == 0 else 1.0 for ell in ells for _ in range(2 * ell + 1)], np.float32)]


def invariant_coherence(sh_coeffs, mask=None, order=6, B=2.0, n_scales=3,
                        n_dense=2000, chunk=4000):
    """Rotation-invariant needlet coherence map from SH coefficients.

    sh_coeffs: (X,Y,Z,n_coeffs) real SH (sh_needlet_core ordering).
    Returns gamma_inv (X,Y,Z), exactly rotation-invariant in the dense-grid limit.
    """
    shape = sh_coeffs.shape[:3]
    ncoef = sh_coeffs.shape[-1]
    flat = sh_coeffs.reshape(-1, ncoef).astype(np.float32)
    if mask is not None:
        idx = np.where(mask.reshape(-1))[0]
    else:
        idx = np.where(np.abs(flat).sum(1) > 0)[0]

    dense = _fib(n_dense)
    Bd = _real_sh_basis(dense, order).astype(np.float32)     # (n_dense, ncoef)
    wins = _windows(order, B, n_scales)

    gamma = np.zeros(flat.shape[0], np.float32)
    for s in range(0, len(idx), chunk):
        vid = idx[s:s + chunk]
        c = flat[vid].astype(np.float64)                     # float64: |beta|^4 overflows float32
        Ej = np.zeros((len(vid), n_scales))
        prfrac = np.zeros((len(vid), n_scales))
        for j in range(n_scales):
            beta = (c * wins[j]) @ Bd.T.astype(np.float64)   # (nv, n_dense)
            e2 = (beta ** 2).mean(1)
            e4 = (beta ** 4).mean(1)
            Ej[:, j] = e2
            prfrac[:, j] = np.where(e4 > 1e-30, e2 ** 2 / np.maximum(e4, 1e-30), 1.0)
        p = Ej / np.maximum(Ej.sum(1, keepdims=True), 1e-30)  # invariant scale weights
        gamma[vid] = 1.0 - (p * prfrac).sum(1)               # invariant coherence
    return gamma.reshape(shape)


def invariant_needlet_descriptors(sh_coeffs, mask=None, order=6, B=2.0, n_scales=3,
                                  n_dense=2000, chunk=4000, windows="discrete"):
    """Full set of rotation-invariant needlet positional descriptors (dense-grid
    integral form). Returns maps: gamma_inv (energy-weighted invariant coherence),
    gamma_inv_scale{j}, PRfrac_pos_inv (energy-weighted invariant concentration
    fraction = (int|b|^2)^2/int|b|^4, the invariant analogue of PR_pos_avg).

    windows: "discrete" (default, the hand-set windows the paper's numbers use, unchanged), "standard" (standard
    needlets with dilation factor B, every scale that touches degrees 2..order, numbered from 0 in that list), or
    "unfiltered" (one window, all l >= 2 at weight 1). For "standard" the output also has gamma_inv_excl_l2only, the
    energy-weighted average over the scales that do not hold l=2 alone."""
    shape = sh_coeffs.shape[:3]
    ncoef = sh_coeffs.shape[-1]
    flat = sh_coeffs.reshape(-1, ncoef).astype(np.float32)
    idx = np.where(mask.reshape(-1))[0] if mask is not None else np.where(np.abs(flat).sum(1) > 0)[0]
    dense = _fib(n_dense)
    Bd = _real_sh_basis(dense, order).astype(np.float64)
    keep = None
    if windows == "discrete":
        wins = _windows(order, B, n_scales)
    elif windows == "standard":
        wins, info = standard_needlet_windows(order, B)
        n_scales = len(wins)
        keep = np.array([not d["l2_only"] for d in info])
    elif windows == "unfiltered":
        wins = unfiltered_window(order)
        n_scales = 1
    else:
        raise ValueError(f"unknown windows {windows!r}")
    gx = np.zeros(flat.shape[0]) if keep is not None else None
    g = np.zeros(flat.shape[0])
    gj = [np.zeros(flat.shape[0]) for _ in range(n_scales)]
    prf = np.zeros(flat.shape[0])
    for s in range(0, len(idx), chunk):
        vid = idx[s:s + chunk]
        c = flat[vid].astype(np.float64)
        Ej = np.zeros((len(vid), n_scales)); frac = np.zeros((len(vid), n_scales))
        for j in range(n_scales):
            beta = (c * wins[j]) @ Bd.T
            e2 = (beta ** 2).mean(1); e4 = (beta ** 4).mean(1)
            Ej[:, j] = e2
            frac[:, j] = np.where(e4 > 1e-30, e2 ** 2 / np.maximum(e4, 1e-30), 1.0)
        p = Ej / np.maximum(Ej.sum(1, keepdims=True), 1e-30)
        g[vid] = 1.0 - (p * frac).sum(1)
        prf[vid] = (p * frac).sum(1)
        for j in range(n_scales):
            gj[j][vid] = 1.0 - frac[:, j]
        if keep is not None:
            Ek = Ej[:, keep]
            pk = Ek / np.maximum(Ek.sum(1, keepdims=True), 1e-30)
            gx[vid] = 1.0 - (pk * frac[:, keep]).sum(1)
    out = {"gamma_inv": g.reshape(shape), "PRfrac_pos_inv": prf.reshape(shape)}
    for j in range(n_scales):
        out[f"gamma_inv_scale{j}"] = gj[j].reshape(shape)
    if keep is not None:
        out["gamma_inv_excl_l2only"] = gx.reshape(shape)
    if mask is not None:
        out = {k: v * mask for k, v in out.items()}
    return out


def sh_bandpower_invariants(sh_coeffs, mask=None, order=6):
    """Exactly rotation-invariant SH descriptors from the per-band powers
    E_ell = sum_m |c_lm|^2 (the RISH features). These isolate the across-degree
    organization (invariant, microstructural) from the within-band split across m
    (which rotation scrambles). Returns maps: H_SH_bp, H_aniso_bp, CDCI_bp,
    PR_SH_bp, PR_aniso_bp, R_aniso."""
    c2 = sh_coeffs.astype(np.float64) ** 2
    ranges, s = [], 0
    for ell in range(0, order + 1, 2):
        n = 2 * ell + 1
        ranges.append((s, s + n)); s += n
    E = np.stack([c2[..., a:b].sum(-1) for (a, b) in ranges], axis=-1)   # (...,nbands)
    Etot = np.maximum(E.sum(-1, keepdims=True), 1e-20)
    q = E / Etot

    def ent(qq):
        return -(qq * np.log(np.maximum(qq, 1e-20))).sum(-1)

    def pr(qq):
        return 1.0 / np.maximum((qq ** 2).sum(-1), 1e-20)

    Ea = E[..., 1:]                                                       # ell >= 2
    Eatot = np.maximum(Ea.sum(-1, keepdims=True), 1e-20)
    qa = Ea / Eatot
    R_aniso = (Ea.sum(-1) / Etot[..., 0])
    out = dict(H_SH_bp=ent(q), PR_SH_bp=pr(q), H_aniso_bp=ent(qa),
               PR_aniso_bp=pr(qa), R_aniso=R_aniso, CDCI_bp=R_aniso * ent(qa))
    if mask is not None:
        out = {k: np.asarray(v) * mask for k, v in out.items()}
    return out
