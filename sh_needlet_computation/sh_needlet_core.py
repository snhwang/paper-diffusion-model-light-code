"""
sh_needlet_core.py -- model-free spherical-harmonic and needlet microstructure.

The exact computation functions used for the SH/needlet descriptors reported in
"Spherical Harmonics and Needlets for Model-Free White-Matter Aging". Extracted
verbatim (dependency-closed) from the lab diffusion processor; pure numeric code
plus optional FSL/SimpleITK atlas registration. No web service.

Entry points (called by batch_cr_metrics_hcp.py): cluster_bvals_into_shells,
compute_spherical_harmonics_decomposition, compute_generalized_anisotropy,
compute_sh_entropy_metrics, compute_needlet_coefficients,
compute_needlet_entropy_metrics, compute_angular_entropy,
compute_model_free_means, register_atlas_to_subject.
"""


import io
import os
import sys
import time
import uuid
import json
import datetime
import tempfile
import shutil
import subprocess
import logging
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import numpy as np
import nibabel as nib
import platform as _platform

logger = logging.getLogger("sh_needlet_core")

def compute_spherical_harmonics_decomposition(dwi_data, bvals, bvecs, mask, sh_order=6):
    """
    Compute spherical harmonics decomposition of the normalized diffusion signal.
    
    Args:
        dwi_data: 4D DWI data array
        bvals: B-values array
        bvecs: B-vectors array (3 x N)
        mask: Brain mask
        sh_order: Maximum spherical harmonic order (default: 6)
    
    Returns:
        sh_coeffs: Spherical harmonic coefficients array
    """
    try:
        from dipy.reconst.shm import real_sph_harm
        
        # Get diffusion directions (non-b0 volumes)
        diff_mask = bvals >= 50
        n_diff = np.sum(diff_mask)
        
        if n_diff < 15:
            raise ValueError(f"Insufficient diffusion directions ({n_diff}). Need at least 15 for SH decomposition.")
        
        # Get gradient directions
        grad_dirs = bvecs[:, diff_mask].T  # Shape: (n_directions, 3)
        
        # Normalize directions
        grad_dirs = grad_dirs / (np.linalg.norm(grad_dirs, axis=1, keepdims=True) + 1e-10)
        
        # Convert Cartesian to spherical coordinates (theta = colatitude, phi = azimuth)
        # DIPY uses physics convention: theta from z-axis, phi from x-axis
        theta = np.arccos(np.clip(grad_dirs[:, 2], -1, 1))  # Colatitude
        phi = np.arctan2(grad_dirs[:, 1], grad_dirs[:, 0])  # Azimuth
        
        # Get b0 indices
        b0_mask = bvals < 50
        if np.sum(b0_mask) == 0:
            raise ValueError("No b0 volumes found for normalization")
        
        # Compute mean b0 for normalization
        b0_mean = np.mean(dwi_data[:, :, :, b0_mask], axis=-1, keepdims=True)
        
        # Normalize diffusion signal by b0
        normalized_signal = dwi_data[:, :, :, diff_mask] / (b0_mean + 1e-10)
        
        # Get spherical harmonic basis functions for gradient directions
        # Compute SH basis matrix: (n_directions, n_coeffs)
        # For even orders only: ell=0,2,4,6 -> 1+5+9+13 = 28 coefficients for order 6
        n_coeffs = sum([2 * ell + 1 for ell in range(0, sh_order + 1, 2)])
        sh_basis = np.zeros((n_diff, n_coeffs))
        
        idx = 0
        for ell in range(0, sh_order + 1, 2):  # Only even orders
            for m in range(-ell, ell + 1):
                sh_basis[:, idx] = real_sph_harm(m, ell, theta, phi)
                idx += 1
        
        # Reshape normalized signal for processing
        shape = normalized_signal.shape
        n_voxels = np.prod(shape[:3])
        signal_2d = normalized_signal.reshape(n_voxels, n_diff)
        
        # Compute SH coefficients using vectorized least squares (much faster!)
        # Instead of voxel-by-voxel loop, solve for all masked voxels at once
        logging.info(f"[SH COMPUTATION] Using vectorized matrix computation (fast method)")

        mask_flat = mask.flatten()
        n_brain_voxels = np.sum(mask_flat)
        logging.info(f"[SH COMPUTATION] Processing {n_brain_voxels} brain voxels...")

        # Extract only masked voxel signals for efficiency
        signal_masked = signal_2d[mask_flat, :]  # Shape: (n_brain_voxels, n_directions)

        # Compute pseudo-inverse of SH basis matrix once (A^+ = (A^T A)^(-1) A^T)
        # Then: coeffs = A^+ @ signal.T
        sh_pinv = np.linalg.pinv(sh_basis)  # Shape: (n_coeffs, n_directions)

        # Vectorized computation: all brain voxels at once
        # sh_coeffs_masked = (sh_pinv @ signal_masked.T).T
        # Equivalent to: for each voxel, coeffs = sh_pinv @ signal_vec
        sh_coeffs_masked = signal_masked @ sh_pinv.T  # Shape: (n_brain_voxels, n_coeffs)

        # Handle any NaN/Inf values from degenerate cases
        sh_coeffs_masked = np.nan_to_num(sh_coeffs_masked, nan=0.0, posinf=0.0, neginf=0.0)

        # Place results back into full array
        sh_coeffs_2d = np.zeros((n_voxels, n_coeffs), dtype=np.float32)
        sh_coeffs_2d[mask_flat, :] = sh_coeffs_masked

        logging.info(f"[SH COMPUTATION] Vectorized computation complete")

        # Reshape back to 4D
        sh_coeffs = sh_coeffs_2d.reshape(list(shape[:3]) + [n_coeffs])

        # Verify the computation worked
        if n_brain_voxels > 0:
            first_coeffs = sh_coeffs_masked[0, :]
            n_unique = len(np.unique(first_coeffs))
            logging.info(f"[SH VERIFY] First brain voxel has {n_unique} unique coefficients (should be >1)")
            if n_unique == 1:
                logging.error(f"[SH ERROR] Coefficients may be corrupt! All values = {first_coeffs[0]}")

        return sh_coeffs, n_coeffs
        
    except Exception as e:
        raise Exception(f"Failed to compute spherical harmonics: {str(e)}")

def compute_generalized_anisotropy(sh_coeffs, n_coeffs):
    """
    Compute generalized anisotropy (R_aniso) from spherical harmonic coefficients.

    R_aniso = sum(ell>=2, m |c_ellm|^2) / sum(ell, m |c_ellm|^2)

    Args:
        sh_coeffs: Spherical harmonic coefficients array
        n_coeffs: Number of coefficients

    Returns:
        R_aniso: Generalized anisotropy map
    """
    # Determine which coefficients belong to ell>=2
    # SH ordering: ell=0: 1 coeff, ell=2: 5 coeffs, ell=4: 9 coeffs, etc.
    ell0_count = 1  # ell=0 has 1 coefficient
    ell2_start = ell0_count  # Start of ell>=2 terms

    # Compute total energy
    total_energy = np.sum(sh_coeffs**2, axis=-1)

    # Compute anisotropic energy (ell>=2)
    aniso_energy = np.sum(sh_coeffs[:, :, :, ell2_start:]**2, axis=-1)

    # Avoid division by zero
    R_aniso = np.zeros_like(total_energy)
    mask_nonzero = total_energy > 1e-10
    R_aniso[mask_nonzero] = aniso_energy[mask_nonzero] / total_energy[mask_nonzero]
    R_aniso[~mask_nonzero] = 0

    # Clip to [0, 1]
    R_aniso = np.clip(R_aniso, 0, 1)

    return R_aniso

def compute_sh_entropy_metrics(sh_coeffs, n_coeffs, mask=None):
    """
    Compute entropy-based metrics from SH coefficients following decomposition.tex.

    Based on Section 3 (From coefficients to probabilities) and Section 3.4 (CDCI).

    Key equations from paper:
    - p_i = |c_i|^2 / sum_j |c_j|^2  (Eq. 321)
    - H_SH = -sum_i p_i log(p_i)  (Shannon entropy of all coefficients)
    - H_aniso = -sum_{i in aniso} p_{i|aniso} log(p_{i|aniso})  (Eq. 383)
    - CDCI = R_aniso × H_aniso  (Eq. 397)
    - CDCI* = R_aniso × H_aniso / log(N_aniso)  (Eq. 424, normalized)

    Args:
        sh_coeffs: SH coefficients array (X, Y, Z, n_coeffs)
        n_coeffs: Number of coefficients
        mask: Optional brain mask

    Returns:
        Dictionary containing:
        - 'H_SH': Total SH entropy
        - 'H_aniso': Anisotropic entropy
        - 'R_aniso': Generalized anisotropy
        - 'CDCI': Composite Diffusion Complexity Index
        - 'CDCI_norm': Normalized CDCI (CDCI*)
        - 'PR_SH': Participation ratio (all coefficients)
        - 'PR_aniso': Participation ratio (anisotropic only)
    """
    ell0_count = 1
    ell2_start = ell0_count
    n_aniso = n_coeffs - ell0_count

    # Compute coefficient energies: E_i = |c_i|^2
    coeff_energies = sh_coeffs**2  # (X, Y, Z, n_coeffs)

    # Total energy per voxel
    E_tot = np.sum(coeff_energies, axis=-1, keepdims=True)  # (X, Y, Z, 1)

    # Avoid division by zero
    E_tot_safe = np.maximum(E_tot, 1e-20)

    # Probability distribution: p_i = E_i / E_tot (Eq. 321)
    p_i = coeff_energies / E_tot_safe  # (X, Y, Z, n_coeffs)

    # ===== Total SH entropy: H_SH = -sum_i p_i log(p_i) =====
    p_i_safe = np.maximum(p_i, 1e-20)
    H_SH = -np.sum(p_i * np.log(p_i_safe), axis=-1)  # (X, Y, Z)

    # ===== Participation ratio (all coefficients) =====
    PR_SH = 1.0 / np.sum(p_i**2, axis=-1)  # (X, Y, Z)

    # ===== Anisotropic energy fraction: R_aniso (Eq. 377) =====
    E_aniso = np.sum(coeff_energies[:, :, :, ell2_start:], axis=-1, keepdims=True)  # (X, Y, Z, 1)
    R_aniso = np.squeeze(E_aniso / E_tot_safe, axis=-1)  # (X, Y, Z)
    R_aniso = np.clip(R_aniso, 0, 1)

    # ===== Anisotropic entropy: H_aniso (Eq. 383-384) =====
    # Conditional probability within anisotropic subspace: p_{i|aniso} = E_i / E_aniso
    E_aniso_safe = np.maximum(E_aniso, 1e-20)
    p_i_given_aniso = coeff_energies[:, :, :, ell2_start:] / E_aniso_safe  # (X, Y, Z, n_aniso)
    p_i_given_aniso_safe = np.maximum(p_i_given_aniso, 1e-20)
    H_aniso = -np.sum(p_i_given_aniso * np.log(p_i_given_aniso_safe), axis=-1)  # (X, Y, Z)

    # ===== Participation ratio (anisotropic only) =====
    PR_aniso = 1.0 / np.sum(p_i_given_aniso**2, axis=-1)  # (X, Y, Z)

    # ===== CDCI: R_aniso × H_aniso (Eq. 397) =====
    CDCI = R_aniso * H_aniso

    # ===== Normalized CDCI: CDCI* = R_aniso × H_aniso / log(N_aniso) (Eq. 424) =====
    max_H_aniso = np.log(n_aniso)  # Maximum possible entropy
    CDCI_norm = R_aniso * (H_aniso / max_H_aniso)

    # Apply mask if provided
    if mask is not None:
        H_SH = H_SH * mask
        H_aniso = H_aniso * mask
        R_aniso = R_aniso * mask
        CDCI = CDCI * mask
        CDCI_norm = CDCI_norm * mask
        PR_SH = PR_SH * mask
        PR_aniso = PR_aniso * mask

    return {
        'H_SH': H_SH,
        'H_aniso': H_aniso,
        'R_aniso': R_aniso,
        'CDCI': CDCI,
        'CDCI_norm': CDCI_norm,
        'PR_SH': PR_SH,
        'PR_aniso': PR_aniso
    }

def needlet_window_function(ell, j, B=2.0):
    """
    Needlet window function b(ell/B^j).

    For SH order 6 with ell=[0,2,4,6] and 3 scales, we use discrete assignments
    to ensure each scale has sufficient energy contribution.

    This avoids the issue where continuous windows with support [B^{-1}, B] = [0.5, 2.0]
    exclude high-degree SH coefficients from low-scale needlets, causing zero scale energies.

    Args:
        ell: SH degree
        j: Scale index (0=coarse, 1=medium, 2=fine)
        B: Scale parameter (default 2.0, not used in discrete version)

    Returns:
        Window value b_j(ell) for scale j
    """
    if ell == 0:
        return 0.0

    # Discrete scale assignments optimized for ell=[2,4,6] and 3 scales
    if j == 0:  # Coarse scale - dominated by ell=2
        if ell == 2:
            return 1.0
        elif ell == 4:
            return 0.3  # Smooth transition
        else:
            return 0.0
    elif j == 1:  # Medium scale - dominated by ell=4
        if ell == 2:
            return 0.3  # Smooth transition
        elif ell == 4:
            return 1.0
        elif ell == 6:
            return 0.3  # Smooth transition
        else:
            return 0.0
    elif j == 2:  # Fine scale - dominated by ell=6
        if ell == 4:
            return 0.3  # Smooth transition
        elif ell == 6:
            return 1.0
        else:
            return 0.0
    else:
        return 0.0

def generate_fibonacci_sphere_points(n_points):
    """
    Generate approximately uniformly distributed points on sphere using Fibonacci spiral.

    This provides a simple, deterministic point set for needlet localization.

    Args:
        n_points: Number of points to generate

    Returns:
        theta, phi: Arrays of spherical coordinates
    """
    indices = np.arange(0, n_points, dtype=float) + 0.5

    phi = np.arccos(1 - 2 * indices / n_points)  # Polar angle [0, pi]
    theta = np.pi * (1 + 5**0.5) * indices  # Azimuthal angle (golden angle)

    return theta, phi

def compute_needlet_coefficients(sh_coeffs, sh_order=6, B=2.0, n_scales=3, n_points_per_scale=None):
    """
    Compute needlet coefficients from SH coefficients.

    Following decomposition.tex Eq. 495:
    β_jk = sqrt(λ_jk) * Σ_ℓ b(ℓ/B^j) * Σ_m c_ℓm Y_ℓm(ξ_jk)

    Args:
        sh_coeffs: SH coefficients (X, Y, Z, n_coeffs)
        sh_order: Maximum SH order (default 6)
        B: Scale parameter (default 2.0)
        n_scales: Number of needlet scales (default 3)
        n_points_per_scale: Points per scale (if None, computed from order)

    Returns:
        needlet_coeffs: List of arrays, one per scale
        n_points: List of point counts per scale

    Fixed 2026-10-01. Earlier versions rebuilt the profile with a scipy-based real-SH
    convention that differs from the dipy basis compute_spherical_harmonics_decomposition
    fits with, and (with scipy >= 1.15, sph_harm_y) passed the azimuth where the polar angle
    belongs. Both distorted beta_jk. It now evaluates the fit's own basis at the grid points.
    """
    from dipy.reconst.shm import real_sph_harm   # the basis the SH fit uses

    shape = sh_coeffs.shape[:3]

    # Default: number of points scales with resolution needed at each scale
    if n_points_per_scale is None:
        # Heuristic: more points at finer scales
        n_points_per_scale = [32, 64, 128][:n_scales]

    needlet_coeffs = []
    n_points_list = []

    # For each scale j
    for j in range(n_scales):
        n_pts = n_points_per_scale[j] if j < len(n_points_per_scale) else 64
        n_points_list.append(n_pts)

        # Generate cubature points on sphere (returned as azimuth, colatitude)
        azim_pts, polar_pts = generate_fibonacci_sphere_points(n_pts)

        # Cubature weights (uniform for Fibonacci sphere)
        lambda_jk = 4 * np.pi / n_pts

        # Initialize coefficients for this scale
        beta_j = np.zeros(shape + (n_pts,), dtype=np.float32)

        # Reconstruct signal at cubature points using SH coefficients
        # For each SH order
        coeff_idx = 0
        for ell in [0, 2, 4, 6][:sh_order//2 + 1]:
            # Window function for this ell and scale j
            window_val = needlet_window_function(ell, j, B)

            if window_val > 1e-10:  # Skip if window is negligible
                for m in range(-ell, ell + 1):
                    # Y_ℓm of the fit's basis at all cubature points (colatitude, azimuth)
                    Y_lm_real = np.asarray(real_sph_harm(m, ell, polar_pts, azim_pts), dtype=np.float32)

                    # Accumulate: β_jk += window * c_ℓm * Y_ℓm(ξ_k)
                    beta_j += window_val * sh_coeffs[..., coeff_idx, None] * Y_lm_real

                    coeff_idx += 1
            else:
                coeff_idx += (2 * ell + 1)

        # Apply cubature weight factor
        beta_j *= np.sqrt(lambda_jk)

        needlet_coeffs.append(beta_j)

    return needlet_coeffs, n_points_list

def compute_needlet_entropy_metrics(needlet_coeffs, n_points_list, mask=None):
    """
    Compute entropy-based metrics from needlet coefficients.

    Following decomposition.tex Section 4:
    - H_scale: Scale entropy (Eq. 524)
    - H_pos^(j): Positional entropy at each scale (Eq. 525)
    - γ_j: Positional coherence (Eq. 532)
    - PR_scale, PR_pos^(j): Participation ratios (Eq. 545, 553)

    Args:
        needlet_coeffs: List of needlet coefficient arrays per scale
        n_points_list: List of point counts per scale
        mask: Optional brain mask

    Returns:
        Dictionary with entropy/PR metrics
    """
    n_scales = len(needlet_coeffs)
    shape = needlet_coeffs[0].shape[:3]

    # Compute total needlet energy: E_tot = Σ_j Σ_k |β_jk|^2
    E_tot = np.zeros(shape, dtype=np.float32)
    for beta_j in needlet_coeffs:
        E_tot += np.sum(beta_j**2, axis=-1)

    E_tot_safe = np.maximum(E_tot, 1e-20)

    # Per-scale energies: E_j = Σ_k |β_jk|^2
    E_scales = []
    for beta_j in needlet_coeffs:
        E_j = np.sum(beta_j**2, axis=-1)
        E_scales.append(E_j)

    # Scale distribution: p_j = E_j / E_tot (marginal over scales)
    p_scales = []
    for E_j in E_scales:
        p_j = E_j / E_tot_safe
        p_scales.append(p_j)

    # ===== H_scale: Scale entropy (Eq. 524) =====
    H_scale = np.zeros(shape, dtype=np.float32)
    for p_j in p_scales:
        p_j_safe = np.maximum(p_j, 1e-20)
        # Only add where p_j > 0
        mask_nonzero = p_j > 1e-20
        H_scale[mask_nonzero] += -p_j[mask_nonzero] * np.log(p_j_safe[mask_nonzero])

    # ===== PR_scale: Scale participation ratio (Eq. 545) =====
    sum_p_j_squared = np.zeros(shape, dtype=np.float32)
    for p_j in p_scales:
        sum_p_j_squared += p_j**2
    PR_scale = 1.0 / np.maximum(sum_p_j_squared, 1e-20)

    # ===== Per-scale positional metrics =====
    H_pos_scales = []
    PR_pos_scales = []
    gamma_scales = []
    gamma2_scales = []
    sparsity_scales = []

    for j, (beta_j, n_pts, E_j) in enumerate(zip(needlet_coeffs, n_points_list, E_scales)):
        E_j_safe = np.maximum(E_j, 1e-20)

        # Conditional distribution: p_{k|j} = |β_jk|^2 / E_j (Eq. 508)
        p_k_given_j = beta_j**2 / E_j_safe[..., np.newaxis]

        # H_pos^(j): Positional entropy at scale j (Eq. 525)
        p_k_safe = np.maximum(p_k_given_j, 1e-20)
        H_pos_j = -np.sum(p_k_given_j * np.log(p_k_safe), axis=-1)
        H_pos_scales.append(H_pos_j)

        # PR_pos^(j): Positional participation ratio (Eq. 553)
        sum_p_k_sq = np.sum(p_k_given_j**2, axis=-1)
        PR_pos_j = 1.0 / np.maximum(sum_p_k_sq, 1e-20)
        PR_pos_scales.append(PR_pos_j)

        # γ_j: Positional coherence (Eq. 532)
        # γ_j = 1 - H_pos^(j) / log(N_j)
        max_H_pos = np.log(n_pts)
        gamma_j = 1.0 - H_pos_j / max_H_pos
        gamma_j = np.clip(gamma_j, 0, 1)
        gamma_scales.append(gamma_j)

        # γ₂_j: Rényi-2 positional coherence (robust variant)
        # γ₂_j = 1 - ln(PR_pos^(j)) / ln(K_j)
        # Uses Rényi entropy of order 2: H₂ = -ln(Σp²) = ln(PR)
        # Less sensitive to noisy tail of small coefficients
        gamma2_j = 1.0 - np.log(np.maximum(PR_pos_j, 1.0)) / max_H_pos
        gamma2_j = np.clip(gamma2_j, 0, 1)
        gamma2_scales.append(gamma2_j)

        # S_j: Scale-specific sparsity index (Paper Eq. 571)
        # S_j = (Σ|β_jk|)² / (N_j · Σ|β_jk|²)
        # Smaller = sparser (few dominant coefficients)
        abs_beta = np.abs(beta_j)
        sum_abs = np.sum(abs_beta, axis=-1)
        sum_abs_sq = np.sum(abs_beta**2, axis=-1)
        S_j = (sum_abs**2) / (n_pts * np.maximum(sum_abs_sq, 1e-20))
        sparsity_scales.append(S_j)

    # ===== H_W: Total needlet entropy (Eq. 520) =====
    # H_W = H_scale + Σ_j p_j * H_pos^(j)
    H_W = H_scale.copy()
    for p_j, H_pos_j in zip(p_scales, H_pos_scales):
        H_W += p_j * H_pos_j

    # ===== Weighted averages across scales =====
    # γ_avg = Σ_j p_j * γ_j (overall localization)
    gamma_avg = np.zeros(shape, dtype=np.float32)
    for p_j, gamma_j in zip(p_scales, gamma_scales):
        gamma_avg += p_j * gamma_j

    # γ₂_avg = Σ_j p_j * γ₂_j (Rényi-2 overall localization)
    gamma2_avg = np.zeros(shape, dtype=np.float32)
    for p_j, gamma2_j in zip(p_scales, gamma2_scales):
        gamma2_avg += p_j * gamma2_j

    # PR_pos,avg = Σ_j p_j * PR_pos^(j) (average effective directions)
    PR_pos_avg = np.zeros(shape, dtype=np.float32)
    for p_j, PR_pos_j in zip(p_scales, PR_pos_scales):
        PR_pos_avg += p_j * PR_pos_j

    # H_pos,avg = Σ_j p_j * H_pos^(j) (average positional entropy)
    H_pos_avg = np.zeros(shape, dtype=np.float32)
    for p_j, H_pos_j in zip(p_scales, H_pos_scales):
        H_pos_avg += p_j * H_pos_j

    # Apply mask if provided
    if mask is not None:
        H_scale = H_scale * mask
        PR_scale = PR_scale * mask
        H_W = H_W * mask
        gamma_avg = gamma_avg * mask
        gamma2_avg = gamma2_avg * mask
        PR_pos_avg = PR_pos_avg * mask
        H_pos_avg = H_pos_avg * mask
        for j in range(n_scales):
            H_pos_scales[j] = H_pos_scales[j] * mask
            PR_pos_scales[j] = PR_pos_scales[j] * mask
            gamma_scales[j] = gamma_scales[j] * mask
            gamma2_scales[j] = gamma2_scales[j] * mask
            sparsity_scales[j] = sparsity_scales[j] * mask

    return {
        'H_scale': H_scale,
        'PR_scale': PR_scale,
        'H_W': H_W,  # Total needlet entropy (chain rule: H_W = H_scale + H_pos,avg)
        'H_pos_scales': H_pos_scales,  # List of arrays, one per scale
        'PR_pos_scales': PR_pos_scales,
        'gamma_scales': gamma_scales,
        'gamma_avg': gamma_avg,  # Weighted average positional coherence
        'gamma2_scales': gamma2_scales,  # Rényi-2 positional coherence per scale
        'gamma2_avg': gamma2_avg,  # Weighted average Rényi-2 positional coherence
        'PR_pos_avg': PR_pos_avg,  # Weighted average positional PR
        'H_pos_avg': H_pos_avg,  # Weighted average positional entropy (= H_W - H_scale)
        'sparsity_scales': sparsity_scales,  # Needlet sparsity index per scale
        'p_scales': p_scales  # Scale energy ratios: p_j = E_j / E_tot
    }

def compute_angular_entropy(dwi_data, bvals, bvecs, mask, signal_floor=1e-2, b0_mean_provided=None):
    """
    Compute angular entropy (H_ang) from normalized diffusion signal.

    H_ang = -sum_i p_i log(p_i), where p_i = S'_i / sum_j S'_j

    Args:
        dwi_data: 4D DWI data array
        bvals: B-values array
        bvecs: B-vectors array
        mask: Brain mask
        signal_floor: Minimum signal value (default: 1e-2)
        b0_mean_provided: Optional pre-computed b0 mean (for 3-direction data without b0 volumes)

    Returns:
        H_ang: Angular entropy map
        H_ang_norm: Normalized angular entropy map
    """
    # Get diffusion directions (non-b0 volumes)
    diff_mask = bvals >= 50
    n_diff = np.sum(diff_mask)

    if n_diff < 3:
        raise ValueError("Insufficient diffusion directions for entropy computation")

    # Get or compute b0 mean for normalization
    if b0_mean_provided is not None:
        b0_mean = b0_mean_provided
        if b0_mean.ndim == 3:
            b0_mean = b0_mean[:, :, :, np.newaxis]
    else:
        # Get b0 indices for normalization
        b0_mask = bvals < 50
        if np.sum(b0_mask) == 0:
            raise ValueError("No b0 volumes found for normalization")

        # Compute mean b0
        b0_mean = np.mean(dwi_data[:, :, :, b0_mask], axis=-1, keepdims=True)
    
    # Normalize diffusion signal
    normalized_signal = dwi_data[:, :, :, diff_mask] / (b0_mean + 1e-10)
    
    # Clip to avoid log issues / retain realistic noise floor
    normalized_signal = np.clip(normalized_signal, signal_floor, 1.0)
    
    # Compute probabilities p_i = S'_i / sum_j S'_j
    signal_sum = np.sum(normalized_signal, axis=-1, keepdims=True)
    p_i = normalized_signal / (signal_sum + 1e-10)
    
    # Avoid log(0) by adding small epsilon
    p_i = np.clip(p_i, 1e-10, 1.0)
    
    # Compute entropy: H = -sum_i p_i * log(p_i)
    H_ang = -np.sum(p_i * np.log(p_i), axis=-1)
    
    # Normalized entropy (divide by ln(N))
    H_ang_norm = H_ang / np.log(n_diff)
    
    # Apply mask
    H_ang = H_ang * mask
    H_ang_norm = H_ang_norm * mask
    
    return H_ang, H_ang_norm

SHELL_TOLERANCE = 100

def cluster_bvals_into_shells(bvals):
    """
    Cluster b-values into nominal shells.

    Groups consecutive unique b-values that are within SHELL_TOLERANCE of each other.
    Returns list of (nominal_bval, shell_mask_over_all_volumes).
    """
    diff_bvals = bvals[bvals > 50]
    if len(diff_bvals) == 0:
        return []

    sorted_unique = np.sort(np.unique(diff_bvals))
    shells = []
    current_group = [sorted_unique[0]]
    for bv in sorted_unique[1:]:
        if bv - current_group[-1] < SHELL_TOLERANCE:
            current_group.append(bv)
        else:
            shells.append(current_group)
            current_group = [bv]
    shells.append(current_group)

    result = []
    for group in shells:
        nominal = int(round(np.mean(group) / 50) * 50)
        mask = np.zeros(len(bvals), dtype=bool)
        for bv in group:
            mask |= (bvals == bv)
        result.append((nominal, mask))
    return result

def compute_model_free_means(
    dwi_data,
    bvals,
    b0_mean,
    mask,
    high_bval_threshold=50,
    signal_floor=1e-2,
    low_signal_ratio=1.1
):
    """
    Compute model-free mean signals and ADCs from paper.
    
    Args:
        dwi_data: 4D DWI data array
        bvals: B-values array
        b0_mean: Mean b0 image (3D)
        mask: Brain mask
        high_bval_threshold: Threshold for high b-value (default 50)
    
    Returns:
        Dictionary with:
        - S_iso_geo: Geometric mean signal
        - S_iso_lin: Arithmetic (linear) mean signal
        - ADC_lin: Linear mean ADC = -1/b * ln(<S'>_Ω) (units: mm²/s)
        - ADC_geo: Geometric mean ADC = -1/b * <ln S'>_Ω (units: mm²/s)
        - J_dir: Jensen gap = ln(<S'>_Ω) - <ln S'>_Ω (dimensionless, no 1/b factor)
    """
    # Get high b-value diffusion directions
    diff_mask = bvals >= high_bval_threshold
    if np.sum(diff_mask) == 0:
        raise ValueError("No high b-value volumes found")
    
    # Get highest b-value (use single shell)
    high_bvals = bvals[diff_mask]
    max_bval = np.max(high_bvals)
    # Use only the highest b-value shell
    shell_mask = bvals == max_bval
    n_directions = np.sum(shell_mask)
    
    if n_directions == 0:
        raise ValueError("No volumes at highest b-value")
    
    # Normalize signal: S' = S / S0
    normalized_signal = dwi_data[:, :, :, shell_mask] / (b0_mean[:, :, :, np.newaxis] + 1e-10)
    
    # Clip to avoid log issues and retain a realistic noise floor
    normalized_signal = np.clip(normalized_signal, signal_floor, 1.0)
    
    # Identify voxels that remain at or below the floor across directions (likely out of brain/noisy)
    mean_signal = np.mean(normalized_signal, axis=-1)
    low_signal_mask = mean_signal <= signal_floor * low_signal_ratio
    
    # Arithmetic (linear) mean: <S'>_Ω
    S_prime_lin = np.mean(normalized_signal, axis=-1)  # (X, Y, Z)
    
    # Geometric mean: exp(<ln S'>_Ω) = (∏ S'_i)^(1/N)
    log_S_prime = np.log(normalized_signal)  # (X, Y, Z, N)
    S_prime_geo = np.exp(np.mean(log_S_prime, axis=-1))  # (X, Y, Z)
    
    # Trace-type images: S_iso = S0 * M_p(S')
    S_iso_lin = b0_mean * S_prime_lin
    S_iso_geo = b0_mean * S_prime_geo
    
    # ADC_lin = -1/b * ln(<S'>_Ω)
    ADC_lin = - (1.0 / max_bval) * np.log(S_prime_lin + 1e-10)
    
    # ADC_geo = -1/b * <ln S'>_Ω
    mean_log_S_prime = np.mean(log_S_prime, axis=-1)
    ADC_geo = - (1.0 / max_bval) * mean_log_S_prime
    
    # Jensen gap (dimensionless): J_dir = ln(<S'>_Ω) - <ln S'>_Ω
    # This is computed in normalized signal space (no 1/b factor)
    J_dir = np.log(S_prime_lin + 1e-10) - mean_log_S_prime
    
    # Apply mask
    combined_mask = mask & (~low_signal_mask)
    S_iso_lin = S_iso_lin * combined_mask
    S_iso_geo = S_iso_geo * combined_mask
    ADC_lin = ADC_lin * combined_mask
    ADC_geo = ADC_geo * combined_mask
    J_dir = J_dir * combined_mask
    
    # Clip ADCs to reasonable range
    ADC_lin = np.clip(ADC_lin, 0, 5e-3)  # 0 to 5 mm²/s
    ADC_geo = np.clip(ADC_geo, 0, 5e-3)
    # Jensen gap is dimensionless (in normalized signal space)
    J_dir = np.maximum(J_dir, 0.0)
    
    return {
        'S_iso_geo': S_iso_geo,
        'S_iso_lin': S_iso_lin,
        'ADC_lin': ADC_lin,
        'ADC_geo': ADC_geo,
        'J_dir': J_dir,
        'max_bval': max_bval,
        'n_directions': n_directions,
        'low_signal_mask': low_signal_mask,
        'combined_mask': combined_mask,
        'normalized_signal': normalized_signal,  # For interactive Huber recomputation
        'shell_mask': shell_mask  # For interactive Huber recomputation
    }

def check_sitk():
    """Check if SimpleITK is available."""
    return SIMPLEITK_AVAILABLE

_RUNNING_IN_LINUX = _platform.system() == 'Linux'

def _to_fsl_path(path: Path) -> str:
    """Convert a path to a format FSL can use.

    - On Linux/WSL: resolve and return as-is (already a Linux path)
    - On Windows: convert C:\\Users\\... → /mnt/c/Users/...
    """
    p = str(path.resolve()).replace('\\', '/')
    if not _RUNNING_IN_LINUX and len(p) >= 2 and p[1] == ':':
        drive = p[0].lower()
        return f'/mnt/{drive}{p[2:]}'
    return p

def _run_fsl(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    """Run an FSL command. Uses direct bash on Linux/WSL, or WSL bridge on Windows."""
    if _RUNNING_IN_LINUX:
        full_cmd = ['bash', '-lc', cmd]
    else:
        full_cmd = ['wsl', 'bash', '-lc', cmd]
    logging.info(f"FSL command: {cmd}")
    result = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        logging.error(f"FSL command failed (exit {result.returncode}): {result.stderr}")
        raise RuntimeError(f"FSL command failed: {result.stderr.strip()}")
    if result.stdout.strip():
        logging.info(f"FSL output: {result.stdout.strip()}")
    return result

def check_fsl() -> bool:
    """Check if FSL is available (directly on Linux/WSL, or via WSL bridge on Windows)."""
    try:
        if _RUNNING_IN_LINUX:
            full_cmd = ['bash', '-lc', 'which flirt && which fnirt && which applywarp']
        else:
            full_cmd = ['wsl', 'bash', '-lc', 'which flirt && which fnirt && which applywarp']
        result = subprocess.run(full_cmd, capture_output=True, text=True, timeout=10)
        return result.returncode == 0
    except Exception:
        return False

FSL_AVAILABLE = check_fsl()

def check_fnirt_config() -> bool:
    """Check that FSL's FA_2_FMRIB58_1mm.cnf exists, which the 'standard' FNIRT preset uses.

    Fixed 2026-12-04. The flag below used to be hard-coded False with no check, so a caller using the defaults got
    FLIRT affine only, with one warning, unless it set the flag to True itself (all the paper's analysis scripts do).
    On Windows the check runs through 'wsl -e', so that wsl.exe's own shell does not expand ${FSLDIR} to empty
    before the login shell sets it.
    """
    cmd = 'test -f "${FSLDIR}/etc/flirtsch/FA_2_FMRIB58_1mm.cnf"'
    full_cmd = ['bash', '-lc', cmd] if _RUNNING_IN_LINUX else ['wsl', '-e', 'bash', '-lc', cmd]
    try:
        return subprocess.run(full_cmd, capture_output=True, text=True, timeout=10).returncode == 0
    except Exception:
        return False

FSL_FNIRT_CONFIG_OK = FSL_AVAILABLE and check_fnirt_config()

def _find_fmrib58():
    """FNIRT target template. FSL's template is not redistributed in this repository, so look for
    it at $FMRIB58_FA, then in atlases/ next to this file, then in $FSLDIR/data/standard/."""
    cands = []
    if os.environ.get('FMRIB58_FA'):
        cands.append(Path(os.environ['FMRIB58_FA']))
    cands.append(Path(__file__).parent / 'atlases' / 'FMRIB58_FA_1mm.nii.gz')
    if os.environ.get('FSLDIR'):
        cands.append(Path(os.environ['FSLDIR']) / 'data' / 'standard' / 'FMRIB58_FA_1mm.nii.gz')
    return next((p for p in cands if p.exists()), None)


FMRIB58_FA_PATH = _find_fmrib58()

FNIRT_PRESETS = {
    'standard': {
        'description': 'Standard FA registration (~1-2 min). Uses FSL FA_2_FMRIB58_1mm config.',
        'use_config': True,  # Use --config=FA_2_FMRIB58_1mm (stock FSL parameters)
    },
    'fine': {
        'description': 'Fine registration (~5-15 min). Finer warp resolution and reduced regularization for better deep structure alignment.',
        'use_config': False,
        'params': (
            '--warpres=4,4,4 '
            '--subsamp=8,4,2,2,1 '
            '--miter=5,5,5,5,10 '
            '--infwhm=12,6,2,2,1 '
            '--reffwhm=12,6,2,2,0 '
            '--lambda=300,75,30,10,5 '
            '--estint=1,1,1,0,0 '
            '--applyinmask=1,1,1,1,1 '
            '--applyrefmask=1,1,1,1,1 '
            '--regmod=bending_energy '
            '--intmod=global_linear '
            '--ssqlambda=1'
        ),
    },
}

def register_atlas_to_subject(
    subject_fa_path: Path,
    atlas_fa_path: Path,
    atlas_labels_path: Path,
    output_dir: Path,
    use_nonlinear: bool = True,
    brain_mask_path: Optional[Path] = None,
    fnirt_preset: str = 'standard'
) -> Dict[str, Path]:
    """
    Register atlas to subject space using FSL FLIRT+FNIRT (preferred) or SimpleITK (fallback).

    Pipeline (FSL):
      1. FLIRT: subject FA → FMRIB58_FA_1mm (affine, 12 DOF)
      2. FNIRT: subject FA → FMRIB58_FA_1mm (nonlinear, with brain mask)
      3. invwarp: invert warp field to get MNI → subject
      4. applywarp: warp atlas labels to subject space via inverse warp

    Parameters:
    -----------
    subject_fa_path : Path
        Path to subject's FA map
    atlas_fa_path : Path
        Path to atlas FA template (e.g. JHU ICBM FA)
    atlas_labels_path : Path
        Path to atlas labels
    output_dir : Path
        Directory to save transformed atlas
    use_nonlinear : bool
        If True and FSL is available, use FNIRT nonlinear registration (default True)
    brain_mask_path : Path, optional
        Path to subject brain mask (improves FNIRT by excluding non-brain tissue)
    fnirt_preset : str
        FNIRT parameter preset: 'standard' (~1-2 min) or 'fine' (~5-15 min)

    Returns:
    --------
    dict : Dictionary with paths to registered atlas files and quality metrics
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    registered_fa_path = output_dir / 'jhu_fa_registered.nii.gz'
    registered_labels_path = output_dir / 'jhu_labels_registered.nii.gz'

    # Auto-detect brain mask if not provided (check common locations)
    if brain_mask_path is None:
        processed_dir = subject_fa_path.parent
        candidates = [
            processed_dir / 'brain_mask.nii.gz',
            processed_dir / 'mask.nii.gz',
            processed_dir / 'bet_temp' / 'brain_mask.nii.gz',
            processed_dir / 'nodif_brain_mask.nii.gz',
        ]
        for candidate in candidates:
            if candidate.exists():
                brain_mask_path = candidate
                logging.info(f"Auto-detected brain mask: {brain_mask_path}")
                break

    if fnirt_preset not in FNIRT_PRESETS:
        logging.warning(f"Unknown FNIRT preset '{fnirt_preset}', using 'standard'")
        fnirt_preset = 'standard'

    if FSL_AVAILABLE:
        result = _register_atlas_fsl(
            subject_fa_path, atlas_fa_path, atlas_labels_path,
            output_dir, registered_fa_path, registered_labels_path,
            use_nonlinear, brain_mask_path, fnirt_preset
        )
    elif check_sitk():
        logging.warning("FSL not available, falling back to SimpleITK affine registration")
        result = _register_atlas_sitk(
            subject_fa_path, atlas_fa_path, atlas_labels_path,
            output_dir, registered_fa_path, registered_labels_path
        )
    else:
        raise Exception(
            "No registration backend available. "
            "Install FSL (via WSL) for nonlinear registration, "
            "or SimpleITK (pip install SimpleITK) for affine fallback."
        )

    # Mark this registration with the current pipeline version + preset
    _write_registration_version(output_dir, fnirt_preset)
    return result

def _register_atlas_fsl(
    subject_fa_path: Path,
    atlas_fa_path: Path,
    atlas_labels_path: Path,
    output_dir: Path,
    registered_fa_path: Path,
    registered_labels_path: Path,
    use_nonlinear: bool = True,
    brain_mask_path: Optional[Path] = None,
    fnirt_preset: str = 'standard'
) -> Dict[str, Path]:
    """
    Register atlas to subject using FSL FLIRT + FNIRT.

    Uses the standard FSL/TBSS approach:
      1. FLIRT: subject FA → FMRIB58_FA_1mm (affine, 12 DOF)
      2. FNIRT: subject FA → FMRIB58_FA_1mm (nonlinear, configurable preset)
      3. invwarp: invert warp field to get MNI → subject
      4. applywarp: warp atlas labels to subject space via the inverse warp

    Presets:
      - 'standard': Stock FA_2_FMRIB58_1mm config (~1-2 min)
      - 'fine': Finer warp (4mm), reduced regularization (~5-15 min)
    """

    # Convert paths for FSL
    subj = _to_fsl_path(subject_fa_path)
    labels = _to_fsl_path(atlas_labels_path)
    odir = _to_fsl_path(output_dir)

    # Use FMRIB58_FA_1mm as FNIRT target (matches the config). Stop rather than silently
    # registering to a different template, which would change every region mean.
    if FMRIB58_FA_PATH:
        fnirt_ref = _to_fsl_path(FMRIB58_FA_PATH)
        logging.info("Using FMRIB58_FA_1mm as registration target (matches FNIRT config)")
    else:
        raise FileNotFoundError(
            "FMRIB58_FA_1mm.nii.gz not found. Set FMRIB58_FA to its path, or copy it from "
            "$FSLDIR/data/standard/ into sh_needlet_computation/atlases/.")

    # For warping atlas images back to subject space, use JHU FA
    atlas_fa = _to_fsl_path(atlas_fa_path)

    # Forward direction: subject → MNI
    subj2mni_mat = f'{odir}/subject_to_mni_affine.mat'
    subj2mni_affine_out = f'{odir}/subject_to_mni_affine.nii.gz'
    subj2mni_warp_coef = f'{odir}/subject_to_mni_warp_coef.nii.gz'
    subj2mni_warp_field = f'{odir}/subject_to_mni_warp.nii.gz'

    # Inverse direction: MNI → subject (for warping labels)
    mni2subj_warp_field = f'{odir}/atlas_to_subject_warp.nii.gz'
    mni2subj_mat = f'{odir}/atlas_to_subject_affine.mat'

    fa_out = _to_fsl_path(registered_fa_path)
    labels_out = _to_fsl_path(registered_labels_path)

    # Brain mask for FNIRT (excludes non-brain tissue from cost function)
    mask_arg = ''
    if brain_mask_path and brain_mask_path.exists():
        mask_arg = f'--inmask={_to_fsl_path(brain_mask_path)}'
        logging.info(f"Using brain mask for registration: {brain_mask_path.name}")

    try:
        # Step 1: FLIRT — affine registration (subject FA → FMRIB58/MNI)
        logging.info("FSL FLIRT: affine registration (subject → FMRIB58)...")
        _run_fsl(
            f'flirt -in {subj} -ref {fnirt_ref} '
            f'-omat {subj2mni_mat} -out {subj2mni_affine_out} '
            f'-dof 12 -cost corratio '
            f'-searchrx -90 90 -searchry -90 90 -searchrz -90 90'
        )

        fnirt_succeeded = False
        preset = FNIRT_PRESETS[fnirt_preset]
        can_run_fnirt = use_nonlinear and (not preset.get('use_config') or FSL_FNIRT_CONFIG_OK)

        if use_nonlinear and not can_run_fnirt:
            logging.warning("Skipping FNIRT: FA_2_FMRIB58_1mm config not available, using affine only")
        elif use_nonlinear:
            try:
                # Step 2: FNIRT — nonlinear warp (subject → FMRIB58)
                logging.info(f"FSL FNIRT ({fnirt_preset}): {preset['description']}")
                fnirt_base = (
                    f'fnirt --in={subj} --ref={fnirt_ref} '
                    f'--aff={subj2mni_mat} '
                    f'--cout={subj2mni_warp_coef} --fout={subj2mni_warp_field}'
                )
                if preset.get('use_config'):
                    fnirt_cmd = f'{fnirt_base} --config=FA_2_FMRIB58_1mm {mask_arg}'.strip()
                else:
                    fnirt_cmd = f'{fnirt_base} {preset["params"]} {mask_arg}'.strip()

                _run_fsl(fnirt_cmd, timeout=900)

                # Step 3: Invert warp to get MNI → subject direction
                logging.info("FSL invwarp: computing inverse warp (MNI → subject)...")
                _run_fsl(
                    f'invwarp --warp={subj2mni_warp_coef} --ref={subj} '
                    f'--out={mni2subj_warp_field}'
                )

                # Step 4a: Apply inverse warp to atlas FA (trilinear)
                logging.info("FSL applywarp: warping atlas FA to subject space...")
                _run_fsl(
                    f'applywarp --in={atlas_fa} --ref={subj} '
                    f'--warp={mni2subj_warp_field} --out={fa_out} --interp=trilinear'
                )

                # Step 4b: Apply inverse warp to atlas labels (nearest-neighbor)
                logging.info("FSL applywarp: warping atlas labels to subject space...")
                _run_fsl(
                    f'applywarp --in={labels} --ref={subj} '
                    f'--warp={mni2subj_warp_field} --out={labels_out} --interp=nn'
                )

                transform_path = output_dir / 'atlas_to_subject_warp.nii.gz'
                fnirt_succeeded = True
            except Exception as fnirt_err:
                logging.warning(f"FNIRT nonlinear registration failed, falling back to affine: {fnirt_err}")

        if not use_nonlinear or not fnirt_succeeded:
            # Affine only — invert the affine matrix then apply to labels
            logging.info("FSL: computing inverse affine and applying...")
            _run_fsl(
                f'convert_xfm -omat {mni2subj_mat} -inverse {subj2mni_mat}'
            )
            _run_fsl(
                f'flirt -in {atlas_fa} -ref {subj} -applyxfm -init {mni2subj_mat} '
                f'-out {fa_out} -interp trilinear'
            )
            _run_fsl(
                f'flirt -in {labels} -ref {subj} -applyxfm -init {mni2subj_mat} '
                f'-out {labels_out} -interp nearestneighbour'
            )
            transform_path = output_dir / 'atlas_to_subject_affine.mat'

        # Compute registration quality: correlation between warped atlas FA and subject FA
        quality = _compute_registration_quality(subject_fa_path, registered_fa_path, brain_mask_path)

        logging.info(f"FSL registration complete. Quality (correlation): {quality:.4f}. Output in {output_dir}")

        return {
            'fa': registered_fa_path,
            'labels': registered_labels_path,
            'transform': transform_path,
            'quality': quality,
            'method': 'fnirt' if (use_nonlinear and fnirt_succeeded) else 'flirt',
        }

    except Exception as e:
        logging.error(f"FSL atlas registration failed: {e}")
        raise

def _compute_registration_quality(
    subject_fa_path: Path,
    registered_fa_path: Path,
    brain_mask_path: Optional[Path] = None
) -> float:
    """
    Compute Pearson correlation between subject FA and registered atlas FA
    within the brain mask. Higher = better registration.
    """
    try:
        import nibabel as nib
        subj = np.asarray(nib.load(str(subject_fa_path)).dataobj).flatten()
        reg = np.asarray(nib.load(str(registered_fa_path)).dataobj).flatten()

        if brain_mask_path and brain_mask_path.exists():
            mask = np.asarray(nib.load(str(brain_mask_path)).dataobj).flatten() > 0
        else:
            # Use voxels where both images have signal
            mask = (subj > 0.05) & (reg > 0.05)

        subj_m = subj[mask]
        reg_m = reg[mask]

        if len(subj_m) < 100:
            return 0.0

        corr = np.corrcoef(subj_m, reg_m)[0, 1]
        return float(corr) if np.isfinite(corr) else 0.0
    except Exception as e:
        logging.warning(f"Could not compute registration quality: {e}")
        return 0.0

def _register_atlas_sitk(
    subject_fa_path: Path,
    atlas_fa_path: Path,
    atlas_labels_path: Path,
    output_dir: Path,
    registered_fa_path: Path,
    registered_labels_path: Path
) -> Dict[str, Path]:
    """Fallback: register atlas to subject using SimpleITK affine registration."""

    transform_path = output_dir / 'atlas_to_subject_transform.tfm'

    fixed_img = sitk.ReadImage(str(subject_fa_path))
    moving_img = sitk.ReadImage(str(atlas_fa_path))
    labels_img = sitk.ReadImage(str(atlas_labels_path))

    fixed_img = sitk.Cast(fixed_img, sitk.sitkFloat32)
    moving_img = sitk.Cast(moving_img, sitk.sitkFloat32)

    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.1)
    registration_method.SetInterpolator(sitk.sitkLinear)
    registration_method.SetOptimizerAsGradientDescentLineSearch(
        learningRate=1.0, numberOfIterations=200,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()
    registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    initial_transform = sitk.CenteredTransformInitializer(
        fixed_img, moving_img,
        sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    logging.info("SimpleITK: starting affine atlas registration...")
    final_transform = registration_method.Execute(fixed_img, moving_img)
    logging.info(f"SimpleITK: registration done. Metric: {registration_method.GetMetricValue():.6f}")

    sitk.WriteTransform(final_transform, str(transform_path))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_img)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(final_transform)

    sitk.WriteImage(resampler.Execute(moving_img), str(registered_fa_path))
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    sitk.WriteImage(resampler.Execute(labels_img), str(registered_labels_path))

    logging.info(f"SimpleITK: registered atlas saved to {output_dir}")
    return {
        'fa': registered_fa_path,
        'labels': registered_labels_path,
        'transform': transform_path,
        'method': 'sitk',
    }

_REGISTRATION_VERSION_BASE = "7"

def _make_version_string(fnirt_preset: str = 'standard') -> str:
    return f"{_REGISTRATION_VERSION_BASE}_{fnirt_preset}"

def _write_registration_version(atlas_dir: Path, fnirt_preset: str = 'standard'):
    """Write current registration version + preset marker."""
    version_file = atlas_dir / '.registration_version'
    version_file.write_text(_make_version_string(fnirt_preset))
