"""Mandatory model-free and linear baselines for PairMD evaluation.

Implements:
  1. Static X_0 baseline (zero dynamics).
  2. Calibrated isotropic Gaussian noise baseline (plus CA-CA bond re-projection option).
  3. Vectorized Gaussian Network Model (GNM) and Anisotropic Network Model (ANM) matching ProDy
     formulations (Bakan et al., Bioinformatics 2011) with pure NumPy/SciPy for portability.
  4. Frozen ESMC-300 (layer 23 + structure stream) Ridge regression and 2-layer MLP probes.

Symbols: l residues, d feature width (1,216), n samples.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from dataclasses import dataclass
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor


def _symmetric_eigh(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ascending eigendecomposition in float64, using CUDA if available for speed."""
    if torch.cuda.is_available() and mat.shape[0] >= 128:
        t_mat = torch.from_numpy(mat).to(device="cuda", dtype=torch.float64)
        vals, vecs = torch.linalg.eigh(t_mat)
        return vals.cpu().numpy(), vecs.cpu().numpy()
    return np.linalg.eigh(mat)


def gnm_rmsf(ca_coords: np.ndarray, cutoff: float = 10.0, gamma: float = 1.0) -> np.ndarray:
    """Compute isotropic Gaussian Network Model (GNM) relative per-residue RMSF from C_alpha (l, 3).

    Constructs the l x l Kirchhoff matrix Gamma (Gamma_ij = -gamma for d_ij <= cutoff, i != j;
    Gamma_ii = -sum_{j != i} Gamma_ij) and returns sqrt(diag(Gamma^+)) excluding zero modes.
    """
    if ca_coords.ndim != 2 or ca_coords.shape[1] != 3:
        raise ValueError(f"Expected ca_coords of shape (l, 3); got {ca_coords.shape}")
    l_res = ca_coords.shape[0]
    dists = cdist(ca_coords.astype(np.float64), ca_coords.astype(np.float64))  # (l, l)
    adj = ((dists <= cutoff) & (dists > 0.0)).astype(np.float64)  # (l, l)
    kirchhoff = -gamma * adj
    np.fill_diagonal(kirchhoff, gamma * adj.sum(axis=1))

    eigvals, eigvecs = _symmetric_eigh(kirchhoff)  # ascending eigenvalues
    nonzero = eigvals > 1e-6
    if not np.any(nonzero):
        return np.zeros(l_res, dtype=np.float32)
    inv_vals = 1.0 / eigvals[nonzero]  # (m,)
    vecs = eigvecs[:, nonzero]  # (l, m)
    msf = (vecs ** 2) @ inv_vals  # (l,)
    return np.sqrt(np.maximum(msf, 0.0)).astype(np.float32)


def anm_modes_and_rmsf(
    ca_coords: np.ndarray,
    cutoff: float = 15.0,
    gamma: float = 1.0,
    n_modes: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Anisotropic Network Model (ANM) Hessian, slow modes, and directional RMSF.

    Args:
        ca_coords: C_alpha coordinates, shape (l, 3), Angstroms.
        cutoff: Interaction cutoff in Angstroms (ProDy default: 15.0 A).
        n_modes: Number of slowest non-trivial normal modes to return.

    Returns:
        rmsf: Per-residue ANM RMSF (l,), arbitrary scale proportional to sqrt(k_B T / gamma).
        eigvals: Non-zero slowest eigenvalues (k,).
        eigvecs: Corresponding 3D eigenvectors (k, l, 3).
    """
    if ca_coords.ndim != 2 or ca_coords.shape[1] != 3:
        raise ValueError(f"Expected ca_coords of shape (l, 3); got {ca_coords.shape}")
    coords = ca_coords.astype(np.float64)  # (l, 3)
    l_res = coords.shape[0]
    diff = coords[:, None, :] - coords[None, :, :]  # (l, l, 3)
    dist_sq = (diff ** 2).sum(axis=-1)  # (l, l)
    contact = (dist_sq <= cutoff ** 2) & (dist_sq > 1e-8)  # (l, l)

    # Fully vectorized 3x3 block construction: H_ij = -gamma * (r_ij r_ij^T) / ||r_ij||^2.
    inv_d2 = np.where(contact, -gamma / np.where(contact, dist_sq, 1.0), 0.0)  # (l, l)
    blocks = diff[:, :, :, None] * diff[:, :, None, :] * inv_d2[:, :, None, None]  # (l, l, 3, 3)
    diag_blocks = -blocks.sum(axis=1)  # (l, 3, 3)
    idx = np.arange(l_res)
    blocks[idx, idx] = diag_blocks
    hessian = blocks.transpose(0, 2, 1, 3).reshape(3 * l_res, 3 * l_res)

    eigvals, eigvecs = _symmetric_eigh(hessian)  # (3l,), (3l, 3l)
    nonzero = eigvals > 1e-6
    if not np.any(nonzero):
        return (
            np.zeros(l_res, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((0, l_res, 3), dtype=np.float32),
        )
    vals_nz = eigvals[nonzero]
    vecs_nz = eigvecs[:, nonzero]  # (3l, m)
    vecs_3d = vecs_nz.reshape(l_res, 3, -1)  # (l, 3, m)
    msf = ((vecs_3d ** 2).sum(axis=1)) @ (1.0 / vals_nz)  # (l,)
    k = min(n_modes, len(vals_nz))
    top_modes = vecs_3d[:, :, :k].transpose(2, 0, 1).astype(np.float32)  # (k, l, 3)
    return np.sqrt(np.maximum(msf, 0.0)).astype(np.float32), vals_nz[:k].astype(np.float32), top_modes


def gaussian_jitter_ensemble(
    ca_coords: np.ndarray,
    n_frames: int,
    sigma: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate isotropic Gaussian perturbation baseline ensemble (n_frames, l, 3)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=(n_frames, *ca_coords.shape)).astype(np.float32)
    return ca_coords.astype(np.float32)[None, :, :] + noise


def static_ensemble(ca_coords: np.ndarray, n_frames: int) -> np.ndarray:
    """Zero-dynamics baseline repeating initial coordinates X_0 (n_frames, l, 3)."""
    return np.repeat(ca_coords.astype(np.float32)[None, :, :], repeats=n_frames, axis=0)


@dataclass
class FrozenPLMRidgeProbe:
    """Standardized L2-regularized linear probe on frozen ESMC-300 layer-23 + structure-stream embeddings."""

    alpha: float = 100.0
    model: Pipeline | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> FrozenPLMRidgeProbe:
        # X: (n, d), y: (n,)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model.fit(X.astype(np.float64), y.astype(np.float64))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("FrozenPLMRidgeProbe must be fit before calling predict()")
        return self.model.predict(X.astype(np.float64)).astype(np.float32)


class FrozenPLMMLPProbe(nn.Module):
    """Lightweight 2-layer MLP baseline on frozen ESMC-300 (layer 23 + structure stream)."""

    def __init__(self, in_dim: int = 1216, hidden_dim: int = 256, out_dim: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, X: Tensor) -> Tensor:
        # X: (..., in_dim) -> (..., out_dim)
        return self.net(X.detach().float())
