"""SE(3) rigid-frame geometry, SO(3) geodesic math, Kabsch alignment, and physical validity metrics.

All geometric calculations run strictly in float32 to avoid bfloat16 coordinate quantization error
and preserve energy conservation and rotational orthogonality.

Symbols: b batch size, f frames, l residues, d coordinate dimension (3).
"""

from __future__ import annotations

import math
import numpy as np
import torch

from torch import Tensor


CA_BOND_MIN_A = 3.50
CA_BOND_MAX_A = 4.19
HARD_CLASH_A = 3.00
SOFT_CLASH_A = 3.50


def backbone_frames_from_atoms(N: Tensor, CA: Tensor, C: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Build right-handed orthonormal SE(3) frames (t, R) from backbone (N, CA, C) coordinates.

    Args:
        N: Backbone nitrogen coordinates, shape (..., l, 3), float32.
        CA: Alpha-carbon coordinates, shape (..., l, 3), float32.
        C: Carbonyl carbon coordinates, shape (..., l, 3), float32.

    Returns:
        t: Frame translations equal to CA, shape (..., l, 3).
        R: Proper rotation matrices in SO(3) with columns [e_1, e_2, e_3], shape (..., l, 3, 3).
    """
    N_f = N.float()  # (..., l, 3)
    CA_f = CA.float()  # (..., l, 3)
    C_f = C.float()  # (..., l, 3)

    v_1 = C_f - CA_f  # (..., l, 3)
    e_1 = v_1 / v_1.norm(dim=-1, keepdim=True).clamp_min(eps)  # (..., l, 3)

    v_2 = N_f - CA_f  # (..., l, 3)
    u_2 = v_2 - (v_2 * e_1).sum(dim=-1, keepdim=True) * e_1  # (..., l, 3)
    e_2 = u_2 / u_2.norm(dim=-1, keepdim=True).clamp_min(eps)  # (..., l, 3)

    e_3 = torch.linalg.cross(e_1, e_2, dim=-1)  # (..., l, 3)
    R = torch.stack((e_1, e_2, e_3), dim=-1)  # (..., l, 3, 3)
    return CA_f, R


def _hat(omega: Tensor) -> Tensor:
    """Map rotation vectors omega (..., 3) to skew-symmetric so(3) matrices (..., 3, 3)."""
    zero = torch.zeros_like(omega[..., 0])
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    row0 = torch.stack((zero, -wz, wy), dim=-1)
    row1 = torch.stack((wz, zero, -wx), dim=-1)
    row2 = torch.stack((-wy, wx, zero), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)  # (..., 3, 3)


def so3_exp(omega: Tensor) -> Tensor:
    """Exponential map so(3) -> SO(3) via Rodrigues formula with stable small-angle series.

    Args:
        omega: Axis-angle rotation vectors, shape (..., 3), float32.

    Returns:
        R: Rotation matrices in SO(3), shape (..., 3, 3).
    """
    omega_f = omega.float()  # (..., 3)
    theta_sq = (omega_f * omega_f).sum(dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)
    theta = torch.sqrt(theta_sq.clamp_min(1e-12))  # (..., 1, 1)
    small = theta_sq < 1e-6

    a_term = torch.where(small, 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0, torch.sin(theta) / theta)
    b_term = torch.where(small, 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0, (1.0 - torch.cos(theta)) / theta_sq.clamp_min(1e-12))

    K = _hat(omega_f)  # (..., 3, 3)
    eye = torch.eye(3, device=omega_f.device, dtype=omega_f.dtype).expand_as(K)
    return eye + a_term * K + b_term * (K @ K)  # (..., 3, 3)


def so3_log(R: Tensor) -> Tensor:
    """Logarithm map SO(3) -> so(3) returning axis-angle vectors (..., 3) in float32."""
    R_f = R.float()  # (..., 3, 3)
    trace = R_f[..., 0, 0] + R_f[..., 1, 1] + R_f[..., 2, 2]  # (...)
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)  # (...)
    theta = torch.acos(cos_theta)  # (...)
    vee = 0.5 * torch.stack(
        (
            R_f[..., 2, 1] - R_f[..., 1, 2],
            R_f[..., 0, 2] - R_f[..., 2, 0],
            R_f[..., 1, 0] - R_f[..., 0, 1],
        ),
        dim=-1,
    )  # (..., 3)
    small = theta < 1e-3
    scale = torch.where(
        small,
        1.0 + (theta * theta) / 6.0 + 7.0 * (theta ** 4) / 360.0,
        theta / torch.sin(theta).clamp_min(1e-7),
    )  # (...)
    return vee * scale.unsqueeze(-1)  # (..., 3)


def so3_geodesic(R_0: Tensor, R_1: Tensor, tau: Tensor) -> Tensor:
    """Geodesic interpolation on SO(3): R(tau) = R_0 exp(tau log(R_0^T R_1))."""
    rel = R_0.float().transpose(-1, -2) @ R_1.float()  # (..., 3, 3)
    omega = so3_log(rel)  # (..., 3)
    return R_0.float() @ so3_exp(tau.float() * omega)  # (..., 3, 3)


def apply_se3_transform(t: Tensor, R: Tensor | None, rot: Tensor, shift: Tensor) -> tuple[Tensor, Tensor | None]:
    """Apply a global SE(3) rigid transform (rot, shift) to translations t and optional frames R.

    Args:
        t: Translations, shape (..., l, 3).
        R: Optional local frames, shape (..., l, 3, 3).
        rot: Global rotation matrix, shape (3, 3) or broadcastable (..., 1, 3, 3).
        shift: Global translation vector, shape (3,) or broadcastable (..., 1, 3).
    """
    t_out = torch.einsum("...ij,...lj->...li", rot, t.float()) + shift.float()
    R_out = None if R is None else torch.einsum("...ij,...ljk->...lik", rot, R.float())
    return t_out, R_out


def kabsch_align(P: Tensor, Q: Tensor, mask: Tensor | None = None) -> Tensor:
    """Align point set P (..., l, 3) onto target Q (..., l, 3) via proper rotation + translation."""
    P_f = P.float()
    Q_f = Q.float()
    if mask is None:
        w = torch.ones(P_f.shape[:-1], device=P_f.device, dtype=torch.float32)  # (..., l)
    else:
        w = mask.float()  # (..., l)
    w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (..., 1)
    p_mean = (P_f * w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum.unsqueeze(-1)  # (..., 1, 3)
    q_mean = (Q_f * w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum.unsqueeze(-1)  # (..., 1, 3)

    P_c = (P_f - p_mean) * w.unsqueeze(-1)  # (..., l, 3)
    Q_c = (Q_f - q_mean) * w.unsqueeze(-1)  # (..., l, 3)

    H = P_c.transpose(-1, -2) @ Q_c  # (..., 3, 3)
    U, _, Vt = torch.linalg.svd(H)  # (..., 3, 3)
    d = torch.sign(torch.linalg.det(Vt.transpose(-1, -2) @ U.transpose(-1, -2)))  # (...)
    corr = torch.eye(3, device=P_f.device, dtype=torch.float32).expand_as(H).clone()
    corr[..., 2, 2] = d
    R = Vt.transpose(-1, -2) @ corr @ U.transpose(-1, -2)  # (..., 3, 3)
    return (P_f - p_mean) @ R.transpose(-1, -2) + q_mean  # (..., l, 3)


def compute_rmsf(ca_traj: np.ndarray) -> np.ndarray:
    """Compute per-residue C_alpha RMSF in Angstroms from trajectory (f, l, 3)."""
    if ca_traj.ndim != 3 or ca_traj.shape[-1] != 3:
        raise ValueError(f"Expected trajectory of shape (f, l, 3); got {ca_traj.shape}")
    X = torch.as_tensor(ca_traj, dtype=torch.float32)  # (f, l, 3)
    ref = X[0:1].expand_as(X)  # (f, l, 3)
    aligned = kabsch_align(X, ref)  # (f, l, 3)
    mean_pos = aligned.mean(dim=0, keepdim=True)  # (1, l, 3)
    # Re-align to trajectory mean structure (standard MD RMSF definition).
    aligned = kabsch_align(aligned, mean_pos.expand_as(aligned))  # (f, l, 3)
    mean_pos = aligned.mean(dim=0, keepdim=True)  # (1, l, 3)
    sq_disp = ((aligned - mean_pos) ** 2).sum(dim=-1)  # (f, l)
    return torch.sqrt(sq_disp.mean(dim=0)).numpy()  # (l,)


def compute_interface_metrics(
    ca_traj: np.ndarray,
    chain_a_len: int,
    ref_ca: np.ndarray | None = None,
    contact_cutoff: float = 8.0,
    interface_cutoff: float = 10.0,
) -> dict[str, np.ndarray | float]:
    """Compute CAPRI-style C_alpha iRMSD(t) and F_nat(t) for a protein-pair trajectory (f, l_a+l_b, 3)."""
    if ca_traj.ndim != 3 or ca_traj.shape[-1] != 3:
        raise ValueError(f"Expected trajectory of shape (f, l, 3); got {ca_traj.shape}")
    l_total = ca_traj.shape[1]
    if not (0 < chain_a_len < l_total):
        raise ValueError(f"chain_a_len={chain_a_len} must satisfy 0 < chain_a_len < {l_total}")

    X = torch.as_tensor(ca_traj, dtype=torch.float32)  # (f, l, 3)
    X_ref = X[0] if ref_ca is None else torch.as_tensor(ref_ca, dtype=torch.float32)  # (l, 3)

    d_ref = torch.cdist(X_ref[:chain_a_len], X_ref[chain_a_len:])  # (l_a, l_b)
    native_contacts = d_ref <= contact_cutoff  # (l_a, l_b)
    n_native = int(native_contacts.sum().item())

    iface_a = (d_ref <= interface_cutoff).any(dim=1)  # (l_a,)
    iface_b = (d_ref <= interface_cutoff).any(dim=0)  # (l_b,)
    iface_mask = torch.cat((iface_a, iface_b), dim=0)  # (l,)
    if int(iface_mask.sum().item()) < 3:
        iface_mask = torch.ones(l_total, dtype=torch.bool)

    d_traj = torch.cdist(X[:, :chain_a_len], X[:, chain_a_len:])  # (f, l_a, l_b)
    if n_native > 0:
        preserved = (d_traj <= contact_cutoff) & native_contacts.unsqueeze(0)  # (f, l_a, l_b)
        fnat_t = (preserved.sum(dim=(1, 2)).float() / float(n_native)).numpy()  # (f,)
    else:
        fnat_t = np.zeros(X.shape[0], dtype=np.float32)

    X_iface = X[:, iface_mask]  # (f, l_iface, 3)
    ref_iface = X_ref[iface_mask].unsqueeze(0).expand_as(X_iface)  # (f, l_iface, 3)
    aligned = kabsch_align(X_iface, ref_iface)  # (f, l_iface, 3)
    irmsd_t = torch.sqrt(((aligned - ref_iface) ** 2).sum(dim=-1).mean(dim=-1)).numpy()  # (f,)

    return {
        "n_native_contacts": n_native,
        "fnat_t": fnat_t,
        "irmsd_t": irmsd_t,
        "fnat_mean": float(np.mean(fnat_t)),
        "irmsd_q50": float(np.quantile(irmsd_t, 0.50)),
        "irmsd_q90": float(np.quantile(irmsd_t, 0.90)),
    }


def physical_validity(
    ca_frames: np.ndarray,
    chain_a_len: int | None = None,
    n_frames: np.ndarray | None = None,
    c_frames: np.ndarray | None = None,
    sc_frames: np.ndarray | None = None,
) -> dict[str, float]:
    """Audit steric clashes, consecutive CA-CA bond integrity, VAL-CA, and optional L-chirality.

    Args:
        ca_frames: C_alpha coordinates, shape (f, l, 3), Angstroms.
        chain_a_len: If provided, excludes the inter-chain break between chain_a_len-1 and chain_a_len.
        n_frames, c_frames, sc_frames: Optional backbone N, C and sidechain centroid coordinates (f, l, 3).
    """
    X = torch.as_tensor(ca_frames, dtype=torch.float32)  # (f, l, 3)
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError(f"Expected ca_frames of shape (f, l, 3); got {X.shape}")
    f, l, _ = X.shape
    finite_frame = torch.isfinite(X).all(dim=(1, 2))  # (f,)
    blowup_rate = float((~finite_frame).float().mean().item())

    X_clean = torch.nan_to_num(X, nan=0.0, posinf=1e4, neginf=-1e4)
    dists = torch.cdist(X_clean, X_clean)  # (f, l, l)

    # Bond mask for consecutive intra-chain residues.
    idx = torch.arange(l - 1)
    bond_valid_idx = idx != (chain_a_len - 1) if chain_a_len is not None else torch.ones(l - 1, dtype=torch.bool)
    bond_lengths = dists[:, idx[bond_valid_idx], idx[bond_valid_idx] + 1]  # (f, l_bonds)
    bond_bad = (bond_lengths < CA_BOND_MIN_A) | (bond_lengths > CA_BOND_MAX_A)  # (f, l_bonds)
    frame_has_bond_break = bond_bad.any(dim=1) | (~finite_frame)  # (f,)

    # Non-consecutive pairs (|i - j| >= 2, plus all inter-chain pairs).
    i_grid = torch.arange(l).unsqueeze(1)
    j_grid = torch.arange(l).unsqueeze(0)
    non_consec = (j_grid - i_grid) >= 2
    if chain_a_len is not None:
        # Inter-chain pair (chain_a_len - 1, chain_a_len) is also non-bonded.
        non_consec[chain_a_len - 1, chain_a_len] = True

    pair_dists = dists[:, non_consec]  # (f, n_pairs)
    frame_has_hard_clash = (pair_dists < HARD_CLASH_A).any(dim=1) | (~finite_frame)  # (f,)
    frame_has_soft_clash = (pair_dists < SOFT_CLASH_A).any(dim=1) | (~finite_frame)  # (f,)
    val_ca = (~frame_has_hard_clash) & (~frame_has_bond_break)  # (f,)

    # Radius of gyration explosion check relative to frame 0.
    rg = torch.sqrt(((X_clean - X_clean.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=1))  # (f,)
    rg0 = rg[0].clamp_min(1.0)
    rg_blowup = (rg > 2.5 * rg0) | (rg < 0.4 * rg0) | (~finite_frame)

    validity: dict[str, float] = {
        "val_ca": float(val_ca.float().mean().item()),
        "hard_clash_rate": float(frame_has_hard_clash.float().mean().item()),
        "soft_clash_rate": float(frame_has_soft_clash.float().mean().item()),
        "bond_break_rate": float(frame_has_bond_break.float().mean().item()),
        "blowup_rate": float(max(blowup_rate, float(rg_blowup.float().mean().item()))),
    }

    if n_frames is not None and c_frames is not None and sc_frames is not None:
        N_t = torch.as_tensor(n_frames, dtype=torch.float32)  # (f, l, 3)
        C_t = torch.as_tensor(c_frames, dtype=torch.float32)  # (f, l, 3)
        SC_t = torch.as_tensor(sc_frames, dtype=torch.float32)  # (f, l, 3)
        v_sc = SC_t - X_clean  # (f, l, 3)
        has_sc = v_sc.norm(dim=-1) > 0.3  # exclude Glycine where SC == CA
        if bool(has_sc.any().item()):
            # Signed volume det([N - CA, C - CA, SC - CA]); L-amino acids have consistent negative sign.
            v_n = N_t - X_clean
            v_c = C_t - X_clean
            signed_vol = (torch.linalg.cross(v_n, v_c, dim=-1) * v_sc).sum(dim=-1)  # (f, l)
            # In standard right-handed Cartesian PDB coords, (N-CA) x (C-CA) points opposite CB/SC for L-aa.
            l_chiral = signed_vol[has_sc] < 0.0
            validity["l_chirality_rate"] = float(l_chiral.float().mean().item())
    return validity


def random_so3_matrix(generator: torch.Generator | None = None) -> Tensor:
    """Sample a uniform random proper rotation matrix R in SO(3) via QR decomposition."""
    mat = torch.randn((3, 3), generator=generator, dtype=torch.float32)
    Q, R_qr = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(R_qr))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    Q = Q * diag_sign.unsqueeze(0)
    if float(torch.linalg.det(Q).item()) < 0.0:
        Q[:, 0] = -Q[:, 0]
    assert math.isclose(float(torch.linalg.det(Q).item()), 1.0, abs_tol=1e-4)
    return Q
