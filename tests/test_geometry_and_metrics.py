"""Analytical unit tests for SE(3) frames, SO(3) exp/log, Kabsch, validity checks, and GNM/ANM."""

from __future__ import annotations

import numpy as np
import torch

from pairmd.baselines import anm_modes_and_rmsf, gnm_rmsf
from pairmd.eval import balanced_mcc, binary_classification_metrics
from pairmd.geometry import (
    compute_interface_metrics,
    compute_rmsf,
    kabsch_align,
    physical_validity,
    random_so3_matrix,
    so3_exp,
    so3_log,
)


def test_so3_exp_log_roundtrip() -> None:
    g = torch.Generator().manual_seed(3)
    omega = torch.randn((20, 3), generator=g) * 0.8
    R = so3_exp(omega)
    eye = torch.eye(3).expand_as(R)
    assert float((R.transpose(-1, -2) @ R - eye).abs().max()) <= 1e-5
    assert float((torch.linalg.det(R) - 1.0).abs().max()) <= 1e-5
    omega_back = so3_log(R)
    assert float((omega - omega_back).abs().max()) <= 1e-4


def test_kabsch_recovers_exact_rigid_alignment() -> None:
    g = torch.Generator().manual_seed(5)
    Q = torch.randn((2, 25, 3), generator=g) * 5.0
    rot = random_so3_matrix(g)
    shift = torch.tensor([12.0, -7.5, 3.3])
    P = Q @ rot.T + shift
    aligned = kabsch_align(P, Q)
    assert float((aligned - Q).abs().max()) <= 1e-4


def test_rmsf_and_interface_metrics_and_validity() -> None:
    # Build two clean linear chains separated by 6.0 A with exact 3.80 A CA-CA spacing.
    x = np.arange(10, dtype=np.float32) * 3.80
    chain_a = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)
    chain_b = np.stack([x, np.full_like(x, 6.0), np.zeros_like(x)], axis=-1)
    base = np.concatenate([chain_a, chain_b], axis=0)  # (20, 3)
    traj = np.stack([base, base.copy(), base.copy()], axis=0)

    rmsf = compute_rmsf(traj)
    assert float(rmsf.max()) <= 1e-4

    im = compute_interface_metrics(traj, chain_a_len=10)
    assert im["fnat_mean"] == 1.0
    assert im["irmsd_q50"] <= 1e-4

    pv = physical_validity(traj, chain_a_len=10)
    assert pv["val_ca"] == 1.0
    assert pv["hard_clash_rate"] == 0.0
    assert pv["bond_break_rate"] == 0.0

    # Inject a hard steric clash on frame 1.
    traj_bad = traj.copy()
    traj_bad[1, 10] = traj_bad[1, 0] + np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pv_bad = physical_validity(traj_bad, chain_a_len=10)
    assert pv_bad["hard_clash_rate"] > 0.3
    assert pv_bad["val_ca"] < 0.7


def test_gnm_anm_and_binary_metrics() -> None:
    rng = np.random.default_rng(1)
    coords = np.cumsum(rng.normal(0.0, 1.5, size=(24, 3)), axis=0).astype(np.float32)
    g_rmsf = gnm_rmsf(coords, cutoff=12.0)
    a_rmsf, eigvals, modes = anm_modes_and_rmsf(coords, cutoff=15.0, n_modes=5)
    assert g_rmsf.shape == (24,) and np.all(np.isfinite(g_rmsf))
    assert a_rmsf.shape == (24,) and eigvals.shape[0] <= 5 and modes.shape[1:] == (24, 3)

    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1, 0.3, 0.05])
    m = binary_classification_metrics(y, s)
    assert m["pr_auc"] == 1.0 and m["roc_auc"] == 1.0 and balanced_mcc(y, s) == 1.0
