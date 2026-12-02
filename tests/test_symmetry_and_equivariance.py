"""Exact single-pass chain-swap symmetry and SE(3) equivariance verification across all model tiers."""

from __future__ import annotations

import torch

from pairmd.backbone import PairConditioner
from pairmd.config import BackboneConfig, Tier2Config, Tier3Config
from pairmd.geometry import apply_se3_transform, backbone_frames_from_atoms, random_so3_matrix
from pairmd.models import ConservativeCGMLFF, DynamicalSurrogate, SE3FramePropagator


def _tiny_backbone_cfg() -> BackboneConfig:
    return BackboneConfig(lm_width=32, struct_width=16, d_model=32, d_pair=8, num_layers=2, num_heads=4, dropout=0.0)


def _mock_pair_streams(seed: int = 7) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    lm_a = torch.randn((1, 9, 32), generator=g)
    st_a = torch.randn((1, 9, 16), generator=g)
    m_a = torch.ones((1, 9), dtype=torch.bool)
    lm_b = torch.randn((1, 7, 32), generator=g)
    st_b = torch.randn((1, 7, 16), generator=g)
    m_b = torch.ones((1, 7), dtype=torch.bool)
    return lm_a, st_a, m_a, lm_b, st_b, m_b


def test_pair_conditioner_exact_single_pass_chain_swap() -> None:
    model = PairConditioner(_tiny_backbone_cfg()).eval()
    lm_a, st_a, m_a, lm_b, st_b, m_b = _mock_pair_streams()
    with torch.no_grad():
        H_a, H_b, Z_ab = model(lm_a, st_a, m_a, lm_b, st_b, m_b)
        H_b_sw, H_a_sw, Z_ba = model(lm_b, st_b, m_b, lm_a, st_a, m_a)

    assert H_b is not None and H_a_sw is not None and Z_ab is not None and Z_ba is not None
    assert float((H_a - H_a_sw).abs().max()) <= 1e-5
    assert float((H_b - H_b_sw).abs().max()) <= 1e-5
    assert float((Z_ab - Z_ba.transpose(1, 2)).abs().max()) <= 1e-5


def test_tier1_surrogate_exact_pair_swap_symmetry() -> None:
    model = DynamicalSurrogate(_tiny_backbone_cfg()).eval()
    lm_a, st_a, m_a, lm_b, st_b, m_b = _mock_pair_streams()
    with torch.no_grad():
        o_ab = model(lm_a, st_a, m_a, lm_b, st_b, m_b)
        o_ba = model(lm_b, st_b, m_b, lm_a, st_a, m_a)

    assert float((o_ab["log_rmsf_a"] - o_ba["log_rmsf_b"]).abs().max()) <= 1e-5
    assert float((o_ab["log_rmsf_b"] - o_ba["log_rmsf_a"]).abs().max()) <= 1e-5
    assert float((o_ab["contact_logits"] - o_ba["contact_logits"].transpose(1, 2)).abs().max()) <= 1e-5
    assert float((o_ab["irmsd_q50_log"] - o_ba["irmsd_q50_log"]).abs().max()) <= 1e-5
    assert float((o_ab["fnat_logit"] - o_ba["fnat_logit"]).abs().max()) <= 1e-5
    assert float((o_ab["log10_koff"] - o_ba["log10_koff"]).abs().max()) <= 1e-5


def test_tier2_cg_mlff_se3_invariance_equivariance_and_finite_diff() -> None:
    cfg_b = _tiny_backbone_cfg()
    cfg_t2 = Tier2Config(representation="ca", hidden_dim=32, num_interactions=2, cutoff_angstrom=12.0, num_rbf=12)
    model = ConservativeCGMLFF(cfg_b, cfg_t2).eval()
    lm_a, st_a, m_a, lm_b, st_b, m_b = _mock_pair_streams()
    H_st, m_all = model.condition_pair(lm_a, st_a, m_a, lm_b, st_b, m_b)

    g = torch.Generator().manual_seed(11)
    X = torch.randn((1, 16, 3), generator=g) * 3.5
    rot = random_so3_matrix(g)
    shift = torch.tensor([4.2, -3.1, 2.7])
    X_rot, _ = apply_se3_transform(X, None, rot, shift)

    u1, f1 = model.energy_and_forces(X, H_st, m_all, chain_a_len=9, create_graph=False)
    u2, f2 = model.energy_and_forces(X_rot, H_st, m_all, chain_a_len=9, create_graph=False)

    assert float((u1 - u2).detach().abs().max()) <= 1e-5 * max(1.0, float(u1.detach().abs().max()))
    f1_rot = torch.einsum("ij,blj->bli", rot, f1)
    assert float((f2 - f1_rot).detach().abs().max()) <= 1e-4 * max(1.0, float(f1.detach().abs().max()))

    # Finite-difference check on one coordinate to confirm forces are strictly conservative (-dU/dX).
    eps = 2e-3
    X_p = X.clone()
    X_m = X.clone()
    X_p[0, 3, 1] += eps
    X_m[0, 3, 1] -= eps
    with torch.no_grad():
        fd_force = -(model.energy(X_p, H_st, m_all, chain_a_len=9) - model.energy(X_m, H_st, m_all, chain_a_len=9)) / (2 * eps)
    f_auto = float(f1[0, 3, 1].detach().item())
    f_num = float(fd_force.item())
    assert abs(f_auto - f_num) <= 1e-3 * max(1.0, abs(f_auto))


def test_tier3_se3_propagator_equivariance() -> None:
    cfg_b = _tiny_backbone_cfg()
    cfg_t3 = Tier3Config(hidden_dim=32, num_ipa_layers=2, num_heads=4, num_query_points=2, num_value_points=2)
    model = SE3FramePropagator(cfg_b, cfg_t3).eval()
    lm_a, st_a, m_a, lm_b, st_b, m_b = _mock_pair_streams()
    H_st, Z_st, m_all = model.condition_pair(lm_a, st_a, m_a, lm_b, st_b, m_b)

    g = torch.Generator().manual_seed(19)
    N = torch.randn((1, 16, 3), generator=g) * 4.0
    CA = N + torch.tensor([1.45, 0.0, 0.0])
    C = CA + torch.tensor([0.5, 1.4, 0.0])
    t0, R0 = backbone_frames_from_atoms(N, CA, C)
    t_tau = t0 + 0.4 * torch.randn(t0.shape, generator=g)
    R_tau = R0.clone()
    tau = torch.tensor([0.35])
    log_dt = torch.tensor([1.2])

    rot = random_so3_matrix(g)
    shift = torch.tensor([-6.0, 3.5, 1.9])
    t0_r, R0_r = apply_se3_transform(t0, R0, rot, shift)
    tt_r, Rt_r = apply_se3_transform(t_tau, R_tau, rot, shift)
    assert R0_r is not None and Rt_r is not None

    with torch.no_grad():
        v1, w1 = model.predict_velocity(t_tau, R_tau, t0, R0, tau, log_dt, H_st, Z_st, m_all, chain_a_len=9)
        v2, w2 = model.predict_velocity(tt_r, Rt_r, t0_r, R0_r, tau, log_dt, H_st, Z_st, m_all, chain_a_len=9)

    v1_rot = torch.einsum("ij,blj->bli", rot, v1)
    assert float((v2 - v1_rot).abs().max()) <= 1e-4
    assert float((w2 - w1).abs().max()) <= 1e-4
