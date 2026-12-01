"""Tier 3: SE(3)-equivariant rigid backbone frame conditional flow-matching propagator (ITO).

Conditions on static chain-swap equivariant residue embeddings (H_a, H_b) and symmetric pair
features Z_ab computed ONCE by PairConditioner over frozen ESMC-300 (layer 23 + structure stream).
Propagates rigid residue frames T_i = (t_i in R^3, R_i in SO(3)) across arbitrary lag times Delta t:
  - Translation path: linear OT interpolation t_tau = (1 - tau) * t_init + tau * t_target,
    predicting global equivariant velocity v_trans = R_tau @ v_local(s_i).
  - Rotation path: SO(3) geodesic interpolation R_tau = R_init exp(tau log(R_init^T R_target)),
    predicting frame-local angular velocity omega_local in so(3).
  - Relative conditioning on starting frame T_0 uses strictly SE(3)-invariant quantities:
    R_tau_i^T (t_0_i - t_tau_i), so3_log(R_tau_i^T R_0_i), and pairwise distances ||t_0_i - t_0_j||.

Every IPA block and velocity readout runs geometry in float32, guaranteeing exact SE(3) equivariance
and single-pass chain-swap equivariance.

Symbols: b batch size, l total residues, d hidden_dim, h heads, p_q/p_v query/value points.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from ..backbone import PairConditioner, RMSNorm
from ..config import BackboneConfig, Tier3Config
from ..geometry import so3_exp, so3_geodesic, so3_log


def _sinusoidal_embedding(x: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding for scalar flow time tau or log(Delta t): (b,) -> (b, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (b, half)
    emb = torch.cat((args.sin(), args.cos()), dim=-1)  # (b, 2*half)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class InvariantPointAttention(nn.Module):
    """SE(3)-invariant point attention over rigid residue frames T_i = (t_i, R_i) in float32."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int = 8,
        num_query_points: int = 4,
        num_value_points: int = 8,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads for IPA")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_qp = num_query_points
        self.num_vp = num_value_points

        self.q_scalar = nn.Linear(d_model, d_model, bias=False)
        self.k_scalar = nn.Linear(d_model, d_model, bias=False)
        self.v_scalar = nn.Linear(d_model, d_model, bias=False)

        self.q_points = nn.Linear(d_model, num_heads * num_query_points * 3)
        self.k_points = nn.Linear(d_model, num_heads * num_query_points * 3)
        self.v_points = nn.Linear(d_model, num_heads * num_value_points * 3)

        self.pair_bias = nn.Linear(d_pair, num_heads, bias=False)
        self.head_weights = nn.Parameter(torch.zeros(num_heads))

        out_in = d_model + num_heads * d_pair + num_heads * num_value_points * 4
        self.out_proj = nn.Linear(out_in, d_model)

    def forward(
        self,
        s: Tensor,
        Z: Tensor,
        t: Tensor,
        R: Tensor,
        mask: Tensor,
    ) -> Tensor:
        # s: (b, l, d), Z: (b, l, l, d_p), t: (b, l, 3), R: (b, l, 3, 3), mask: (b, l)
        b, l_seq, d = s.shape
        h = self.num_heads
        s_f = s.float()
        Z_f = Z.float()
        t_f = t.float()
        R_f = R.float()

        Q = self.q_scalar(s_f).view(b, l_seq, h, self.head_dim)  # (b, l, h, d_h)
        K = self.k_scalar(s_f).view(b, l_seq, h, self.head_dim)  # (b, l, h, d_h)
        V = self.v_scalar(s_f).view(b, l_seq, h, self.head_dim)  # (b, l, h, d_h)

        qp_loc = self.q_points(s_f).view(b, l_seq, h, self.num_qp, 3)  # (b, l, h, p_q, 3)
        kp_loc = self.k_points(s_f).view(b, l_seq, h, self.num_qp, 3)  # (b, l, h, p_q, 3)
        vp_loc = self.v_points(s_f).view(b, l_seq, h, self.num_vp, 3)  # (b, l, h, p_v, 3)

        # Map local points into global frame: T_i(p) = R_i p + t_i.
        qp_glob = torch.einsum("blcd,blhpd->blhpc", R_f, qp_loc) + t_f[:, :, None, None, :]  # (b, l, h, p_q, 3)
        kp_glob = torch.einsum("blcd,blhpd->blhpc", R_f, kp_loc) + t_f[:, :, None, None, :]  # (b, l, h, p_q, 3)
        vp_glob = torch.einsum("blcd,blhpd->blhpc", R_f, vp_loc) + t_f[:, :, None, None, :]  # (b, l, h, p_v, 3)

        # Scalar + pair + SE(3)-invariant point-distance attention logits.
        w_l = math.sqrt(1.0 / 3.0)
        logits_scalar = torch.einsum("bihd,bjhd->bhij", Q, K) / math.sqrt(self.head_dim)  # (b, h, l, l)
        logits_pair = self.pair_bias(Z_f).permute(0, 3, 1, 2)  # (b, h, l, l)

        pt_diff = qp_glob[:, :, None, :, :, :] - kp_glob[:, None, :, :, :, :]  # (b, l, l, h, p_q, 3)
        pt_sq = (pt_diff ** 2).sum(dim=(-1, -2)).permute(0, 3, 1, 2)  # (b, h, l, l)
        gamma_h = F.softplus(self.head_weights).view(1, h, 1, 1)
        w_c = math.sqrt(2.0 / (9.0 * self.num_qp))
        logits_pts = -0.5 * gamma_h * w_c * pt_sq

        logits = w_l * (logits_scalar + logits_pair + logits_pts)  # (b, h, l, l)
        key_mask = mask[:, None, None, :] | torch.eye(l_seq, device=s.device, dtype=torch.bool)[None, None, :, :]
        logits = logits.masked_fill(~key_mask, -1e4)
        attn = F.softmax(logits, dim=-1)  # (b, h, l, l)

        # Aggregate scalar, pair, and global point values.
        out_scalar = torch.einsum("bhij,bjhd->bihd", attn, V).reshape(b, l_seq, d)  # (b, l, d)
        out_pair = torch.einsum("bhij,bijp->bihp", attn, Z_f).reshape(b, l_seq, h * Z_f.shape[-1])  # (b, l, h*d_p)
        out_pts_glob = torch.einsum("bhij,bjhpc->bihpc", attn, vp_glob)  # (b, l, h, p_v, 3)

        # Map aggregated global points back into residue i's local frame: R_i^T (p - t_i).
        rel_pts = out_pts_glob - t_f[:, :, None, None, :]  # (b, l, h, p_v, 3)
        out_pts_loc = torch.einsum("blcd,blhpc->blhpd", R_f, rel_pts)  # (b, l, h, p_v, 3)
        out_pts_norm = torch.sqrt((out_pts_loc ** 2).sum(dim=-1, keepdim=True) + 1e-8)  # (b, l, h, p_v, 1)
        pts_flat = torch.cat((out_pts_loc, out_pts_norm), dim=-1).reshape(b, l_seq, h * self.num_vp * 4)

        combined = torch.cat((out_scalar, out_pair, pts_flat), dim=-1)
        return self.out_proj(combined) * mask.float().unsqueeze(-1)


class _IPABlock(nn.Module):
    """IPA + AdaLN-Zero time/lag-time conditioning + FFN."""

    def __init__(self, d_model: int, d_pair: int, cfg: Tier3Config) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.ipa = InvariantPointAttention(
            d_model, d_pair, cfg.num_heads, cfg.num_query_points, cfg.num_value_points,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.ada = nn.Linear(d_model, 4 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, s: Tensor, Z: Tensor, cond: Tensor, t: Tensor, R: Tensor, mask: Tensor) -> Tensor:
        # s: (b, l, d), cond: (b, 1, d)
        shift1, scale1, shift2, scale2 = self.ada(cond).chunk(4, dim=-1)
        s_mod = self.norm1(s) * (1.0 + scale1) + shift1
        s = s + self.ipa(s_mod, Z, t, R, mask)
        s_ffn = self.norm2(s) * (1.0 + scale2) + shift2
        s = s + self.ffn(s_ffn)
        return s * mask.float().unsqueeze(-1)


class SE3FramePropagator(nn.Module):
    """Tier 3 SE(3)-equivariant conditional flow-matching ITO propagator."""

    def __init__(
        self,
        backbone_cfg: BackboneConfig | None = None,
        tier3_cfg: Tier3Config | None = None,
    ) -> None:
        super().__init__()
        self.backbone_cfg = backbone_cfg or BackboneConfig()
        self.tier3_cfg = tier3_cfg or Tier3Config()
        d = self.tier3_cfg.hidden_dim
        d_p = self.backbone_cfg.d_pair

        self.conditioner = PairConditioner(self.backbone_cfg)
        self.node_proj = nn.Linear(self.backbone_cfg.d_model + 6, d)  # +6 for invariant relative pose to T_0
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.dist_rbf_centers = nn.Parameter(torch.linspace(0.5, 22.0, 16), requires_grad=False)
        self.pair_proj = nn.Linear(d_p + 16 + 16 + 1, d_p)  # Z_ab + RBF(d_tau) + RBF(d_0) + same_chain
        self.blocks = nn.ModuleList(
            [_IPABlock(d, d_p, self.tier3_cfg) for _ in range(self.tier3_cfg.num_ipa_layers)]
        )
        self.out_norm = RMSNorm(d)
        self.trans_head = nn.Linear(d, 3)
        self.rot_head = nn.Linear(d, 3)

    def condition_pair(
        self,
        lm_a: Tensor,
        struct_a: Tensor,
        mask_a: Tensor,
        lm_b: Tensor | None = None,
        struct_b: Tensor | None = None,
        mask_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute static chain-swap equivariant (H_all, Z_full, mask_all) once per protein/pair."""
        H_a, H_b, Z_ab = self.conditioner(lm_a, struct_a, mask_a, lm_b, struct_b, mask_b)
        b, l_a, _ = H_a.shape
        d_p = self.backbone_cfg.d_pair
        if H_b is None or mask_b is None or Z_ab is None:
            Z_zero = torch.zeros((b, l_a, l_a, d_p), device=H_a.device, dtype=H_a.dtype)
            return H_a, Z_zero, mask_a

        l_b = H_b.shape[1]
        H_all = torch.cat((H_a, H_b), dim=1)  # (b, l_a+l_b, d)
        mask_all = torch.cat((mask_a, mask_b), dim=1)  # (b, l_a+l_b)
        Z_full = torch.zeros((b, l_a + l_b, l_a + l_b, d_p), device=H_a.device, dtype=Z_ab.dtype)
        Z_full[:, :l_a, l_a:] = Z_ab
        Z_full[:, l_a:, :l_a] = Z_ab.transpose(1, 2)
        return H_all, Z_full, mask_all

    def _rbf(self, dist: Tensor) -> Tensor:
        return torch.exp(-0.5 * ((dist.unsqueeze(-1) - self.dist_rbf_centers) / 1.5) ** 2)

    def predict_velocity(
        self,
        t_tau: Tensor,
        R_tau: Tensor,
        t_0: Tensor,
        R_0: Tensor,
        tau: Tensor,
        log_dt: Tensor,
        H_static: Tensor,
        Z_static: Tensor,
        mask: Tensor,
        chain_a_len: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict SE(3)-equivariant translation velocity v_trans (b, l, 3) and frame-local angular
        velocity omega_local (b, l, 3) in float32."""
        b, l_seq, _ = t_tau.shape
        t_tau_f, R_tau_f = t_tau.float(), R_tau.float()
        t_0_f, R_0_f = t_0.float(), R_0.float()

        # Strictly SE(3)-invariant relative pose between current frame T_tau and starting frame T_0.
        rel_t_loc = torch.einsum("blcd,blc->bld", R_tau_f, t_0_f - t_tau_f)  # (b, l, 3)
        rel_rot = so3_log(R_tau_f.transpose(-1, -2) @ R_0_f)  # (b, l, 3)
        rel_pose = torch.cat((rel_t_loc * 0.1, rel_rot), dim=-1)  # (b, l, 6)

        s = self.node_proj(torch.cat((H_static.float(), rel_pose), dim=-1)) * mask.float().unsqueeze(-1)
        cond = self.time_mlp(
            torch.cat(
                (
                    _sinusoidal_embedding(tau, self.tier3_cfg.hidden_dim),
                    _sinusoidal_embedding(log_dt, self.tier3_cfg.hidden_dim),
                ),
                dim=-1,
            )
        ).unsqueeze(1)  # (b, 1, d)

        d_tau = torch.cdist(t_tau_f, t_tau_f)  # (b, l, l)
        d_0 = torch.cdist(t_0_f, t_0_f)  # (b, l, l)
        same_chain = torch.ones((b, l_seq, l_seq, 1), device=t_tau.device, dtype=torch.float32)
        if chain_a_len is not None and 0 < chain_a_len < l_seq:
            same_chain[:, :chain_a_len, chain_a_len:, :] = 0.0
            same_chain[:, chain_a_len:, :chain_a_len, :] = 0.0
        Z_in = self.pair_proj(
            torch.cat((Z_static.float(), self._rbf(d_tau), self._rbf(d_0), same_chain), dim=-1)
        )  # (b, l, l, d_p)

        for block in self.blocks:
            s = block(s, Z_in, cond, t_tau_f, R_tau_f, mask)

        s = self.out_norm(s) * mask.float().unsqueeze(-1)
        v_local = self.trans_head(s)  # (b, l, 3)
        v_trans = torch.einsum("blcd,bld->blc", R_tau_f, v_local) * mask.float().unsqueeze(-1)  # (b, l, 3)
        omega_local = self.rot_head(s) * mask.float().unsqueeze(-1)  # (b, l, 3)
        return v_trans, omega_local

    def flow_matching_loss(
        self,
        t_0: Tensor,
        R_0: Tensor,
        t_1: Tensor,
        R_1: Tensor,
        log_dt: Tensor,
        H_static: Tensor,
        Z_static: Tensor,
        mask: Tensor,
        chain_a_len: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute SE(3) conditional flow-matching loss between frame T_0 and future frame T_1."""
        b = t_0.shape[0]
        tau = torch.rand((b,), device=t_0.device, dtype=torch.float32).clamp(1e-3, 1.0 - 1e-3)
        tau_3 = tau.view(b, 1, 1)

        # Sample slight Gaussian perturbation around T_0 so rollout errors stay in distribution.
        t_start = t_0.float() + 0.15 * torch.randn_like(t_0.float()) * mask.float().unsqueeze(-1)
        t_tau = (1.0 - tau_3) * t_start + tau_3 * t_1.float()  # (b, l, 3)
        v_target = t_1.float() - t_start  # (b, l, 3)

        R_tau = so3_geodesic(R_0.float(), R_1.float(), tau_3)  # (b, l, 3, 3)
        # Geodesic tangent vector in R_tau's local frame is constant along the geodesic:
        omega_target = so3_log(R_0.float().transpose(-1, -2) @ R_1.float())  # (b, l, 3)

        v_pred, omega_pred = self.predict_velocity(
            t_tau, R_tau, t_0, R_0, tau, log_dt, H_static, Z_static, mask, chain_a_len=chain_a_len,
        )

        m = mask.float().unsqueeze(-1)
        denom = m.sum().clamp_min(1.0) * 3.0
        loss_trans = (((v_pred - v_target) ** 2) * m).sum() / denom
        loss_rot = (((omega_pred - omega_target) ** 2) * m).sum() / denom

        # Auxiliary distance preservation on 1-step Euler projection to t=1.
        t_hat_1 = t_tau + (1.0 - tau_3) * v_pred
        d_pred = torch.cdist(t_hat_1, t_hat_1)
        d_true = torch.cdist(t_1.float(), t_1.float())
        p_mask = (mask.unsqueeze(2) & mask.unsqueeze(1) & (d_true < 12.0)).float()
        loss_dist = (((d_pred - d_true) ** 2) * p_mask).sum() / p_mask.sum().clamp_min(1.0)

        total = (
            self.tier3_cfg.trans_loss_weight * loss_trans
            + self.tier3_cfg.rot_loss_weight * loss_rot
            + self.tier3_cfg.aux_dist_weight * loss_dist
        )
        return {"loss": total, "loss_trans": loss_trans, "loss_rot": loss_rot, "loss_dist": loss_dist}

    @torch.inference_mode()
    def sample_step(
        self,
        t_0: Tensor,
        R_0: Tensor,
        log_dt: Tensor,
        H_static: Tensor,
        Z_static: Tensor,
        mask: Tensor,
        ode_steps: int | None = None,
        chain_a_len: int | None = None,
        noise_scale: float = 0.15,
        seed: int = 42,
    ) -> tuple[Tensor, Tensor]:
        """Propagate one macro-stride Delta t via SE(3) Euler ODE integration."""
        steps = ode_steps or self.tier3_cfg.ode_steps
        gen = torch.Generator(device=t_0.device)
        gen.manual_seed(seed)
        t_curr = t_0.float() + noise_scale * torch.randn(
            t_0.shape, generator=gen, device=t_0.device, dtype=torch.float32,
        ) * mask.float().unsqueeze(-1)
        R_curr = R_0.float().clone()
        dt_ode = 1.0 / float(steps)

        for k in range(steps):
            tau = torch.full((t_0.shape[0],), k * dt_ode, device=t_0.device, dtype=torch.float32)
            v_pred, omega_pred = self.predict_velocity(
                t_curr, R_curr, t_0, R_0, tau, log_dt, H_static, Z_static, mask, chain_a_len=chain_a_len,
            )
            t_curr = t_curr + dt_ode * v_pred
            R_curr = R_curr @ so3_exp(dt_ode * omega_pred)
        return t_curr, R_curr
