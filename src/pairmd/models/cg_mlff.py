"""Tier 2: Conservative O(3)/SE(3)-equivariant PaiNN CG-MLFF conditioned on frozen ESMC-300 states.

Design principles from literature (CGSchNet, PaiNN, Two-for-One, Fu et al. TMLR 2023):
  1. Static conditioning: PairConditioner runs ONCE per protein/pair to emit (H_a, H_b), which
     remain fixed outside the inner force-evaluation autograd graph.
  2. Strict conservation: predicts total scalar energy U_total(X; H) = U_prior(X) + U_ML(X; H)
     in float32, with conservative forces F = -grad_X U_total(X; H).
  3. Analytical physical priors prevent chain breaking and steric explosion out of distribution:
       - Harmonic intra-chain CA-CA bond prior centered at 3.80 A.
       - Soft 1-3 backbone angle distance bounds [4.5, 7.4] A.
       - Smooth quartic excluded-volume repulsion for non-bonded pairs below 3.80 A.
       - Optional 2-bead mode (representation="ca_sc") adding CA-SC tether and SC-SC repulsion.
  4. Hybrid Force Matching (mdCATH) + Conservative Two-for-One Denoising Score Matching (ATLAS,
     DynaRepo): s_theta(X_noisy, sigma) = -grad_X U_total(X_noisy, sigma).

Symbols: b batch size, n beads (l for ca, 2l for ca_sc), h hidden_dim, r num_rbf.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from ..backbone import PairConditioner
from ..config import BackboneConfig, Tier2Config


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion with cosine cutoff envelope."""

    def __init__(self, num_rbf: int = 24, cutoff: float = 12.0) -> None:
        super().__init__()
        self.cutoff = cutoff
        centers = torch.linspace(0.5, cutoff, num_rbf)
        width = (cutoff - 0.5) / max(num_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 0.5 / (width ** 2)

    def forward(self, dist: Tensor) -> tuple[Tensor, Tensor]:
        # dist: (b, n, n) float32 -> rbf (b, n, n, r), env (b, n, n)
        env = 0.5 * (torch.cos(math.pi * (dist / self.cutoff).clamp(0.0, 1.0)) + 1.0)
        env = env * (dist < self.cutoff).float()
        rbf = torch.exp(-self.gamma * (dist.unsqueeze(-1) - self.centers) ** 2) * env.unsqueeze(-1)
        return rbf, env


class PaiNNInteraction(nn.Module):
    """O(3)-equivariant scalar-vector message passing layer (Schutt et al., ICML 2021)."""

    def __init__(self, hidden_dim: int, num_rbf: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.phi_s = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.rbf_w = nn.Linear(num_rbf, 3 * hidden_dim)
        self.u_vec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_vec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        u_ij: Tensor,
        rbf: Tensor,
        edge_mask: Tensor,
        node_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        # s: (b, n, h), v: (b, n, h, 3), u_ij: (b, n, n, 3), rbf: (b, n, n, r), edge_mask: (b, n, n)
        msg_s = self.phi_s(s)  # (b, n, 3h)
        filt = self.rbf_w(rbf) * edge_mask.float().unsqueeze(-1)  # (b, n, n, 3h)
        # Neighbor j sends message to node i: combine msg_s[b, j] with filt[b, i, j].
        w = filt * msg_s.unsqueeze(1)  # (b, n, n, 3h)
        w_vv, w_s, w_vs = w.chunk(3, dim=-1)  # each (b, n, n, h)

        ds = w_s.sum(dim=2)  # (b, n, h)
        dv_from_v = torch.einsum("bijh,bjhd->bihd", w_vv, v)  # (b, n, h, 3)
        dv_from_u = torch.einsum("bijh,bijd->bihd", w_vs, u_ij)  # (b, n, h, 3)

        s = s + ds
        v = v + dv_from_v + dv_from_u

        # Equivariant local mixing step.
        u_v = self.u_vec(v.transpose(-1, -2)).transpose(-1, -2)  # (b, n, h, 3)
        v_v = self.v_vec(v.transpose(-1, -2)).transpose(-1, -2)  # (b, n, h, 3)
        v_norm = torch.sqrt((v_v ** 2).sum(dim=-1) + 1e-8)  # (b, n, h)
        dot_uv = (u_v * v_v).sum(dim=-1)  # (b, n, h)

        upd = self.update_mlp(torch.cat((s, v_norm), dim=-1))  # (b, n, 3h)
        a_vv, a_sv, a_ss = upd.chunk(3, dim=-1)  # each (b, n, h)
        s = (s + a_ss + a_sv * dot_uv) * node_mask.float().unsqueeze(-1)
        v = (v + a_vv.unsqueeze(-1) * u_v) * node_mask.float().unsqueeze(-1).unsqueeze(-1)
        return s, v


class ConservativeCGMLFF(nn.Module):
    """Tier 2 conservative CG force field conditioned on static PairConditioner embeddings."""

    def __init__(
        self,
        backbone_cfg: BackboneConfig | None = None,
        tier2_cfg: Tier2Config | None = None,
    ) -> None:
        super().__init__()
        self.backbone_cfg = backbone_cfg or BackboneConfig()
        self.tier2_cfg = tier2_cfg or Tier2Config()
        h = self.tier2_cfg.hidden_dim

        self.conditioner = PairConditioner(self.backbone_cfg)
        self.node_init = nn.Sequential(
            nn.Linear(self.backbone_cfg.d_model + 2, h),  # +2 for [bead_type_flag, log_sigma]
            nn.SiLU(),
            nn.Linear(h, h),
        )
        self.rbf = GaussianRBF(self.tier2_cfg.num_rbf, self.tier2_cfg.cutoff_angstrom)
        self.interactions = nn.ModuleList(
            [PaiNNInteraction(h, self.tier2_cfg.num_rbf) for _ in range(self.tier2_cfg.num_interactions)]
        )
        self.energy_head = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.SiLU(),
            nn.Linear(h // 2, 1),
        )
        # Learnable positive prior stiffness (softplus) anchored near physical CG scales.
        self.raw_k_bond = nn.Parameter(torch.tensor(2.0))
        self.raw_k_rep = nn.Parameter(torch.tensor(1.0))

    def condition_pair(
        self,
        lm_a: Tensor,
        struct_a: Tensor,
        mask_a: Tensor,
        lm_b: Tensor | None = None,
        struct_b: Tensor | None = None,
        mask_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run the frozen-ESMC-300 interleaved SA/CA backbone once to get static node states H."""
        H_a, H_b, _ = self.conditioner(lm_a, struct_a, mask_a, lm_b, struct_b, mask_b)
        if H_b is None or mask_b is None:
            return H_a, mask_a
        return torch.cat((H_a, H_b), dim=1), torch.cat((mask_a, mask_b), dim=1)

    def analytical_prior_energy(
        self,
        X: Tensor,
        mask: Tensor,
        chain_a_len: int | None = None,
    ) -> Tensor:
        """Exact E(3)-invariant analytical bonded + 1-3 angle + excluded-volume prior (b,)."""
        X_f = X.float()  # (b, n, 3)
        b, n, _ = X_f.shape
        diff = X_f.unsqueeze(2) - X_f.unsqueeze(1)  # (b, n, n, 3)
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # (b, n, n)

        k_bond = F.softplus(self.raw_k_bond) * 10.0
        k_rep = F.softplus(self.raw_k_rep) * 5.0

        # Consecutive intra-chain CA-CA bonds (target 3.80 A).
        idx = torch.arange(n - 1, device=X.device)
        if self.tier2_cfg.representation == "ca":
            is_bonded = torch.ones(n - 1, device=X.device, dtype=torch.bool)
            if chain_a_len is not None and 0 < chain_a_len < n:
                is_bonded[chain_a_len - 1] = False
            pair_valid = mask[:, :-1] & mask[:, 1:] & is_bonded.unsqueeze(0)  # (b, n-1)
            d_bond = dist[:, idx, idx + 1]  # (b, n-1)
            u_bond = 0.5 * k_bond * (((d_bond - 3.80) ** 2) * pair_valid.float()).sum(dim=-1)  # (b,)

            # Soft 1-3 distance bounds [4.5, 7.4] A.
            if n >= 3:
                idx2 = torch.arange(n - 2, device=X.device)
                is_13 = torch.ones(n - 2, device=X.device, dtype=torch.bool)
                if chain_a_len is not None and 0 < chain_a_len < n:
                    if chain_a_len - 1 < n - 2:
                        is_13[chain_a_len - 1] = False
                    if chain_a_len - 2 >= 0:
                        is_13[chain_a_len - 2] = False
                valid_13 = mask[:, :-2] & mask[:, 2:] & is_13.unsqueeze(0)
                d_13 = dist[:, idx2, idx2 + 2]
                u_13 = 2.0 * ((F.relu(4.5 - d_13) ** 2 + F.relu(d_13 - 7.4) ** 2) * valid_13.float()).sum(dim=-1)
            else:
                u_13 = torch.zeros(b, device=X.device, dtype=torch.float32)

            i_g = torch.arange(n, device=X.device).unsqueeze(1)
            j_g = torch.arange(n, device=X.device).unsqueeze(0)
            non_bonded = (j_g - i_g) >= 2
            if chain_a_len is not None and 0 < chain_a_len < n:
                non_bonded[chain_a_len - 1, chain_a_len] = True
            rep_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & non_bonded.unsqueeze(0)
            u_rep = k_rep * ((F.relu(3.80 - dist) ** 4) * rep_mask.float()).sum(dim=(1, 2))  # (b,)
            return u_bond + u_13 + u_rep

        # 2-bead (CA, SC interleaved per residue: even = CA, odd = SC).
        l_res = n // 2
        ca_idx = 2 * torch.arange(l_res, device=X.device)
        sc_idx = ca_idx + 1
        ca_mask = mask[:, ca_idx]
        sc_mask = mask[:, sc_idx]
        d_ca_sc = dist[:, ca_idx, sc_idx]
        u_tether = 0.5 * k_bond * (((d_ca_sc - 2.20) ** 2) * (ca_mask & sc_mask).float()).sum(dim=-1)
        if l_res >= 2:
            is_bonded = torch.ones(l_res - 1, device=X.device, dtype=torch.bool)
            if chain_a_len is not None and 0 < chain_a_len < l_res:
                is_bonded[chain_a_len - 1] = False
            d_ca_ca = dist[:, ca_idx[:-1], ca_idx[1:]]
            valid_ca = ca_mask[:, :-1] & ca_mask[:, 1:] & is_bonded.unsqueeze(0)
            u_bond = 0.5 * k_bond * (((d_ca_ca - 3.80) ** 2) * valid_ca.float()).sum(dim=-1)
        else:
            u_bond = torch.zeros(b, device=X.device, dtype=torch.float32)
        i_g = torch.arange(n, device=X.device).unsqueeze(1)
        j_g = torch.arange(n, device=X.device).unsqueeze(0)
        non_bonded = (j_g - i_g) >= 2
        rep_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & non_bonded.unsqueeze(0)
        u_rep = k_rep * ((F.relu(3.00 - dist) ** 4) * rep_mask.float()).sum(dim=(1, 2))
        return u_bond + u_tether + u_rep

    def energy(
        self,
        X: Tensor,
        H_static: Tensor,
        mask: Tensor,
        chain_a_len: int | None = None,
        sigma: Tensor | None = None,
        bead_types: Tensor | None = None,
    ) -> Tensor:
        """Compute exact E(3)-invariant scalar potential energy U_total(X; H_static) in float32 (b,)."""
        X_f = X.float()  # (b, n, 3)
        b, n, _ = X_f.shape
        H_f = H_static.float()  # (b, n, d)

        btype = torch.zeros((b, n, 1), device=X.device, dtype=torch.float32) if bead_types is None else bead_types.float().unsqueeze(-1)
        if sigma is None:
            # Clean-manifold limit (FM & Langevin rollout): strictly below dsm_sigma_min (0.05 A).
            log_sig = torch.full((b, n, 1), math.log(0.01), device=X.device, dtype=torch.float32)
        else:
            log_sig = torch.log(sigma.float().clamp_min(1e-4)).view(b, 1, 1).expand(b, n, 1)

        s = self.node_init(torch.cat((H_f, btype, log_sig), dim=-1)) * mask.float().unsqueeze(-1)  # (b, n, h)
        v = torch.zeros((b, n, self.tier2_cfg.hidden_dim, 3), device=X.device, dtype=torch.float32)

        diff = X_f.unsqueeze(1) - X_f.unsqueeze(2)  # r_ij = X_j - X_i, shape (b, n, n, 3)
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # (b, n, n)
        u_ij = diff / dist.unsqueeze(-1).clamp_min(1e-6)  # (b, n, n, 3)
        rbf, env = self.rbf(dist)  # (b, n, n, r), (b, n, n)

        not_self = ~torch.eye(n, device=X.device, dtype=torch.bool).unsqueeze(0)
        edge_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & not_self & (env > 0.0)  # (b, n, n)

        for layer in self.interactions:
            s, v = layer(s, v, u_ij, rbf, edge_mask, mask)

        u_nodes = self.energy_head(s).squeeze(-1) * mask.float()  # (b, n)
        u_ml = u_nodes.sum(dim=-1)  # (b,)
        u_prior = self.analytical_prior_energy(X_f, mask, chain_a_len=chain_a_len)  # (b,)
        return u_prior + u_ml

    def energy_and_forces(
        self,
        X: Tensor,
        H_static: Tensor,
        mask: Tensor,
        chain_a_len: int | None = None,
        sigma: Tensor | None = None,
        bead_types: Tensor | None = None,
        create_graph: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Return conservative energy U (b,) and forces F = -grad_X U (b, n, 3) in float32."""
        X_req = X.float().detach().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            U = self.energy(
                X_req, H_static, mask, chain_a_len=chain_a_len, sigma=sigma, bead_types=bead_types,
            )  # (b,)
            grad_x = torch.autograd.grad(
                U.sum(), X_req, create_graph=create_graph, retain_graph=create_graph,
            )[0]
        F_vec = (-grad_x) * mask.float().unsqueeze(-1)  # (b, n, 3)
        return U, F_vec

    def langevin_rollout(
        self,
        X_0: Tensor,
        H_static: Tensor,
        mask: Tensor,
        n_steps: int = 50,
        step_size: float = 0.005,
        temperature_scale: float = 0.05,
        chain_a_len: int | None = None,
        bead_types: Tensor | None = None,
        save_every: int = 1,
        seed: int = 42,
    ) -> Tensor:
        """Overdamped Langevin CG trajectory rollout returning frames (n_saved, b, n, 3)."""
        gen = torch.Generator(device=X_0.device)
        gen.manual_seed(seed)
        X = X_0.float().detach().clone()
        frames: list[Tensor] = [X.detach().cpu()]
        noise_std = math.sqrt(2.0 * step_size * temperature_scale)

        for step in range(1, n_steps + 1):
            _, F_vec = self.energy_and_forces(
                X, H_static, mask, chain_a_len=chain_a_len, bead_types=bead_types, create_graph=False,
            )
            F_clipped = F_vec.clamp(-50.0, 50.0)
            noise = torch.randn(X.shape, generator=gen, device=X.device, dtype=torch.float32) * noise_std
            X = (X + step_size * F_clipped + noise * mask.float().unsqueeze(-1)).detach()
            if step % save_every == 0:
                frames.append(X.cpu())
        return torch.stack(frames, dim=0)  # (n_saved, b, n, 3)
