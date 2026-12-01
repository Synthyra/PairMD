"""Tier 1: Fast dynamical summary and binding kinetics surrogate on frozen ESMC-300 embeddings.

Directly predicts per-residue flexibility (log RMSF), pairwise contact persistence probabilities,
complex trajectory summaries (iRMSD quantiles q50/q90, mean native contact retention F_nat), and
binding kinetics/affinity (log10 k_off, ddG) with exact single-pass pair-order symmetry.

For small-N kinetics targets (SKEMPI 2.0), a decoupled linear/MLP anchor is combined with a
zero-initialized symmetric cross-attention residual head so the deep interface head must earn its
contribution on validation without overfitting complex identities.

Symbols: b batch size, l_a / l_b chain lengths, d trunk width, d_p pair width.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from torch import Tensor

from ..backbone import PairConditioner
from ..config import BackboneConfig


class _AttentionPool(nn.Module):
    """Masked attention + mean pooling over a chain's residue representations (b, l, d) -> (b, 2d)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, H: Tensor, mask: Tensor) -> Tensor:
        # H: (b, l, d), mask: (b, l) bool
        mask_f = mask.float().unsqueeze(-1)  # (b, l, 1)
        mean_pool = (H * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)  # (b, d)
        logits = self.attn(H).masked_fill(~mask.unsqueeze(-1), -1e4)  # (b, l, 1)
        weights = torch.softmax(logits.float(), dim=1).to(H.dtype)  # (b, l, 1)
        attn_pool = (H * weights).sum(dim=1)  # (b, d)
        return torch.cat((mean_pool, attn_pool), dim=-1)  # (b, 2d)


class DynamicalSurrogate(nn.Module):
    """Tier 1 f(a, b) -> y surrogate for monomer/pair RMSF, contact persistence, iRMSD, F_nat, and k_off."""

    def __init__(self, cfg: BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BackboneConfig()
        d = self.cfg.d_model
        d_p = self.cfg.d_pair

        self.backbone = PairConditioner(self.cfg)
        self.rmsf_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        self.contact_head = nn.Sequential(
            nn.Linear(d_p, d_p),
            nn.SiLU(),
            nn.Linear(d_p, 1),
        )
        self.chain_pool = _AttentionPool(d)

        # Pair scalar readout: symmetric combination [0.5*(p_a + p_b), |p_a - p_b|, p_a * p_b, z_pool]
        pair_in = 3 * (2 * d) + d_p
        self.complex_summary_head = nn.Sequential(
            nn.LayerNorm(pair_in),
            nn.Linear(pair_in, d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 3),  # [log_irmsd_q50, log_irmsd_q90, logit_fnat_mean]
        )

        # Decoupled kinetics/affinity anchor + zero-initialized residual delta head.
        raw_dim = self.cfg.lm_width + self.cfg.struct_width
        self.kinetics_anchor = nn.Sequential(
            nn.LayerNorm(3 * raw_dim),
            nn.Linear(3 * raw_dim, 128),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(128, 2),  # [log10_koff, ddg_or_pkd]
        )
        self.kinetics_residual = nn.Sequential(
            nn.LayerNorm(pair_in),
            nn.Linear(pair_in, d // 2),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d // 2, 2),
        )
        nn.init.zeros_(self.kinetics_residual[-1].weight)
        nn.init.zeros_(self.kinetics_residual[-1].bias)

    @staticmethod
    def _symmetric_pair_vector(p_a: Tensor, p_b: Tensor) -> Tensor:
        """Combine chain embeddings symmetrically: invariant under A <-> B swap."""
        return torch.cat((0.5 * (p_a + p_b), (p_a - p_b).abs(), p_a * p_b), dim=-1)

    def forward(
        self,
        lm_a: Tensor,
        struct_a: Tensor,
        mask_a: Tensor,
        lm_b: Tensor | None = None,
        struct_b: Tensor | None = None,
        mask_b: Tensor | None = None,
        pair_bias: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run Tier 1 surrogate on monomers or protein pairs.

        Returns a dictionary containing:
            log_rmsf_a: (b, l_a) predicted log(RMSF + eps) for chain A
            log_rmsf_b: (b, l_b) when chain B is provided
            contact_logits: (b, l_a, l_b) inter-chain equilibrium contact persistence logits
            irmsd_q50_log, irmsd_q90_log, fnat_logit: (b,) complex trajectory summaries
            log10_koff, affinity_pred: (b,) kinetics and affinity predictions
        """
        H_a, H_b, Z_ab = self.backbone(
            lm_a, struct_a, mask_a, lm_b, struct_b, mask_b, pair_bias=pair_bias,
        )
        out: dict[str, Tensor] = {
            "log_rmsf_a": self.rmsf_head(H_a).squeeze(-1).masked_fill(~mask_a, 0.0),  # (b, l_a)
        }
        if H_b is None or mask_b is None or Z_ab is None or lm_b is None or struct_b is None:
            return out

        out["log_rmsf_b"] = self.rmsf_head(H_b).squeeze(-1).masked_fill(~mask_b, 0.0)  # (b, l_b)
        pair_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)  # (b, l_a, l_b)
        out["contact_logits"] = self.contact_head(Z_ab).squeeze(-1).masked_fill(~pair_mask, 0.0)  # (b, l_a, l_b)

        p_a = self.chain_pool(H_a, mask_a)  # (b, 2d)
        p_b = self.chain_pool(H_b, mask_b)  # (b, 2d)
        pair_denom = pair_mask.float().sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(-1)  # (b, 1)
        z_pool = Z_ab.masked_fill(~pair_mask.unsqueeze(-1), 0.0).sum(dim=(1, 2)) / pair_denom  # (b, d_p)
        pair_vec = torch.cat((self._symmetric_pair_vector(p_a, p_b), z_pool), dim=-1)  # (b, 6d + d_p)

        summary = self.complex_summary_head(pair_vec)  # (b, 3)
        out["irmsd_q50_log"] = summary[:, 0]
        out["irmsd_q90_log"] = summary[:, 1]
        out["fnat_logit"] = summary[:, 2]

        # Frozen raw pooled anchor for kinetics/affinity regularization.
        raw_a = torch.cat((lm_a.detach().float(), struct_a.detach().float()), dim=-1)  # (b, l_a, 1216)
        raw_b = torch.cat((lm_b.detach().float(), struct_b.detach().float()), dim=-1)  # (b, l_b, 1216)
        m_a = mask_a.float().unsqueeze(-1)
        m_b = mask_b.float().unsqueeze(-1)
        pool_raw_a = (raw_a * m_a).sum(dim=1) / m_a.sum(dim=1).clamp_min(1.0)  # (b, 1216)
        pool_raw_b = (raw_b * m_b).sum(dim=1) / m_b.sum(dim=1).clamp_min(1.0)  # (b, 1216)
        raw_pair = self._symmetric_pair_vector(pool_raw_a, pool_raw_b)  # (b, 3648)

        kin = self.kinetics_anchor(raw_pair) + self.kinetics_residual(pair_vec.float())  # (b, 2)
        out["log10_koff"] = kin[:, 0]
        out["affinity_pred"] = kin[:, 1]
        return out
