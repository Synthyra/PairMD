"""Shared f(a, b) -> y interleaved self- and cross-attention backbone over frozen ESMC-300 embeddings.

Architecture:
  1. Independent per-chain StreamFusion: separate RMSNorm over ESMC-300 layer-23 (960-d) and
     ESMFold2-300 structure stream (256-d), concatenated (1,216-d) and mapped to d_model.
  2. N synchronous interleaved blocks:
       (a) Weight-shared intra-chain self-attention with chain-local RoPE (0..l-1 per chain).
       (b) Weight-shared synchronous (Jacobi) bidirectional cross-attention with NO RoPE and a
           learnable null key-value sink token to prevent interface attention dilution.
       (c) Weight-shared SwiGLU feed-forward network.
  3. Symmetric pair interface tensor Z_ab (b, l_a, l_b, d_pair) satisfying Z_ba = Z_ab^T exactly.

Exact single-pass chain-swap equivariance holds by construction:
  forward(A, B) -> (H_a, H_b, Z_ab)  ==>  forward(B, A) -> (H_b, H_a, Z_ab^T) to <= 1e-5.
Single-chain monomer inputs run through the exact same weights with cross-attention skipped.

Symbols: b batch size, l_a / l_b chain lengths, d trunk width, d_p pair width, h heads, d_h head dim.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from .config import BackboneConfig


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, X: Tensor) -> Tensor:
        # X: (..., dim)
        norm = torch.rsqrt(X.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (X.float() * norm).to(X.dtype) * self.weight


class StreamFusion(nn.Module):
    """Weight-shared per-protein fusion of frozen ESMC-300 layer 23 and structure stream."""

    def __init__(self, lm_width: int, struct_width: int, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.lm_width = lm_width
        self.struct_width = struct_width
        self.lm_norm = RMSNorm(lm_width)
        self.struct_norm = RMSNorm(struct_width)
        self.proj = nn.Sequential(
            nn.Linear(lm_width + struct_width, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, lm_hidden: Tensor, struct_stream: Tensor, mask: Tensor) -> Tensor:
        # lm_hidden: (b, l, 960), struct_stream: (b, l, 256), mask: (b, l) bool
        if lm_hidden.shape[-1] != self.lm_width or struct_stream.shape[-1] != self.struct_width:
            raise ValueError(
                f"Expected widths ({self.lm_width}, {self.struct_width}); got "
                f"({lm_hidden.shape[-1]}, {struct_stream.shape[-1]})"
            )
        rows = mask.unsqueeze(-1)  # (b, l, 1)
        h_lm = self.lm_norm(lm_hidden.detach()).masked_fill(~rows, 0.0)  # (b, l, 960)
        h_st = self.struct_norm(struct_stream.detach()).masked_fill(~rows, 0.0)  # (b, l, 256)
        joined = torch.cat((h_lm, h_st), dim=-1)  # (b, l, 1216)
        out = self.out_norm(self.proj(joined))  # (b, l, d)
        return out.masked_fill(~rows, 0.0)  # (b, l, d)


def _apply_rope(Q: Tensor, K: Tensor) -> tuple[Tensor, Tensor]:
    """Apply chain-local Rotary Positional Embeddings to Q, K of shape (b, h, l, d_h)."""
    l_seq = Q.shape[2]
    d_h = Q.shape[3]
    half = d_h // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=Q.device, dtype=torch.float32) / half))
    pos = torch.arange(l_seq, device=Q.device, dtype=torch.float32)  # (l,)
    freqs = torch.outer(pos, inv_freq)  # (l, d_h/2)
    cos = freqs.cos()[None, None, :, :].to(Q.dtype)  # (1, 1, l, d_h/2)
    sin = freqs.sin()[None, None, :, :].to(Q.dtype)  # (1, 1, l, d_h/2)

    def rotate(T: Tensor) -> Tensor:
        t1, t2 = T[..., :half], T[..., half:]
        return torch.cat((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1)

    return rotate(Q), rotate(K)


class RotarySelfAttention(nn.Module):
    """Intra-chain multi-head self-attention with chain-local RoPE."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0 or (d_model // num_heads) % 2 != 0:
            raise ValueError("d_model must be divisible by num_heads with even head dimension for RoPE")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, X: Tensor, mask: Tensor) -> Tensor:
        # X: (b, l, d), mask: (b, l) bool
        b, l_seq, d = X.shape
        qkv = self.qkv(X).view(b, l_seq, 3, self.num_heads, self.head_dim)  # (b, l, 3, h, d_h)
        Q = qkv[:, :, 0].transpose(1, 2)  # (b, h, l, d_h)
        K = qkv[:, :, 1].transpose(1, 2)  # (b, h, l, d_h)
        V = qkv[:, :, 2].transpose(1, 2)  # (b, h, l, d_h)
        Q, K = _apply_rope(Q, K)

        attn_mask = mask[:, None, None, :]  # (b, 1, 1, l)
        # Keep at least diagonal valid on fully padded rows so softmax never yields NaN.
        eye = torch.eye(l_seq, device=X.device, dtype=torch.bool)[None, None, :, :]
        attn_mask = attn_mask | eye
        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
        )  # (b, h, l, d_h)
        out = out.transpose(1, 2).contiguous().view(b, l_seq, d)  # (b, l, d)
        return self.out(out).masked_fill(~mask.unsqueeze(-1), 0.0)


class NullSinkCrossAttention(nn.Module):
    """Bidirectional inter-chain cross-attention with NO RoPE and a learnable null KV sink."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, use_null_sink: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_null_sink = use_null_sink
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        if use_null_sink:
            self.k_sink = nn.Parameter(torch.zeros(1, num_heads, 1, self.head_dim))
            self.v_sink = nn.Parameter(torch.zeros(1, num_heads, 1, self.head_dim))
            nn.init.normal_(self.k_sink, std=0.02)

    def forward(
        self,
        X_q: Tensor,
        X_kv: Tensor,
        mask_q: Tensor,
        mask_kv: Tensor,
        pair_bias: Tensor | None = None,
    ) -> Tensor:
        # X_q: (b, l_q, d), X_kv: (b, l_k, d), pair_bias: optional (b, h, l_q, l_k)
        b, l_q, d = X_q.shape
        l_k = X_kv.shape[1]
        Q = self.q_proj(X_q).view(b, l_q, self.num_heads, self.head_dim).transpose(1, 2)  # (b, h, l_q, d_h)
        K = self.k_proj(X_kv).view(b, l_k, self.num_heads, self.head_dim).transpose(1, 2)  # (b, h, l_k, d_h)
        V = self.v_proj(X_kv).view(b, l_k, self.num_heads, self.head_dim).transpose(1, 2)  # (b, h, l_k, d_h)

        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (b, h, l_q, l_k)
        if pair_bias is not None:
            logits = logits + pair_bias.to(logits.dtype)
        logits = logits.masked_fill(~mask_kv[:, None, None, :], -1e4)

        if self.use_null_sink:
            sink_logit = torch.matmul(Q, self.k_sink.to(Q.dtype).transpose(-2, -1)) / math.sqrt(self.head_dim)  # (b, h, l_q, 1)
            logits = torch.cat((logits, sink_logit), dim=-1)  # (b, h, l_q, l_k+1)
            V_full = torch.cat((V, self.v_sink.to(V.dtype).expand(b, -1, -1, -1)), dim=2)  # (b, h, l_k+1, d_h)
        else:
            V_full = V

        weights = F.softmax(logits.float(), dim=-1).to(V_full.dtype)  # (b, h, l_q, l_k(+1))
        if self.training and self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout)
        out = torch.matmul(weights, V_full).transpose(1, 2).contiguous().view(b, l_q, d)  # (b, l_q, d)
        return self.out(out).masked_fill(~mask_q.unsqueeze(-1), 0.0)


class SwiGLU(nn.Module):
    """Gated feed-forward block."""

    def __init__(self, d_model: int, hidden_mult: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(d_model * hidden_mult)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: Tensor, mask: Tensor) -> Tensor:
        gate, up = self.w_gate_up(X).chunk(2, dim=-1)
        out = self.w_down(self.dropout(F.silu(gate) * up))
        return out.masked_fill(~mask.unsqueeze(-1), 0.0)


class InterleavedPairBlock(nn.Module):
    """One synchronous SA -> bidirectional CA -> SwiGLU block with exact chain-swap equivariance."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.norm_sa = RMSNorm(cfg.d_model)
        self.self_attn = RotarySelfAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.norm_ca = RMSNorm(cfg.d_model)
        self.cross_attn = NullSinkCrossAttention(cfg.d_model, cfg.num_heads, cfg.dropout, cfg.use_null_sink)
        self.ca_gate = nn.Parameter(torch.full((cfg.d_model,), 0.1))
        self.norm_ffn = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden_mult=2, dropout=cfg.dropout)

    def forward(
        self,
        H_a: Tensor,
        mask_a: Tensor,
        H_b: Tensor | None = None,
        mask_b: Tensor | None = None,
        pair_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        # Step 1: Intra-chain self-attention with shared weights and chain-local RoPE.
        H_a = H_a + self.self_attn(self.norm_sa(H_a), mask_a)
        if H_b is None or mask_b is None:
            H_a = H_a + self.ffn(self.norm_ffn(H_a), mask_a)
            return H_a.masked_fill(~mask_a.unsqueeze(-1), 0.0), None

        H_b = H_b + self.self_attn(self.norm_sa(H_b), mask_b)

        # Step 2: Synchronous (Jacobi) bidirectional cross-attention from identical pre-CA states.
        N_a = self.norm_ca(H_a)  # (b, l_a, d)
        N_b = self.norm_ca(H_b)  # (b, l_b, d)
        bias_ba = None if pair_bias is None else pair_bias.transpose(-2, -1)
        C_a = self.cross_attn(N_a, N_b, mask_a, mask_b, pair_bias=pair_bias)  # (b, l_a, d)
        C_b = self.cross_attn(N_b, N_a, mask_b, mask_a, pair_bias=bias_ba)  # (b, l_b, d)
        gate = torch.tanh(self.ca_gate)  # (d,)
        H_a = (H_a + gate * C_a).masked_fill(~mask_a.unsqueeze(-1), 0.0)
        H_b = (H_b + gate * C_b).masked_fill(~mask_b.unsqueeze(-1), 0.0)

        # Step 3: Shared SwiGLU FFN.
        H_a = (H_a + self.ffn(self.norm_ffn(H_a), mask_a)).masked_fill(~mask_a.unsqueeze(-1), 0.0)
        H_b = (H_b + self.ffn(self.norm_ffn(H_b), mask_b)).masked_fill(~mask_b.unsqueeze(-1), 0.0)
        return H_a, H_b


class PairConditioner(nn.Module):
    """Frozen ESMC-300 (layer 23 + structure stream) -> chain-swap equivariant (H_a, H_b, Z_ab)."""

    def __init__(self, cfg: BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BackboneConfig()
        self.fusion = StreamFusion(self.cfg.lm_width, self.cfg.struct_width, self.cfg.d_model, self.cfg.dropout)
        self.blocks = nn.ModuleList([InterleavedPairBlock(self.cfg) for _ in range(self.cfg.num_layers)])
        self.out_norm = RMSNorm(self.cfg.d_model)
        self.pair_proj = nn.Linear(self.cfg.d_model, self.cfg.d_pair, bias=False)
        self.pair_out = nn.Sequential(
            nn.Linear(3 * self.cfg.d_pair, self.cfg.d_pair),
            nn.SiLU(),
            nn.Linear(self.cfg.d_pair, self.cfg.d_pair),
        )

    def forward(
        self,
        lm_a: Tensor,
        struct_a: Tensor,
        mask_a: Tensor,
        lm_b: Tensor | None = None,
        struct_b: Tensor | None = None,
        mask_b: Tensor | None = None,
        pair_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Compute chain-swap equivariant residue representations and symmetric interface tensor.

        Args:
            lm_a, struct_a, mask_a: Chain A frozen ESMC-300 layer-23 (b, l_a, 960), structure (b, l_a, 256), mask (b, l_a).
            lm_b, struct_b, mask_b: Optional chain B streams of matching batch size b.
            pair_bias: Optional static geometric bias (b, h, l_a, l_b) satisfying bias(B, A) = bias(A, B)^T.

        Returns:
            H_a: (b, l_a, d_model)
            H_b: (b, l_b, d_model) or None for monomers
            Z_ab: Symmetric pair tensor (b, l_a, l_b, d_pair) or None for monomers
        """
        H_a = self.fusion(lm_a, struct_a, mask_a)  # (b, l_a, d)
        H_b = None if (lm_b is None or struct_b is None or mask_b is None) else self.fusion(lm_b, struct_b, mask_b)

        for block in self.blocks:
            H_a, H_b = block(H_a, mask_a, H_b, mask_b, pair_bias=pair_bias)

        H_a = self.out_norm(H_a).masked_fill(~mask_a.unsqueeze(-1), 0.0)  # (b, l_a, d)
        if H_b is None or mask_b is None:
            return H_a, None, None

        H_b = self.out_norm(H_b).masked_fill(~mask_b.unsqueeze(-1), 0.0)  # (b, l_b, d)
        U_a = self.pair_proj(H_a).unsqueeze(2)  # (b, l_a, 1, d_p)
        U_b = self.pair_proj(H_b).unsqueeze(1)  # (b, 1, l_b, d_p)
        # Every feature in pair_feats is symmetric under A <-> B swap (with transpose of axes 1 and 2).
        pair_feats = torch.cat((U_a * U_b, (U_a - U_b).abs(), 0.5 * (U_a + U_b)), dim=-1)  # (b, l_a, l_b, 3*d_p)
        pair_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)  # (b, l_a, l_b)
        Z_ab = self.pair_out(pair_feats).masked_fill(~pair_mask.unsqueeze(-1), 0.0)  # (b, l_a, l_b, d_p)
        return H_a, H_b, Z_ab
