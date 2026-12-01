"""Standalone frozen ESMC-300 layer-23 (960-d) + ESMFold2-300 structure-stream (256-d) extractor.

Each protein sequence is embedded independently in bfloat16 at full context (up to 2,046 residues).
The 256-d structure stream reproduces ESMFold2-300's LanguageModelShim projection exactly:
  For each hidden state H_k (k = 0..30): P_k = Linear(LayerNorm(H_k))
  S = sum_k softmax(layer_logits)[k] * P_k
Embeddings are cached by SHA-256(canonical_sequence) in HDF5 shards as bfloat16 (stored as uint16
raw bit patterns for universal h5py compatibility).

Symbols: b batch size, l sequence length, n = 31 hidden states (embedding + 30 blocks).
"""

from __future__ import annotations

import hashlib
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from collections.abc import Mapping, Sequence
from pathlib import Path
from torch import Tensor


ESMC_300_REPO = "Synthyra/ESMplusplus_small"
ESMFOLD2_300_REPO = "biohub/ESMFold2-Experimental-Fast-base300M-step1500k"
ESMC_300_LAYER = 23
ESMC_300_WIDTH = 960
STRUCTURAL_WIDTH = 256
MAX_RESIDUES = 2046

STRUCTURAL_TENSOR_MAP = {
    "layer_logits": "base_z_combine",
    "projection.0.weight": "base_z_linear.0.weight",
    "projection.0.bias": "base_z_linear.0.bias",
    "projection.1.weight": "base_z_linear.1.weight",
}


def canonical_sequence(sequence: str) -> str:
    """Normalize a single-letter amino-acid sequence."""
    return "".join(sequence.strip().upper().split())


def sequence_sha256(sequence: str) -> str:
    """Return the deterministic SHA-256 hex digest of a canonical amino-acid sequence."""
    return hashlib.sha256(canonical_sequence(sequence).encode("ascii")).hexdigest()


def _find_cached_snapshot(repo_id: str, cache_dir: str | Path | None) -> Path | None:
    """Return an existing Hugging Face snapshot directory inside cache_dir if present."""
    if cache_dir is None:
        return None
    root = Path(cache_dir)
    folder = f"models--{repo_id.replace('/', '--')}"
    for base in (root / folder / "snapshots", root / "hub" / folder / "snapshots"):
        if base.is_dir():
            snaps = sorted(p for p in base.iterdir() if p.is_dir())
            if snaps:
                return snaps[-1]
    return None


def _load_structural_weights(
    esmfold2_repo: str = ESMFOLD2_300_REPO,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, Tensor]:
    """Load only the four small FP32 structural projection tensors from ESMFold2-300."""
    import json
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors import safe_open

    extracted: dict[str, Tensor] = {}
    local_snap = _find_cached_snapshot(esmfold2_repo, cache_dir)
    if local_snap is not None:
        st_local = sorted(local_snap.glob("*.safetensors"))
        pt_local = sorted(list(local_snap.glob("*.pt")) + list(local_snap.glob("*.bin")))
        idx_local = local_snap / "model.safetensors.index.json"
        if idx_local.is_file():
            weight_map: dict[str, str] = json.loads(idx_local.read_text(encoding="utf-8"))["weight_map"]
            needed: dict[str, list[tuple[str, str]]] = {}
            for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
                matched = [k for k in weight_map if k.endswith(suffix)]
                if matched:
                    needed.setdefault(weight_map[matched[0]], []).append((out_key, matched[0]))
            for shard, pairs in needed.items():
                with safe_open(str(local_snap / shard), framework="pt", device="cpu") as handle:
                    for out_key, tensor_name in pairs:
                        extracted[out_key] = handle.get_tensor(tensor_name).detach().to(torch.float32).to(device)
        elif st_local:
            for shard_path in st_local:
                with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                    all_keys = list(handle.keys())
                    for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
                        if out_key in extracted:
                            continue
                        matched = [k for k in all_keys if k.endswith(suffix)]
                        if matched:
                            extracted[out_key] = handle.get_tensor(matched[0]).detach().to(torch.float32).to(device)
        elif pt_local:
            state = torch.load(str(pt_local[0]), map_location="cpu", weights_only=True)
            if isinstance(state, Mapping) and "model" in state:
                state = state["model"]
            all_keys = list(state.keys())
            for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
                matched = [k for k in all_keys if k.endswith(suffix)]
                if matched:
                    extracted[out_key] = state[matched[0]].detach().to(torch.float32).to(device)
        if set(extracted) == set(STRUCTURAL_TENSOR_MAP):
            for value in extracted.values():
                value.requires_grad_(False)
            return extracted

    cache_arg = None if cache_dir is None else str(cache_dir)
    files = list_repo_files(esmfold2_repo)
    index_files = [f for f in files if f.endswith("model.safetensors.index.json")]

    if index_files:
        idx_path = hf_hub_download(esmfold2_repo, index_files[0], cache_dir=cache_arg)
        weight_map = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
        needed_files: dict[str, list[tuple[str, str]]] = {}
        for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
            matched = [k for k in weight_map if k.endswith(suffix)]
            if not matched:
                raise KeyError(f"Could not find tensor ending with {suffix!r} in {esmfold2_repo}")
            shard = weight_map[matched[0]]
            needed_files.setdefault(shard, []).append((out_key, matched[0]))
        for shard, pairs in needed_files.items():
            shard_path = hf_hub_download(esmfold2_repo, shard, cache_dir=cache_arg)
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                for out_key, tensor_name in pairs:
                    extracted[out_key] = handle.get_tensor(tensor_name).detach().to(torch.float32).to(device)
    else:
        st_files = [f for f in files if f.endswith(".safetensors")]
        pt_files = [f for f in files if f.endswith(".pt") or f.endswith(".bin")]
        if st_files:
            shard_path = hf_hub_download(esmfold2_repo, st_files[0], cache_dir=cache_arg)
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                all_keys = list(handle.keys())
                for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
                    matched = [k for k in all_keys if k.endswith(suffix)]
                    if not matched:
                        raise KeyError(f"Could not find tensor ending with {suffix!r} in {shard_path}")
                    extracted[out_key] = handle.get_tensor(matched[0]).detach().to(torch.float32).to(device)
        elif pt_files:
            pt_path = hf_hub_download(esmfold2_repo, pt_files[0], cache_dir=cache_arg)
            state = torch.load(pt_path, map_location="cpu", weights_only=True)
            if isinstance(state, Mapping) and "model" in state:
                state = state["model"]
            all_keys = list(state.keys())
            for out_key, suffix in STRUCTURAL_TENSOR_MAP.items():
                matched = [k for k in all_keys if k.endswith(suffix)]
                if not matched:
                    raise KeyError(f"Could not find tensor ending with {suffix!r} in {pt_path}")
                extracted[out_key] = state[matched[0]].detach().to(torch.float32).to(device)
        else:
            raise FileNotFoundError(f"No checkpoint weights found in {esmfold2_repo}")

    for value in extracted.values():
        value.requires_grad_(False)
    return extracted


def compute_structure_stream(
    hidden_states: Sequence[Tensor],
    weights: Mapping[str, Tensor],
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Compute the 256-d ESMFold2-300 structure stream from all 31 ESMC-300 hidden states.

    Args:
        hidden_states: Sequence of 31 tensors, each (b, l_tok, 960).
        weights: Dict with keys layer_logits, projection.0.weight, projection.0.bias, projection.1.weight.
    Returns:
        S: Structure stream tensor of shape (b, l_tok, 256) in compute_dtype.
    """
    n_expected = int(weights["layer_logits"].numel())
    if len(hidden_states) != n_expected:
        raise ValueError(f"Expected {n_expected} hidden states for structural mixture; got {len(hidden_states)}")
    norm_w = weights["projection.0.weight"]
    norm_b = weights["projection.0.bias"]
    proj_w = weights["projection.1.weight"]
    projected: list[Tensor] = []
    half = compute_dtype != torch.float32
    for H_k in hidden_states:
        with torch.autocast(H_k.device.type, enabled=half, dtype=compute_dtype if half else torch.bfloat16):
            normed = F.layer_norm(H_k, (H_k.shape[-1],), norm_w, norm_b, 1e-5)  # (b, l_tok, 960)
            projected.append(F.linear(normed, proj_w))  # (b, l_tok, 256)
    stacked = torch.stack(projected, dim=0)  # (31, b, l_tok, 256)
    coeffs = weights["layer_logits"].softmax(0).to(stacked.dtype)  # (31,)
    with torch.autocast(stacked.device.type, enabled=False):
        return torch.einsum("n,nbld->bld", coeffs, stacked)  # (b, l_tok, 256)


class ESMC300StreamExtractor:
    """Frozen ESMC-300 (layer 23 + ESMFold2-300 structure stream) single-protein extractor."""

    def __init__(
        self,
        esmc_repo: str = ESMC_300_REPO,
        esmfold2_repo: str = ESMFOLD2_300_REPO,
        cache_dir: str | Path | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        from transformers import AutoModelForMaskedLM

        self.device = torch.device(device)
        cache_arg = None if cache_dir is None else str(cache_dir)
        local_esmc = _find_cached_snapshot(esmc_repo, cache_dir)
        use_local = local_esmc is not None and any(local_esmc.glob("modeling_*.py"))
        model_source = str(local_esmc) if use_local else esmc_repo
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_source,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            local_files_only=use_local,
        ).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.tokenizer = self.model.tokenizer
        self.struct_weights = _load_structural_weights(esmfold2_repo, cache_dir=cache_arg, device=self.device)

    @torch.inference_mode()
    def embed_sequence(self, sequence: str) -> tuple[Tensor, Tensor]:
        """Embed one protein independently, returning residue-only (layer23 [l, 960], struct [l, 256]) in bf16."""
        seq = canonical_sequence(sequence)
        if len(seq) > MAX_RESIDUES:
            raise ValueError(f"Sequence length {len(seq)} exceeds ESMC-300 max residues {MAX_RESIDUES}")
        tokenized = self.tokenizer(seq, return_tensors="pt")
        input_ids = tokenized["input_ids"].to(self.device)  # (1, l+2)
        attention_mask = tokenized.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # tuple of 31 tensors (1, l+2, 960)
            layer23 = hidden_states[ESMC_300_LAYER][0, 1 : 1 + len(seq)].to(torch.bfloat16)  # (l, 960)
            struct_full = compute_structure_stream(hidden_states, self.struct_weights, compute_dtype=torch.bfloat16)
            struct = struct_full[0, 1 : 1 + len(seq)].to(torch.bfloat16)  # (l, 256)

        assert layer23.shape == (len(seq), ESMC_300_WIDTH)
        assert struct.shape == (len(seq), STRUCTURAL_WIDTH)
        return layer23.cpu(), struct.cpu()


def write_embedding_cache(
    cache_path: Path,
    sequences: Mapping[str, str],
    extractor: ESMC300StreamExtractor,
) -> int:
    """Precompute and store unique sequence embeddings in an HDF5 cache keyed by sequence SHA-256."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with h5py.File(cache_path, "a") as h5:
        for seq_hash, seq in sequences.items():
            if seq_hash in h5:
                continue
            layer23, struct = extractor.embed_sequence(seq)  # (l, 960), (l, 256) bf16
            grp = h5.create_group(seq_hash)
            grp.attrs["length"] = len(seq)
            grp.create_dataset("layer23_u16", data=layer23.view(torch.uint16).numpy(), compression="lzf")
            grp.create_dataset("struct_u16", data=struct.view(torch.uint16).numpy(), compression="lzf")
            written += 1
    return written


def read_cached_embedding(cache_path: Path, seq_hash: str) -> tuple[Tensor, Tensor]:
    """Load precomputed frozen ESMC-300 (layer23 [l, 960], struct [l, 256]) in bfloat16."""
    with h5py.File(cache_path, "r") as h5:
        if seq_hash not in h5:
            raise KeyError(f"Sequence hash {seq_hash} missing from embedding cache {cache_path}")
        grp = h5[seq_hash]
        l23 = torch.from_numpy(np.asarray(grp["layer23_u16"], dtype=np.uint16)).view(torch.bfloat16)
        st = torch.from_numpy(np.asarray(grp["struct_u16"], dtype=np.uint16)).view(torch.bfloat16)
    return l23, st
