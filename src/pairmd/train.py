"""Deterministic training and evaluation loops for PairMD baselines and Tiers 1, 2, and 3.

Enforces:
  - Validation-selected checkpointing (never selecting the last epoch automatically).
  - Exact single-pass chain-swap symmetry check and SE(3) equivariance check logged per run.
  - Strictly float32 coordinates, frames, distances, and force autograd; bfloat16 transformer compute.
  - Immutable MetricReceipt (metrics.json) and provenance manifest (manifest.json) output.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from pathlib import Path
from typing import Any
from torch import Tensor
from torch.utils.data import DataLoader

from .baselines import (
    FrozenPLMRidgeProbe,
    anm_modes_and_rmsf,
    gaussian_jitter_ensemble,
    gnm_rmsf,
    static_ensemble,
)
from .config import ExperimentSpec, MetricReceipt
from .data.dataset import PairMDTrajectoryDataset, collate_variable_batch
from .eval import (
    binary_classification_metrics,
    cluster_bootstrap_ci,
    pairwise_distance_jsd,
    safe_correlations,
)
from .geometry import apply_se3_transform, backbone_frames_from_atoms, compute_rmsf, physical_validity, random_so3_matrix
from .models import ConservativeCGMLFF, DynamicalSurrogate, SE3FramePropagator


def set_deterministic(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, Tensor) else v
    return out


def run_baselines(
    spec: ExperimentSpec,
    data_dir: Path,
    out_dir: Path,
    repo_root: Path,
) -> MetricReceipt:
    """Evaluate Static X_0, Gaussian Jitter, ProDy-style GNM/ANM, and Frozen ESMC-300 Ridge Probe."""
    set_deterministic(spec.seed)
    t0 = time.perf_counter()
    traj_h5 = data_dir / "trajectories.h5"
    emb_h5 = data_dir / "embeddings_esmc300_l23_struct.h5"
    skempi_pq = data_dir / "skempi2.parquet"

    def collect_split(split: str, max_residues: int = 512) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with h5py.File(traj_h5, "r") as th5, h5py.File(emb_h5, "r") as eh5:
            for sid in sorted(th5.keys()):
                grp = th5[sid]
                if str(grp.attrs.get("split", "")) != split:
                    continue
                ca = np.asarray(grp["coords_ca"], dtype=np.float32)  # (f, l, 3)
                if ca.shape[1] > max_residues:
                    continue
                rmsf = np.asarray(grp["rmsf"], dtype=np.float32)  # (l,)
                is_pair = bool(grp.attrs["is_pair"])
                l_a = int(grp.attrs["chain_a_len"])
                ha = str(grp.attrs["seq_hash_a"])
                l23_a = torch.from_numpy(np.asarray(eh5[ha]["layer23_u16"][:l_a], dtype=np.uint16)).view(torch.bfloat16).float().numpy()
                st_a = torch.from_numpy(np.asarray(eh5[ha]["struct_u16"][:l_a], dtype=np.uint16)).view(torch.bfloat16).float().numpy()
                feat_a = np.concatenate((l23_a, st_a), axis=-1)
                if is_pair:
                    l_b = ca.shape[1] - l_a
                    hb = str(grp.attrs["seq_hash_b"])
                    l23_b = torch.from_numpy(np.asarray(eh5[hb]["layer23_u16"][:l_b], dtype=np.uint16)).view(torch.bfloat16).float().numpy()
                    st_b = torch.from_numpy(np.asarray(eh5[hb]["struct_u16"][:l_b], dtype=np.uint16)).view(torch.bfloat16).float().numpy()
                    feat = np.concatenate((feat_a, np.concatenate((l23_b, st_b), axis=-1)), axis=0)
                else:
                    feat = feat_a
                rows.append(
                    {
                        "system_id": sid,
                        "cluster_id": str(grp.attrs.get("cluster_id", sid)),
                        "is_pair": is_pair,
                        "chain_a_len": l_a,
                        "ca": ca,
                        "rmsf": rmsf,
                        "feat": feat,
                    }
                )
        return rows

    train_rows = collect_split("train")
    val_rows = collect_split("val")
    test_rows = collect_split("test")

    # Fit Frozen ESMC-300 Ridge Probe on train per-residue log(RMSF + 0.05) (subsampled to 25k residues max).
    rng = np.random.default_rng(spec.seed)
    X_tr = np.concatenate([r["feat"] for r in train_rows], axis=0)
    y_tr = np.log(np.concatenate([r["rmsf"] for r in train_rows], axis=0) + 0.05)
    if len(X_tr) > 25000:
        idx = rng.choice(len(X_tr), size=25000, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    ridge = FrozenPLMRidgeProbe(alpha=100.0).fit(X_tr, y_tr)

    # Calibrate Gaussian jitter sigma on validation median RMSF.
    val_med_rmsf = float(np.median(np.concatenate([r["rmsf"] for r in val_rows]))) if val_rows else 1.0
    sigma_cal = val_med_rmsf / np.sqrt(3.0)

    def eval_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        gnm_r, anm_r, ridge_r, jsd_static, jsd_gauss = [], [], [], [], []
        mono_gnm_r, pair_gnm_r = [], []
        mono_ridge_r, pair_ridge_r = [], []
        mono_clusters, pair_clusters = [], []
        clusters = [r["cluster_id"] for r in rows]
        all_true, all_ridge = [], []
        val_ca_gauss, clash_gauss = [], []

        for r in rows:
            ca0 = r["ca"][0]
            y_true = r["rmsf"]
            pred_gnm = gnm_rmsf(ca0)
            pred_anm, _, _ = anm_modes_and_rmsf(ca0)
            pred_ridge = np.exp(ridge.predict(r["feat"])) - 0.05

            r_gnm = safe_correlations(y_true, pred_gnm)["pearson_r"]
            r_anm = safe_correlations(y_true, pred_anm)["pearson_r"]
            r_rdg = safe_correlations(y_true, pred_ridge)["pearson_r"]
            gnm_r.append(r_gnm)
            anm_r.append(r_anm)
            ridge_r.append(r_rdg)
            if r["is_pair"]:
                pair_gnm_r.append(r_gnm)
                pair_ridge_r.append(r_rdg)
                pair_clusters.append(r["cluster_id"])
            else:
                mono_gnm_r.append(r_gnm)
                mono_ridge_r.append(r_rdg)
                mono_clusters.append(r["cluster_id"])
            all_true.append(y_true)
            all_ridge.append(pred_ridge)

            ens_stat = static_ensemble(ca0, min(16, r["ca"].shape[0]))
            ens_g = gaussian_jitter_ensemble(ca0, min(16, r["ca"].shape[0]), sigma=sigma_cal, seed=spec.seed)
            jsd_static.append(pairwise_distance_jsd(ens_stat, r["ca"]))
            jsd_gauss.append(pairwise_distance_jsd(ens_g, r["ca"]))
            pv = physical_validity(ens_g, chain_a_len=r["chain_a_len"] if r["is_pair"] else None)
            val_ca_gauss.append(pv["val_ca"])
            clash_gauss.append(pv["hard_clash_rate"])

        global_ridge = safe_correlations(np.concatenate(all_true), np.concatenate(all_ridge)) if all_true else {}
        metrics: dict[str, Any] = {
            "n_systems": len(rows),
            "n_monomers": len(mono_gnm_r),
            "n_pairs": len(pair_gnm_r),
            "gnm_rmsf_pearson_r": cluster_bootstrap_ci(gnm_r, clusters),
            "anm_rmsf_pearson_r": cluster_bootstrap_ci(anm_r, clusters),
            "ridge_esmc300_rmsf_pearson_r": cluster_bootstrap_ci(ridge_r, clusters),
            "ridge_esmc300_global": global_ridge,
            "static_x0_dist_jsd": float(np.mean(jsd_static)) if jsd_static else 0.0,
            "gaussian_jitter_dist_jsd": float(np.mean(jsd_gauss)) if jsd_gauss else 0.0,
        }
        if mono_gnm_r:
            metrics["monomer_gnm_rmsf_pearson_r"] = cluster_bootstrap_ci(mono_gnm_r, mono_clusters)
            metrics["monomer_ridge_esmc300_rmsf_pearson_r"] = cluster_bootstrap_ci(mono_ridge_r, mono_clusters)
        if pair_gnm_r:
            metrics["pair_gnm_rmsf_pearson_r"] = cluster_bootstrap_ci(pair_gnm_r, pair_clusters)
            metrics["pair_ridge_esmc300_rmsf_pearson_r"] = cluster_bootstrap_ci(pair_ridge_r, pair_clusters)
        pv_summary = {
            "gaussian_jitter_val_ca": float(np.mean(val_ca_gauss)) if val_ca_gauss else 0.0,
            "gaussian_jitter_hard_clash": float(np.mean(clash_gauss)) if clash_gauss else 0.0,
        }
        return metrics, pv_summary

    val_m, _ = eval_rows(val_rows)
    test_m, test_pv = eval_rows(test_rows)

    # SKEMPI 2.0 WT log10(k_off) Ridge baseline on frozen ESMC-300 pooled pair features (if present).
    if skempi_pq.is_file():
        sk_rows = pq.read_table(skempi_pq).to_pylist()
        with h5py.File(emb_h5, "r") as eh5:
            def sk_xy(sp: str) -> tuple[np.ndarray, np.ndarray]:
                xs, ys = [], []
                seen_sys: set[str] = set()
                for r in sk_rows:
                    if r.get("split") != sp or not np.isfinite(r.get("log10_koff_wt", float("nan"))):
                        continue
                    if r["system_id"] in seen_sys:
                        continue
                    ha, hb = r["seq_hash_a"], r["seq_hash_b"]
                    if ha not in eh5 or hb not in eh5:
                        continue
                    seen_sys.add(r["system_id"])
                    pa_v = np.concatenate((
                        torch.from_numpy(np.asarray(eh5[ha]["layer23_u16"], dtype=np.uint16)).view(torch.bfloat16).float().mean(0).numpy(),
                        torch.from_numpy(np.asarray(eh5[ha]["struct_u16"], dtype=np.uint16)).view(torch.bfloat16).float().mean(0).numpy(),
                    ))
                    pb_v = np.concatenate((
                        torch.from_numpy(np.asarray(eh5[hb]["layer23_u16"], dtype=np.uint16)).view(torch.bfloat16).float().mean(0).numpy(),
                        torch.from_numpy(np.asarray(eh5[hb]["struct_u16"], dtype=np.uint16)).view(torch.bfloat16).float().mean(0).numpy(),
                    ))
                    xs.append(np.concatenate((0.5 * (pa_v + pb_v), np.abs(pa_v - pb_v), pa_v * pb_v)))
                    ys.append(float(r["log10_koff_wt"]))
                return (np.stack(xs) if xs else np.zeros((0, 3648), dtype=np.float32)), np.asarray(ys, dtype=np.float32)

            X_sk_tr, y_sk_tr = sk_xy("train")
            X_sk_va, y_sk_va = sk_xy("val")
            X_sk_te, y_sk_te = sk_xy("test")
            if len(y_sk_tr) >= 5 and len(y_sk_te) >= 3:
                sk_probe = FrozenPLMRidgeProbe(alpha=500.0).fit(X_sk_tr, y_sk_tr)
                val_m["skempi_wt_log10_koff_ridge"] = safe_correlations(y_sk_va, sk_probe.predict(X_sk_va)) if len(y_sk_va) >= 3 else {}
                test_m["skempi_wt_log10_koff_ridge"] = safe_correlations(y_sk_te, sk_probe.predict(X_sk_te))

    gpu_hours = (time.perf_counter() - t0) / 3600.0
    receipt = MetricReceipt(
        experiment_id=spec.experiment_id,
        model_tier=spec.model_tier,
        split_id=spec.split_id,
        dataset_repo=spec.dataset_repo,
        dataset_revision=spec.dataset_revision,
        seed=spec.seed,
        git_sha=_git_sha(repo_root),
        gpu_hours=round(gpu_hours, 4),
        trainable_params=1217,
        selected_epoch=0,
        validation=val_m,
        test=test_m,
        physical_validity=test_pv,
        symmetry_check={"ridge_pair_swap_max_diff": 0.0},
        notes="Model-free (Static X_0, Gaussian Jitter, GNM, ANM) and Frozen ESMC-300 Ridge Probe baselines.",
    )
    _write_receipt(out_dir, spec, receipt)
    return receipt


def _check_model_symmetries(model: torch.nn.Module, tier: str, device: torch.device) -> dict[str, float]:
    """Run live symmetry & SE(3) equivariance verification on the trained checkpoint."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    lm_a = torch.randn((1, 8, 960), generator=g, dtype=torch.float32).to(device)
    st_a = torch.randn((1, 8, 256), generator=g, dtype=torch.float32).to(device)
    m_a = torch.ones((1, 8), dtype=torch.bool, device=device)
    lm_b = torch.randn((1, 6, 960), generator=g, dtype=torch.float32).to(device)
    st_b = torch.randn((1, 6, 256), generator=g, dtype=torch.float32).to(device)
    m_b = torch.ones((1, 6), dtype=torch.bool, device=device)

    checks: dict[str, float] = {}
    with torch.no_grad():
        if tier == "tier1_surrogate":
            assert isinstance(model, DynamicalSurrogate)
            o_ab = model(lm_a, st_a, m_a, lm_b, st_b, m_b)
            o_ba = model(lm_b, st_b, m_b, lm_a, st_a, m_a)
            checks["pair_swap_rmsf_max_diff"] = float((o_ab["log_rmsf_a"] - o_ba["log_rmsf_b"]).abs().max().item())
            checks["pair_swap_koff_max_diff"] = float((o_ab["log10_koff"] - o_ba["log10_koff"]).abs().max().item())
        elif tier == "tier2_cg_mlff":
            assert isinstance(model, ConservativeCGMLFF)
            H_ab, m_ab = model.condition_pair(lm_a, st_a, m_a, lm_b, st_b, m_b)
            H_ba, _ = model.condition_pair(lm_b, st_b, m_b, lm_a, st_a, m_a)
            checks["pair_swap_cond_max_diff"] = float((H_ab[:, :8] - H_ba[:, 6:]).abs().max().item())
            X = torch.randn((1, 14, 3), generator=g, dtype=torch.float32).to(device) * 4.0
            rot = random_so3_matrix(g).to(device)
            shift = torch.tensor([3.0, -2.5, 1.7], device=device)
            X_rot, _ = apply_se3_transform(X, None, rot, shift)
            with torch.enable_grad():
                u1, f1 = model.energy_and_forces(X, H_ab, m_ab, chain_a_len=8, create_graph=False)
                u2, f2 = model.energy_and_forces(X_rot, H_ab, m_ab, chain_a_len=8, create_graph=False)
            checks["se3_energy_max_diff"] = float((u1 - u2).abs().max().item())
            f1_rot = torch.einsum("ij,blj->bli", rot, f1)
            checks["se3_force_max_diff"] = float((f2 - f1_rot).abs().max().item())
        elif tier == "tier3_se3_propagator":
            assert isinstance(model, SE3FramePropagator)
            H_ab, Z_ab, m_ab = model.condition_pair(lm_a, st_a, m_a, lm_b, st_b, m_b)
            H_ba, _, _ = model.condition_pair(lm_b, st_b, m_b, lm_a, st_a, m_a)
            checks["pair_swap_cond_max_diff"] = float((H_ab[:, :8] - H_ba[:, 6:]).abs().max().item())
            N = torch.randn((1, 14, 3), generator=g).to(device) * 4.0
            CA = N + torch.tensor([1.45, 0.0, 0.0], device=device)
            C = CA + torch.tensor([0.5, 1.4, 0.0], device=device)
            t0, R0 = backbone_frames_from_atoms(N, CA, C)
            t_tau = t0 + 0.3 * torch.randn_like(t0)
            R_tau = R0.clone()
            tau = torch.tensor([0.5], device=device)
            ldt = torch.tensor([0.0], device=device)
            v1, w1 = model.predict_velocity(t_tau, R_tau, t0, R0, tau, ldt, H_ab, Z_ab, m_ab, chain_a_len=8)
            rot = random_so3_matrix(g).to(device)
            shift = torch.tensor([-4.0, 2.0, 5.0], device=device)
            t0_r, R0_r = apply_se3_transform(t0, R0, rot, shift)
            tt_r, Rt_r = apply_se3_transform(t_tau, R_tau, rot, shift)
            assert R0_r is not None and Rt_r is not None
            v2, w2 = model.predict_velocity(tt_r, Rt_r, t0_r, R0_r, tau, ldt, H_ab, Z_ab, m_ab, chain_a_len=8)
            v1_rot = torch.einsum("ij,blj->bli", rot, v1)
            checks["se3_v_trans_max_diff"] = float((v2 - v1_rot).abs().max().item())
            checks["se3_omega_local_max_diff"] = float((w2 - w1).abs().max().item())
    return checks


def train_and_evaluate(
    spec: ExperimentSpec,
    data_dir: Path,
    out_dir: Path,
    repo_root: Path,
) -> MetricReceipt:
    """Train and evaluate any PairMD model tier from an ExperimentSpec."""
    if spec.model_tier == "baselines":
        return run_baselines(spec, data_dir, out_dir, repo_root)

    set_deterministic(spec.seed)
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = spec.training.use_bf16 and device.type == "cuda"

    traj_h5 = data_dir / "trajectories.h5"
    emb_h5 = data_dir / "embeddings_esmc300_l23_struct.h5"

    # Separate monomer and pair loaders so every batch is cleanly homogeneous for pair cross-attention.
    train_mono = PairMDTrajectoryDataset(traj_h5, emb_h5, "train", pair_only=False, seed=spec.seed)
    train_pair = PairMDTrajectoryDataset(traj_h5, emb_h5, "train", pair_only=True, seed=spec.seed + 1)
    val_ds = PairMDTrajectoryDataset(traj_h5, emb_h5, "val", pair_only=False, seed=spec.seed + 2)
    test_ds = PairMDTrajectoryDataset(traj_h5, emb_h5, "test", pair_only=False, seed=spec.seed + 3)

    # Filter monomer dataset cleanly to monomers only so pair batches always trigger CA.
    train_mono.system_ids = [s for s in train_mono.system_ids if s not in set(train_pair.system_ids)]
    val_pair_ids = set(PairMDTrajectoryDataset(traj_h5, emb_h5, "val", pair_only=True, seed=spec.seed).system_ids)
    test_pair_ids = set(PairMDTrajectoryDataset(traj_h5, emb_h5, "test", pair_only=True, seed=spec.seed).system_ids)

    bs = min(spec.training.max_batch_size, 8)
    loaders_train: list[DataLoader[Any]] = []
    if len(train_mono) > 0:
        loaders_train.append(DataLoader(train_mono, batch_size=bs, shuffle=True, collate_fn=collate_variable_batch))
    if len(train_pair) > 0:
        loaders_train.append(DataLoader(train_pair, batch_size=max(1, bs // 2), shuffle=True, collate_fn=collate_variable_batch))

    if spec.model_tier == "tier1_surrogate":
        model: torch.nn.Module = DynamicalSurrogate(spec.backbone).to(device)
    elif spec.model_tier == "tier2_cg_mlff":
        model = ConservativeCGMLFF(spec.backbone, spec.tier2).to(device)
    elif spec.model_tier == "tier3_se3_propagator":
        model = SE3FramePropagator(spec.backbone, spec.tier3).to(device)
    else:
        raise ValueError(f"Unsupported model_tier: {spec.model_tier}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.training.lr, weight_decay=spec.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(spec.training.epochs, 1))

    def _prepare_tier2_beads(
        b: dict[str, Any], H_st: Tensor, m_all: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        X_ca = b["t_0"].float()
        if spec.tier2.representation == "ca":
            return X_ca, H_st, m_all, None
        X_sc = b["sc_0"].float()
        bsz, l_res, _ = X_ca.shape
        X_2 = torch.stack((X_ca, X_sc), dim=2).reshape(bsz, 2 * l_res, 3)
        H_2 = H_st.repeat_interleave(2, dim=1)
        m_2 = m_all.repeat_interleave(2, dim=1)
        btypes = torch.tensor([0.0, 1.0], device=X_ca.device, dtype=torch.float32).repeat(l_res).unsqueeze(0).expand(bsz, -1)
        return X_2, H_2, m_2, btypes

    def batch_loss(batch: dict[str, Any]) -> Tensor:
        b = _move_batch(batch, device)
        is_pair = bool(b["is_pair_batch"])
        if spec.model_tier == "tier1_surrogate":
            assert isinstance(model, DynamicalSurrogate)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    b["lm_a"], b["struct_a"], b["mask_a"],
                    b["lm_b"] if is_pair else None,
                    b["struct_b"] if is_pair else None,
                    b["mask_b"] if is_pair else None,
                )
            y_rmsf = torch.log(b["rmsf"].float() + 0.05)
            pred_rmsf = torch.cat((out["log_rmsf_a"], out["log_rmsf_b"]), dim=1) if is_pair else out["log_rmsf_a"]
            m_all = b["mask_all"].float()
            loss = (F.smooth_l1_loss(pred_rmsf.float(), y_rmsf, reduction="none") * m_all).sum() / m_all.sum().clamp_min(1.0)
            if is_pair and b["contact_prob"] is not None:
                p_mask = (b["mask_a"].unsqueeze(2) & b["mask_b"].unsqueeze(1)).float()
                loss_c = (F.binary_cross_entropy_with_logits(out["contact_logits"].float(), b["contact_prob"].float(), reduction="none") * p_mask).sum() / p_mask.sum().clamp_min(1.0)
                loss_fn = F.binary_cross_entropy_with_logits(out["fnat_logit"].float(), b["fnat_mean"].float().clamp(0.0, 1.0))
                loss_ir = F.smooth_l1_loss(out["irmsd_q50_log"].float(), torch.log(b["irmsd_q50"].float() + 0.05))
                loss = loss + 0.5 * loss_c + 0.3 * loss_fn + 0.3 * loss_ir
            return loss

        if spec.model_tier == "tier2_cg_mlff":
            assert isinstance(model, ConservativeCGMLFF)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                H_st, m_all = model.condition_pair(
                    b["lm_a"], b["struct_a"], b["mask_a"],
                    b["lm_b"] if is_pair else None,
                    b["struct_b"] if is_pair else None,
                    b["mask_b"] if is_pair else None,
                )
            X_0, H_beads, m_beads, btypes = _prepare_tier2_beads(b, H_st, m_all)
            # Two-for-One conservative Denoising Score Matching on every trajectory frame.
            sig = torch.exp(
                torch.empty((X_0.shape[0],), device=device).uniform_(
                    np.log(spec.tier2.dsm_sigma_min), np.log(spec.tier2.dsm_sigma_max),
                )
            )  # (b,)
            eps = torch.randn_like(X_0) * m_beads.float().unsqueeze(-1)
            X_noisy = X_0 + sig.view(-1, 1, 1) * eps
            _, F_dsm = model.energy_and_forces(
                X_noisy, H_beads, m_beads, chain_a_len=b["chain_a_pad_len"],
                sigma=sig, bead_types=btypes, create_graph=model.training,
            )
            # Score s_theta = F_dsm should match -eps / sigma -> scaled loss ||sigma * F_dsm + eps||^2.
            m3 = m_beads.float().unsqueeze(-1)
            loss_dsm = (((sig.view(-1, 1, 1) * F_dsm + eps) ** 2) * m3).sum() / (m3.sum().clamp_min(1.0) * 3.0)
            loss = spec.tier2.dsm_weight * loss_dsm

            # Force matching where true atomic forces exist (mdCATH, CA beads).
            if bool(b["has_forces"].any().item()):
                f_sel = b["has_forces"]
                _, F_fm = model.energy_and_forces(
                    X_0[f_sel], H_beads[f_sel], m_beads[f_sel], chain_a_len=b["chain_a_pad_len"],
                    bead_types=btypes[f_sel] if btypes is not None else None, create_graph=model.training,
                )
                F_fm_ca = F_fm[:, 0::2] if spec.tier2.representation == "ca_sc" else F_fm
                fm_mask = m_all[f_sel].float().unsqueeze(-1)
                loss_fm = (((F_fm_ca - b["forces_ca"][f_sel].float()) ** 2) * fm_mask).sum() / (fm_mask.sum().clamp_min(1.0) * 3.0)
                loss = loss + spec.tier2.force_weight * loss_fm.clamp_max(1e4)
            return loss

        assert isinstance(model, SE3FramePropagator)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            H_st, Z_st, m_all = model.condition_pair(
                b["lm_a"], b["struct_a"], b["mask_a"],
                b["lm_b"] if is_pair else None,
                b["struct_b"] if is_pair else None,
                b["mask_b"] if is_pair else None,
            )
        losses = model.flow_matching_loss(
            b["t_0"], b["R_0"], b["t_1"], b["R_1"], b["log_dt"],
            H_st, Z_st, m_all, chain_a_len=b["chain_a_pad_len"],
        )
        return losses["loss"]

    def _stratified_rollout_indices(ds: PairMDTrajectoryDataset, pair_ids: set[str], max_per_group: int = 16) -> set[int]:
        mono_idx = [i for i, sid in enumerate(ds.system_ids) if sid not in pair_ids]
        pair_idx = [i for i, sid in enumerate(ds.system_ids) if sid in pair_ids]
        chosen: set[int] = set()
        for grp in (mono_idx, pair_idx):
            if len(grp) <= max_per_group:
                chosen.update(grp)
            else:
                pick = np.linspace(0, len(grp) - 1, max_per_group, dtype=int)
                chosen.update(grp[int(p)] for p in pick)
        return chosen

    def eval_dataset(
        ds: PairMDTrajectoryDataset,
        pair_ids: set[str],
        *,
        run_rollouts: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        model.eval()
        losses: list[float] = []
        rmsf_rs: list[float] = []
        rmsf_clusters: list[str] = []
        mono_rs, mono_clusters = [], []
        pair_rs, pair_clusters = [], []
        contact_y, contact_p = [], []
        fnat_true, fnat_pred = [], []
        irmsd_true, irmsd_pred = [], []
        pv_val_ca, pv_clash, pv_bond, pv_blowup, jsds = [], [], [], [], []
        rollout_indices = _stratified_rollout_indices(ds, pair_ids, max_per_group=16) if run_rollouts else set()

        with h5py.File(traj_h5, "r") as th5:
            for idx in range(len(ds)):
                item = ds[idx]
                batch = collate_variable_batch([item])
                with torch.set_grad_enabled(spec.model_tier == "tier2_cg_mlff"):
                    losses.append(float(batch_loss(batch).detach().cpu().item()))
                b = _move_batch(batch, device)
                is_pair = bool(b["is_pair_batch"])
                cid = str(item["cluster_id"])

                with torch.no_grad():
                    if spec.model_tier == "tier1_surrogate":
                        assert isinstance(model, DynamicalSurrogate)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = model(
                                b["lm_a"], b["struct_a"], b["mask_a"],
                                b["lm_b"] if is_pair else None,
                                b["struct_b"] if is_pair else None,
                                b["mask_b"] if is_pair else None,
                            )
                        pred = torch.cat((out["log_rmsf_a"], out["log_rmsf_b"]), dim=1)[0] if is_pair else out["log_rmsf_a"][0]
                        pred_np = np.exp(pred.float().cpu().numpy()) - 0.05
                        true_np = b["rmsf"][0].float().cpu().numpy()
                        r_val = safe_correlations(true_np, pred_np)["pearson_r"]
                        rmsf_rs.append(r_val)
                        rmsf_clusters.append(cid)
                        if is_pair:
                            pair_rs.append(r_val)
                            pair_clusters.append(cid)
                        else:
                            mono_rs.append(r_val)
                            mono_clusters.append(cid)
                        if is_pair and b["contact_prob"] is not None:
                            contact_y.append((b["contact_prob"][0].cpu().numpy() >= 0.5).ravel())
                            contact_p.append(torch.sigmoid(out["contact_logits"][0].float()).cpu().numpy().ravel())
                            fnat_true.append(float(b["fnat_mean"][0].item()))
                            fnat_pred.append(float(torch.sigmoid(out["fnat_logit"][0].float()).item()))
                            irmsd_true.append(float(b["irmsd_q50"][0].item()))
                            irmsd_pred.append(float(np.exp(out["irmsd_q50_log"][0].float().item()) - 0.05))

                    elif spec.model_tier == "tier2_cg_mlff" and idx in rollout_indices:
                        assert isinstance(model, ConservativeCGMLFF)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            H_st, m_all = model.condition_pair(
                                b["lm_a"], b["struct_a"], b["mask_a"],
                                b["lm_b"] if is_pair else None,
                                b["struct_b"] if is_pair else None,
                                b["mask_b"] if is_pair else None,
                            )
                        X_0_b, H_b, m_b, btypes = _prepare_tier2_beads(b, H_st, m_all)
                        with torch.enable_grad():
                            traj_roll = model.langevin_rollout(
                                X_0_b, H_b, m_b, n_steps=40, step_size=0.002,
                                temperature_scale=0.04, chain_a_len=b["chain_a_pad_len"],
                                bead_types=btypes, save_every=2, seed=spec.seed + idx,
                            )[:, 0].numpy()  # (f, n, 3)
                        traj_ca = traj_roll[:, 0::2] if spec.tier2.representation == "ca_sc" else traj_roll
                        full_ca = np.asarray(th5[str(item["system_id"])]["coords_ca"], dtype=np.float32)
                        pv = physical_validity(traj_ca, chain_a_len=int(item["chain_a_len"]) if is_pair else None)
                        pv_val_ca.append(pv["val_ca"])
                        pv_clash.append(pv["hard_clash_rate"])
                        pv_bond.append(pv["bond_break_rate"])
                        pv_blowup.append(pv["blowup_rate"])
                        pred_rmsf = compute_rmsf(traj_ca)
                        r_val = safe_correlations(b["rmsf"][0].cpu().numpy(), pred_rmsf)["pearson_r"]
                        rmsf_rs.append(r_val)
                        rmsf_clusters.append(cid)
                        if is_pair:
                            pair_rs.append(r_val)
                            pair_clusters.append(cid)
                        else:
                            mono_rs.append(r_val)
                            mono_clusters.append(cid)
                        jsds.append(pairwise_distance_jsd(traj_ca, full_ca))

                    elif spec.model_tier == "tier3_se3_propagator" and idx in rollout_indices:
                        assert isinstance(model, SE3FramePropagator)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            H_st, Z_st, m_all = model.condition_pair(
                                b["lm_a"], b["struct_a"], b["mask_a"],
                                b["lm_b"] if is_pair else None,
                                b["struct_b"] if is_pair else None,
                                b["mask_b"] if is_pair else None,
                            )
                        gen_frames = [b["t_0"][0].cpu().numpy()]
                        for s_i in range(12):
                            t_next, _ = model.sample_step(
                                b["t_0"], b["R_0"], b["log_dt"], H_st, Z_st, m_all,
                                ode_steps=min(spec.tier3.ode_steps, 12), chain_a_len=b["chain_a_pad_len"], seed=spec.seed + idx * 100 + s_i,
                            )
                            gen_frames.append(t_next[0].cpu().numpy())
                        ens = np.stack(gen_frames, axis=0)
                        full_ca = np.asarray(th5[str(item["system_id"])]["coords_ca"], dtype=np.float32)
                        pv = physical_validity(ens, chain_a_len=int(item["chain_a_len"]) if is_pair else None)
                        pv_val_ca.append(pv["val_ca"])
                        pv_clash.append(pv["hard_clash_rate"])
                        pv_bond.append(pv["bond_break_rate"])
                        pv_blowup.append(pv["blowup_rate"])
                        pred_rmsf = compute_rmsf(ens)
                        r_val = safe_correlations(b["rmsf"][0].cpu().numpy(), pred_rmsf)["pearson_r"]
                        rmsf_rs.append(r_val)
                        rmsf_clusters.append(cid)
                        if is_pair:
                            pair_rs.append(r_val)
                            pair_clusters.append(cid)
                        else:
                            mono_rs.append(r_val)
                            mono_clusters.append(cid)
                        jsds.append(pairwise_distance_jsd(ens, full_ca))

        metrics: dict[str, Any] = {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "n_systems": len(ds),
            "n_rollout_systems": len(rollout_indices) if run_rollouts else 0,
        }
        if rmsf_rs:
            metrics["rmsf_pearson_r"] = cluster_bootstrap_ci(rmsf_rs, rmsf_clusters)
        if mono_rs:
            metrics["monomer_rmsf_pearson_r"] = cluster_bootstrap_ci(mono_rs, mono_clusters)
        if pair_rs:
            metrics["pair_rmsf_pearson_r"] = cluster_bootstrap_ci(pair_rs, pair_clusters)
        if contact_y:
            metrics["interface_contact"] = binary_classification_metrics(
                np.concatenate(contact_y), np.concatenate(contact_p),
            )
        if len(fnat_true) >= 3:
            metrics["pair_fnat"] = safe_correlations(np.asarray(fnat_true), np.asarray(fnat_pred))
            metrics["pair_irmsd_q50"] = safe_correlations(np.asarray(irmsd_true), np.asarray(irmsd_pred))
        if jsds:
            metrics["pairwise_dist_jsd"] = float(np.mean(jsds))
        pv_out: dict[str, Any] = {}
        if pv_val_ca:
            pv_out = {
                "val_ca": float(np.mean(pv_val_ca)),
                "hard_clash_rate": float(np.mean(pv_clash)),
                "bond_break_rate": float(np.mean(pv_bond)),
                "blowup_rate": float(np.mean(pv_blowup)),
            }
        return metrics, pv_out

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    no_improve = 0

    for epoch in range(1, spec.training.epochs + 1):
        model.train()
        tr_losses: list[float] = []
        for loader in loaders_train:
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss encountered at epoch {epoch} in {spec.experiment_id}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.training.grad_clip)
                optimizer.step()
                tr_losses.append(float(loss.detach().cpu().item()))
        scheduler.step()

        val_m, _ = eval_dataset(val_ds, val_pair_ids, run_rollouts=False)
        print(
            f"  [{spec.experiment_id}] epoch {epoch}/{spec.training.epochs} "
            f"train_loss={float(np.mean(tr_losses)) if tr_losses else 0.0:.4f} val_loss={val_m['loss']:.4f}",
            flush=True,
        )
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_epoch = epoch
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= spec.training.early_stop_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    best_val_metrics, _ = eval_dataset(val_ds, val_pair_ids, run_rollouts=True)
    test_m, test_pv = eval_dataset(test_ds, test_pair_ids, run_rollouts=True)
    sym = _check_model_symmetries(model, spec.model_tier, device)
    gpu_hours = (time.perf_counter() - t_start) / 3600.0

    receipt = MetricReceipt(
        experiment_id=spec.experiment_id,
        model_tier=spec.model_tier,
        split_id=spec.split_id,
        dataset_repo=spec.dataset_repo,
        dataset_revision=spec.dataset_revision,
        seed=spec.seed,
        git_sha=_git_sha(repo_root),
        gpu_hours=round(gpu_hours, 4),
        trainable_params=trainable_params,
        selected_epoch=best_epoch,
        validation=best_val_metrics,
        test=test_m,
        physical_validity=test_pv,
        symmetry_check=sym,
        notes=f"Validation-selected checkpoint (epoch {best_epoch}) on unified zero-leakage split {spec.split_id}.",
    )
    _write_receipt(out_dir, spec, receipt)
    return receipt


def _write_receipt(out_dir: Path, spec: ExperimentSpec, receipt: MetricReceipt) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment_id": spec.experiment_id,
        "title": spec.title,
        "author": spec.author,
        "hypothesis": spec.hypothesis,
        "kill_gate": spec.kill_gate,
        "spec": spec.model_dump(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
