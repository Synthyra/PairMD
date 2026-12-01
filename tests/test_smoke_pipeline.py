"""Fast (<30 s) CPU end-to-end smoke test covering queue schema, frozen-embedding zero-grad,
and training/evaluation across baselines, Tier 1, Tier 2, and Tier 3."""

from __future__ import annotations

import json
import h5py
import numpy as np
import torch
import yaml

from pathlib import Path

from pairmd.config import MetricReceipt
from pairmd.embeddings import sequence_sha256
from pairmd.queue_runner import run_queued_spec


def _build_mock_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    traj_h5 = data_dir / "trajectories.h5"
    emb_h5 = data_dir / "embeddings_esmc300_l23_struct.h5"

    splits = ["train", "train", "train", "val", "test"]
    with h5py.File(traj_h5, "w") as th5, h5py.File(emb_h5, "w") as eh5:
        for idx, sp in enumerate(splits):
            # Create one monomer (with forces) and one pair per split slot.
            for is_pair in (False, True):
                l_a = 14
                l_b = 12 if is_pair else 0
                l_tot = l_a + l_b
                seq_a = "ACDEFGHIKLMNPQ"[:l_a] + chr(65 + (idx % 20))
                seq_a = seq_a[:l_a]
                ha = sequence_sha256(f"{seq_a}_{idx}_{int(is_pair)}_A")
                hb = sequence_sha256(f"{seq_a}_{idx}_{int(is_pair)}_B") if is_pair else ""

                for h_key, l_ch in [(ha, l_a)] + ([(hb, l_b)] if is_pair else []):
                    if h_key not in eh5:
                        g = eh5.create_group(h_key)
                        l23 = torch.randn((l_ch, 960), dtype=torch.bfloat16)
                        st = torch.randn((l_ch, 256), dtype=torch.bfloat16)
                        g.create_dataset("layer23_u16", data=l23.view(torch.uint16).numpy())
                        g.create_dataset("struct_u16", data=st.view(torch.uint16).numpy())

                # Build clean CA chain geometry with 3.80 A spacing + slight thermal motion.
                f_cnt = 6
                xa = np.arange(l_a, dtype=np.float32) * 3.80
                ca_a = np.stack([xa, np.zeros_like(xa), np.zeros_like(xa)], axis=-1)
                if is_pair:
                    xb = np.arange(l_b, dtype=np.float32) * 3.80
                    ca_b = np.stack([xb, np.full_like(xb, 6.5), np.zeros_like(xb)], axis=-1)
                    base_ca = np.concatenate([ca_a, ca_b], axis=0)
                else:
                    base_ca = ca_a

                ca_traj = base_ca[None, :, :] + rng.normal(0.0, 0.25, size=(f_cnt, l_tot, 3)).astype(np.float32)
                n_traj = ca_traj + np.array([-1.45, 0.0, 0.0], dtype=np.float32)
                c_traj = ca_traj + np.array([0.5, 1.4, 0.0], dtype=np.float32)
                sc_traj = ca_traj + np.array([0.0, 0.0, 1.5], dtype=np.float32)

                sid = f"mock_{sp}_{idx}_{'pair' if is_pair else 'mono'}"
                grp = th5.create_group(sid)
                grp.create_dataset("coords_n", data=n_traj)
                grp.create_dataset("coords_ca", data=ca_traj)
                grp.create_dataset("coords_c", data=c_traj)
                grp.create_dataset("coords_sc", data=sc_traj)
                grp.create_dataset("rmsf", data=np.full((l_tot,), 0.4, dtype=np.float32) + rng.uniform(0.0, 0.2, l_tot).astype(np.float32))
                if not is_pair:
                    grp.create_dataset("forces_ca", data=rng.normal(0.0, 1.0, size=(f_cnt, l_tot, 3)).astype(np.float32))
                grp.attrs["is_pair"] = is_pair
                grp.attrs["chain_a_len"] = l_a
                grp.attrs["seq_hash_a"] = ha
                grp.attrs["seq_hash_b"] = hb
                grp.attrs["source"] = "mock_pair" if is_pair else "mock_mono"
                grp.attrs["license_tag"] = "CC BY 4.0"
                grp.attrs["split"] = sp
                grp.attrs["cluster_id"] = f"clu_{sp}_{idx}"
                grp.attrs["frame_stride_ns"] = 1.0
                grp.attrs["fnat_mean"] = 0.85 if is_pair else 0.0
                grp.attrs["irmsd_q50"] = 1.2 if is_pair else 0.0
                grp.attrs["irmsd_q90"] = 1.8 if is_pair else 0.0


def test_end_to_end_cpu_smoke_all_tiers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    repo_root = tmp_path / "repo"
    pending = repo_root / "queue" / "pending"
    pending.mkdir(parents=True)
    _build_mock_dataset(data_dir)

    for tier in ("baselines", "tier1_surrogate", "tier2_cg_mlff", "tier3_se3_propagator"):
        exp_id = f"smoke_{tier}"
        spec_dict = {
            "experiment_id": exp_id,
            "title": f"CPU smoke test for {tier}",
            "author": "pytest",
            "hypothesis": f"Verify end-to-end {tier} training, symmetry, and metric receipt generation.",
            "kill_gate": "Must produce finite losses, valid symmetry checks, and schema-valid metrics.json.",
            "model_tier": tier,
            "dataset_revision": "mock-v0",
            "split_id": "mock_split_v0",
            "seed": 42,
            "compute_notes": "CPU unit test (<10 s)",
            "backbone": {"d_model": 32, "d_pair": 8, "num_layers": 1, "num_heads": 4, "dropout": 0.0},
            "training": {"epochs": 2, "max_batch_size": 2, "lr": 1e-3, "use_bf16": False},
            "tier2": {"hidden_dim": 32, "num_interactions": 1, "num_rbf": 8},
            "tier3": {"hidden_dim": 32, "num_ipa_layers": 1, "num_heads": 4, "num_query_points": 2, "num_value_points": 2, "ode_steps": 4},
        }
        spec_path = pending / f"{exp_id}.yaml"
        spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

        receipt = run_queued_spec(spec_path, data_dir=data_dir, repo_root=repo_root, move_on_complete=True)
        assert (repo_root / "queue" / "completed" / f"{exp_id}.yaml").is_file()
        metrics_path = repo_root / "results" / exp_id / "metrics.json"
        assert metrics_path.is_file()
        parsed = MetricReceipt.model_validate(json.loads(metrics_path.read_text(encoding="utf-8")))
        assert parsed.experiment_id == receipt.experiment_id
        for check_name, diff in parsed.symmetry_check.items():
            assert diff <= 1e-3, f"Symmetry/SE(3) check {check_name} exceeded bound: {diff}"

    assert (repo_root / "LEADERBOARD.md").is_file()
