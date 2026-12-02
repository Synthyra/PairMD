"""Execute all seeded PairMD baselines and Tier 1-3 specs sequentially on a local dataset directory."""

from __future__ import annotations

import argparse

from pathlib import Path

from pairmd.queue_runner import rebuild_leaderboard, run_queued_spec


SEED_SPECS: tuple[str, ...] = (
    "seed_00_baselines_esmc300.yaml",
    "seed_01_tier1_surrogate_esmc300.yaml",
    "seed_02_tier2_cg_mlff_esmc300.yaml",
    "seed_03_tier3_se3_propagator_esmc300.yaml",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all seeded PairMD baseline and Tier 1-3 specs.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--dataset-revision", type=str, default=None)
    args = parser.parse_args()

    pending = args.repo_root / "queue" / "pending"
    completed = args.repo_root / "queue" / "completed"
    completed.mkdir(parents=True, exist_ok=True)

    for name in SEED_SPECS:
        spec_path = pending / name
        if not spec_path.is_file():
            spec_path = completed / name
        if not spec_path.is_file():
            raise FileNotFoundError(f"Seed spec missing: {name}")
        if args.dataset_revision:
            text = spec_path.read_text(encoding="utf-8").replace(
                "dataset_revision: main", f"dataset_revision: {args.dataset_revision}",
            )
            spec_path.write_text(text, encoding="utf-8")

        print(f"=== Running {name} ===", flush=True)
        receipt = run_queued_spec(
            spec_path,
            data_dir=args.data_dir,
            repo_root=args.repo_root,
            move_on_complete=True,
        )
        print(
            f"=== Finished {receipt.experiment_id}: epoch={receipt.selected_epoch}, "
            f"gpu_h={receipt.gpu_hours:.4f}, test={receipt.test} ===",
            flush=True,
        )

    lb = rebuild_leaderboard(args.repo_root)
    print(f"Leaderboard updated: {lb}", flush=True)


if __name__ == "__main__":
    main()
