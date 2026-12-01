"""Command-line entry point for PairMD (`pairmd check-pr`, `pairmd run`, `pairmd leaderboard`)."""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from .queue_runner import check_pr_spec, rebuild_leaderboard, run_queued_spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pairmd", description="PairMD open-source MD collaboration CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check-pr", help="Strictly validate a queued PR experiment YAML spec.")
    p_check.add_argument("spec", type=Path)

    p_run = sub.add_parser("run", help="Execute a queued PR experiment spec against a local data directory.")
    p_run.add_argument("spec", type=Path)
    p_run.add_argument("--data-dir", type=Path, required=True)
    p_run.add_argument("--repo-root", type=Path, default=Path("."))
    p_run.add_argument("--keep-pending", action="store_true")

    p_lb = sub.add_parser("leaderboard", help="Rebuild LEADERBOARD.md from results/*/metrics.json.")
    p_lb.add_argument("--repo-root", type=Path, default=Path("."))

    args = parser.parse_args(argv)
    if args.command == "check-pr":
        spec = check_pr_spec(args.spec)
        print(f"OK: {spec.experiment_id} ({spec.model_tier}, split={spec.split_id})")
        return 0
    if args.command == "run":
        receipt = run_queued_spec(
            args.spec,
            data_dir=args.data_dir,
            repo_root=args.repo_root,
            move_on_complete=not args.keep_pending,
        )
        print(f"DONE: {receipt.experiment_id} (epoch={receipt.selected_epoch}, gpu_h={receipt.gpu_hours})")
        return 0
    if args.command == "leaderboard":
        out = rebuild_leaderboard(args.repo_root)
        print(f"WROTE: {out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
