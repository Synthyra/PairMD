"""Push a completed local PairMD-Starter build directory to public Hugging Face using HF_TOKEN from env."""

from __future__ import annotations

import argparse
import json

from pathlib import Path
from huggingface_hub import HfApi

from build_starter_dataset import _render_dataset_card


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload PairMD-Starter dataset directory to public Hugging Face.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="Synthyra/PairMD-Starter")
    args = parser.parse_args()

    stats_path = args.data_dir / "dataset_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing dataset_stats.json in {args.data_dir}; wait for build to finish.")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    (args.data_dir / "README.md").write_text(_render_dataset_card(args.repo_id, stats), encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=False, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(args.data_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        ignore_patterns=["build.log", "*.tmp"],
        commit_message="Upload unified zero-leakage Synthyra/PairMD-Starter dataset and ESMC-300 L23+struct cache",
    )
    (args.data_dir / "hf_revision.txt").write_text(str(commit_info.oid) + "\n", encoding="utf-8")
    print(f"UPLOADED_OK: {args.repo_id} @ {commit_info.oid}", flush=True)


if __name__ == "__main__":
    main()
