"""PR experiment queue validator, runner, and LEADERBOARD.md generator."""

from __future__ import annotations

import json
import shutil

from pathlib import Path

from .config import ExperimentSpec, MetricReceipt, load_experiment_spec
from .train import train_and_evaluate


def check_pr_spec(spec_path: Path) -> ExperimentSpec:
    """Validate an experiment YAML spec strictly before GPU execution."""
    spec = load_experiment_spec(spec_path)
    expected_stem = spec.experiment_id
    if spec_path.stem != expected_stem:
        raise ValueError(f"Spec filename {spec_path.name!r} must match experiment_id {expected_stem!r}")
    return spec


def run_queued_spec(spec_path: Path, data_dir: Path, repo_root: Path, *, move_on_complete: bool = True) -> MetricReceipt:
    """Validate and execute one queued experiment spec, writing results/<id>/metrics.json."""
    spec = check_pr_spec(spec_path)
    out_dir = repo_root / "results" / spec.experiment_id
    receipt = train_and_evaluate(spec, data_dir=data_dir, out_dir=out_dir, repo_root=repo_root)
    if move_on_complete and spec_path.parent.name == "pending":
        completed_dir = spec_path.parent.parent / "completed"
        completed_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(spec_path), str(completed_dir / spec_path.name))
    rebuild_leaderboard(repo_root)
    return receipt


def rebuild_leaderboard(repo_root: Path) -> Path:
    """Regenerate LEADERBOARD.md strictly from committed results/*/metrics.json receipts."""
    results_dir = repo_root / "results"
    receipts: list[MetricReceipt] = []
    if results_dir.is_dir():
        for metrics_file in sorted(results_dir.glob("*/metrics.json")):
            receipt_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
            receipts.append(MetricReceipt.model_validate(receipt_payload))

    lines = [
        "# PairMD Leaderboard",
        "",
        "Generated strictly from `results/*/metrics.json` receipts. Do not edit by hand.",
        "",
        "| Experiment ID | Tier | Split | Params | Epoch | Test RMSF `r` (95% CI) | Test VAL-CA | GPU h |",
        "| --- | --- | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for rec in receipts:
        rmsf_entry = rec.test.get("rmsf_pearson_r") or rec.test.get("ridge_esmc300_rmsf_pearson_r")
        if isinstance(rmsf_entry, dict) and "point" in rmsf_entry:
            rmsf_str = f"{rmsf_entry['point']:.3f} [{rmsf_entry['ci_low']:.3f}, {rmsf_entry['ci_high']:.3f}]"
        else:
            rmsf_str = "n/a"
        val_ca = rec.physical_validity.get("val_ca", rec.physical_validity.get("gaussian_jitter_val_ca"))
        val_ca_str = f"{val_ca:.3f}" if isinstance(val_ca, (int, float)) else "n/a"
        lines.append(
            f"| `{rec.experiment_id}` | `{rec.model_tier}` | `{rec.split_id}` | {rec.trainable_params:,} | "
            f"{rec.selected_epoch} | {rmsf_str} | {val_ca_str} | {rec.gpu_hours:.3f} |"
        )
    out = repo_root / "LEADERBOARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
