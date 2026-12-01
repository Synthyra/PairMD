# PairMD Experiment Queue

All GPU experiments in `Synthyra/PairMD` enter through pull requests targeting `queue/pending/`.

## How the Queue Works

1. **Create a spec** at `queue/pending/<experiment_id>.yaml` matching the strict `ExperimentSpec` Pydantic schema in `src/pairmd/config.py`. The filename stem must match `experiment_id`.
2. **State a falsifiable hypothesis and kill gate** along with your target `model_tier`, `split_id`, `dataset_revision`, and `compute_notes`.
3. **Verify locally before opening your PR:**
   ```bash
   pytest
   pairmd check-pr queue/pending/<experiment_id>.yaml
   ```
4. **Compute execution by Synthyra:** Once reviewed, Synthyra runs the experiment on supplied GPU compute via `pairmd run queue/pending/<experiment_id>.yaml --data-dir <path>`, commits `results/<experiment_id>/metrics.json` and `manifest.json`, moves the spec to `queue/completed/`, rebuilds `LEADERBOARD.md`, and merges the PR to `main`.

## Directory Layout

- `queue/pending/`: Proposed experiments awaiting review and compute execution.
- `queue/completed/`: Executed experiments whose verified receipts live under `results/<experiment_id>/`.
