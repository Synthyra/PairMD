## Experiment PR Checklist

- [ ] Added a valid experiment spec under `queue/pending/<exp_id>.yaml` with clear `hypothesis`, `kill_gate`, `dataset_revision`, `split_id`, and `compute_notes`.
- [ ] Confirmed zero data leakage across `train` / `val` / `test` (`pytest tests/test_leakage_and_splits.py`).
- [ ] Confirmed exact pair-order symmetry (`<= 1e-5`) and `SE(3)` equivariance (`<= 1e-4`) (`pytest tests/test_symmetry_and_equivariance.py`).
- [ ] Ran full local test suite and PR validator cleanly:
  ```bash
  pytest
  pairmd check-pr queue/pending/<exp_id>.yaml
  ```
- [ ] No raw trajectories, checkpoints, secrets, or large binaries included in git.
- [ ] Updated `docs/explainer.md` if introducing a new baseline, model tier, or metric.
