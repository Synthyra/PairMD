# PairMD Agent and Collaborator Guide

Welcome to `Synthyra/PairMD`, an open-source academic research collaboration investigating how frozen protein language model representations (`ESMC-300` layer 23 fused with the `ESMFold2-300` structure stream) can drive fast, physically faithful protein and protein-pair molecular dynamics (MD) through joint `f(a, b) -> y` architectures.

This file is the binding contract for every human contributor and coding agent working in this repository.

## 1. Research Scope and Core Architecture

- **Frozen input representation (fixed across baseline comparisons):** Each protein chain is embedded independently in `bfloat16` using `Synthyra/ESMplusplus_small` (`ESMC-300`, layer 23 hidden state, `960-d`) concatenated with the `ESMFold2-300` structure stream (`256-d`) for a total per-residue width of `1,216`. Never fine-tune or LoRA-adapt `ESMC-300` unless an experiment spec explicitly registers an ablation justifying the compute.
- **Primary pair backbone (`f(a, b) -> y`):** Independent per-chain `StreamFusion` followed by interleaved intra-chain self-attention (with chain-local Rotary Positional Embeddings, RoPE) and synchronous bidirectional inter-chain cross-attention (with no RoPE and a learnable null key-value sink). The backbone runs once per protein pair to produce chain-swap equivariant residue embeddings `(H_a, H_b)` and symmetric interface features `Z_ab`.
- **Three dynamical tiers:**
  1. **Tier 1 (Dynamical Surrogate):** Fast invariant heads predicting per-residue root-mean-square fluctuation (`RMSF`), pairwise contact persistence, complex interface RMSD (`iRMSD`) quantiles, native contact retention (`F_nat`), and experimental binding kinetics (`log10 k_off`) and affinity (`ddG`).
  2. **Tier 2 (Conservative CG-MLFF):** `O(3)`/`SE(3)`-equivariant conservative coarse-grained potential (`U_total = U_prior + U_ml`, `F = -grad_X U_total` in `float32`) trained with force matching and denoising score matching (Two-for-One).
  3. **Tier 3 (`SE(3)` Long-Stride Propagator):** Conditional flow-matching Implicit Transfer Operator (ITO) over `SE(3)` rigid residue frames `(t_i, R_i)` across multi-lag time strides `Delta t`.
- **SE(3) by default:** Datasets store `N, C_alpha, C, SC` coordinates in `float32` so exact `SE(3)` rigid residue frames are available everywhere. Coordinates, distances, rotations, and conservative force gradients always remain in `float32`; transformer projections and attention run in `bfloat16`.

## 2. PR Experiment Queue Workflow

Contributors and interns collaborate through pull requests (PRs); Synthyra executes approved GPU runs on supplied compute and merges results back to `main`.

1. **Propose an experiment:** Open a PR that adds:
   - A YAML specification in `queue/pending/<exp_id>.yaml` conforming strictly to `pairmd.config.ExperimentSpec` (Pydantic v2, `extra="forbid"`). Every spec must state `hypothesis`, `kill_gate`, `dataset_revision`, `split_id`, `seed`, `model_tier`, and requested `compute_notes`.
   - Any new model module, loss, or dataset loader under `src/pairmd/` plus unit tests under `tests/`.
2. **Verify locally before opening the PR (required):**
   ```bash
   pytest
   pairmd check-pr queue/pending/<exp_id>.yaml
   ```
   There are no GitHub Actions CI workflows; contributors run the local test suite and `pairmd check-pr` before requesting review. A PR must pass:
   - Strict Pydantic schema validation on the queued YAML spec.
   - Exact single-pass chain-swap symmetry (`<= 1e-5`) and `SE(3)` equivariance (`<= 1e-4`) tests.
   - Zero-leakage split verification tests.
   - The `< 30 s` CPU end-to-end smoke test (zero gradient on frozen embeddings, finite non-zero gradients on trainable parameters, valid `metrics.json` output).
3. **Execution and merge:** Synthyra reviews the PR, runs `pairmd run queue/pending/<exp_id>.yaml` inside Docker (`--gpus all --ipc=host`), writes `results/<exp_id>/metrics.json` and `results/<exp_id>/manifest.json` (with Weights & Biases run URL and git SHA), moves the spec to `queue/completed/<exp_id>.yaml`, regenerates `LEADERBOARD.md` via `pairmd leaderboard`, and merges into `main`.

## 3. Strict Data-Leakage and Evaluation Standards

- **Unified zero-leakage splits are non-negotiable:** All datasets in `Synthyra/PairMD-Starter` are split by building a unified similarity graph across every chain in every source (`ATLAS`, `mdCATH`, `DynaRepo`, `SKEMPI 2.0`, `DB5.5`, `PINDER`) using `MMseqs2` at `30%` sequence identity (`-c 0.8`), CATH superfamily / structural clustering, and `PINDER` interface clusters. Entire connected components are assigned to `train`, `val`, or `test`, purging monomer-to-complex transitivity leakage and partner-overlap leakage.
- **No silent cross-database duplication:** Every chain is canonicalized by sequence SHA-256 and deduplicated before splitting.
- **Validation selects checkpoints; test reports once:** Never pick the final epoch by default. Report validation and held-out test metrics side by side with 95% cluster-bootstrap confidence intervals against all mandatory baselines (`Static X_0`, `Gaussian Jitter`, `ProDy-style GNM/ANM`, and `Frozen ESMC-300 Ridge/MLP Probe`).
- **Physical validity gates:** Every trajectory or ensemble generator must report unfiltered `VAL-CA` (hard steric clash rate `< 3.0 A`, chain-break rate outside `[3.50, 4.19] A`), L-chirality accuracy (for frames), and rollout blow-up rate (`< 1%` target).
- **Classification metrics:** Whenever reporting binary contact or stability classification, always include PR AUC, ROC AUC, and balanced MCC.
- **License provenance:** Preserve per-entry license tags (`CC BY 4.0`, `Apache-2.0`, `CDLA-Permissive-2.0`, `Academic-Only`) in dataset manifests so downstream users can filter strictly commercial-safe subsets when needed.

## 4. Python Coding Standards

Follow these standards across all Python code in `src/pairmd/` and `tests/`:

1. **Imports:** Module docstring first, then `from __future__ import annotations`, then direct `import ...` statements before `from ... import ...` statements. Within each block, order standard library, third party, and repository local imports (blank line before local imports), followed by two blank lines.
2. **Direct, typed code:** Give every function one clear responsibility with explicit parameter and return type annotations. Raise ordinary exceptions (`ValueError`, `RuntimeError`) for invalid external inputs and use `assert` for internal invariants. Never add silent fallback cascades, empty `except` blocks, or `pytest.skip` / `xfail` to force green tests.
3. **Naming and numerical notation:** Use lowercase snake case for descriptive Python identifiers (`hidden_states`, `frame_rotations`, `attention_mask`). Follow shared mathematical capitalization for short symbols in equations, docstrings, and comments: lowercase for scalars and vectors (`l`, `d`, `t`, `x`), uppercase for matrices and tensors of rank two or greater (`H`, `X`, `R`, `Z`).
4. **Tensor shape traces:** Annotate every non-trivial PyTorch or NumPy transformation with exact symbolic shapes, e.g. `# (b, l_a, d_model)`. Define dimension symbols (`b`, `l_a`, `l_b`, `d`, `f`) in the module or function docstring.
5. **Cohesion:** Keep helpers beside the module that owns them. Do not create catch-all `utils.py`, `helpers.py`, `common.py`, or `misc.py` files.
6. **Determinism and GPU hygiene:** Call `pairmd.train.set_deterministic(seed)` at startup. Run GPU workloads inside Docker with `--ipc=host`. Pilot any training run expected to exceed 10 minutes before launching full runs.
7. **Credentials and data hygiene:** Never commit secrets, tokens, raw trajectory binaries, model weights, or large generated data files to git. Load `HF_TOKEN` and `WANDB_API_KEY` solely from environment variables.

## 5. Documentation and Prose Standards

- State outcomes first, backed by concrete measurements, splits, and controls.
- Keep claims strictly inside the evidence; report null or failed ablations as plainly as improvements.
- Use plain American English, the Oxford comma, numerals with `%` (never the spelled-out word `percent`), and no em dashes or emojis.
- Update `docs/explainer.md` whenever adding a new model family, representation, or baseline so collaborators outside protein ML can follow the exact equations, tensor shapes, and experimental evidence.
