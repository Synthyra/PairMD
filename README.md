# PairMD

**Open-source research collaboration on coarse-grained protein and protein-protein pair molecular dynamics conditioned on frozen `ESMC-300` embeddings.**

`Synthyra/PairMD` explores which public datasets, zero-leakage splits, and interleaved self- and cross-attention neural architectures best leverage frozen `ESMC-300` (layer 23 fused with the `ESMFold2-300` structure stream) to model protein and protein-pair conformational dynamics, interface stability, and binding kinetics at low training cost.

![PairMD Architecture Pipeline](docs/figures/fig_cg_pair_md_architecture.png)

## Architecture Overview

1. **Frozen Independent Protein Encoding (`1,216-d` per residue, `bfloat16`):** Each chain is embedded once independently via frozen `ESMC-300` (`Synthyra/ESMplusplus_small`, layer 23, `960-d`) concatenated with the `ESMFold2-300` structure stream (`256-d`).
2. **Shared `f(a, b) -> y` Interleaved Backbone (`PairConditioner`):** Weight-shared `StreamFusion` followed by synchronous interleaved blocks of intra-chain self-attention (with chain-local RoPE) and bidirectional inter-chain cross-attention (no RoPE, with a learnable null key-value sink). Guarantees exact single-pass chain-swap equivariance (`<= 1e-5`).
3. **Three Dynamical Model Tiers (all `SE(3)`-native):**
   - **Tier 1 (`DynamicalSurrogate`):** Fast invariant predictor of per-residue RMSF, inter-chain contact persistence, complex `iRMSD` quantiles, `F_nat`, and decoupled `SKEMPI 2.0` `log10(k_off)` / `ddG`.
   - **Tier 2 (`ConservativeCGMLFF`):** `O(3)`/`SE(3)`-equivariant `PaiNN` conservative potential (`U_total = U_prior + U_ml`, `F = -grad_X U_total` in `float32`) with analytical bonded/angle/repulsive priors, trained via Force Matching (`mdCATH`) + Two-for-One Denoising Score Matching (`ATLAS` + `DynaRepo`).
   - **Tier 3 (`SE3FramePropagator`):** `SE(3)` rigid backbone frame multi-lag Conditional Flow Matching / Implicit Transfer Operator (ITO) with Invariant Point Attention (IPA) and AdaLN-Zero conditioning over `(t_i, R_i)`.

## Quick Start

```bash
pip install -e ".[dev,md]"
pytest
pairmd check-pr queue/pending/intern_01_tier1_no_null_sink_ablation.yaml
```

## Starter Dataset

Precomputed trajectories (`N, C_alpha, C, SC` coordinates, `mdCATH` `C_alpha` forces, `SKEMPI 2.0` kinetics), unified zero-leakage splits (`unified_c30_interface_v1`), and frozen `ESMC-300` layer-23 + `ESMFold2-300` structure-stream embeddings are hosted publicly at [`Synthyra/PairMD-Starter`](https://huggingface.co/datasets/Synthyra/PairMD-Starter).

## Documentation & Collaboration

- **[Baseline & Architecture Explainer](docs/explainer.md):** Step-by-step plain-words primer, matrix/tensor equations, symbol tables, diagrams, worked numerical examples, and experiment cards for every baseline and tier.
- **[12-Week Research Trajectory](docs/research_trajectory.md):** Phased open-source roadmap, falsifiable gates, and open research questions.
- **[Dataset & Leakage Protocol](docs/datasets.md):** Public dataset catalog, license tags, and unified `MMseqs2 c30` + interface-cluster zero-leakage splitting standard.
- **[PR Experiment Queue](queue/README.md):** How collaborators submit experiment PRs under `queue/pending/` for compute execution and merge into `main`.
- **[Leaderboard](LEADERBOARD.md):** Automatically generated from committed `results/*/metrics.json` receipts.
- **[AGENTS.md](AGENTS.md):** Binding coding, testing, determinism, and collaboration rules for contributors and agents.

## License

Released under the [MIT License](LICENSE). Individual upstream datasets retain their own permissive or academic licenses as recorded per row in `Synthyra/PairMD-Starter`.
