# PairMD 12-Week Open-Source Research Trajectory

This roadmap organizes the `Synthyra/PairMD` academic collaboration into five phased, falsifiable milestones. Collaborators refine hypotheses and submit experiment specifications via pull requests to `queue/pending/`; Synthyra executes approved specs on supplied GPU compute and merges verified metric receipts into `main`.

## Core Scientific Questions

1. **Dataset leverage under zero leakage:** Which combinations of monomer MD (`ATLAS`, `mdCATH` with atomic forces, `BioEmu-1` AMBER ensembles, `IDRome`), complex MD (`DynaRepo`, `DESRES` association holdout), apo-holo structural benchmarks (`PINDER`, `DB5.5`), and experimental kinetics (`SKEMPI 2.0`) maximize held-out generalization on unseen protein-protein interfaces?
2. **Best `f(a, b) -> y` architecture over frozen `ESMC-300` (layer 23 + structure stream):** How do interleaved intra-chain self-attention and synchronous bidirectional cross-attention (`PairConditioner`) compare against concatenated joint self-attention (`Dyad`-style), lightweight pairformers, and geometric message passing when conditioned on precomputed `1,216-d` frozen features?
3. **Cost-optimal dynamical formulation:** Across a fixed single-GPU budget, how do fast dynamical surrogates (Tier 1), conservative coarse-grained ML force fields (Tier 2), and `SE(3)` rigid-frame conditional flow-matching propagators (Tier 3) trade off structural fidelity (`RMSF`, pairwise distance `JSD`, `VAL-CA`), complex stability (`iRMSD`, `F_nat(t)`), and kinetic ranking (`log10 k_off`)?

## Phased Schedule and Falsifiable Gates

![Operating Envelope and 12-Week Execution Roadmap](figures/fig_stage5_funnel_roadmap.png)

| Weeks | Phase | Scope & Pre-Registered Hypotheses | Est. Single-GH200 Compute | Gate & Pivot Criterion |
| --- | --- | --- | ---: | --- |
| W1-W2 | **P0: Corpus & Leakage Audit** | Scale starter corpus (`ATLAS`, `mdCATH`, `DynaRepo`, `SKEMPI 2.0`, `DB5.5`, `PINDER`), verify `MMseqs2 c30` + interface closure, validate `ESMC-300` cache and baseline floors. | 0.5-2 GPU-h | **G0:** Zero cross-split sequence/structure/interface overlap; `GNM` and frozen `ESMC-300` Ridge baselines verified with 95% CIs. |
| W3-W4 | **P1: Tier 1 Surrogate & `f(a,b)` Ablations** | Ablate interleaved SA/CA depth, null KV sink, pair bias, and decoupled kinetics heads against `GNM`/`ANM` and frozen linear probes on RMSF, `F_nat`, `iRMSD`, and `SKEMPI 2.0` `log10(k_off)`. | 1-4 GPU-h | **G1:** Beat frozen `ESMC-300` linear probe and static geometry controls on held-out `RMSF r` and pair contact `PR AUC` while passing exact symmetry `<= 1e-5`. |
| W5-W7 | **P2: Tier 2 Conservative CG-MLFF** | Scale hybrid Force Matching (`mdCATH`) + Two-for-One DSM (`ATLAS` + `DynaRepo`); ablate 1-bead `C_alpha` vs. 2-bead `C_alpha+SC` and `PaiNN` vs. `TensorNet` priors. | 8-20 GPU-h | **G2:** Achieve `SE(3)` force equivariance `<= 1e-4`, rollout `VAL-CA >= 95%`, blow-up `< 1%`, and beat lookup-table CG baselines on held-out complex `F_nat(t)`. |
| W8-W10 | **P3: Tier 3 `SE(3)` Long-Stride Propagator** | Train multi-lag `SE(3)` rigid-frame IPA flow matching across `Delta t` (`0.1-50 ns`) plus equilibrium pairs; test apo-to-holo relaxation on `DB5.5`/`PINDER` and hybrid Tier 3 + Tier 2 cleanup. | 10-25 GPU-h | **G3:** Beat static `X_0` and Gaussian jitter on pairwise distance `JSD`, improve unbound-to-bound `iRMSD`, and maintain `VAL-CA >= 95%`. |
| W11-W12 | **P4: Cross-Force-Field Generalization & Paper** | Cross-force-field test (CHARMM train -> AMBER `DynaRepo` / `BioEmu-1` test), optional academic-only `DESRES` kinetics holdout, multi-seed final reproducibility, open-source release and preprint. | 4-10 GPU-h | **G4:** Full 3-seed leaderboard on `Synthyra/PairMD-Starter` with reproducible Docker build, explainer docs, and clean paper artifacts. |
