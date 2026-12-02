# PairMD Explainer: How Every Baseline and Dynamical Tier Works

This explainer is written so a collaborator outside protein machine learning (for example, a biophysicist or structural biologist) can follow every piece of `Synthyra/PairMD`: the literature foundations behind our design choices, what goes into the frozen representations, what each baseline computes, how the interleaved pair backbone and all three dynamical tiers work mathematically, and how every experiment is judged.

## Literature-to-Design Foundations

| Research Stream | Key Prior Work | Core Empirical Lesson | PairMD Design Choice |
| --- | --- | --- | --- |
| **ENMs & Physics CG** | ProDy (Bakan 2011), ATLAS (Vander Meersche 2024), Martini 3 (Souza 2021; Thomasen 2024), CALVADOS 3 (Cao 2024) | Zero-parameter GNM reaches `r = 0.75-0.78` on monomer RMSF; physics CG models struggle on sequence-specific folded interfaces. | Mandatory `GNM`/`ANM` and Ridge controls on identical splits; optional CLI CG baselines. |
| **Conservative CG-MLFFs** | CGSchNet (Husic 2020), PaiNN (Schutt 2021), TensorNet (Simeon 2023), Fu et al. (TMLR 2023), Two-for-One DSM (Arts 2023) | Static force RMSE misses rollout blow-up; conservative `-grad U` + analytical priors + DSM cut force-labeled MD needs up to 100x. | Tier 2 `PaiNN` + analytical priors; hybrid `mdCATH` FM + `ATLAS`/`DynaRepo` DSM; `VAL-CA` gate. |
| **Long-Stride ITOs** | AlphaFlow (Jing 2024), BioEmu1/2 (Lewis 2025; Gastegger 2026), ITO (Schreiner 2023), PLaTITO (Antoniadis 2026) | Multi-lag `SE(3)` flow matching crosses microsecond barriers; frozen `ESMC-300M` boosts generalization ~10x cheaper. | Cached frozen `ESMC-300` L23 + struct stream; Tier 3 `SE(3)` rigid-frame IPA flow-matching ITO. |
| **Pair Models & Kinetics** | TUnA (Ko 2024), MINT (Ullanat 2025), SKEMPI 2.0 (Jankauskaite 2019), DB5.5 (Vreven 2015), DESRES (Pan 2019) | Synchronous Bi-CA + null sink guarantees exact pair symmetry; scarce `k_off` complexes overfit easily. | Exact-swap `PairConditioner` (`<= 1e-5`); decoupled kinetics anchor + zero-init residual head. |
| **Leakage Controls** | PINDER (Kovtun 2024), DynaRepo (Mokhtari 2026), mdCATH (Mirarchi 2024) | Global 30% sequence-identity splits leak `>50%` of interfaces and permit monomer-to-complex transitivity. | Unified `MMseqs2 c30` + CATH + complex connected-component split (`assert_zero_leakage`). |

---

## Part 1: Plain-Words Primer (In Teaching Order)

### 1.1 Frozen `ESMC-300` Layer-23 and Structure-Stream Embeddings

**What it is and what it is not.** The frozen embedding is neither a trainable model parameter nor a 3D coordinate trajectory. It is a fixed numerical table computed once per unique amino-acid sequence by running `Synthyra/ESMplusplus_small` (`ESMC-300`, 300M parameters, 30 transformer layers) in `bfloat16` without updating any weights.

**Why layer 23 plus the structure stream instead of the final layer.** Layer 30 of a masked language model specializes in predicting masked amino-acid identities. Probing studies across ESMC models show that structural, biophysical, and interaction signals peak around 75% depth (layer 23 of 30 in `ESMC-300`, width 960). In parallel, `ESMFold2-300` learned four small frozen projection tensors (`base_z_combine` over all 31 hidden states plus a LayerNorm and linear map to width 256) trained directly for 3D folding. Concatenating both streams gives a `1,216`-dimensional residue descriptor in one forward pass without running a full 3D folding trunk.

**Numbered steps (for one chain of length `l`):**
1. Tokenize sequence `s` with `[CLS]` and `[EOS]` tokens and run frozen `ESMC-300` to obtain all 31 hidden state matrices `H^(0), ..., H^(30)`, each of shape `(l + 2, 960)`.
2. Strip `[CLS]` and `[EOS]` from layer 23 to get `H^(23)` of shape `(l, 960)`, where row `i` describes residue `i`.
3. Project every hidden state `k = 0..30` into width 256 and mix with softmax layer weights `alpha = softmax(w_logits)`:
   $$P^{(k)} = \mathrm{LayerNorm}(H^{(k)}) W_{\mathrm{proj}}^\top, \qquad S = \sum_{k=0}^{30} \alpha_k P^{(k)} \in \mathbb{R}^{l \times 256}$$
4. Cache `(H^(23), S)` once in `bfloat16` keyed by `SHA-256(sequence)` (`2.43 KB` per residue; `~7.1 GB` for 10,000 proteins of length 300).

**Symbol table (concrete example: chain A with `l_a = 150` residues):**

| Symbol | Meaning | Kind | Symbolic Shape | Concrete Shape |
| --- | --- | --- | --- | --- |
| `H^(23)_a` | Frozen `ESMC-300` layer-23 activations | Computed (cached once) | `(l_a, 960)` | `(150, 960)` |
| `S_a` | Frozen `ESMFold2-300` structure stream | Computed (cached once) | `(l_a, 256)` | `(150, 256)` |
| `w_logits` | Softmax layer mixture weights (`base_z_combine`) | Fixed weight | `(31,)` | `(31,)` |
| `W_proj` | Linear structural map (`base_z_linear.1.weight`) | Fixed weight | `(256, 960)` | `(256, 960)` |

**Why separate normalization matters (measured directly on `ESMC-300`).** On a 33-residue test peptide run on GH200, `||H^(23)||_F = 2901.3` whereas `||S||_F = 70.1`, a **41x scale gap**. Concatenating them raw would allow `H^(23)` to drown out the 256-d structure stream. `StreamFusion` therefore applies independent `RMSNorm(960)` and `RMSNorm(256)` to each stream before the linear projection.

---

### 1.2 The `f(a, b) -> y` Interleaved `PairConditioner`

**What it is and what it is not.** `PairConditioner` (`src/pairmd/backbone.py`) is the shared trainable front end (~5M parameters at `d = 256`, 4 layers). Unlike an independent dual encoder that compresses each protein alone before a dot product, `PairConditioner` lets residues on chain A directly attend to residues on chain B (`f(a, b) -> y`). Crucially, it runs **once per protein pair** before any MD rollout, not inside the inner force loop.

**Numbered steps:**
1. **Weight-shared `StreamFusion`:** Map chain A and chain B independently with the same parameters:
   $$H_a^{(0)} = \mathrm{RMSNorm}\!\left(\mathrm{MLP}\!\left([\mathrm{RMSNorm}(H_a^{(23)}),\; \mathrm{RMSNorm}(S_a)]\right)\right) \in \mathbb{R}^{l_a \times d}$$
   and identically for `H_b^(0)` of shape `(l_b, d)`.
2. **Intra-chain rotary self-attention (RoPE):** Update `H_a` and `H_b` independently with shared attention weights and chain-local residue positions `0..l_a-1` and `0..l_b-1` (zero positional leakage across chains).
3. **Synchronous (Jacobi) bidirectional cross-attention with null KV sink:** Compute both cross-chain messages from the **same** pre-cross-attention states `(N_a, N_b)` with shared weights and **no RoPE**:
   $$C_a = \mathrm{CrossAttn}(Q=N_a,\; K=[N_b, k_{\mathrm{sink}}],\; V=[N_b, v_{\mathrm{sink}}]), \qquad C_b = \mathrm{CrossAttn}(Q=N_b,\; K=[N_a, k_{\mathrm{sink}}],\; V=[N_a, v_{\mathrm{sink}}])$$
   The learnable sink `(k_sink, v_sink)` lets non-interface residues attend to "no partner contact" instead of forcing softmax weight onto unrelated partner residues. Because both directions read identical inputs simultaneously, swapping `(A, B)` to `(B, A)` swaps `(H_a, H_b)` exactly (`<= 1e-5` in one forward pass).
4. **Shared SwiGLU feed-forward network** and **symmetric pair readout `Z_ab`:** Project `U_a = H_a W_p`, `U_b = H_b W_p`, and form:
   $$Z_{ab}[i, j] = \mathrm{MLP}\!\left([U_a[i] \odot U_b[j],\; |U_a[i] - U_b[j]|,\; \tfrac{1}{2}(U_a[i] + U_b[j])]\right) \in \mathbb{R}^{d_p}$$
   which satisfies `Z_ba = Z_ab^T` exactly. Single-chain monomers skip step 3 cleanly and reuse the exact same weights.

```mermaid
flowchart LR
  A["Chain A frozen (l_a x 1216)"] --> FA["StreamFusion (shared)"]
  B["Chain B frozen (l_b x 1216)"] --> FB["StreamFusion (shared)"]
  FA --> SA["Intra-chain RoPE Self-Attention"]
  FB --> SA
  SA --> CA["Synchronous Bi-CA (no RoPE + null sink)"]
  CA --> FFN["Shared SwiGLU FFN (x4 blocks)"]
  FFN --> OUT["Static (H_a, H_b, Z_ab)"]
  OUT --> T1["Tier 1: Surrogate"]
  OUT --> T2["Tier 2: Conservative CG-MLFF"]
  OUT --> T3["Tier 3: SE(3) Flow Propagator"]
```

![PairMD Tensor Pipeline](figures/fig_cg_pair_md_architecture.png)

---

### 1.3 `SE(3)` Rigid Residue Frames and Physical Validity

**What it is.** A rigid frame `T_i = (t_i, R_i)` places residue `i` at its alpha-carbon coordinate `t_i = x_{CA,i} in R^3` and gives its local peptide-plane orientation via a proper `3 x 3` rotation matrix `R_i in SO(3)` (`R_i^T R_i = I`, `det(R_i) = +1`) constructed by Gram-Schmidt orthogonalization of `(C_i - CA_i)` and `(N_i - CA_i)`.

**Why float32 is mandatory for geometry.** `bfloat16` carries only 7 mantissa bits (~0.01-0.05 A rounding error at 20 A), which breaks conservative force energy conservation and introduces bond jitter. All coordinates, frames, distances, and force gradients in PairMD therefore execute strictly in `float32`.

**Worked example of `VAL-CA` physical validity (made-up 4-frame trajectory):**

| Frame | Min non-bonded `d(CA, CA)` | Min/Max consecutive `CA-CA` bond | Hard Clash (`< 3.0 A`)? | Bond Break (`[3.50, 4.19] A`)? | Passes `VAL-CA`? |
| --- | ---: | --- | --- | --- | --- |
| Frame 0 | `4.12 A` | `3.79 / 3.82 A` | No | No | **Yes** |
| Frame 1 | `2.65 A` | `3.78 / 3.84 A` | **Yes** | No | **No** |
| Frame 2 | `3.95 A` | `3.80 / 4.61 A` | No | **Yes** | **No** |
| Frame 3 | `3.42 A` | `3.77 / 3.83 A` | No (soft clash `< 3.5 A`) | No | **Yes** |

Result for this 4-frame toy trajectory: `VAL-CA = 2/4 = 0.50`, `hard_clash_rate = 0.25`, `soft_clash_rate = 0.50`, `bond_break_rate = 0.25`.

---

### 1.4 Mandatory Baselines: What Goes Into Each One

Every learned model must beat four mandatory baselines evaluated on the **exact same zero-leakage test split**:

1. **Static Structure (`X_0`):** Repeats the initial structure for all frames (`RMSF = 0`, `F_nat = 1.0`). Measures pure crystal-to-MD drift on pairwise distance Jensen-Shannon divergence (`JSD`).
2. **Calibrated Gaussian Jitter (`X_0 + eps`):** Adds isotropic Gaussian noise `eps ~ N(0, sigma^2 I)` with `sigma` calibrated on the validation set's median RMSF (`sigma = median_RMSF_val / sqrt(3)`). Tests whether a generative model captures correlated collective motions rather than isotropic thermal noise.
3. **Gaussian and Anisotropic Network Models (`GNM` and `ANM`, zero trainable parameters):**
   - `GNM` connects `C_alpha` pairs within `10.0 A` into an `l x l` Kirchhoff matrix `Gamma` (`Gamma_ij = -1` for contacts, `Gamma_ii = deg(i)`). Its pseudoinverse diagonal gives relative flexibility `RMSF_i proportional to sqrt([Gamma^+]_ii)`. Because buried core residues have high degree and surface loops have low degree, `GNM` alone achieves strong per-target RMSF correlation (`r ~ 0.70-0.78` on monomer MD) with zero training!
   - `ANM` builds the `3l x 3l` directional Hessian matrix (cutoff `15.0 A`) to extract slow 3D collective normal modes.
4. **Frozen `ESMC-300` Ridge Linear Probe (`1,217` parameters):** Fits L2-regularized linear regression (`alpha = 100`) directly from concatenated frozen `[H^(23), S]` (`1,216-d`) to `log(RMSF + 0.05)` on train residues (and from symmetric pooled pair embeddings `[0.5*(p_a+p_b), |p_a-p_b|, p_a*p_b]` to `SKEMPI 2.0` `log10 k_off`). Isolates how much signal comes from the frozen representation alone versus the learned interleaved SA/CA backbone and 3D dynamics.

---

### 1.5 Three Dynamical Model Tiers

- **Tier 1 (`DynamicalSurrogate`, `src/pairmd/models/surrogate.py`):** Predicts per-residue `log(RMSF + 0.05)` from `(H_a, H_b)`, inter-chain contact persistence from `Z_ab`, complex `iRMSD` quantiles and `F_nat` from symmetric attention-pooled vectors, and `log10(k_off)` via a frozen-feature anchor plus zero-initialized cross-attention residual.
- **Tier 2 (`ConservativeCGMLFF`, `src/pairmd/models/cg_mlff.py`):** Feeds static `(H_a, H_b)` into a `PaiNN` `O(3)`-equivariant scalar-vector message-passing potential (`U_total = U_prior + U_ml`, `F = -grad_X U_total` in `float32`). Analytical priors (`U_prior`) enforce harmonic `3.80 A` consecutive `CA-CA` bonds, `1-3` angle bounds `[4.5, 7.4] A`, and quartic excluded-volume repulsion below `3.80 A`. Trained jointly with Force Matching on `mdCATH` atomic forces and conservative Two-for-One Denoising Score Matching (`||sigma * F(X + sigma*eps) + eps||^2`) on `ATLAS` and `DynaRepo`.
- **Tier 3 (`SE3FramePropagator`, `src/pairmd/models/propagator.py`):** Predicts multi-lag transitions `T_0 -> T_1` across lag `Delta t` using `SE(3)`-equivariant Invariant Point Attention (`IPA`) conditioned on static `(H_a, H_b, Z_ab)`, flow time `tau in [0, 1]`, `log(Delta t)`, and strictly `SE(3)`-invariant relative poses between `T_tau` and `T_0`. Trains in one forward pass per step via linear optimal-transport translation velocity matching plus `SO(3)` geodesic angular velocity matching.

---

### 1.6 Zero-Leakage Unified Split Protocol (`unified_c30_interface_v1`)

Every unique chain across `ATLAS`, `mdCATH`, `DynaRepo`, `SKEMPI 2.0`, `DB5.5`, and `PINDER` is clustered jointly by `MMseqs2` (`--min-seq-id 0.30 -c 0.80`) and closed under CATH superfamily, complex co-occurrence, and interface-cluster edges into connected components (`src/pairmd/data/splits.py`). Entire connected components stay inside one split (`train`, `val`, or `test`), eliminating sequence homology leakage, bipartite partner-overlap leakage, and monomer-to-complex transitivity leakage. All summary metrics report 95% cluster-bootstrap confidence intervals resampled over these connected components.

---

## Part 2: Seeded Experiment Cards

*All four seeded runs below executed deterministically (`seed = 42`) on a single NVIDIA GH200 GPU in **0.551 total GPU-hours** (`33 minutes` wall time) against [`Synthyra/PairMD-Starter`](https://huggingface.co/datasets/Synthyra/PairMD-Starter) (`revision = ddd9d0b08dc45b7ffa988d381bc389a1cffa0a88`, `2,476` total systems, `2,894` unique chains; `unified_c30_interface_v1` zero-leakage split: `train = 1,733`, `val = 372`, `test = 371`; evaluated on the `L <= 512` cohort of `n_val = 217` [60 monomers, 157 pairs] and `n_test = 250` [90 monomers, 160 pairs]). Every number comes directly from committed `results/seed_00..seed_03/metrics.json` receipts.*

### Summary Comparison Across Seeded Runs (Held-Out `test`, `unified_c30_interface_v1`)

![Measured GH200 Seeded Benchmark Floor](figures/fig_seed_benchmark_floor.png)

| Experiment | Tier | Params | Selected Epoch | Val RMSF `r` | Test RMSF `r` (95% CI) | Test Pair JSD | Test `VAL-CA` | Hard Clash | Blow-up | GPU h |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `seed_00` (`Static X_0`) | Baseline | `0` | `0` | n/a | n/a | `0.402` | `1.000`* | `0.000` | `0.000` | `0.008` |
| `seed_00` (`Gaussian Jitter`) | Baseline | `1` | `0` | n/a | n/a | `0.2565` | `0.000` | `0.917` | n/a | `0.008` |
| `seed_00` (`GNM`, `r_c=10 A`) | Baseline | `0` | `0` | `0.670` | `0.689 [0.663, 0.740]` | n/a | n/a | n/a | n/a | `0.008` |
| `seed_00` (`ANM`, `r_c=15 A`) | Baseline | `0` | `0` | `0.692` | `0.717 [0.704, 0.751]` | n/a | n/a | n/a | n/a | `0.008` |
| `seed_00` (`ESMC-300 Ridge`) | Baseline | `1,217` | `0` | `0.556` | `0.514 [0.479, 0.615]` | n/a | n/a | n/a | n/a | `0.008` |
| `seed_01` (`DynamicalSurrogate`) | Tier 1 | `5,186,378` | `5 / 20` | `0.639` | **`0.621 [0.573, 0.702]`** | n/a | n/a | n/a | n/a | `0.088` |
| `seed_02` (`ConservativeCGMLFF`) | Tier 2 | `4,698,115` | `8 / 15` | `-0.114` | `-0.117 [-0.170, -0.076]` | `0.365` | **`0.717`** | **`0.000`** | **`0.000`** | `0.238` |
| `seed_03` (`SE3FramePropagator`) | Tier 3 | `5,856,928` | `15 / 15` | `0.441` | `0.466 [0.408, 0.520]` | **`0.2562`** | `0.050` | `0.647` | **`0.000`** | `0.217` |

*\*`Static X_0` trivially repeats the crystal/initial MD frame with zero motion.*

---

### Card B0: Mandatory Model-Free and Frozen-ESMC-300 Linear Baselines (`seed_00_baselines_esmc300`)
- **In plain terms:** Before training any neural network, we measure how well zero-parameter spring-network physics (`GNM`/`ANM`), isotropic thermal jitter, and a standardized linear probe on frozen `ESMC-300` embeddings predict residue flexibility and pairwise distance distributions on unseen protein families.
- **Question:** What accuracy and validity floors do model-free physics and linear probes establish on `unified_c30_interface_v1`?
- **Model:** Static `X_0`, calibrated Gaussian noise, `GNM` (`r_c = 10 A`), `ANM` (`r_c = 15 A`), and standardized Ridge probe (`1,217` params) on frozen `ESMC-300` (`1,216-d`).
- **Data:** `Synthyra/PairMD-Starter @ ddd9d0b0` (`n_val = 217`, `n_test = 250` for `L <= 512`, plus `SKEMPI 2.0` WT kinetics complexes).
- **Measured Result (`0.008 GPU-h`, 29 s):**
  - **Structure-based ENMs (0 params):** `GNM` reaches `val r = 0.670 [0.644, 0.686]` and `test r = 0.689 [0.663, 0.740]` (monomers `0.738`, pairs `0.676`); `ANM` reaches `val r = 0.692 [0.676, 0.719]` and `test r = 0.717 [0.704, 0.751]`.
  - **Sequence-only Frozen `ESMC-300` Ridge Probe (`1,217` params):** `val r = 0.556 [0.542, 0.601]`, `test r = 0.514 [0.479, 0.615]` (monomers `0.553`, pairs `0.487`; global Spearman `rho = 0.388`, `MAE = 1.13 A`). Pair swap max diff = `0.0`.
  - **Ensemble JSD & Validity:** Static `X_0` gives `test JSD = 0.402` (`val = 0.391`); Calibrated Gaussian Jitter lowers `test JSD` to `0.2565` (`val = 0.246`) but completely fails physical geometry (`VAL-CA = 0.000`, `hard_clash_rate = 0.917`).
  - **Experimental `SKEMPI 2.0` WT `log10(k_off)` Ridge Probe:** `val r = 0.441` (`rho = 0.460`, `MAE = 1.24`), `test r = 0.181` (`rho = 0.236`, `MAE = 1.50`).
- **Impact & Limits:** Confirms that `GNM`/`ANM` remain formidable structure-informed baselines (`r = 0.69-0.72`) and that isotropic Gaussian noise looks competitive on distance JSD (`0.2565`) only until checked with `VAL-CA` (`0.000`).

### Card T1: Tier 1 Dynamical Summary and Interface Surrogate (`seed_01_tier1_surrogate_esmc300`)
- **In plain terms:** Tests whether a 4-layer exact-symmetric interleaved self- and cross-attention transformer over frozen `ESMC-300` embeddings outperforms the per-residue linear probe on flexibility and complex interface persistence.
- **Question:** Does `PairConditioner` (`f(a, b) -> y`) beat the frozen `ESMC-300` Ridge probe on held-out RMSF and predict inter-chain contact persistence (`PR AUC`, `ROC AUC`, `balanced MCC`)?
- **Model:** `DynamicalSurrogate` (`5,186,378` params; `d_model = 256`, `4` interleaved SA/CA blocks, null KV sink, no 3D `pair_bias`).
- **Data:** `Synthyra/PairMD-Starter @ ddd9d0b0` (`unified_c30_interface_v1`).
- **Measured Result (validation-selected epoch `5 / 20`, `0.088 GPU-h`):**
  - **RMSF (sequence-only, no input 3D coordinates):** `val r = 0.639 [0.607, 0.676]`, `test r = 0.621 [0.573, 0.702]` (**`+0.107`** Pearson `r` over the Frozen `ESMC-300` Ridge probe; monomers `0.664 [0.632, 0.794]` vs Ridge `0.553`; pairs `0.585 [0.533, 0.663]` vs Ridge `0.487`).
  - **Exact symmetry check:** `pair_swap_rmsf_max_diff = 0.0`, `pair_swap_koff_max_diff = 0.0`.
  - **Sparse interface contacts & complex stability (diagnostic finding):** Without positive-class reweighting (`pos_weight`) or geometric 3D `pair_bias`, unweighted BCE over `~0.3%` positive residue-pair contacts collapses (`test PR AUC = 0.0028`, `ROC AUC = 0.470`, `balanced MCC = 0.0`; `pair_fnat r = 0.017`, `pair_irmsd_q50 r = 0.073`).
- **Impact & Next Intern PRs:** Proves interleaved SA/CA over frozen `ESMC-300` adds substantial (`+0.107 r`) sequence-to-dynamics signal at `< 0.1 GPU-h`. Immediate Phase P1 PRs: (1) ablate the null KV sink (`queue/pending/intern_01_tier1_no_null_sink_ablation.yaml`), (2) add focal / `pos_weight` contact loss, and (3) inject initial 3D distance `pair_bias` into `PairConditioner`.

### Card T2: Tier 2 Conservative `PaiNN` CG-MLFF (`seed_02_tier2_cg_mlff_esmc300`)
- **In plain terms:** Tests whether conditioning a conservative `O(3)`-equivariant neural force field (with analytical bond and steric-clash priors) on frozen `ESMC-300` embeddings produces physically valid, clash-free Langevin rollouts.
- **Question:** Can hybrid Force Matching (`mdCATH`) + Two-for-One DSM (`ATLAS`, `DynaRepo`) achieve exact `SE(3)` force equivariance, high `VAL-CA`, and `0%` rollout blow-up on unseen families?
- **Model:** `ConservativeCGMLFF` (`4,698,115` params; `PaiNN`, `3` interaction layers, `h = 128`, `r_cut = 12 A`, analytical bonded/1-3/repulsive priors, 1-bead `C_alpha`).
- **Data:** `Synthyra/PairMD-Starter @ ddd9d0b0` (`unified_c30_interface_v1`; stratified 32-system rollout evaluation: 16 monomers + 16 pairs).
- **Measured Result (validation-selected epoch `8 / 15`, `0.238 GPU-h`):**
  - **Physical validity (`test` 40-step Langevin rollouts):** **`VAL-CA = 0.717`**, **`hard_clash_rate = 0.000`**, **`blowup_rate = 0.000`**, `bond_break_rate = 0.283` (massive jump from Gaussian Jitter's `VAL-CA = 0.000` and `91.7%` hard clashes).
  - **Distribution & flexibility:** `test pairwise_dist_jsd = 0.365` (`val = 0.351`), beating Static `X_0` (`0.402`), while short 40-step Langevin rollouts yield `test RMSF r = -0.117 [-0.170, -0.076]` (`val = -0.114`).
  - **Exact symmetry & `SE(3)` check:** `pair_swap_cond_max_diff = 0.0`, `se3_energy_max_diff = 2.44e-4` (1 ULP `float32`), `se3_force_max_diff = 1.09e-4`.
- **Impact & Next Intern PRs:** Analytical priors + conservative gradients eliminate steric clashes (`0.0%`) and explosions (`0.0%`). The negative RMSF correlation in short 40-step rollouts diagnoses two concrete Phase P2 levers: (1) rescale `mdCATH` force-matching loss (`kcal/(mol*A)`) to match dimensionless `k_B T` DSM scores so forces do not over-damp loop fluctuations, (2) run longer Langevin equilibration (`500-2,000` steps), and (3) test the 2-bead `C_alpha + SC` toggle (`queue/pending/intern_02_tier2_2bead_casc.yaml`).

### Card T3: Tier 3 `SE(3)` Rigid-Frame Flow-Matching Propagator (`seed_03_tier3_se3_propagator_esmc300`)
- **In plain terms:** Tests whether an `SE(3)`-equivariant Invariant Point Attention flow matcher conditioned on frozen `ESMC-300` `f(a, b)` states can jump directly across nanosecond lags `Delta t` in 12 ODE steps.
- **Question:** Does `SE3FramePropagator` beat static `X_0` and Gaussian jitter on pairwise distance `JSD` and capture real residue flexibility while maintaining exact `SE(3)` velocity equivariance?
- **Model:** `SE3FramePropagator` (`5,856,928` params; `3` IPA layers, `h = 192`, `6` heads, `12` Euler ODE steps).
- **Data:** `Synthyra/PairMD-Starter @ ddd9d0b0` (`unified_c30_interface_v1`; stratified 32-system rollout evaluation: 16 monomers + 16 pairs).
- **Measured Result (validation-selected epoch `15 / 15` — still improving, `val_loss` dropped `1.721 -> 0.267`, `0.217 GPU-h`):**
  - **Ensemble flexibility & distribution:** Achieves **`test RMSF r = 0.466 [0.408, 0.520]`** (`val = 0.441`; monomers `0.492`, pairs `0.450`) from generated 3D coordinate ensembles and **`test pairwise_dist_jsd = 0.2562`** (`val = 0.2440`), beating both Static `X_0` (`0.402`) and Calibrated Gaussian Jitter (`0.2565`) in only 15 epochs!
  - **Physical validity & exact `SE(3)` check:** **`blowup_rate = 0.000`**, `VAL-CA = 0.050`, `hard_clash_rate = 0.647`, `bond_break_rate = 0.950`; `pair_swap_cond_max_diff = 0.0`, `se3_v_trans_max_diff = 3.30e-6`, `se3_omega_local_max_diff = 4.54e-7`.
- **Impact & Next Intern PRs:** Highlights the clean complementarity between Tier 2 and Tier 3: Tier 3 learns fast collective motions (`r = 0.466`, best JSD) in 12 ODE steps, whereas Tier 2 enforces strict local geometry (`0%` clashes, `VAL-CA = 0.717`). Immediate Phase P3 PRs: (1) train Tier 3 for `50-100` epochs (validation loss was still dropping steeply at epoch 15), (2) add a consecutive `CA-CA` bond-length & clash auxiliary loss during flow matching, and (3) test a **hybrid Tier 3 + Tier 2 cleanup** pipeline (5-10 conservative Tier 2 Langevin steps after each Tier 3 jump).
