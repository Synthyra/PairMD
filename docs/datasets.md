# Datasets and Zero-Leakage Splitting Standard

`Synthyra/PairMD` is an open-source academic collaboration. Both permissively licensed datasets (`CC BY 4.0`, `Apache-2.0`, `CDLA-Permissive-2.0`) and academic-only benchmarks (such as `DESRES` trajectories for evaluation) are welcome in research experiments. Every dataset row carries an explicit `license_tag` so commercial-safe subsets can always be filtered cleanly.

## Starter Dataset (`Synthyra/PairMD-Starter`)

The ready-to-train starter release is hosted publicly on Hugging Face at [`Synthyra/PairMD-Starter`](https://huggingface.co/datasets/Synthyra/PairMD-Starter) (pinned revision `ddd9d0b08dc45b7ffa988d381bc389a1cffa0a88`, `2.3 GB` total):

| Metric | Verified Value |
| --- | --- |
| Total systems | `2,476` (`667` protein pairs, `1,809` monomers) |
| Sources | `ATLAS` (`1,336`, `CC BY 4.0`), `DynaRepo` (`699` incl. `426` pairs, `Apache-2.0`), `mdCATH` (`200` force-labeled, `CC BY 4.0`), `SKEMPI 2.0` (`241` kinetics complexes, `CC BY 4.0`) + `DB5.5` manifest |
| Unique chains embedded (`ESMC-300` L23 + struct, `bf16`) | `2,894` (`1.4 GB` HDF5 cache) |
| Unified zero-leakage split (`unified_c30_interface_v1`) | `train = 1,733`, `val = 372`, `test = 371` |
| Coordinate arrays (`trajectories.h5`, `852 MB`) | `float32` `N, C_alpha, C, SC` (native `SE(3)` frames + 1-bead/2-bead CG) + `mdCATH` `C_alpha` atomic forces |

## Public Dataset Catalog

| Resource | Scale & Content | Resolution / Forces | License | Role in PairMD |
| --- | --- | --- | --- | --- |
| **ATLAS** (Vander Meersche et al., *NAR* 2024) | 1,390 non-redundant chains, `3 x 100 ns` | All-atom CHARMM36m, coords (no forces) | `CC BY 4.0` | Primary monomer equilibrium & DSM corpus |
| **mdCATH** (Mirarchi et al., *Sci. Data* 2024) | 5,398 CATH domains x 5 temperatures | All-atom CHARMM22* + **atomic forces** | `CC BY 4.0` | Force matching & thermal unfolding anchor |
| **DynaRepo** (Mokhtari et al., *NAR* 2026) | 930 published projects (~450 complexes + single chains, `3 x 500 ns`) | All-atom AMBER ff14SB, coords (no forces) | `Apache-2.0` (verified via live API) | Primary all-atom protein-protein complex MD |
| **BioEmu-1 Archives** (Lewis et al., *Science* 2025) | CATH1/2 + MegaSim equilibrium MD | All-atom AMBER ff99SB-ILDN/disp | `CDLA-Permissive-2.0` | Cross-force-field generalization |
| **IDRome** (Tesei et al., *Nature* 2024) | 28,058 human IDRs | CALVADOS2 CG ensembles (`R_g`, `nu`) | `CC BY 4.0` | Disordered loop & `R_g` calibration |
| **SKEMPI 2.0** (Jankauskaite et al., 2019) | 7,085 mutations across 345 complexes (**1,844 `k_on`/`k_off`**) | Experimental SPR/BLI kinetics & `ddG` | `CC BY 4.0` | Experimental `log10(k_off)` & `ddG` benchmark |
| **DB5.5 / Affinity v2** (Vreven 2015; Guest 2021) | 257 bound/unbound complexes (179 with `K_d`) | Experimental apo/holo crystals | `CC BY 4.0` | Apo-to-holo induced-fit benchmark |
| **PINDER** (Kovtun et al., 2024) | 2.3M dimeric PPIs + 1,955 de-leaked test dimers | Holo, apo, AF2 + interface clusters | `CC BY 4.0` | De-leaked test anchor & interface clustering |
| **DESRES** (Lindorff-Larsen 2011; Pan 2019) | 12 fast folders; 5 reversible PPI association pairs | Anton explicit MD (`100 us - 1 ms`) | Academic / NC | Optional academic-only ms-kinetics holdout |

## Zero-Leakage Unified Split Protocol (`src/pairmd/data/splits.py`)

Combining monomer MD, complex MD, and mutation tables creates three subtle leakage modes: (1) monomer-to-complex transitivity (a monomer trained in `ATLAS`/`mdCATH` reappearing as one subunit of a held-out dimer), (2) bipartite partner overlap (`(A, B)` in test with `(A', C)` in train), and (3) cross-database duplication (`DynaRepo`, `DB5.5`, and `SKEMPI 2.0` share PDB complexes).

PairMD eliminates all three by constructing one undirected graph across every unique canonical chain in every source:
1. Canonicalize every chain sequence and hash with SHA-256.
2. Cluster all unique chains with `MMseqs2 easy-cluster --min-seq-id 0.30 -c 0.80 --cov-mode 0`.
3. Add graph edges for shared `MMseqs2` cluster, shared CATH superfamily or Foldseek cluster, shared `PINDER` interface cluster, and co-occurrence within any protein complex.
4. Lock anchored benchmark components (`PINDER-test`) into `test` first, then assign all remaining connected components atomically to `train`, `val`, or `test`.
5. Assert zero overlap with `assert_zero_leakage()` before writing any split attribute or training any model.
