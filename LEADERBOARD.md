# PairMD Leaderboard

Generated strictly from `results/*/metrics.json` receipts. Do not edit by hand.

| Experiment ID | Tier | Split | Params | Epoch | Test RMSF `r` (95% CI) | Test VAL-CA | GPU h |
| --- | --- | --- | ---: | ---: | --- | --- | ---: |
| `seed_00_baselines_esmc300` | `baselines` | `unified_c30_interface_v1` | 1,217 | 0 | 0.514 [0.479, 0.615] | 0.000 | 0.008 |
| `seed_01_tier1_surrogate_esmc300` | `tier1_surrogate` | `unified_c30_interface_v1` | 5,186,378 | 5 | 0.621 [0.573, 0.702] | n/a | 0.088 |
| `seed_02_tier2_cg_mlff_esmc300` | `tier2_cg_mlff` | `unified_c30_interface_v1` | 4,698,115 | 8 | -0.117 [-0.170, -0.076] | 0.717 | 0.238 |
| `seed_03_tier3_se3_propagator_esmc300` | `tier3_se3_propagator` | `unified_c30_interface_v1` | 5,856,928 | 15 | 0.466 [0.408, 0.520] | 0.050 | 0.217 |
