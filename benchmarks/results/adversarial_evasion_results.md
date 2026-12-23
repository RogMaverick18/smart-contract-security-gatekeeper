# CAL-CSNet Adversarial Evasion & Perturbation Benchmark (Blind Spot A1)

- **Corpus:** `32` vulnerable contracts (8 Attack Lab harnesses + SmartBugs-Curated sample) | **Calibrator:** `platt`
- **Evasion Rate Definition:** Fraction of baseline-detected (`BLOCK` / fail-closed `MANUAL_REVIEW`) vulnerable contracts that bypass detection as `ALLOW` after semantics-preserving source/compiler perturbation.

| Transform | N (Compiled) | CAL-CSNet Block / Evasion | Selective (`MANUAL_REVIEW` Esc. Rate) Block / Evasion | Full 2-Tier (`OR` Merge) Block / Evasion |
|---|---:|---:|---:|---:|
| **Baseline** | 32 (32) | 93.75% / **0.00%** (0/30) | (3.1% Slither) 93.75% / **0.00%** (0/30) | 93.75% / **0.00%** (0/30) |
| **T1_DeadViewPure** | 32 (32) | 84.38% / **10.00%** (3/30) | (3.1% Slither) 87.50% / **6.67%** (2/30) | 90.62% / **3.33%** (1/30) |
| **T2_DummyStateVars** | 32 (32) | 96.88% / **3.33%** (1/30) | (9.4% Slither) 100.00% / **0.00%** (0/30) | 100.00% / **0.00%** (0/30) |
| **T3_OptimizerToggle** | 32 (32) | 93.75% / **3.33%** (1/30) | (9.4% Slither) 93.75% / **3.33%** (1/30) | 93.75% / **3.33%** (1/30) |
| **T4_CombinedEvasion** | 32 (32) | 90.62% / **6.67%** (2/30) | (15.6% Slither) 93.75% / **3.33%** (1/30) | 93.75% / **3.33%** (1/30) |
