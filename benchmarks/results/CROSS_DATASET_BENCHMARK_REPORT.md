# Cross-Dataset & Controlled In-Domain Evaluation of CAL-CSNet (210-D Clean Schema)

## 1. Experimental Scope & Leakage Controls
- **Feature Pipeline:** Compiler-backed `feature_extractor.py` (multi-version `py-solc-x` + AST + ABI + 150-opcode disassembly -> exact **210-D** strictly pre-deployment DIVE numeric schema; `contractID` and `timeStamp` dropped; zero `class_prototypes` shortcuts).
- **Compilation Audit:** **992 / 997 (99.5%)** contracts compiled via `solcx` across all 5 external benchmarks.
- **Missing-Label Policy:** Uncovered (`null`) DASP labels are strictly masked out prior to all metric calculations and loss/threshold optimization.
- **0-Negative Isolation:** Single-class all-positive subsets (`VeriSmart Access_Control` `104/0`, `ESC Time_Manipulation` `11/0`, and `6/7` `NSSC` classes) are isolated into a dedicated **Recall-Only Sensitivity** table so 0-negative classes never artificially force 100% precision or inflate Macro-Precision/F1.
- **Protocol B Seeds & Calibration Guards:** Multi-seed `StratifiedGroupKFold` / `GroupKFold` over SHA-256-merged `contract_group` (`49` unique SolidiFI base groups across `400` files; `4` duplicate VeriSmart CVE pairs merged, all `Arithmetic: None`) across seeds `[42, 101, 2026]`. `StandardScaler` and base models are fit strictly on `train_sub`; `Isotonic`, `Platt / Logistic`, `Temperature Scaling`, and `tau*` are fit strictly on `val_sub`; test folds remain completely unseen.

### Compilation Summary Across External Benchmarks

| Dataset | Indexed `.sol` | Compiled (`solcx`) | Regex Fallback | Compile Rate |
| :--- | ---: | ---: | ---: | ---: |
| `smartbugs_curated` | 143 | 142 | 1 | 99.3% |
| `solidifi_benchmark` | 400 | 400 | 0 | 100.0% |
| `verismart_benchmarks` | 412 | 412 | 0 | 100.0% |
| `esc_gnnsc` | 28 | 27 | 1 | 96.4% |
| `not_so_smart_contracts` | 14 | 11 | 3 | 78.6% |

## 1.5 DIVE 210-D Canonical Training, Matched Controls, Bayes Cost & Label Noise Audit

### DIVE 210-D Held-Out Test (`n = 4,466`, Canonical Platt vs. Matched Controls & Baselines)

| Model / Regime | Macro-F1 | PR-AUC | Prec | Rec | MCC | ExactMatch | Hamming | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic_Regression | 67.57% | 72.26% | 62.27% | 83.84% | 0.5992 | 41.02% | 0.1326 | 0.0871 | 0.0979 |
| Random_Forest | 68.96% | 76.32% | 62.60% | 83.35% | 0.5964 | 40.08% | 0.1385 | 0.1525 | 0.1102 |
| Linear_SVM | 60.59% | 72.06% | 75.94% | 56.04% | 0.5415 | 47.58% | 0.1028 | 0.0234 | 0.0757 |
| Classifier_Chain | 65.02% | 81.69% | 87.68% | 59.44% | 0.6195 | 58.11% | 0.0793 | 0.0457 | 0.0603 |
| CatBoost | 75.82% | 82.52% | 69.84% | 88.01% | 0.7008 | 54.64% | 0.0908 | 0.0637 | 0.0653 |
| Deep_MultiLabel_Net (Unweighted) | 77.69% | 83.58% | 81.49% | 74.81% | 0.7166 | 63.48% | 0.0700 | 0.0271 | 0.0526 |
| LightGBM (Unweighted, tau=0.5) | 77.40% | 86.01% | 85.82% | 72.49% | 0.7264 | 64.13% | 0.0653 | 0.0154 | 0.0471 |
| XGBoost (Unweighted, tau=0.5) | 77.55% | 86.34% | 86.70% | 72.47% | 0.7301 | 64.29% | 0.0643 | 0.0140 | 0.0471 |
| XGBoost (Unweighted, Platt + tau*) | 80.72% | 86.34% | 80.54% | 81.15% | 0.7505 | 64.58% | 0.0656 | 0.0097 | 0.0468 |
| LightGBM (Unweighted, Platt + tau*) | 80.50% | 86.01% | 81.89% | 79.54% | 0.7469 | 63.86% | 0.0666 | 0.0093 | 0.0468 |
| Deep_MultiLabel_Net (Cost-Sens) | 75.72% | 81.91% | 70.66% | 83.78% | 0.6879 | 54.59% | 0.0912 | 0.0394 | 0.0662 |
| LightGBM (Cost-Sens, tau=0.5) | 78.84% | 84.68% | 75.09% | 84.48% | 0.7307 | 60.68% | 0.0748 | 0.0346 | 0.0528 |
| XGBoost (Cost-Sens, tau=0.5) | 79.43% | 85.09% | 75.73% | 85.39% | 0.7384 | 61.11% | 0.0734 | 0.0347 | 0.0523 |
| XGBoost (Cost-Sens, Platt + tau*) | 79.74% | 85.09% | 78.16% | 82.12% | 0.7394 | 62.23% | 0.0701 | 0.0096 | 0.0472 |
| LightGBM (Cost-Sens, Platt + tau*) | 79.51% | 84.68% | 78.88% | 80.97% | 0.7359 | 62.05% | 0.0704 | 0.0096 | 0.0477 |
| FT-Transformer-lite (tau=0.5) | 56.27% | 68.81% | 62.83% | 52.59% | 0.4915 | 48.07% | 0.1004 | 0.0180 | 0.0739 |
| FT-Transformer-lite (Platt + tau*) | 66.01% | 68.81% | 63.50% | 69.79% | 0.5671 | 45.50% | 0.1122 | 0.0129 | 0.0734 |
| CAL-CSNet (Cost-Sens. Weighted A4b) | 79.89% | 85.54% | 78.22% | 81.98% | 0.7402 | 62.92% | 0.0688 | 0.0093 | 0.0470 |
| CAL-CSNet (210-D, Platt) | 81.64% | 86.73% | 82.26% | 81.43% | 0.7636 | 66.50% | 0.0613 | 0.0086 | 0.0446 |
| CAL-CSNet (Meta-Stacker + Platt) | 81.45% | 86.30% | 81.76% | 81.37% | 0.7602 | 65.99% | 0.0618 | 0.0094 | 0.0446 |

### Component Ablations (`A0-A4b`) & Partition Generalization

| Variant | Macro-F1 | PR-AUC | Prec | Rec | MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0: Single XGBoost (Unweighted, tau=0.5) | 77.55% | 86.34% | 86.70% | 72.47% | 0.7301 | 0.0140 | 0.0471 |
| A0b: Single XGBoost (Unweighted + Platt + tau*) | 80.72% | 86.34% | 80.54% | 81.15% | 0.7505 | 0.0097 | 0.0468 |
| A1: 3-Model Ensemble (Unweighted, tau=0.5) | 78.46% | 86.73% | 87.28% | 73.41% | 0.7415 | 0.0148 | 0.0450 |
| A1b: Canonical CAL-CSNet (210-D, Unweighted + Platt + tau*) | 81.64% | 86.73% | 82.26% | 81.43% | 0.7636 | 0.0086 | 0.0446 |
| A2: 3-Model Ensemble (Cost-Sensitive, tau=0.5) | 79.66% | 85.54% | 76.28% | 84.89% | 0.7402 | 0.0366 | 0.0523 |
| A3: 3-Model Ensemble (Cost-Sensitive + tau*, Uncalibrated) | 79.91% | 85.54% | 78.19% | 82.06% | 0.7406 | 0.0366 | 0.0523 |
| A4: 3-Model Ensemble (Cost-Sensitive + Isotonic + tau*) | 79.97% | 83.91% | 78.26% | 82.07% | 0.7412 | 0.0103 | 0.0473 |
| A4b: 3-Model Ensemble (Cost-Sensitive + Platt + tau*) | 79.89% | 85.54% | 78.22% | 81.98% | 0.7402 | 0.0093 | 0.0470 |

- **Structural-Fingerprint Grouping (`L4`):** Macro-F1 = **80.76%** (`cross_split_fingerprint_collisions = 0`, `cross_split_exact_vector_collisions = 0`); **3-Seed Reproducibility (`[42, 101, 2026]`):** Macro-F1 = **81.18 +/- 0.35%**, PR-AUC = **86.64 +/- 0.14%**.

### Asymmetric Bayes Cost Curves (`tau*(lambda) = 1/(1+lambda)`, `maxRisk = floor(1000/(1+lambda))`)

| `lambda` | `tau*(lambda)` | `maxRisk` | Regime | Expected Loss `L_lambda` | Macro-F1 | Macro-Rec | Macro-Prec | Flag Rate |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.500 | 500 | Uncalibrated Raw | 0.0607 | 78.46% | 73.41% | 87.28% | 29.33% |
| 1 | 0.500 | 500 | Isotonic | 0.0603 | 81.50% | 79.13% | 84.38% | 30.19% |
| 1 | 0.500 | 500 | Platt / Logistic | 0.0598 | 80.82% | 76.77% | 86.53% | 29.65% |
| 2 | 0.333 | 333 | Uncalibrated Raw | 0.0914 | 80.54% | 81.11% | 80.93% | 32.71% |
| 2 | 0.333 | 333 | Isotonic | 0.0906 | 81.39% | 83.56% | 79.71% | 32.41% |
| 2 | 0.333 | 333 | Platt / Logistic | 0.0903 | 81.31% | 82.66% | 80.29% | 32.56% |
| 5 | 0.167 | 166 | Uncalibrated Raw | 0.1393 | 78.58% | 89.24% | 71.04% | 38.31% |
| 5 | 0.167 | 166 | Isotonic | 0.1389 | 78.84% | 89.99% | 70.64% | 37.32% |
| 5 | 0.167 | 166 | Platt / Logistic | 0.1390 | 78.96% | 90.12% | 70.96% | 37.35% |
| 10 | 0.091 | 90 | Uncalibrated Raw | 0.1780 | 74.79% | 93.18% | 63.62% | 42.74% |
| 10 | 0.091 | 90 | Isotonic | 0.1796 | 74.98% | 94.56% | 63.62% | 41.57% |
| 10 | 0.091 | 90 | Platt / Logistic | 0.1767 | 75.37% | 93.61% | 64.31% | 41.23% |
| 25 | 0.038 | 38 | Uncalibrated Raw | 0.2483 | 68.10% | 96.52% | 54.20% | 49.62% |
| 25 | 0.038 | 38 | Isotonic | 0.2446 | 70.50% | 96.27% | 57.36% | 45.10% |
| 25 | 0.038 | 38 | Platt / Logistic | 0.2346 | 69.15% | 97.05% | 55.73% | 46.79% |

### Compiler-Shift PSI/KS Pruning (`<=0.6.x -> >=0.7.x`)

| `k` Dropped | Kept Features | Compiler-Shift F1 | Compiler-Shift PR-AUC | In-Domain F1 | In-Domain PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 210 | 50.09% | 53.87% | 81.64% | 86.73% |
| 5 | 205 | 50.43% | 54.49% | 81.51% | 86.67% |
| 10 | 200 | 50.00% | 54.95% | 81.19% | 86.74% |
| 20 | 190 | 51.51% | 54.20% | 81.84% | 86.80% |

### Blind Spot A4: DIVE Silver-Standard Label Noise & Inter-Rater Reliability (`Tool_Results.csv`)

- **Consensus Audit (`N = 22,330` unique `contractID`s from `26,071` tool rows):** **65.91%** (`36,198/54,919`) of DIVE `Y=1` labels rely on a **single tool**; Macro Mean Pairwise Cohen's `kappa = 0.0753`, Fleiss' `kappa = -0.0060`, Krippendorff's `alpha = 0.0279`.

| DASP Class | DIVE Pos (%) | SmartBugs Pos (%) | Single-Tool Y=1 (%) | >=2-Tool Consensus (%) | Mean Cohen `kappa` | Fleiss `kappa` | Krippendorff `alpha` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | 51.05% | 21.68% | 84.96% | 15.04% | -0.0094 | -0.1109 | -0.1116 |
| Access_Control | 74.89% | 12.59% | 49.78% | 50.22% | 0.0298 | -0.0920 | -0.0989 |
| Arithmetic | 42.73% | 10.49% | 82.32% | 17.68% | 0.0031 | -0.2110 | -0.0853 |
| Unchecked_Low_Level_Calls | 26.47% | 36.36% | 64.27% | 35.73% | 0.1952 | 0.1433 | 0.2693 |
| Denial_of_Service | 16.93% | 4.20% | 84.21% | 15.79% | 0.0227 | 0.0141 | 0.0012 |
| Bad_Randomness | 2.84% | 5.59% | 86.44% | 13.56% | 0.1114 | 0.0999 | 0.1056 |
| Front_Running | 2.71% | 2.80% | 100.00% | 0.00% | N/A (1 tool) | N/A | N/A |
| Time_Manipulation | 28.31% | 3.50% | 34.75% | 65.11% | 0.1741 | 0.1148 | 0.1149 |

## 2. Protocol A: Zero-Shot Cross-Dataset Generalization (210-D DIVE Weights -> External Datasets)

Discriminative metrics below are aggregated **strictly over two-class (`n_pos > 0` and `n_neg > 0`) covered classes** (`eval_scope='all'`), reporting threshold-free `ROC-AUC`, `PR-AUC`, and prior-adjusted `PR-AUC Lift` (`PR-AUC - Prevalence`).

| Dataset | Threshold Mode | 2-Cls / Cov | Macro-F1 | Macro-Prec | Macro-Recall | Macro-MCC | Bal-Acc | PR-AUC | PR-AUC Lift | ROC-AUC | ECE (W) | Brier | Note |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SmartBugs-Curated | CAL-CSNet (Platt, tau*) | 8/8 | 24.00% | 17.80% | 46.73% | 0.1053 | 57.41% | 23.94% | 11.79% | 56.26% | 0.2606 | 0.2134 |  |
| SmartBugs-Curated | CAL-CSNet (Platt, tau=0.5) | 8/8 | 23.64% | 17.72% | 45.17% | 0.1087 | 58.15% | 23.94% | 11.79% | 56.26% | 0.2606 | 0.2134 |  |
| SmartBugs-Curated | CAL-CSNet (Raw Ensemble, tau=0.5) | 8/8 | 22.23% | 17.32% | 42.04% | 0.0945 | 56.99% | 23.94% | 11.79% | 56.26% | 0.2539 | 0.2067 |  |
| SmartBugs-Curated | CAL-CSNet (Isotonic, tau*) | 8/8 | 23.94% | 17.74% | 46.73% | 0.1032 | 57.26% | 21.51% | 9.36% | 56.29% | 0.2659 | 0.2196 |  |
| SolidiFI-Benchmark | CAL-CSNet (Platt, tau*) | 6/6 | 28.80% | 21.09% | 74.83% | 0.1859 | 62.58% | 31.10% | 16.51% | 69.58% | 0.4083 | 0.3593 |  |
| SolidiFI-Benchmark | CAL-CSNet (Platt, tau=0.5) | 6/6 | 28.21% | 18.36% | 73.33% | 0.1826 | 62.62% | 31.10% | 16.51% | 69.58% | 0.4083 | 0.3593 |  |
| SolidiFI-Benchmark | CAL-CSNet (Raw Ensemble, tau=0.5) | 6/6 | 28.23% | 18.45% | 73.00% | 0.1833 | 62.68% | 31.10% | 16.51% | 69.58% | 0.4011 | 0.3504 |  |
| SolidiFI-Benchmark | CAL-CSNet (Isotonic, tau*) | 6/6 | 28.76% | 21.06% | 74.83% | 0.1854 | 62.53% | 28.27% | 13.69% | 68.85% | 0.4127 | 0.3647 |  |
| VeriSmart-Benchmarks | CAL-CSNet (Platt, tau*) | 1/2 | 51.27% | 80.53% | 37.60% | -0.0027 | 49.84% | 83.93% | 3.26% | 59.00% | 0.4096 | 0.3401 |  |
| VeriSmart-Benchmarks | CAL-CSNet (Platt, tau=0.5) | 1/2 | 46.15% | 81.25% | 32.23% | 0.0101 | 50.60% | 83.93% | 3.26% | 59.00% | 0.4096 | 0.3401 |  |
| VeriSmart-Benchmarks | CAL-CSNet (Raw Ensemble, tau=0.5) | 1/2 | 45.70% | 81.05% | 31.82% | 0.0067 | 50.39% | 83.93% | 3.26% | 59.00% | 0.4035 | 0.3265 |  |
| VeriSmart-Benchmarks | CAL-CSNet (Isotonic, tau*) | 1/2 | 51.69% | 80.70% | 38.02% | 0.0007 | 50.04% | 84.36% | 3.70% | 59.24% | 0.4088 | 0.3373 |  |
| ESC (GNNSCVulDetector .sol) | CAL-CSNet (Platt, tau*) | 1/2 | 78.57% | 78.57% | 78.57% | -0.2143 | 39.29% | 82.57% | 0.21% | 38.10% | 0.1742 | 0.2422 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | CAL-CSNet (Platt, tau=0.5) | 1/2 | 78.57% | 78.57% | 78.57% | -0.2143 | 39.29% | 82.57% | 0.21% | 38.10% | 0.1742 | 0.2422 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | CAL-CSNet (Raw Ensemble, tau=0.5) | 1/2 | 78.57% | 78.57% | 78.57% | -0.2143 | 39.29% | 82.57% | 0.21% | 38.10% | 0.2052 | 0.2407 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | CAL-CSNet (Isotonic, tau*) | 1/2 | 78.57% | 78.57% | 78.57% | -0.2143 | 39.29% | 81.26% | -1.09% | 39.29% | 0.2785 | 0.2482 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | CAL-CSNet (Platt, tau*) | 1/7 | 85.71% | 75.00% | 100.00% | 0.0000 | 50.00% | 100.00% | 25.00% | 100.00% | 0.2818 | 0.1215 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | CAL-CSNet (Platt, tau=0.5) | 1/7 | 85.71% | 75.00% | 100.00% | 0.0000 | 50.00% | 100.00% | 25.00% | 100.00% | 0.2818 | 0.1215 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | CAL-CSNet (Raw Ensemble, tau=0.5) | 1/7 | 85.71% | 75.00% | 100.00% | 0.0000 | 50.00% | 100.00% | 25.00% | 100.00% | 0.0880 | 0.1228 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | CAL-CSNet (Isotonic, tau*) | 1/7 | 85.71% | 75.00% | 100.00% | 0.0000 | 50.00% | 91.67% | 16.67% | 83.33% | 0.0964 | 0.1344 | [underpowered: n_neg<=3] |
| Pooled External (All 5 Benchmarks) | CAL-CSNet (Platt, tau*) | 8/8 | 33.26% | 24.64% | 56.29% | 0.1389 | 59.03% | 31.85% | 14.00% | 63.08% | 0.2779 | 0.2625 |  |
| Pooled External (All 5 Benchmarks) | CAL-CSNet (Platt, tau=0.5) | 8/8 | 32.22% | 24.52% | 53.94% | 0.1386 | 58.91% | 31.85% | 14.00% | 63.08% | 0.2779 | 0.2625 |  |
| Pooled External (All 5 Benchmarks) | CAL-CSNet (Raw Ensemble, tau=0.5) | 8/8 | 30.97% | 24.67% | 50.96% | 0.1278 | 57.83% | 31.85% | 14.00% | 63.08% | 0.2702 | 0.2549 |  |
| Pooled External (All 5 Benchmarks) | CAL-CSNet (Isotonic, tau*) | 8/8 | 33.24% | 24.63% | 56.33% | 0.1382 | 58.95% | 29.84% | 11.99% | 62.72% | 0.2812 | 0.2661 |  |

### Protocol A Per-Class Two-Class Zero-Shot Breakdown (`CAL-CSNet (Platt, tau*)`, `eval_scope='all'`)

| Dataset | DASP Class | Pos / Neg | Prev | `tau*` | F1 (`tau*`) | Prec | Rec | Spec | MCC | PR-AUC | Lift | ROC-AUC | ECE (W) | Brier |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmartBugs-Curated | Reentrancy | 31 / 112 | 21.68% | 0.495 | 25.00% | 18.46% | 38.71% | 52.68% | -0.0713 | 25.56% | 3.88% | 50.60% | 0.3740 | 0.3243 |
| SmartBugs-Curated | Access_Control | 18 / 125 | 12.59% | 0.447 | 18.64% | 11.00% | 61.11% | 28.80% | -0.0730 | 10.69% | -1.89% | 42.18% | 0.5339 | 0.4878 |
| SmartBugs-Curated | Arithmetic | 15 / 128 | 10.49% | 0.456 | 0.00% | 0.00% | 0.00% | 75.00% | -0.1838 | 6.66% | -3.83% | 20.16% | 0.2784 | 0.2006 |
| SmartBugs-Curated | Unchecked_Low_Level_Calls | 52 / 91 | 36.36% | 0.456 | 69.23% | 57.69% | 86.54% | 63.74% | 0.4857 | 78.97% | 42.61% | 84.81% | 0.2645 | 0.2630 |
| SmartBugs-Curated | Denial_of_Service | 6 / 137 | 4.20% | 0.418 | 0.00% | 0.00% | 0.00% | 78.83% | -0.1056 | 3.12% | -1.08% | 26.03% | 0.2421 | 0.1411 |
| SmartBugs-Curated | Bad_Randomness | 8 / 135 | 5.59% | 0.359 | 45.45% | 35.71% | 62.50% | 93.33% | 0.4318 | 38.46% | 32.87% | 85.65% | 0.0592 | 0.0579 |
| SmartBugs-Curated | Front_Running | 4 / 139 | 2.80% | 0.224 | 4.26% | 2.33% | 25.00% | 69.78% | -0.0188 | 4.27% | 1.48% | 48.02% | 0.1697 | 0.1122 |
| SmartBugs-Curated | Time_Manipulation | 5 / 138 | 3.50% | 0.544 | 29.41% | 17.24% | 100.00% | 82.61% | 0.3774 | 23.82% | 20.33% | 92.61% | 0.1628 | 0.1205 |
| SolidiFI-Benchmark | Reentrancy | 50 / 350 | 12.50% | 0.495 | 34.13% | 20.58% | 100.00% | 44.86% | 0.3038 | 56.17% | 43.67% | 91.14% | 0.4543 | 0.3412 |
| SolidiFI-Benchmark | Access_Control | 50 / 350 | 12.50% | 0.447 | 22.88% | 12.92% | 100.00% | 3.71% | 0.0693 | 9.09% | -3.41% | 34.90% | 0.7819 | 0.7436 |
| SolidiFI-Benchmark | Arithmetic | 50 / 350 | 12.50% | 0.456 | 26.82% | 15.70% | 92.00% | 29.43% | 0.1601 | 22.38% | 9.88% | 66.77% | 0.4402 | 0.3150 |
| SolidiFI-Benchmark | Unchecked_Low_Level_Calls | 100 / 300 | 25.00% | 0.456 | 39.71% | 31.07% | 55.00% | 59.33% | 0.1250 | 35.51% | 10.51% | 59.72% | 0.3795 | 0.3911 |
| SolidiFI-Benchmark | Front_Running | 50 / 350 | 12.50% | 0.224 | 3.57% | 16.67% | 2.00% | 98.57% | 0.0155 | 20.86% | 8.36% | 74.95% | 0.1042 | 0.1186 |
| SolidiFI-Benchmark | Time_Manipulation | 50 / 350 | 12.50% | 0.544 | 45.66% | 29.59% | 100.00% | 66.00% | 0.4419 | 42.57% | 30.07% | 89.99% | 0.2898 | 0.2461 |
| VeriSmart-Benchmarks | Arithmetic | 242 / 58 | 80.67% | 0.456 | 51.27% | 80.53% | 37.60% | 62.07% | -0.0027 | 83.93% | 3.26% | 59.00% | 0.4096 | 0.3401 |
| ESC (GNNSCVulDetector .sol) | Reentrancy | 14 / 3 | 82.35% | 0.495 | 78.57% | 78.57% | 78.57% | 0.00% | -0.2143 | 82.57% | 0.21% | 38.10% | 0.1742 | 0.2422 |
| Not-So-Smart-Contracts | Reentrancy | 3 / 1 | 75.00% | 0.495 | 85.71% | 75.00% | 100.00% | 0.00% | 0.0000 | 100.00% | 25.00% | 100.00% | 0.2818 | 0.1215 |

### Protocol A Recall-Only Sensitivity Table (Isolated 0-Negative All-Positive Subsets)

Classes below contain **zero negative examples** (`n_neg = 0`), so Precision, F1, PR-AUC, and ROC-AUC are undefined or trivially 100% and are intentionally omitted.

| Dataset | DASP Class | `n_pos` / `n_neg` | `tau*` | TP | Sensitivity (Recall) | ECE (W) | Brier |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| VeriSmart-Benchmarks | Access_Control | 104 / 0 | 0.447 | 100 | 96.15% | 0.0964 | 0.0295 |
| ESC (GNNSCVulDetector .sol) | Time_Manipulation | 11 / 0 | 0.544 | 11 | 100.00% | 0.0836 | 0.0198 |
| Not-So-Smart-Contracts | Access_Control | 4 / 0 | 0.447 | 2 | 50.00% | 0.4498 | 0.3175 |
| Not-So-Smart-Contracts | Arithmetic | 1 / 0 | 0.456 | 0 | 0.00% | 0.9710 | 0.9428 |
| Not-So-Smart-Contracts | Unchecked_Low_Level_Calls | 1 / 0 | 0.456 | 0 | 0.00% | 0.6049 | 0.3659 |
| Not-So-Smart-Contracts | Denial_of_Service | 2 / 0 | 0.418 | 0 | 0.00% | 0.8506 | 0.7430 |
| Not-So-Smart-Contracts | Bad_Randomness | 1 / 0 | 0.359 | 1 | 100.00% | 0.1090 | 0.0119 |
| Not-So-Smart-Contracts | Front_Running | 1 / 0 | 0.224 | 0 | 0.00% | 0.9970 | 0.9940 |

### 2.1 Saerens Prior-Shift Recalibration on Zero-Shot External Datasets (`Addition #3 Part 2`)

| Dataset | Regime | Macro-F1 | Macro-Prec | Macro-Rec | Macro-Spec | Macro-MCC | ECE (W) | Brier | Note |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SmartBugs-Curated | Platt Zero-Shot (tau*) | 24.00% | 17.80% | 46.73% | 68.10% | 0.1053 | 0.2606 | 0.2134 |  |
| SmartBugs-Curated | Platt Zero-Shot (tau=0.5) | 23.64% | 17.72% | 45.17% | 71.12% | 0.1087 | 0.2606 | 0.2134 |  |
| SmartBugs-Curated | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 21.51% | 17.90% | 29.06% | 86.74% | 0.1242 | 0.1592 | 0.1414 |  |
| SmartBugs-Curated | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 23.98% | 18.21% | 45.35% | 69.47% | 0.1305 | 0.2894 | 0.2514 |  |
| SolidiFI-Benchmark | Platt Zero-Shot (tau*) | 28.80% | 21.09% | 74.83% | 50.32% | 0.1859 | 0.4083 | 0.3593 |  |
| SolidiFI-Benchmark | Platt Zero-Shot (tau=0.5) | 28.21% | 18.36% | 73.33% | 51.90% | 0.1826 | 0.4083 | 0.3593 |  |
| SolidiFI-Benchmark | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 30.16% | 24.68% | 49.00% | 74.63% | 0.1803 | 0.2344 | 0.2176 |  |
| SolidiFI-Benchmark | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 26.12% | 16.62% | 76.17% | 42.01% | 0.1272 | 0.5180 | 0.4959 |  |
| VeriSmart-Benchmarks | Platt Zero-Shot (tau*) | 51.27% | 80.53% | 37.60% | 62.07% | -0.0027 | 0.4096 | 0.3401 |  |
| VeriSmart-Benchmarks | Platt Zero-Shot (tau=0.5) | 46.15% | 81.25% | 32.23% | 68.97% | 0.0101 | 0.4096 | 0.3401 |  |
| VeriSmart-Benchmarks | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 87.87% | 84.67% | 91.32% | 31.03% | 0.2625 | 0.1373 | 0.1665 |  |
| VeriSmart-Benchmarks | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 28.67% | 93.18% | 16.94% | 94.83% | 0.1314 | 0.5169 | 0.4303 |  |
| ESC (GNNSCVulDetector .sol) | Platt Zero-Shot (tau*) | 78.57% | 78.57% | 78.57% | 0.00% | -0.2143 | 0.1742 | 0.2422 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | Platt Zero-Shot (tau=0.5) | 78.57% | 78.57% | 78.57% | 0.00% | -0.2143 | 0.1742 | 0.2422 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 86.67% | 81.25% | 92.86% | 0.00% | -0.1157 | 0.2274 | 0.1873 | [underpowered: n_neg<=3] |
| ESC (GNNSCVulDetector .sol) | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 90.32% | 82.35% | 100.00% | 0.00% | 0.0000 | 0.1764 | 0.1765 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | Platt Zero-Shot (tau*) | 85.71% | 75.00% | 100.00% | 0.00% | 0.0000 | 0.2818 | 0.1215 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | Platt Zero-Shot (tau=0.5) | 85.71% | 75.00% | 100.00% | 0.00% | 0.0000 | 0.2818 | 0.1215 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 85.71% | 75.00% | 100.00% | 0.00% | 0.0000 | 0.2585 | 0.1630 | [underpowered: n_neg<=3] |
| Not-So-Smart-Contracts | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 85.71% | 75.00% | 100.00% | 0.00% | 0.0000 | 0.2500 | 0.2500 | [underpowered: n_neg<=3] |
| Pooled External (All 5 Benchmarks) | Platt Zero-Shot (tau*) | 33.26% | 24.64% | 56.29% | 61.76% | 0.1389 | 0.2779 | 0.2625 |  |
| Pooled External (All 5 Benchmarks) | Platt Zero-Shot (tau=0.5) | 32.22% | 24.52% | 53.94% | 63.88% | 0.1386 | 0.2779 | 0.2625 |  |
| Pooled External (All 5 Benchmarks) | Saerens Prior-Adjusted (Target pi_t, tau=0.5) | 33.40% | 26.56% | 47.67% | 73.83% | 0.1611 | 0.2102 | 0.2110 |  |
| Pooled External (All 5 Benchmarks) | Saerens EM Unsupervised (Est pi_t, tau=0.5) | 34.33% | 24.49% | 64.55% | 52.49% | 0.1366 | 0.3375 | 0.3197 |  |

## 3. Protocol B: Fair Same-Partition In-Domain Benchmark & Regime-Aware Calibration

Mean +/- std across 3 random seeds (`[42, 101, 2026]`) using identical contract-grouped folds. Includes `MCC`, `Specificity`, `Balanced Accuracy`, and Regime-Aware Calibration comparison (`Raw`, `Isotonic`, `Platt / Logistic`, `Temperature Scaling`).

### SmartBugs-Curated (8-Class, 4-Fold StratifiedGroupCV) (`N=143`, `4-Fold`)

| Model / Calibration Regime | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | Spec (%) | Bal-Acc (%) | Macro-MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic_Regression | 45.00 +/- 2.98 | 50.84 +/- 1.88 | 49.19 +/- 5.06 | 42.48 +/- 2.34 | 95.77 +/- 0.72 | 69.13 +/- 1.21 | 0.4080 +/- 0.0335 | 0.0547 +/- 0.0026 | 0.0636 +/- 0.0028 |
| Random_Forest | 42.34 +/- 3.86 | 48.94 +/- 3.16 | 46.00 +/- 4.60 | 41.68 +/- 3.03 | 95.82 +/- 0.45 | 68.75 +/- 1.49 | 0.3863 +/- 0.0359 | 0.1334 +/- 0.0046 | 0.0783 +/- 0.0004 |
| Linear_SVM | 12.46 +/- 1.65 | 28.27 +/- 0.61 | 21.84 +/- 1.29 | 9.44 +/- 1.56 | 99.24 +/- 0.16 | 54.34 +/- 0.77 | 0.1171 +/- 0.0160 | 0.0559 +/- 0.0051 | 0.0776 +/- 0.0013 |
| XGBoost | 38.80 +/- 2.98 | 48.44 +/- 1.62 | 40.90 +/- 4.73 | 38.49 +/- 1.98 | 95.83 +/- 0.23 | 67.16 +/- 0.88 | 0.3476 +/- 0.0309 | 0.0511 +/- 0.0021 | 0.0619 +/- 0.0016 |
| LightGBM | 41.06 +/- 1.40 | 50.01 +/- 3.19 | 45.98 +/- 2.15 | 40.40 +/- 2.19 | 94.33 +/- 0.43 | 67.37 +/- 0.88 | 0.3663 +/- 0.0101 | 0.0869 +/- 0.0010 | 0.0828 +/- 0.0015 |
| DeepResidualMultiLabelNet | 41.03 +/- 2.31 | 52.07 +/- 3.22 | 51.10 +/- 4.86 | 36.30 +/- 0.70 | 96.83 +/- 0.64 | 66.57 +/- 0.58 | 0.3839 +/- 0.0273 | 0.0576 +/- 0.0025 | 0.0614 +/- 0.0039 |
| XGBoost (Cost-Sens., Platt + tau*) | 38.16 +/- 1.39 | 44.18 +/- 2.22 | 37.05 +/- 2.36 | 53.60 +/- 5.74 | 80.02 +/- 2.39 | 66.81 +/- 2.53 | 0.3200 +/- 0.0186 | 0.0386 +/- 0.0028 | 0.0575 +/- 0.0016 |
| LightGBM (Cost-Sens., Platt + tau*) | 36.30 +/- 1.64 | 40.87 +/- 0.91 | 34.28 +/- 1.38 | 55.21 +/- 3.23 | 76.36 +/- 0.98 | 65.78 +/- 1.82 | 0.2952 +/- 0.0233 | 0.0452 +/- 0.0006 | 0.0651 +/- 0.0011 |
| XGBoost (Unweighted, Platt + tau*) | 37.96 +/- 2.25 | 42.86 +/- 2.54 | 38.25 +/- 1.23 | 48.75 +/- 4.56 | 82.52 +/- 1.95 | 65.63 +/- 3.09 | 0.3167 +/- 0.0283 | 0.0368 +/- 0.0020 | 0.0581 +/- 0.0010 |
| LightGBM (Unweighted, Platt + tau*) | 36.10 +/- 2.93 | 40.07 +/- 1.23 | 34.86 +/- 2.17 | 53.90 +/- 6.50 | 75.86 +/- 1.59 | 64.88 +/- 2.49 | 0.2917 +/- 0.0320 | 0.0422 +/- 0.0040 | 0.0648 +/- 0.0006 |
| DeepResidualMultiLabelNet (Unweighted) | 35.72 +/- 5.40 | 53.31 +/- 3.60 | 51.36 +/- 13.02 | 30.38 +/- 3.31 | 97.93 +/- 0.31 | 64.16 +/- 1.81 | 0.3488 +/- 0.0702 | 0.0602 +/- 0.0027 | 0.0605 +/- 0.0040 |
| DeepResidualMultiLabelNet (Unweighted, Platt + tau*) | 43.30 +/- 1.25 | 48.73 +/- 2.41 | 42.67 +/- 3.66 | 54.07 +/- 6.81 | 86.41 +/- 2.84 | 70.24 +/- 1.99 | 0.3816 +/- 0.0052 | 0.0373 +/- 0.0038 | 0.0597 +/- 0.0025 |
| CAL-CSNet (Unweighted, Platt, tau=0.5) | 36.57 +/- 1.59 | 45.34 +/- 1.97 | 47.12 +/- 3.28 | 32.23 +/- 1.90 | 97.78 +/- 0.21 | 65.00 +/- 0.85 | 0.3462 +/- 0.0156 | 0.0400 +/- 0.0021 | 0.0576 +/- 0.0008 |
| CAL-CSNet (Unweighted, Platt + tau*) | 38.87 +/- 1.96 | 45.34 +/- 1.97 | 37.58 +/- 1.89 | 51.90 +/- 4.81 | 82.34 +/- 2.09 | 67.12 +/- 3.37 | 0.3279 +/- 0.0324 | 0.0400 +/- 0.0021 | 0.0576 +/- 0.0008 |
| CAL-CSNet (Raw Ensemble, tau=0.5) | 39.23 +/- 4.17 | 51.65 +/- 2.57 | 46.49 +/- 8.09 | 36.30 +/- 3.21 | 96.95 +/- 0.29 | 66.62 +/- 1.47 | 0.3644 +/- 0.0466 | 0.0484 +/- 0.0027 | 0.0555 +/- 0.0018 |
| CAL-CSNet (Raw Ensemble, tau*) | 44.34 +/- 1.82 | 51.65 +/- 2.57 | 43.25 +/- 1.40 | 47.74 +/- 3.15 | 94.04 +/- 0.73 | 70.89 +/- 1.21 | 0.3984 +/- 0.0147 | 0.0484 +/- 0.0027 | 0.0555 +/- 0.0018 |
| CAL-CSNet (Isotonic, tau=0.5) | 36.35 +/- 1.79 | 41.80 +/- 1.45 | 38.80 +/- 3.18 | 35.84 +/- 1.61 | 96.45 +/- 0.22 | 66.15 +/- 0.81 | 0.3293 +/- 0.0200 | 0.0509 +/- 0.0062 | 0.0623 +/- 0.0015 |
| CAL-CSNet (Proposed, Isotonic + tau*) | 45.56 +/- 0.58 | 41.80 +/- 1.45 | 42.35 +/- 0.61 | 58.17 +/- 2.56 | 86.89 +/- 0.78 | 72.53 +/- 0.92 | 0.4072 +/- 0.0042 | 0.0509 +/- 0.0062 | 0.0623 +/- 0.0015 |
| CAL-CSNet (Platt, tau=0.5) | 35.43 +/- 1.94 | 47.80 +/- 1.33 | 42.12 +/- 2.13 | 31.46 +/- 2.24 | 98.09 +/- 0.26 | 64.78 +/- 1.06 | 0.3284 +/- 0.0211 | 0.0383 +/- 0.0012 | 0.0564 +/- 0.0024 |
| CAL-CSNet (Platt, tau*) | 40.60 +/- 3.29 | 47.80 +/- 1.33 | 38.35 +/- 1.66 | 56.76 +/- 3.07 | 81.39 +/- 3.39 | 69.07 +/- 3.19 | 0.3501 +/- 0.0402 | 0.0383 +/- 0.0012 | 0.0564 +/- 0.0024 |
| CAL-CSNet (TempScale, tau=0.5) | 39.23 +/- 4.17 | 49.69 +/- 2.58 | 46.49 +/- 8.09 | 36.30 +/- 3.21 | 96.95 +/- 0.29 | 66.62 +/- 1.47 | 0.3644 +/- 0.0466 | 0.0444 +/- 0.0026 | 0.0562 +/- 0.0019 |
| CAL-CSNet (TempScale, tau*) | 44.81 +/- 0.40 | 49.69 +/- 2.58 | 40.96 +/- 0.89 | 57.18 +/- 4.55 | 87.67 +/- 1.64 | 72.42 +/- 1.52 | 0.3990 +/- 0.0074 | 0.0444 +/- 0.0026 | 0.0562 +/- 0.0019 |

### SolidiFI-Benchmark (6-Class, 5-Fold GroupCV on Base Contract) (`N=400`, `5-Fold`)

| Model / Calibration Regime | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | Spec (%) | Bal-Acc (%) | Macro-MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic_Regression | 93.86 +/- 0.46 | 97.61 +/- 0.86 | 92.34 +/- 0.50 | 95.61 +/- 0.42 | 98.69 +/- 0.13 | 97.15 +/- 0.27 | 0.9293 +/- 0.0055 | 0.0189 +/- 0.0008 | 0.0137 +/- 0.0007 |
| Random_Forest | 95.27 +/- 0.65 | 98.96 +/- 0.32 | 99.09 +/- 0.74 | 91.78 +/- 0.70 | 99.87 +/- 0.10 | 95.82 +/- 0.38 | 0.9465 +/- 0.0076 | 0.0976 +/- 0.0023 | 0.0240 +/- 0.0007 |
| Linear_SVM | 58.84 +/- 1.80 | 92.28 +/- 0.50 | 100.00 +/- 0.00 | 47.28 +/- 1.59 | 100.00 +/- 0.00 | 73.64 +/- 0.80 | 0.6269 +/- 0.0152 | 0.0793 +/- 0.0048 | 0.0529 +/- 0.0013 |
| XGBoost | 91.85 +/- 1.31 | 97.18 +/- 0.27 | 91.25 +/- 1.76 | 92.61 +/- 0.82 | 98.58 +/- 0.27 | 95.60 +/- 0.54 | 0.9058 +/- 0.0148 | 0.0170 +/- 0.0005 | 0.0178 +/- 0.0021 |
| LightGBM | 90.03 +/- 0.48 | 97.59 +/- 0.30 | 88.36 +/- 0.64 | 92.06 +/- 0.21 | 98.11 +/- 0.15 | 95.08 +/- 0.17 | 0.8852 +/- 0.0053 | 0.0268 +/- 0.0015 | 0.0254 +/- 0.0018 |
| DeepResidualMultiLabelNet | 94.70 +/- 0.99 | 98.07 +/- 0.23 | 95.94 +/- 1.33 | 93.56 +/- 0.67 | 99.29 +/- 0.21 | 96.42 +/- 0.43 | 0.9380 +/- 0.0117 | 0.0120 +/- 0.0023 | 0.0119 +/- 0.0019 |
| XGBoost (Cost-Sens., Platt + tau*) | 91.33 +/- 0.85 | 96.15 +/- 0.81 | 91.53 +/- 2.41 | 91.44 +/- 0.98 | 98.59 +/- 0.48 | 95.02 +/- 0.26 | 0.9004 +/- 0.0091 | 0.0186 +/- 0.0019 | 0.0177 +/- 0.0023 |
| LightGBM (Cost-Sens., Platt + tau*) | 91.44 +/- 0.47 | 93.24 +/- 1.13 | 90.86 +/- 0.22 | 92.28 +/- 0.68 | 98.50 +/- 0.08 | 95.39 +/- 0.38 | 0.9015 +/- 0.0055 | 0.0202 +/- 0.0019 | 0.0203 +/- 0.0005 |
| XGBoost (Unweighted, Platt + tau*) | 91.95 +/- 1.41 | 95.91 +/- 0.85 | 91.86 +/- 1.51 | 92.22 +/- 1.37 | 98.63 +/- 0.21 | 95.43 +/- 0.76 | 0.9070 +/- 0.0161 | 0.0170 +/- 0.0028 | 0.0171 +/- 0.0027 |
| LightGBM (Unweighted, Platt + tau*) | 92.54 +/- 0.18 | 96.69 +/- 0.32 | 91.92 +/- 0.88 | 93.50 +/- 1.22 | 98.60 +/- 0.26 | 96.05 +/- 0.48 | 0.9141 +/- 0.0016 | 0.0164 +/- 0.0014 | 0.0153 +/- 0.0012 |
| DeepResidualMultiLabelNet (Unweighted) | 94.91 +/- 0.89 | 98.18 +/- 0.23 | 98.09 +/- 0.97 | 92.00 +/- 0.89 | 99.68 +/- 0.12 | 95.84 +/- 0.50 | 0.9416 +/- 0.0105 | 0.0126 +/- 0.0019 | 0.0119 +/- 0.0018 |
| DeepResidualMultiLabelNet (Unweighted, Platt + tau*) | 93.12 +/- 0.31 | 97.35 +/- 0.58 | 94.22 +/- 1.21 | 92.28 +/- 0.79 | 98.92 +/- 0.24 | 95.60 +/- 0.28 | 0.9201 +/- 0.0035 | 0.0126 +/- 0.0002 | 0.0139 +/- 0.0009 |
| CAL-CSNet (Unweighted, Platt, tau=0.5) | 93.70 +/- 1.07 | 98.16 +/- 0.45 | 95.21 +/- 1.48 | 92.39 +/- 0.67 | 99.20 +/- 0.17 | 95.79 +/- 0.42 | 0.9275 +/- 0.0121 | 0.0150 +/- 0.0017 | 0.0130 +/- 0.0023 |
| CAL-CSNet (Unweighted, Platt + tau*) | 93.14 +/- 0.57 | 98.16 +/- 0.45 | 93.82 +/- 0.59 | 92.67 +/- 0.68 | 98.93 +/- 0.05 | 95.80 +/- 0.32 | 0.9209 +/- 0.0064 | 0.0150 +/- 0.0017 | 0.0130 +/- 0.0023 |
| CAL-CSNet (Raw Ensemble, tau=0.5) | 95.08 +/- 0.34 | 98.63 +/- 0.23 | 96.22 +/- 0.25 | 94.06 +/- 0.61 | 99.38 +/- 0.07 | 96.72 +/- 0.32 | 0.9430 +/- 0.0040 | 0.0158 +/- 0.0012 | 0.0120 +/- 0.0006 |
| CAL-CSNet (Raw Ensemble, tau*) | 94.34 +/- 0.52 | 98.63 +/- 0.23 | 95.14 +/- 0.39 | 93.67 +/- 0.83 | 99.24 +/- 0.08 | 96.46 +/- 0.42 | 0.9347 +/- 0.0060 | 0.0158 +/- 0.0012 | 0.0120 +/- 0.0006 |
| CAL-CSNet (Isotonic, tau=0.5) | 92.39 +/- 0.56 | 92.72 +/- 0.84 | 91.75 +/- 1.64 | 93.39 +/- 0.57 | 98.63 +/- 0.31 | 96.01 +/- 0.13 | 0.9127 +/- 0.0063 | 0.0191 +/- 0.0021 | 0.0174 +/- 0.0015 |
| CAL-CSNet (Proposed, Isotonic + tau*) | 92.39 +/- 0.51 | 92.72 +/- 0.84 | 91.70 +/- 1.62 | 93.44 +/- 0.64 | 98.61 +/- 0.31 | 96.03 +/- 0.17 | 0.9127 +/- 0.0057 | 0.0191 +/- 0.0021 | 0.0174 +/- 0.0015 |
| CAL-CSNet (Platt, tau=0.5) | 91.82 +/- 0.34 | 98.02 +/- 0.34 | 93.17 +/- 0.11 | 90.78 +/- 0.61 | 98.90 +/- 0.03 | 94.84 +/- 0.29 | 0.9062 +/- 0.0037 | 0.0163 +/- 0.0023 | 0.0161 +/- 0.0005 |
| CAL-CSNet (Platt, tau*) | 91.34 +/- 0.12 | 98.02 +/- 0.34 | 91.65 +/- 0.98 | 91.39 +/- 0.83 | 98.63 +/- 0.21 | 95.01 +/- 0.31 | 0.9006 +/- 0.0017 | 0.0163 +/- 0.0023 | 0.0161 +/- 0.0005 |
| CAL-CSNet (TempScale, tau=0.5) | 95.08 +/- 0.34 | 97.03 +/- 0.56 | 96.22 +/- 0.25 | 94.06 +/- 0.61 | 99.38 +/- 0.07 | 96.72 +/- 0.32 | 0.9430 +/- 0.0040 | 0.0137 +/- 0.0010 | 0.0124 +/- 0.0006 |
| CAL-CSNet (TempScale, tau*) | 93.69 +/- 0.61 | 97.03 +/- 0.56 | 94.05 +/- 1.78 | 93.56 +/- 0.67 | 99.05 +/- 0.29 | 96.30 +/- 0.19 | 0.9275 +/- 0.0067 | 0.0137 +/- 0.0010 | 0.0124 +/- 0.0006 |

### VeriSmart CVE Arithmetic (Binary, 5-Fold StratifiedGroupCV) (`N=300`, `5-Fold`)

| Model / Calibration Regime | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | Spec (%) | Bal-Acc (%) | Macro-MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic_Regression | 84.95 +/- 0.79 | 86.75 +/- 0.43 | 84.37 +/- 0.58 | 85.54 +/- 1.01 | 33.91 +/- 2.15 | 59.72 +/- 1.58 | 0.1992 +/- 0.0339 | 0.1815 +/- 0.0092 | 0.1983 +/- 0.0074 |
| Random_Forest | 81.37 +/- 0.99 | 91.01 +/- 0.97 | 84.44 +/- 0.97 | 78.51 +/- 1.01 | 39.66 +/- 3.72 | 59.08 +/- 2.35 | 0.1657 +/- 0.0429 | 0.1669 +/- 0.0058 | 0.1810 +/- 0.0060 |
| Linear_SVM | 89.30 +/- 0.00 | 81.92 +/- 1.66 | 80.67 +/- 0.00 | 100.00 +/- 0.00 | 0.00 +/- 0.00 | 50.00 +/- 0.00 | 0.0000 +/- 0.0000 | 0.0273 +/- 0.0077 | 0.1547 +/- 0.0003 |
| XGBoost | 87.37 +/- 0.40 | 90.25 +/- 0.82 | 82.08 +/- 0.40 | 93.39 +/- 0.58 | 14.94 +/- 2.15 | 54.17 +/- 1.17 | 0.1196 +/- 0.0327 | 0.1388 +/- 0.0202 | 0.1723 +/- 0.0118 |
| LightGBM | 86.27 +/- 1.10 | 90.30 +/- 1.20 | 81.75 +/- 0.75 | 91.32 +/- 1.55 | 14.94 +/- 2.93 | 53.13 +/- 2.18 | 0.0846 +/- 0.0597 | 0.1801 +/- 0.0056 | 0.1898 +/- 0.0066 |
| DeepResidualMultiLabelNet | 86.71 +/- 0.66 | 89.77 +/- 0.80 | 82.65 +/- 0.67 | 91.18 +/- 0.97 | 20.11 +/- 3.54 | 55.65 +/- 1.89 | 0.1424 +/- 0.0463 | 0.2107 +/- 0.0099 | 0.2084 +/- 0.0114 |
| XGBoost (Cost-Sens., Platt + tau*) | 88.07 +/- 0.93 | 89.82 +/- 1.66 | 81.26 +/- 0.31 | 96.14 +/- 2.03 | 7.47 +/- 2.15 | 51.81 +/- 0.96 | 0.0774 +/- 0.0530 | 0.0598 +/- 0.0136 | 0.1511 +/- 0.0076 |
| LightGBM (Cost-Sens., Platt + tau*) | 88.57 +/- 0.21 | 89.92 +/- 1.04 | 81.03 +/- 0.16 | 97.66 +/- 0.70 | 4.60 +/- 1.63 | 51.13 +/- 0.48 | 0.0531 +/- 0.0149 | 0.0557 +/- 0.0080 | 0.1505 +/- 0.0056 |
| XGBoost (Unweighted, Platt + tau*) | 88.07 +/- 0.93 | 89.82 +/- 1.66 | 81.26 +/- 0.31 | 96.14 +/- 2.03 | 7.47 +/- 2.15 | 51.81 +/- 0.96 | 0.0774 +/- 0.0530 | 0.0598 +/- 0.0136 | 0.1511 +/- 0.0076 |
| LightGBM (Unweighted, Platt + tau*) | 88.57 +/- 0.21 | 89.92 +/- 1.04 | 81.03 +/- 0.16 | 97.66 +/- 0.70 | 4.60 +/- 1.63 | 51.13 +/- 0.48 | 0.0531 +/- 0.0149 | 0.0557 +/- 0.0080 | 0.1505 +/- 0.0056 |
| DeepResidualMultiLabelNet (Unweighted) | 86.71 +/- 0.66 | 89.77 +/- 0.80 | 82.65 +/- 0.67 | 91.18 +/- 0.97 | 20.11 +/- 3.54 | 55.65 +/- 1.89 | 0.1424 +/- 0.0463 | 0.2107 +/- 0.0099 | 0.2084 +/- 0.0114 |
| DeepResidualMultiLabelNet (Unweighted, Platt + tau*) | 88.82 +/- 0.05 | 87.18 +/- 1.61 | 80.88 +/- 0.26 | 98.48 +/- 0.52 | 2.87 +/- 2.15 | 50.68 +/- 0.82 | 0.0289 +/- 0.0499 | 0.0312 +/- 0.0114 | 0.1531 +/- 0.0020 |
| CAL-CSNet (Unweighted, Platt, tau=0.5) | 88.90 +/- 0.42 | 90.45 +/- 1.15 | 81.21 +/- 0.09 | 98.21 +/- 1.08 | 5.17 +/- 1.41 | 51.69 +/- 0.28 | 0.0912 +/- 0.0158 | 0.0463 +/- 0.0073 | 0.1492 +/- 0.0070 |
| CAL-CSNet (Unweighted, Platt + tau*) | 88.55 +/- 0.67 | 90.45 +/- 1.15 | 81.10 +/- 0.33 | 97.52 +/- 1.22 | 5.17 +/- 1.41 | 51.35 +/- 1.05 | 0.0681 +/- 0.0569 | 0.0463 +/- 0.0073 | 0.1492 +/- 0.0070 |
| CAL-CSNet (Raw Ensemble, tau=0.5) | 88.05 +/- 0.42 | 90.60 +/- 1.06 | 82.53 +/- 0.42 | 94.35 +/- 0.52 | 16.67 +/- 2.15 | 55.51 +/- 1.22 | 0.1624 +/- 0.0351 | 0.1341 +/- 0.0172 | 0.1690 +/- 0.0120 |
| CAL-CSNet (Raw Ensemble, tau*) | 88.54 +/- 0.61 | 90.60 +/- 1.06 | 81.17 +/- 0.31 | 97.38 +/- 1.18 | 5.75 +/- 1.63 | 51.57 +/- 0.97 | 0.0745 +/- 0.0532 | 0.1341 +/- 0.0172 | 0.1690 +/- 0.0120 |
| CAL-CSNet (Isotonic, tau=0.5) | 87.85 +/- 1.15 | 89.07 +/- 1.67 | 81.19 +/- 0.28 | 95.73 +/- 2.37 | 7.47 +/- 0.81 | 51.60 +/- 0.88 | 0.0716 +/- 0.0545 | 0.0801 +/- 0.0241 | 0.1577 +/- 0.0123 |
| CAL-CSNet (Proposed, Isotonic + tau*) | 88.47 +/- 0.69 | 89.07 +/- 1.67 | 81.15 +/- 0.31 | 97.25 +/- 1.36 | 5.75 +/- 1.63 | 51.50 +/- 0.98 | 0.0714 +/- 0.0547 | 0.0801 +/- 0.0241 | 0.1577 +/- 0.0123 |
| CAL-CSNet (Platt, tau=0.5) | 88.90 +/- 0.42 | 90.45 +/- 1.15 | 81.21 +/- 0.09 | 98.21 +/- 1.08 | 5.17 +/- 1.41 | 51.69 +/- 0.28 | 0.0912 +/- 0.0158 | 0.0463 +/- 0.0073 | 0.1492 +/- 0.0070 |
| CAL-CSNet (Platt, tau*) | 88.55 +/- 0.67 | 90.45 +/- 1.15 | 81.10 +/- 0.33 | 97.52 +/- 1.22 | 5.17 +/- 1.41 | 51.35 +/- 1.05 | 0.0681 +/- 0.0569 | 0.0463 +/- 0.0073 | 0.1492 +/- 0.0070 |
| CAL-CSNet (TempScale, tau=0.5) | 88.05 +/- 0.42 | 90.55 +/- 0.87 | 82.53 +/- 0.42 | 94.35 +/- 0.52 | 16.67 +/- 2.15 | 55.51 +/- 1.22 | 0.1624 +/- 0.0351 | 0.0672 +/- 0.0058 | 0.1515 +/- 0.0081 |
| CAL-CSNet (TempScale, tau*) | 88.54 +/- 0.61 | 90.55 +/- 0.87 | 81.17 +/- 0.31 | 97.38 +/- 1.18 | 5.75 +/- 1.63 | 51.57 +/- 0.97 | 0.0745 +/- 0.0532 | 0.0672 +/- 0.0058 | 0.1515 +/- 0.0081 |

### 3.1 Target-Domain Few-Shot Adaptation Curve (`k in {0, 20, 50, 100}`, `Addition #3 Part 3`)

| Dataset | Support `k` | Macro-F1 (%) | PR-AUC (%) | Macro-MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmartBugs-Curated (8-Class) | 0 | 24.00 +/- 0.00 | 23.94 +/- 0.00 | 0.1053 +/- 0.0000 | 0.2606 +/- 0.0000 | 0.2134 |
| SmartBugs-Curated (8-Class) | 20 | 29.72 +/- 0.58 | 30.44 +/- 1.31 | 0.2178 +/- 0.0138 | 0.1409 +/- 0.0109 | 0.1331 |
| SmartBugs-Curated (8-Class) | 50 | 44.60 +/- 1.24 | 44.33 +/- 2.18 | 0.3941 +/- 0.0135 | 0.0778 +/- 0.0032 | 0.0794 |
| SmartBugs-Curated (8-Class) | 100 | 50.40 +/- 0.82 | 54.74 +/- 2.32 | 0.4658 +/- 0.0100 | 0.0315 +/- 0.0032 | 0.0498 |
| SolidiFI-Benchmark (6-Class) | 0 | 28.80 +/- 0.00 | 31.10 +/- 0.00 | 0.1859 +/- 0.0000 | 0.4083 +/- 0.0000 | 0.3593 |
| SolidiFI-Benchmark (6-Class) | 20 | 50.33 +/- 0.69 | 48.58 +/- 5.00 | 0.4360 +/- 0.0127 | 0.1032 +/- 0.0285 | 0.1242 |
| SolidiFI-Benchmark (6-Class) | 50 | 82.24 +/- 2.47 | 91.86 +/- 2.16 | 0.7949 +/- 0.0280 | 0.0345 +/- 0.0034 | 0.0343 |
| SolidiFI-Benchmark (6-Class) | 100 | 90.25 +/- 1.65 | 96.94 +/- 0.21 | 0.8878 +/- 0.0194 | 0.0225 +/- 0.0007 | 0.0169 |

## 4. Isolated Local Slither Static-Analysis Baseline on SmartBugs-Curated (`N=143`)

- **Tool & Isolation:** Trail of Bits `slither` (`0.11.6`) executed in an isolated venv via subprocess with per-contract `~/.solcx/solc-v*/solc.exe` (30s timeout), keeping the runtime `web3==8.0.0` environment untouched.
- **Execution Audit:** **140 / 143 (97.9%)** contracts succeeded (`n_failed=3`, `n_timeouts=0`).
- **Wall-Clock Latency (`n=140` succeeded):** Mean = `1307.4 +/- 286.9 ms` | Median (`p50`) = **`1266.2 ms`** | `p95 = 1498.0 ms` | `p99 = 2029.2 ms` (vs. CAL-CSNet ML-only median `17.218 ms`).
- **Aggregate Scores (`All 143`):** `Macro-F1 = 35.13%`, `Micro-F1 = 59.33%`, `Macro-Prec = 29.70%`, `Macro-Rec = 49.71%`, `Macro-MCC = 0.3175` (`Compiled-Only n=140`: `Macro-F1 = 35.50%`, `Macro-MCC = 0.3230`).

| DASP Class | Pos / Neg | TP / FP / FN | Prec (%) | Rec (%) | F1 (%) | MCC | Mapped Slither Detectors |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| Reentrancy | 31 / 112 | 29 / 10 / 2 | 74.36% | 93.55% | 82.86% | 0.7829 | `reentrancy-eth, reentrancy-no-eth, reentrancy-benign, reentrancy-events, reentrancy-balance` |
| Access_Control | 18 / 125 | 6 / 26 / 12 | 18.75% | 33.33% | 24.00% | 0.0998 | `suicidal, arbitrary-send-eth, arbitrary-send-erc20, arbitrary-send-erc20-permit, tx-origin, controlled-delegatecall, protected-vars, unprotected-upgrade` |
| Arithmetic | 15 / 128 | 0 / 3 / 15 | 0.00% | 0.00% | 0.00% | -0.0501 | `divide-before-multiply, incorrect-exp, incorrect-unary` |
| Unchecked_Low_Level_Calls | 52 / 91 | 52 / 6 / 0 | 89.66% | 100.00% | 94.55% | 0.9151 | `unchecked-lowlevel, unchecked-send, unchecked-transfer, unused-return` |
| Denial_of_Service | 6 / 137 | 2 / 18 / 4 | 10.00% | 33.33% | 15.38% | 0.1167 | `calls-loop, msg-value-loop, delegatecall-loop, locked-ether, return-bomb, costly-loop` |
| Bad_Randomness | 8 / 135 | 3 / 10 / 5 | 23.08% | 37.50% | 28.57% | 0.2406 | `weak-prng, gelato-unprotected-randomness` |
| Front_Running | 4 / 139 | 0 / 0 / 4 | 0.00% | 0.00% | 0.00% | 0.0000 | `(None in Slither)` |
| Time_Manipulation | 5 / 138 | 5 / 18 / 0 | 21.74% | 100.00% | 35.71% | 0.4348 | `timestamp` |

### 4.1 Hybrid `CAL-CSNet -> Slither` Oracle Pareto Frontier (`SmartBugs-Curated`, `Addition #2`)

| Policy | `delta` | Esc. Contracts (%) | Mean Latency (ms, Formula) | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-MCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slither_only` | -- | 100.0% | 1266.2 | 35.13 +/- 0.00 | 29.70% | 49.71% | 0.3175 |
| `cal_csnet_a1b_only` | 0.00 | 0.0% | 17.2 | 38.87 +/- 1.96 | 37.58% | 51.90% | 0.3279 |
| `cal_csnet_only` | 0.00 | 0.0% | 17.2 | 40.60 +/- 3.29 | 38.35% | 56.76% | 0.3501 |
| `hybrid_or_merge` | 0.005 | 13.8% | 191.4 | 40.64 +/- 3.16 | 38.34% | 56.89% | 0.3505 |
| `hybrid_defer_slither` | 0.005 | 13.8% | 191.4 | 41.26 +/- 3.52 | 38.90% | 56.89% | 0.3584 |
| `hybrid_syntactic_or` | 0.005 | 1.4% | 34.9 | 40.68 +/- 3.19 | 38.37% | 56.89% | 0.3510 |
| `hybrid_syntactic_defer` | 0.005 | 1.4% | 34.9 | 40.71 +/- 3.22 | 38.44% | 56.89% | 0.3516 |
| `hybrid_or_merge` | 0.01 | 37.8% | 495.3 | 40.50 +/- 3.17 | 38.15% | 56.89% | 0.3488 |
| `hybrid_defer_slither` | 0.01 | 37.8% | 495.3 | 42.49 +/- 2.87 | 39.82% | 56.09% | 0.3732 |
| `hybrid_syntactic_or` | 0.01 | 10.3% | 147.1 | 40.62 +/- 3.26 | 38.26% | 56.89% | 0.3503 |
| `hybrid_syntactic_defer` | 0.01 | 10.3% | 147.1 | 41.26 +/- 2.46 | 38.75% | 56.89% | 0.3571 |
| `hybrid_or_merge` | 0.02 | 56.4% | 731.5 | 40.49 +/- 3.15 | 38.09% | 56.97% | 0.3486 |
| `hybrid_defer_slither` | 0.02 | 56.4% | 731.5 | 43.35 +/- 1.71 | 41.11% | 53.98% | 0.3823 |
| `hybrid_syntactic_or` | 0.02 | 14.0% | 194.3 | 40.64 +/- 3.25 | 38.21% | 56.97% | 0.3504 |
| `hybrid_syntactic_defer` | 0.02 | 14.0% | 194.3 | 41.62 +/- 2.24 | 39.08% | 56.97% | 0.3609 |
| `hybrid_or_merge` | 0.03 | 70.6% | 911.5 | 40.49 +/- 2.75 | 38.00% | 57.66% | 0.3496 |
| `hybrid_defer_slither` | 0.03 | 70.6% | 911.5 | 42.34 +/- 2.06 | 40.35% | 52.72% | 0.3718 |
| `hybrid_syntactic_or` | 0.03 | 20.0% | 271.0 | 40.58 +/- 3.22 | 38.16% | 56.97% | 0.3498 |
| `hybrid_syntactic_defer` | 0.03 | 20.0% | 271.0 | 41.58 +/- 2.22 | 39.04% | 56.97% | 0.3605 |
| `hybrid_or_merge` | 0.05 | 84.1% | 1082.7 | 40.89 +/- 2.21 | 37.98% | 59.46% | 0.3556 |
| `hybrid_defer_slither` | 0.05 | 84.1% | 1082.7 | 43.17 +/- 1.07 | 41.22% | 54.29% | 0.3835 |
| `hybrid_syntactic_or` | 0.05 | 26.1% | 347.8 | 40.79 +/- 3.15 | 38.00% | 58.02% | 0.3533 |
| `hybrid_syntactic_defer` | 0.05 | 26.1% | 347.8 | 42.04 +/- 2.17 | 39.17% | 58.02% | 0.3667 |
| `hybrid_or_merge` | 0.10 | 92.8% | 1191.9 | 41.92 +/- 2.81 | 38.15% | 62.39% | 0.3700 |
| `hybrid_defer_slither` | 0.10 | 92.8% | 1191.9 | 44.40 +/- 1.61 | 42.81% | 54.97% | 0.3996 |
| `hybrid_syntactic_or` | 0.10 | 38.0% | 498.3 | 41.17 +/- 3.42 | 37.86% | 59.44% | 0.3593 |
| `hybrid_syntactic_defer` | 0.10 | 38.0% | 498.3 | 42.94 +/- 2.90 | 39.71% | 59.44% | 0.3786 |
| `hybrid_or_merge` | 0.15 | 96.5% | 1239.1 | 41.25 +/- 2.68 | 36.84% | 62.93% | 0.3622 |
| `hybrid_defer_slither` | 0.15 | 96.5% | 1239.1 | 44.40 +/- 1.75 | 42.43% | 55.52% | 0.3991 |
| `hybrid_syntactic_or` | 0.15 | 51.3% | 666.5 | 40.60 +/- 3.28 | 37.05% | 59.52% | 0.3533 |
| `hybrid_syntactic_defer` | 0.15 | 51.3% | 666.5 | 42.45 +/- 3.02 | 38.98% | 59.52% | 0.3735 |
| `hybrid_or_merge` | 0.20 | 99.8% | 1280.4 | 41.21 +/- 2.48 | 36.15% | 64.42% | 0.3629 |
| `hybrid_defer_slither` | 0.20 | 99.8% | 1280.4 | 43.67 +/- 1.28 | 41.31% | 55.51% | 0.3925 |
| `hybrid_syntactic_or` | 0.20 | 64.6% | 834.8 | 40.80 +/- 3.20 | 37.04% | 60.08% | 0.3563 |
| `hybrid_syntactic_defer` | 0.20 | 64.6% | 834.8 | 42.76 +/- 2.67 | 39.18% | 60.08% | 0.3785 |
| `hybrid_or_merge` | 0.25 | 99.8% | 1280.4 | 41.00 +/- 2.50 | 35.55% | 64.87% | 0.3601 |
| `hybrid_defer_slither` | 0.25 | 99.8% | 1280.4 | 42.69 +/- 1.96 | 40.71% | 54.43% | 0.3821 |
| `hybrid_syntactic_or` | 0.25 | 74.8% | 964.6 | 40.78 +/- 3.25 | 36.90% | 60.30% | 0.3561 |
| `hybrid_syntactic_defer` | 0.25 | 74.8% | 964.6 | 42.71 +/- 2.96 | 39.03% | 60.30% | 0.3783 |
| `hybrid_or_merge` | 0.30 | 100.0% | 1283.4 | 41.10 +/- 2.67 | 35.27% | 66.15% | 0.3617 |
| `hybrid_defer_slither` | 0.30 | 100.0% | 1283.4 | 42.20 +/- 2.83 | 40.58% | 54.55% | 0.3788 |
| `hybrid_syntactic_or` | 0.30 | 82.1% | 1056.1 | 41.01 +/- 3.41 | 36.83% | 61.35% | 0.3593 |
| `hybrid_syntactic_defer` | 0.30 | 82.1% | 1056.1 | 42.87 +/- 2.85 | 38.97% | 61.35% | 0.3817 |
| `hybrid_or_merge` | 0.40 | 100.0% | 1283.4 | 40.86 +/- 2.62 | 34.15% | 68.73% | 0.3621 |
| `hybrid_defer_slither` | 0.40 | 100.0% | 1283.4 | 41.22 +/- 1.87 | 39.51% | 55.05% | 0.3708 |
| `hybrid_syntactic_or` | 0.40 | 93.0% | 1194.8 | 41.09 +/- 3.26 | 36.34% | 62.71% | 0.3620 |
| `hybrid_syntactic_defer` | 0.40 | 93.0% | 1194.8 | 43.21 +/- 2.85 | 38.78% | 62.71% | 0.3873 |
| `hybrid_or_merge` | 0.50 | 100.0% | 1283.4 | 40.56 +/- 2.50 | 32.61% | 74.06% | 0.3668 |
| `hybrid_defer_slither` | 0.50 | 100.0% | 1283.4 | 39.72 +/- 2.61 | 35.04% | 59.04% | 0.3568 |
| `hybrid_syntactic_or` | 0.50 | 100.0% | 1283.4 | 41.05 +/- 3.12 | 35.47% | 66.37% | 0.3682 |
| `hybrid_syntactic_defer` | 0.50 | 100.0% | 1283.4 | 43.26 +/- 2.44 | 37.83% | 66.37% | 0.3939 |
| `hybrid_or_merge` | 1.00 | 100.0% | 1283.4 | 40.63 +/- 2.51 | 32.57% | 74.46% | 0.3681 |
| `hybrid_defer_slither` | 1.00 | 100.0% | 1283.4 | 35.97 +/- 0.13 | 29.92% | 55.96% | 0.3171 |
| `hybrid_syntactic_or` | 1.00 | 100.0% | 1283.4 | 41.10 +/- 3.15 | 35.44% | 66.53% | 0.3692 |
| `hybrid_syntactic_defer` | 1.00 | 100.0% | 1283.4 | 43.35 +/- 2.41 | 37.86% | 66.53% | 0.3953 |

## 5. On-Chain Py-EVM Gas Overhead & End-to-End Inference Latency (Stage 5)

### 5.1 Py-EVM Deployment, Revert & DeFi Composability Gas (`solc 0.8.20`, `$2,500/ETH` Reference)

| Section | Benchmark | Tier | Bytes | Gas Used | Delta Gas | Overhead (%) | USD @ 10/30/100 Gwei |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| infrastructure | Deploy VulnerabilityRegistry | infra | 3214 | 771,069 | -- | -- | $19.28 / $57.83 / $192.77 |
| infrastructure | Deploy SecureDeployerGuardian | infra | 7174 | 1,577,390 | -- | -- | $39.43 / $118.30 / $394.35 |
| infrastructure | Deploy MockDeFiLendingPool | infra | 1349 | 339,259 | -- | -- | $8.48 / $25.44 / $84.81 |
| tier_deploy | Raw CREATE | Small | 983 | 259,700 | +0 | +0.00% | $6.49 / $19.48 / $64.92 |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Small | 983 | 385,929 | +126,229 | +48.61% | $9.65 / $28.94 / $96.48 |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Small | 983 | 368,855 | +109,155 | +42.03% | $9.22 / $27.66 / $92.21 |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Small | 983 | 542,208 | +282,508 | +108.78% | $13.56 / $40.67 / $135.55 |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Small | 983 | 525,132 | +265,432 | +102.21% | $13.13 / $39.38 / $131.28 |
| revert_gas | Revert: DeploymentBlocked | Small | 983 | 70,680 | -189,020 | -72.78% | $1.77 / $5.30 / $17.67 |
| revert_gas | Revert: InvalidOracleSignature | Small | 983 | 70,650 | -189,050 | -72.80% | $1.77 / $5.30 / $17.66 |
| revert_gas | Revert: ForbiddenSelfDestruct | Small | 1072 | 154,287 | -105,413 | -40.59% | $3.86 / $11.57 / $38.57 |
| tier_deploy | Raw CREATE | Medium | 5009 | 1,130,382 | +0 | +0.00% | $28.26 / $84.78 / $282.60 |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Medium | 5009 | 1,258,231 | +127,849 | +11.31% | $31.46 / $94.37 / $314.56 |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Medium | 5009 | 1,241,131 | +110,749 | +9.80% | $31.03 / $93.08 / $310.28 |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Medium | 5009 | 2,043,958 | +913,576 | +80.82% | $51.10 / $153.30 / $510.99 |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Medium | 5009 | 2,026,832 | +896,450 | +79.31% | $50.67 / $152.01 / $506.71 |
| revert_gas | Revert: DeploymentBlocked | Medium | 5009 | 231,780 | -898,602 | -79.50% | $5.79 / $17.38 / $57.95 |
| revert_gas | Revert: InvalidOracleSignature | Medium | 5009 | 231,780 | -898,602 | -79.50% | $5.79 / $17.38 / $57.95 |
| revert_gas | Revert: ForbiddenSelfDestruct | Medium | 5113 | 535,901 | -594,481 | -52.59% | $13.40 / $40.19 / $133.98 |
| tier_deploy | Raw CREATE | Large | 16436 | 3,601,853 | +0 | +0.00% | $90.05 / $270.14 / $900.46 |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Large | 16436 | 3,734,564 | +132,711 | +3.68% | $93.36 / $280.09 / $933.64 |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Large | 16436 | 3,717,450 | +115,597 | +3.21% | $92.94 / $278.81 / $929.36 |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Large | 16436 | 6,280,478 | +2,678,625 | +74.37% | $157.01 / $471.04 / $1570.12 |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Large | 16436 | 6,263,404 | +2,661,551 | +73.89% | $156.59 / $469.76 / $1565.85 |
| revert_gas | Revert: DeploymentBlocked | Large | 16436 | 688,650 | -2,913,203 | -80.88% | $17.22 / $51.65 / $172.16 |
| revert_gas | Revert: InvalidOracleSignature | Large | 16436 | 688,620 | -2,913,233 | -80.88% | $17.22 / $51.65 / $172.16 |
| revert_gas | Revert: ForbiddenSelfDestruct | Large | 16525 | 1,599,712 | -2,002,141 | -55.59% | $39.99 / $119.98 / $399.93 |
| quorum_scaling | Quorum 1-of-1 Cold (0->1) | Medium | 5009 | 2,043,958 | +913,576 | +80.82% | $51.10 / $153.30 / $510.99 |
| quorum_scaling | Quorum 1-of-1 Warm (1->2) | Medium | 5009 | 2,026,858 | +896,476 | +79.31% | $50.67 / $152.01 / $506.71 |
| quorum_scaling | Quorum 2-of-3 Cold (0->1) | Medium | 5009 | 2,051,990 | +921,608 | +81.53% | $51.30 / $153.90 / $513.00 |
| quorum_scaling | Quorum 2-of-3 Warm (1->2) | Medium | 5009 | 2,034,902 | +904,520 | +80.02% | $50.87 / $152.62 / $508.73 |
| quorum_scaling | Quorum 3-of-5 Cold (0->1) | Medium | 5009 | 2,060,037 | +929,655 | +82.24% | $51.50 / $154.50 / $515.01 |
| quorum_scaling | Quorum 3-of-5 Warm (1->2) | Medium | 5009 | 2,042,975 | +912,593 | +80.73% | $51.07 / $153.22 / $510.74 |
| revert_gas | Revert: DuplicateOrUnsortedSigner (2-of-3) | Medium | 5009 | 234,660 | -895,722 | -79.24% | $5.87 / $17.60 / $58.66 |
| revert_gas | Revert: Post-CREATE Runtime 0xFF (XOR) | Obfuscated | 13 | 107,417 | -- | -- | $2.69 / $8.06 / $26.85 |
| payable_args | Raw CREATE (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378 | 137,604 | +0 | +0.00% | $3.44 / $10.32 / $34.40 |
| payable_args | Guardian Cold (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378 | 308,086 | +170,482 | +123.89% | $7.70 / $23.11 / $77.02 |
| payable_args | Guardian Warm (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378 | 290,986 | +153,382 | +111.47% | $7.27 / $21.82 / $72.75 |
| registry_defi | VulnerabilityRegistry.recordAudit (cold counter 0->1) | Registry | -- | 118,520 | -- | -- | $2.96 / $8.89 / $29.63 |
| registry_defi | VulnerabilityRegistry.recordAudit (steady-state 3 slots) | Registry | -- | 101,420 | -- | -- | $2.54 / $7.61 / $25.36 |
| registry_defi | VulnerabilityRegistry.revokeAudit (direct oracle) | Registry | -- | 32,120 | -- | -- | $0.80 / $2.41 / $8.03 |
| registry_defi | SecureDeployerGuardian.revokeAuditWithQuorum (2-of-3) | Registry | -- | 78,740 | -- | -- | $1.97 / $5.91 / $19.68 |
| registry_defi | DeFiConsumer.baselineDeposit (no registry check) | Composability | -- | 29,203 | +0 | +0.00% | $0.73 / $2.19 / $7.30 |
| registry_defi | DeFiConsumer.gatedDeposit (integrateProtocolVault) | Composability | -- | 46,194 | +16,991 | +58.18% | $1.15 / $3.46 / $11.55 |
| registry_defi | DeFiConsumer.riskBudgetedDeposit (with maxRisk) | Composability | -- | 46,747 | +17,544 | +60.08% | $1.17 / $3.51 / $11.69 |

### 5.2 Per-Stage Steady-State Latency Across External Corpus (`N=991` Warm Off-Chain, `N=50` Py-EVM)

| Stage | N | Median (ms) | Mean +/- Std (ms) | p95 (ms) | p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1: solc Compilation (solcx) | 991 | 230.227 | 272.003 +/- 244.743 | 598.575 | 1112.795 |
| Stage 2: AST + ABI + Opcodes + 210-D Scaling | 991 | 4.352 | 4.997 +/- 3.097 | 11.136 | 16.221 |
| Stage 3: CAL-CSNet Ensemble CPU Inference | 991 | 10.974 | 11.576 +/- 5.778 | 14.745 | 22.424 |
| Stage 4: Platt Calib + tau* + Bitmask Pack | 991 | 1.744 | 1.914 +/- 0.906 | 2.809 | 4.232 |
| Stage 5: EIP-712 AuditAttestation Sign | 991 | 8.299 | 8.441 +/- 1.434 | 9.611 | 10.693 |
| Subtotal: ML-Only (Stages 2+3+4) | 991 | 17.218 | 18.487 +/- 7.079 | 25.551 | 36.057 |
| Subtotal: Off-Chain Audit Total (Stages 1-5) | 991 | 254.662 | 298.931 +/- 246.810 | 632.145 | 1145.901 |
| Stage 6a: Py-EVM Guardian Admit Tx (All Tiers) | 50 | 415.638 | 615.686 +/- 526.281 | 1528.287 | 1664.420 |
| Stage 6a-Small: Py-EVM Admit (983 B) | 17 | 123.567 | 127.145 +/- 11.757 | 147.053 | 161.732 |
| Stage 6a-Medium: Py-EVM Admit (5009 B) | 17 | 417.794 | 419.244 +/- 11.698 | 438.680 | 439.974 |
| Stage 6a-Large: Py-EVM Admit (16436 B) | 16 | 1284.794 | 1343.480 +/- 158.915 | 1640.597 | 1695.574 |
| Stage 6b: Py-EVM DeploymentBlocked Revert Tx (status=0) | 50 | 42.504 | 43.638 +/- 3.495 | 50.506 | 53.962 |

### 5.3 Cloud Concurrency & Throughput Stress (`C in {1, 4, 8, 16}`, `0%` Error Rate)

| Regime | Clients (`C`) | Requests (`N`) | Errors | Throughput (`contracts/s`) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Compile + Audit + Py-EVM Gate | 1 | 16 | 0 (0.0%) | 4.22 | 227.05 | 297.24 | 308.69 | 475.45 |
| Full Compile + Audit + Py-EVM Gate | 4 | 16 | 0 (0.0%) | 5.44 | 720.30 | 860.57 | 887.84 | 478.50 |
| Full Compile + Audit + Py-EVM Gate | 8 | 16 | 0 (0.0%) | 6.38 | 1096.76 | 1496.68 | 1602.01 | 486.82 |
| Full Compile + Audit + Py-EVM Gate | 16 | 32 | 0 (0.0%) | 6.14 | 2269.41 | 3163.20 | 3369.65 | 500.95 |
| ML Inference + Platt Calib + EIP-712 Sign | 1 | 64 | 0 (0.0%) | 41.40 | 23.44 | 26.56 | 30.27 | 500.26 |
| ML Inference + Platt Calib + EIP-712 Sign | 4 | 64 | 0 (0.0%) | 48.80 | 79.86 | 98.65 | 107.83 | 504.08 |
| ML Inference + Platt Calib + EIP-712 Sign | 8 | 64 | 0 (0.0%) | 45.87 | 155.18 | 355.56 | 393.44 | 512.77 |
| ML Inference + Platt Calib + EIP-712 Sign | 16 | 128 | 0 (0.0%) | 45.70 | 243.78 | 937.96 | 1301.83 | 529.41 |

### 5.4 Blind Spot A1: Adversarial Semantics-Preserving Evasion Robustness (`N=32` Contracts)

| Transform | Compiled | CAL Block / Evasion | Selective Uncertainty-Band Esc. Block / Evasion | Full 2-Tier (`OR`) Block / Evasion |
| :--- | :---: | ---: | ---: | ---: |
| `Baseline` | 32/32 | 93.75% / 0.00% (0/30) | (3.1% Slither) 93.75% / 0.00% (0/30) | 93.75% / 0.00% (0/30) |
| `T1_DeadViewPure` | 32/32 | 84.38% / 10.00% (3/30) | (3.1% Slither) 87.50% / 6.67% (2/30) | 90.62% / 3.33% (1/30) |
| `T2_DummyStateVars` | 32/32 | 96.88% / 3.33% (1/30) | (9.4% Slither) 100.00% / 0.00% (0/30) | 100.00% / 0.00% (0/30) |
| `T3_OptimizerToggle` | 32/32 | 93.75% / 3.33% (1/30) | (9.4% Slither) 93.75% / 3.33% (1/30) | 93.75% / 3.33% (1/30) |
| `T4_CombinedEvasion` | 32/32 | 90.62% / 6.67% (2/30) | (15.6% Slither) 93.75% / 3.33% (1/30) | 93.75% / 3.33% (1/30) |

- **Selective Uncertainty-Band Trigger Rule:** Calls isolated Slither when `tier == "MANUAL_REVIEW"` (`max_ratio >= 0.70`) or `tier == "ALLOW"` with `max_ratio >= 0.50` or `min_tau_dist <= 0.15`.

## 6. Contextual Literature Comparison (`Comparable_Same_Split = False`)

> **CRITICAL METHODOLOGICAL BOUNDARY:** **Comparable_Same_Split = False** for all four prior works below. CPGNet (Liang et al., 2026), TMF-Net (Wang et al., *Information Fusion* 2025), DA-GNN (Zhen et al., *Computer Networks* 2024; 2022 lineage), and WIDENNet (Osei et al., *Sci. Comput. Program.* 2024; 2023 lineage) do not release public pre-trained checkpoints or reproducible Python 3.12 training code, and their published numbers were measured on isolated binary ESC/VSC tasks rather than our multi-label 210-D SmartBugs/SolidiFI/DIVE partitions.

| Method | Verified Citation | Evaluation Corpus & Scope | Reentrancy F1 (%) | Time Manipulation F1 (%) | Comparable Same Split? |
| :--- | :--- | :--- | ---: | ---: | :---: |
| DA-GNN | Zhen et al., Computer Networks (2024; 2022 lineage) | ESC / VSC (isolated binary subsets) | 72.92% | 55.13% | **No (`Comparable_Same_Split = False`)** |
| WIDENNet | Osei et al., Sci. Comput. Program. (2024; 2023 lineage) | ESC / EVM opcode datasets (isolated binary) | 67.44% | 54.78% | **No (`Comparable_Same_Split = False`)** |
| TMF-Net | Wang et al., Information Fusion (2025) | ESC / VSC / SmartBugs (binary/per-type) | 75.43% | 72.88% | **No (`Comparable_Same_Split = False`)** |
| CPGNet | Liang et al., Blockchain: Research & Applications (2026) | ESC / VSC (isolated binary CPG tasks) | 78.10% | 71.53% | **No (`Comparable_Same_Split = False`)** |
| **CAL-CSNet (Platt, tau*)** | Ours (210-D Controlled CV) | SmartBugs-Curated (8-class Protocol B) | 83.93 +/- 2.21% | 24.57 +/- 10.92% | **Yes (Controlled In-Domain)** |
| **CAL-CSNet (Platt, tau*)** | Ours (210-D Controlled CV) | SolidiFI-Benchmark (6-class GroupCV Protocol B) | 93.15 +/- 0.93% | 88.41 +/- 4.57% | **Yes (Controlled In-Domain)** |

## 7. Diagnostic & Hardening Experiments (`Exp 1 - Exp 5`)

### 7.1 Exp 1: >=2-Tool Consensus Training & Zero-Shot Transfer (`cal_csnet_consensus2_ondevice.pkl`)

- **7-Class `Y^(>=2)` Reconstruction:** Retained **18,712 / 54,313** positives across the 7 multi-tool DASP classes (`Front_Running` `606 -> 0` excluded since only Mythril covers it).

| Benchmark | Model | Cls | Macro-F1 | Prec | Rec | Spec | MCC | PR-AUC | ECE(W) | Brier | `Access_Ctrl` Spec | `Reentrancy` Spec |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DIVE Test (Y>=2 Consensus Labels) | Standard_DIVE_A1b_7cls | 7 | 40.53% | 28.81% | 90.44% | 71.99% | 0.3879 | 38.92% | 0.2258 | 0.1976 | 36.37% | 51.73% |
| DIVE Test (Y>=2 Consensus Labels) | Consensus2_A1b_7cls | 7 | 71.16% | 74.35% | 68.66% | 97.62% | 0.6861 | 76.75% | 0.0077 | 0.0305 | 91.22% | 98.51% |
| DIVE Test (Original Silver Labels) | Standard_DIVE_A1b_7cls | 7 | 85.61% | 87.23% | 84.18% | 94.01% | 0.7972 | 90.89% | 0.0092 | 0.0487 | 87.40% | 92.78% |
| DIVE Test (Original Silver Labels) | Consensus2_A1b_7cls | 7 | 38.17% | 91.32% | 26.77% | 99.24% | 0.3757 | 67.84% | 0.2299 | 0.2187 | 97.68% | 99.54% |
| SmartBugs-Curated (N=143) | Standard_DIVE_A1b_7cls | 7 | 26.82% | 20.02% | 49.84% | 67.86% | 0.1230 | 26.76% | 0.2736 | 0.2279 | 28.80% | 52.68% |
| SmartBugs-Curated (N=143) | Consensus2_A1b_7cls | 7 | 23.40% | 23.87% | 30.13% | 88.97% | 0.1636 | 29.06% | 0.1470 | 0.1368 | 64.80% | 93.75% |
| SolidiFI-Benchmark (N=400) | Standard_DIVE_A1b_7cls | 5 | 33.84% | 21.97% | 89.40% | 40.67% | 0.2200 | 33.14% | 0.4691 | 0.4074 | 3.71% | 44.86% |
| SolidiFI-Benchmark (N=400) | Consensus2_A1b_7cls | 5 | 44.23% | 41.20% | 66.60% | 72.83% | 0.3465 | 43.84% | 0.2122 | 0.1877 | 38.00% | 87.43% |
| VeriSmart-Benchmarks (N=412) | Standard_DIVE_A1b_7cls | 1 | 51.27% | 80.53% | 37.60% | 62.07% | -0.0027 | 83.93% | 0.4096 | 0.3401 | N/A | N/A |
| VeriSmart-Benchmarks (N=412) | Consensus2_A1b_7cls | 1 | 0.82% | 100.00% | 0.41% | 100.00% | 0.0283 | 82.63% | 0.7960 | 0.7869 | N/A | N/A |
| Pooled External (All 5 Benchmarks, N=997) | Standard_DIVE_A1b_7cls | 7 | 37.46% | 27.58% | 63.81% | 57.68% | 0.1677 | 34.58% | 0.3000 | 0.2831 | 10.32% | 46.35% |
| Pooled External (All 5 Benchmarks, N=997) | Consensus2_A1b_7cls | 7 | 33.65% | 41.37% | 40.64% | 82.17% | 0.2234 | 36.34% | 0.1837 | 0.1888 | 45.05% | 89.06% |

- **Sparsity Trade-Off & Dawid-Skene Motivation:** On `SmartBugs-Curated` (7-cls), `>=2`-tool consensus lifts Specificity (`67.86% -> 88.97%`), Precision (`20.02% -> 23.87%`), MCC (`0.1230 -> 0.1636`), PR-AUC (`26.76% -> 29.06%`), and `ECE(W)` (`0.2736 -> 0.1470`) while trading Macro-Recall (`49.84% -> 30.13%`) and Macro-F1 (`26.82% -> 23.40%`). On `VeriSmart Arithmetic`, consensus Recall drops `37.60% -> 0.41%` because `VeriSmart_3` supplies **`40.61%`** (`3,875/9,542`) of DIVE `Arithmetic` positives at only **`26.90%`** tool coverage (`dive_label_noise_audit.md`), motivating coverage-weighted **Dawid-Skene / Snorkel** latent-label aggregation rather than naive unweighted intersection.

### 7.2 Exp 2: Exact Native TreeSHAP Attribution & `ProductionTreasury_Hardened.sol` Forensics

- **Exact Additivity (Max Error):** `8.58e-06` (DIVE `n=4,466`), `1.43e-06` (`ProductionTreasury_Hardened.sol`); **Macro Modality Share:** Bytecode/Opcodes `63.43%`, Source/AST `30.82%`, ABI `5.72%`, Compiler/Opt `0.03%`.

| DASP Class | Compiler/Opt (2) | Source/AST (30) | ABI (15) | Bytecode/Opcodes (163) | Top-1 SHAP Driver (`Mean |phi|`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Reentrancy | 0.00% | 35.88% | 2.95% | 61.17% | `Payable Functions` (0.8880, 12.67%) |
| Access_Control | 0.01% | 51.64% | 4.90% | 43.46% | `StateVariablesTotal` (1.3366, 18.68%) |
| Arithmetic | 0.00% | 35.32% | 6.01% | 58.67% | `View Functions` (0.6980, 13.62%) |
| Unchecked_Low_Level_Calls | 0.00% | 37.90% | 5.31% | 56.80% | `Internal Functions` (0.7614, 10.77%) |
| Denial_of_Service | 0.03% | 29.58% | 8.82% | 61.57% | `Payable Functions` (0.8394, 15.45%) |
| Bad_Randomness | 0.01% | 15.66% | 7.56% | 76.77% | `NUMBER_Distribution` (0.7819, 11.98%) |
| Front_Running | 0.07% | 23.31% | 5.98% | 70.64% | `Transfers ETH` (1.0069, 16.37%) |
| Time_Manipulation | 0.12% | 17.27% | 4.22% | 78.39% | `TIMESTAMP_Distribution` (2.4305, 36.72%) |

- **`ProductionTreasury_Hardened.sol` (`solc 0.8.20`, `nSLOC=37`, `opcodes=614`, Flagged=`['Access_Control', 'Unchecked_Low_Level_Calls']`):**
  - `Access_Control`: `p_platt=0.9909` (`tau*=0.447`) -> `Payable Functions` (+0.5029), `avg_ConstantPerFunction` (+0.4807), `SLT_Distribution` (+0.3536), `Logic Contracts` (-0.3507)
  - `Unchecked_Low_Level_Calls`: `p_platt=0.7139` (`tau*=0.456`) -> `CALL_Distribution` (+0.8224), `GAS_Distribution` (+0.6411), `EXTCODESIZE_Distribution` (+0.4525), `Internal Functions` (-0.3823)

### 7.3 Exp 3: Protocol B Unweighted (`A1b`) vs. Cost-Sensitive (`A4b`) Regime Parity

| Dataset | Family | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | A1b MCC | A4b MCC | A1b ECE(W) | A4b ECE(W) | Winner |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| SmartBugs (143) | CAL-CSNet Ensemble | 38.87 +/- 1.96 | 40.60 +/- 3.29 | -1.73 pts | 45.34% | 47.80% | 0.3279 | 0.3501 | 0.0400 | 0.0383 | **A4b** |
| SmartBugs (143) | CAL-CSNet Ensemble (tau=0.5) | 36.57 +/- 1.59 | 35.43 +/- 1.94 | +1.14 pts | 45.34% | 47.80% | 0.3462 | 0.3284 | 0.0400 | 0.0383 | **A1b** |
| SmartBugs (143) | XGBoost | 37.96 +/- 2.25 | 38.16 +/- 1.39 | -0.20 pts | 42.86% | 44.18% | 0.3167 | 0.3200 | 0.0368 | 0.0386 | **A4b** |
| SmartBugs (143) | LightGBM | 36.10 +/- 2.93 | 36.30 +/- 1.64 | -0.20 pts | 40.07% | 40.87% | 0.2917 | 0.2952 | 0.0422 | 0.0452 | **A4b** |
| SolidiFI (400) | CAL-CSNet Ensemble | 93.14 +/- 0.57 | 91.34 +/- 0.12 | +1.80 pts | 98.16% | 98.02% | 0.9209 | 0.9006 | 0.0150 | 0.0163 | **A1b** |
| SolidiFI (400) | CAL-CSNet Ensemble (tau=0.5) | 93.70 +/- 1.07 | 91.82 +/- 0.34 | +1.88 pts | 98.16% | 98.02% | 0.9275 | 0.9062 | 0.0150 | 0.0163 | **A1b** |
| SolidiFI (400) | XGBoost | 91.95 +/- 1.41 | 91.33 +/- 0.85 | +0.62 pts | 95.91% | 96.15% | 0.9070 | 0.9004 | 0.0170 | 0.0186 | **A1b** |
| SolidiFI (400) | LightGBM | 92.54 +/- 0.18 | 91.44 +/- 0.47 | +1.10 pts | 96.69% | 93.24% | 0.9141 | 0.9015 | 0.0164 | 0.0202 | **A1b** |
| VeriSmart (300) | CAL-CSNet Ensemble | 88.55 +/- 0.67 | 88.55 +/- 0.67 | +0.00 pts | 90.45% | 90.45% | 0.0681 | 0.0681 | 0.0463 | 0.0463 | **Tie** |
| VeriSmart (300) | CAL-CSNet Ensemble (tau=0.5) | 88.90 +/- 0.42 | 88.90 +/- 0.42 | +0.00 pts | 90.45% | 90.45% | 0.0912 | 0.0912 | 0.0463 | 0.0463 | **Tie** |
| VeriSmart (300) | XGBoost | 88.07 +/- 0.93 | 88.07 +/- 0.93 | +0.00 pts | 89.82% | 89.82% | 0.0774 | 0.0774 | 0.0598 | 0.0598 | **Tie** |
| VeriSmart (300) | LightGBM | 88.57 +/- 0.21 | 88.57 +/- 0.21 | +0.00 pts | 89.92% | 89.92% | 0.0531 | 0.0531 | 0.0557 | 0.0557 | **Tie** |

| SmartBugs Stratification Bucket | Classes | Mean Train Pos/Fold | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | F1 Wins (A1b/A4b) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| SmartBugs Low-Count (<=10 mean train positives/fold) | 6 | 4.65 | 24.00% | 26.00% | -2.00 pts | 30.06% | 33.30% | 1 / 5 |
| SmartBugs Higher-Count (>10 mean train positives/fold) | 2 | 20.67 | 83.48% | 84.41% | -0.93 pts | 91.17% | 91.32% | 1 / 1 |

### 7.4 Exp 4: 10-Bin Reliability, Selective Risk-Coverage & Epistemic OOD Detection

| Calibration Regime (`n=4,466`) | Macro ECE(W) | Macro ECE(U) | Overall Pooled ECE(W) | Brier |
| :--- | ---: | ---: | ---: | ---: |
| Raw Ensemble | 0.0148 | 0.0632 | 0.0084 | 0.0450 |
| Isotonic | 0.0088 | 0.0617 | 0.0048 | 0.0451 |
| Platt | 0.0086 | 0.0415 | 0.0041 | 0.0446 |

| Selective Coverage (Min-Margin) | Retained `N` | Routed `MANUAL_REVIEW` | Macro-F1 (%) | Hamming Error | Exact Match (%) | Brier |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 4,466 | 0 | 81.64% | 0.0613 | 66.50% | 0.0446 |
| 95% | 4,243 | 223 | 82.73% | 0.0561 | 68.49% | 0.0414 |
| 90% | 4,019 | 447 | 83.46% | 0.0511 | 70.84% | 0.0385 |
| 85% | 3,796 | 670 | 84.55% | 0.0455 | 73.34% | 0.0354 |
| 80% | 3,573 | 893 | 85.62% | 0.0405 | 75.65% | 0.0320 |
| 75% | 3,350 | 1,116 | 86.50% | 0.0359 | 77.97% | 0.0287 |
| 70% | 3,126 | 1,340 | 88.05% | 0.0306 | 80.61% | 0.0251 |
| 65% | 2,903 | 1,563 | 88.61% | 0.0267 | 83.09% | 0.0222 |
| 60% | 2,680 | 1,786 | 90.39% | 0.0217 | 85.63% | 0.0186 |
| 55% | 2,456 | 2,010 | 90.95% | 0.0197 | 86.77% | 0.0172 |
| 50% | 2,233 | 2,233 | 90.31% | 0.0191 | 87.28% | 0.0167 |

| ID vs. OOD Disagreement (`sigma(x)`) Comparison | ID Mean +/- Std (Med) `sigma` | OOD Mean +/- Std (Med) `sigma` | Ratio | OOD AUROC | OOD AUPRC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| In-Distribution Sanity Control (stratified >=0.7.x, N=4,466 ID vs N=12,640 >=0.7.x) | 0.0297 +/- 0.0279 (0.0202) | 0.0187 +/- 0.0195 (0.0118) | 0.63x | **0.3805** | **0.6567** |
| In-Distribution Sanity Control (stratified test <=0.6.x N=1964 vs >=0.7.x N=2502) | 0.0400 +/- 0.0300 (0.0348) | 0.0217 +/- 0.0232 (0.0131) | 0.54x | **0.2923** | **0.4357** |
| True Compiler-Shift OOD (<=0.6.x trained: ID holdout N=1938 vs unseen >=0.7.x N=12640) | 0.0402 +/- 0.0325 (0.0331) | 0.0702 +/- 0.0306 (0.0644) | 1.75x | **0.7683** | **0.9386** |
| DIVE Test (N=4,466) vs SmartBugs-Curated (N=143) | 0.0297 +/- 0.0279 (0.0202) | 0.0843 +/- 0.0440 (0.0835) | 2.83x | **0.8531** | **0.2861** |
| DIVE Test (N=4,466) vs SolidiFI-Benchmark (N=400) | 0.0297 +/- 0.0279 (0.0202) | 0.0647 +/- 0.0249 (0.0611) | 2.17x | **0.8378** | **0.2294** |

### 7.5 Exp 5: Benign Hardened-Contract Admission Audit (`N = 20` `0.8.20` Contracts, `0/20` Slither H/M)

#### ML-Only Zero-Circularity Admission Progression (Regimes 1-3)

| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Regime 1: Canonical DIVE A1b (Zero-Shot)** | 1/20 | **5.0%** | 0/20 | 0.0% | 19/20 | **95.0%** | 8 DASP classes, raw Platt + tau* |
| **Regime 2: DIVE A1b + Saerens (SmartBugs Prior, tau=0.5)** | 5/20 | **25.0%** | 1/20 | 5.0% | 14/20 | **70.0%** | Closed-form prior-odds shift pi_t=SmartBugs |
| **Regime 3: >=2-Tool Consensus A1b (7 Multi-Tool Classes)** | 11/20 | **55.0%** | 6/20 | 30.0% | 3/20 | **15.0%** | Retrained on Y^(>=2) eliminating single-tool Solhint noise |

#### Syntactic Second-Stage Confirmation Upper Bound (Regime 4)

| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Regime 4: Selective Hybrid (CAL-CSNet A1b -> Slither)** | 20/20 | **100.0%** | 0/20 | 0.0% | 0/20 | **0.0%** | Defers syntactic/Access_Control verdicts to Slither verification |

- **Syntactic Scope Guard:** `0/20` FP block reflects the Slither-clean ground-truth audit of this suite and acts as an upper bound; in production, Slither confirmation must be restricted to Slither-supported syntactic classes (`Reentrancy`, `Unchecked_Low_Level_Calls`, `Access_Control`, `Time_Manipulation`) rather than overriding semantic ML verdicts on `Arithmetic` or `Front_Running`.
