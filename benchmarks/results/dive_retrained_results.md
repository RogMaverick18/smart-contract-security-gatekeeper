# DIVE 210-D Leakage-Free Retraining, Platt Standardization & Wave 1 Results

## 1. Leakage Remediation & Canonical Configuration
- **Dropped Leakage Columns:** `['contractID', 'timeStamp']` (`212 -> 210` strictly pre-deployment features: `2` Compiler/Optimizer + `30` Source/AST + `15` ABI + `163` Bytecode Summary & Opcodes).
- **Canonical Variant (`A1b (Unweighted Ensemble + Platt + Post-Hoc Bayes tau*)`):** **Platt / Logistic Scaling** (`calibrator_type='platt'`, fit on `n=3350` validation logits; `class_prototypes` deleted from `cal_csnet_ondevice.pkl`).
- **Cost-Sensitive Finding:** Training-time `pw_c` upweighting distorts tree splits/ranking (`A4b`), whereas **unweighted training + Platt calibration + post-hoc Bayesian cost thresholding `tau*(lambda) = 1/(1+lambda)` (`A1b`)** achieves strictly superior Macro-F1, PR-AUC, MCC, ECE, and Brier.

## 2. Main DIVE Test Comparison (`n = 4,466`)

| Model | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | MCC | ExactMatch | Hamming | ECE (W) | ECE (U) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic_Regression | 67.57% | 72.26% | 62.27% | 83.84% | 0.5992 | 41.02% | 0.1326 | 0.0871 | 0.1990 | 0.0979 |
| Random_Forest | 68.96% | 76.32% | 62.60% | 83.35% | 0.5964 | 40.08% | 0.1385 | 0.1525 | 0.1559 | 0.1102 |
| Linear_SVM | 60.59% | 72.06% | 75.94% | 56.04% | 0.5415 | 47.58% | 0.1028 | 0.0234 | 0.0806 | 0.0757 |
| Classifier_Chain | 65.02% | 81.69% | 87.68% | 59.44% | 0.6195 | 58.11% | 0.0793 | 0.0457 | 0.1222 | 0.0603 |
| CatBoost | 75.82% | 82.52% | 69.84% | 88.01% | 0.7008 | 54.64% | 0.0908 | 0.0637 | 0.1530 | 0.0653 |
| Deep_MultiLabel_Net (Unweighted) | 77.69% | 83.58% | 81.49% | 74.81% | 0.7166 | 63.48% | 0.0700 | 0.0271 | 0.0923 | 0.0526 |
| LightGBM (Unweighted, tau=0.5) | 77.40% | 86.01% | 85.82% | 72.49% | 0.7264 | 64.13% | 0.0653 | 0.0154 | 0.0605 | 0.0471 |
| XGBoost (Unweighted, tau=0.5) | 77.55% | 86.34% | 86.70% | 72.47% | 0.7301 | 64.29% | 0.0643 | 0.0140 | 0.0565 | 0.0471 |
| XGBoost (Unweighted, Platt + tau*) | 80.72% | 86.34% | 80.54% | 81.15% | 0.7505 | 64.58% | 0.0656 | 0.0097 | 0.0487 | 0.0468 |
| LightGBM (Unweighted, Platt + tau*) | 80.50% | 86.01% | 81.89% | 79.54% | 0.7469 | 63.86% | 0.0666 | 0.0093 | 0.0402 | 0.0468 |
| Deep_MultiLabel_Net (Cost-Sens) | 75.72% | 81.91% | 70.66% | 83.78% | 0.6879 | 54.59% | 0.0912 | 0.0394 | 0.1570 | 0.0662 |
| LightGBM (Cost-Sens, tau=0.5) | 78.84% | 84.68% | 75.09% | 84.48% | 0.7307 | 60.68% | 0.0748 | 0.0346 | 0.1253 | 0.0528 |
| XGBoost (Cost-Sens, tau=0.5) | 79.43% | 85.09% | 75.73% | 85.39% | 0.7384 | 61.11% | 0.0734 | 0.0347 | 0.1158 | 0.0523 |
| XGBoost (Cost-Sens, Platt + tau*) | 79.74% | 85.09% | 78.16% | 82.12% | 0.7394 | 62.23% | 0.0701 | 0.0096 | 0.0449 | 0.0472 |
| LightGBM (Cost-Sens, Platt + tau*) | 79.51% | 84.68% | 78.88% | 80.97% | 0.7359 | 62.05% | 0.0704 | 0.0096 | 0.0412 | 0.0477 |
| FT-Transformer-lite (tau=0.5) | 56.27% | 68.81% | 62.83% | 52.59% | 0.4915 | 48.07% | 0.1004 | 0.0180 | 0.0604 | 0.0739 |
| FT-Transformer-lite (Platt + tau*) | 66.01% | 68.81% | 63.50% | 69.79% | 0.5671 | 45.50% | 0.1122 | 0.0129 | 0.0552 | 0.0734 |
| CAL-CSNet (Cost-Sens. Weighted A4b) | 79.89% | 85.54% | 78.22% | 81.98% | 0.7402 | 62.92% | 0.0688 | 0.0093 | 0.0387 | 0.0470 |
| CAL-CSNet (210-D, Platt) | 81.64% | 86.73% | 82.26% | 81.43% | 0.7636 | 66.50% | 0.0613 | 0.0086 | 0.0415 | 0.0446 |
| CAL-CSNet (Meta-Stacker + Platt) | 81.45% | 86.30% | 81.76% | 81.37% | 0.7602 | 65.99% | 0.0618 | 0.0094 | 0.0463 | 0.0446 |

## 3. Per-Class Canonical CAL-CSNet (`210-D, Platt`) Breakdown

| DASP Class | Positives (Test) | `tau*` | F1 (%) | Prec (%) | Rec (%) | PR-AUC (%) | MCC | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | 2279 (51.03%) | 0.495 | 93.53% | 93.13% | 93.94% | 98.20% | 0.8674 | 0.0108 | 0.0508 |
| Access_Control | 3347 (74.94%) | 0.447 | 96.91% | 95.88% | 97.97% | 99.47% | 0.8735 | 0.0056 | 0.0365 |
| Arithmetic | 1910 (42.77%) | 0.456 | 83.43% | 84.92% | 81.99% | 92.65% | 0.7146 | 0.0174 | 0.0974 |
| Unchecked_Low_Level_Calls | 1183 (26.49%) | 0.456 | 91.48% | 93.63% | 89.43% | 97.33% | 0.8855 | 0.0066 | 0.0342 |
| Denial_of_Service | 757 (16.95%) | 0.418 | 74.17% | 74.37% | 73.98% | 82.46% | 0.6892 | 0.0080 | 0.0619 |
| Bad_Randomness | 131 (2.93%) | 0.359 | 71.07% | 77.48% | 65.65% | 70.44% | 0.7053 | 0.0051 | 0.0132 |
| Front_Running | 119 (2.66%) | 0.224 | 53.82% | 47.44% | 62.18% | 57.64% | 0.5289 | 0.0044 | 0.0161 |
| Time_Manipulation | 1263 (28.28%) | 0.544 | 88.69% | 91.21% | 86.30% | 95.69% | 0.8446 | 0.0109 | 0.0470 |

## 4. Unconfounded Component Ablation (`A0-A4b`)

| Variant | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | MCC | ECE (W) | ECE (U) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0: Single XGBoost (Unweighted, tau=0.5) | 77.55% | 86.34% | 86.70% | 72.47% | 0.7301 | 0.0140 | 0.0565 | 0.0471 |
| A0b: Single XGBoost (Unweighted + Platt + tau*) | 80.72% | 86.34% | 80.54% | 81.15% | 0.7505 | 0.0097 | 0.0487 | 0.0468 |
| A1: 3-Model Ensemble (Unweighted, tau=0.5) | 78.46% | 86.73% | 87.28% | 73.41% | 0.7415 | 0.0148 | 0.0632 | 0.0450 |
| A1b: Canonical CAL-CSNet (210-D, Unweighted + Platt + tau*) | 81.64% | 86.73% | 82.26% | 81.43% | 0.7636 | 0.0086 | 0.0415 | 0.0446 |
| A2: 3-Model Ensemble (Cost-Sensitive, tau=0.5) | 79.66% | 85.54% | 76.28% | 84.89% | 0.7402 | 0.0366 | 0.1141 | 0.0523 |
| A3: 3-Model Ensemble (Cost-Sensitive + tau*, Uncalibrated) | 79.91% | 85.54% | 78.19% | 82.06% | 0.7406 | 0.0366 | 0.1141 | 0.0523 |
| A4: 3-Model Ensemble (Cost-Sensitive + Isotonic + tau*) | 79.97% | 83.91% | 78.26% | 82.07% | 0.7412 | 0.0103 | 0.0789 | 0.0473 |
| A4b: 3-Model Ensemble (Cost-Sensitive + Platt + tau*) | 79.89% | 85.54% | 78.22% | 81.98% | 0.7402 | 0.0093 | 0.0387 | 0.0470 |

## 5. Ensemble Weight & Meta-Stacker Ablation (Platt + `tau*`, Batched vs. Online `N=1` Latency)

| Scheme | Macro-F1 (%) | PR-AUC (%) | ExactMatch | Hamming | ECE (W) | Brier | Batched CPU (ms/contract, `N=4,466`) | Online `N=1` Mean (ms) | Online `N=1` Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree-Only (XGB 0.533 + LGB 0.467) | 80.58% | 86.40% | 64.51% | 0.0654 | 0.0092 | 0.0464 | 0.0545 | 9.364 | 9.330 |
| Canonical CAL-CSNet (0.40 / 0.35 / 0.25) | 81.64% | 86.73% | 66.50% | 0.0613 | 0.0086 | 0.0446 | 0.0615 | 11.406 | 11.214 |
| Equal Weight (1/3, 1/3, 1/3) | 81.49% | 86.66% | 66.32% | 0.0616 | 0.0085 | 0.0446 | 0.0564 | 12.149 | 11.429 |
| 2nd-Stage L2 Meta-Stacker (24-D) | 81.45% | 86.30% | 65.99% | 0.0618 | 0.0094 | 0.0446 | 0.0669 | 14.115 | 13.371 |

## 6. Mutually Exclusive Feature-Group Ablation (`2 + 30 + 15 + 163 = 210`, Platt)

| Feature Group | # Features | Macro-F1 (%) | PR-AUC (%) | Recall (%) | ECE (W) | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compiler/Optimizer (2) | 2 | 42.42% | 32.39% | 99.62% | 0.0024 | 0.1580 |
| Source/AST (30) | 30 | 72.42% | 77.42% | 74.51% | 0.0099 | 0.0650 |
| ABI (15) | 15 | 66.86% | 69.68% | 72.02% | 0.0141 | 0.0982 |
| Bytecode Summary & Opcodes (163) | 163 | 75.63% | 79.91% | 80.29% | 0.0131 | 0.0776 |
| Combined (210) | 210 | 81.64% | 86.73% | 81.43% | 0.0086 | 0.0446 |

## 7. Generalization Partitions & Structural-Fingerprint Proof

| Regime | Partition / Seeds | Macro-F1 (%) | PR-AUC (%) | ECE (W) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Stratified Reference | 14,514 / 3,350 / 4,466 | 81.64% | 86.73% | 0.0086 | Canonical Platt |
| Structural-Fingerprint Grouped | 15815 / 2668 / 3847 | 80.76% | 84.82% | 0.0096 | `Delta=+0.88%`, `fp_coll=0`, `exact_coll=0` |
| Compiler Shift (`<=0.6 -> >=0.7`) | 8236 + 1454 -> 12640 | 50.09% | 53.87% | 0.0968 | `Shift=-31.55 pts` |
| 3-Seed Reproducibility | `[42, 101, 2026]` | 81.18 +/- 0.35% | 86.64 +/- 0.14% | 0.0087 +/- 0.0003 | Full Platt pipeline |

## 8. Compiler-Shift PSI/KS Top-10 & Compiler-Invariant Pruning

| Rank | Feature | PSI | KS Stat | Mean (`<=0.6.x`) | Mean (`>=0.7.x`) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `NoOfConstantFunctions` | 21.2331 | 0.9370 | 10.1169 | 0.0000 |
| 2 | `avg_ConstantPerFunction` | 21.1173 | 0.9370 | 0.5379 | 0.0000 |
| 3 | `Unchecked` | 6.2868 | 0.2848 | 0.0000 | 0.2848 |
| 4 | `SLT_Distribution` | 6.0106 | 0.9630 | 0.0001 | 0.0021 |
| 5 | `NoPayableFunctions` | 5.9646 | 0.2680 | 0.4522 | 0.0000 |
| 6 | `JUMP_Distribution` | 5.4719 | 0.9120 | 0.0222 | 0.0489 |
| 7 | `SHL_Distribution` | 5.1381 | 0.8865 | 0.0009 | 0.0158 |
| 8 | `avg_PayablePerFunction` | 4.2386 | 0.2680 | 0.0334 | 0.0000 |
| 9 | `DUP1_Distribution` | 4.2190 | 0.8006 | 0.0614 | 0.0416 |
| 10 | `EXP_Distribution` | 4.1312 | 0.6298 | 0.0109 | 0.0019 |

| `k` Dropped | Kept Features | Compiler-Shift F1 (%) | Compiler-Shift PR-AUC (%) | In-Domain F1 (%) | In-Domain PR-AUC (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 210 | 50.09% | 53.87% | 81.64% | 86.73% |
| 5 | 205 | 50.43% | 54.49% | 81.51% | 86.67% |
| 10 | 200 | 50.00% | 54.95% | 81.19% | 86.74% |
| 20 | 190 | 51.51% | 54.20% | 81.84% | 86.80% |

## 9. Asymmetric Bayes Cost Curves (`tau*(lambda) = 1/(1+lambda)`)

| `lambda` | `tau*(lambda)` | `maxRisk` | Regime | Expected Loss `L_lambda` | Macro-F1 (%) | Macro-Rec (%) | Macro-Prec (%) | Flag Rate |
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

## 10. Statistical Significance (Paired Bootstrap `B=1000` & McNemar vs. Fixed and Matched Controls)

| Contrast | Macro-F1 (95% CI) | PR-AUC (95% CI) | ECE (W) (95% CI) | Brier (95% CI) |
| :--- | :--- | :--- | :--- | :--- |
| CAL-CSNet (210-D, Canonical Platt A1b) | +81.62% [+80.27, +82.95] | +86.82% [+84.90, +88.64] | +0.0113 [+0.0097, +0.0131] | +0.0447 [+0.0429, +0.0465] |
| CAL-CSNet - XGBoost (Unweighted, tau=0.5) | +4.15% [+2.74, +5.64] | +0.42% [-0.02, +0.87] | -0.0049 [-0.0069, -0.0028] | -0.0025 [-0.0029, -0.0021] |
| CAL-CSNet - LightGBM (Unweighted, tau=0.5) | +4.26% [+2.92, +5.65] | +0.76% [+0.25, +1.24] | -0.0060 [-0.0081, -0.0039] | -0.0025 [-0.0029, -0.0021] |
| CAL-CSNet - XGBoost (Unweighted, Platt + tau*) | +0.92% [+0.19, +1.63] | +0.42% [-0.02, +0.87] | -0.0009 [-0.0028, +0.0010] | -0.0022 [-0.0025, -0.0018] |
| CAL-CSNet - LightGBM (Unweighted, Platt + tau*) | +1.15% [+0.31, +2.02] | +0.76% [+0.25, +1.24] | -0.0009 [-0.0026, +0.0009] | -0.0022 [-0.0026, -0.0018] |
| CAL-CSNet - XGBoost (Cost-Sens, Platt + tau*) | +1.91% [+0.92, +2.86] | +1.69% [+0.96, +2.49] | -0.0009 [-0.0027, +0.0010] | -0.0026 [-0.0030, -0.0021] |
| CAL-CSNet - LightGBM (Cost-Sens, Platt + tau*) | +2.14% [+1.09, +3.06] | +2.10% [+1.28, +2.98] | -0.0011 [-0.0030, +0.0008] | -0.0030 [-0.0036, -0.0026] |

### Per-Class McNemar (`CAL-CSNet` vs. Matched Unweighted `XGBoost (Platt+tau*)` & `LightGBM (Platt+tau*)`)

| DASP Class | vs. Unweighted XGBoost (`n10/n01`, exact `p`, `chi2` `p`) | vs. Unweighted LightGBM (`n10/n01`, exact `p`, `chi2` `p`) |
| :--- | :--- | :--- |
| Reentrancy | 49/31 (`p=5.666e-02`, `chi2=3.61, p=5.735e-02`) | 65/33 (`p=1.601e-03`, `chi2=9.81, p=1.739e-03`) |
| Access_Control | 29/17 (`p=1.038e-01`, `chi2=2.63, p=1.048e-01`) | 44/24 (`p=2.053e-02`, `chi2=5.31, p=2.122e-02`) |
| Arithmetic | 79/71 (`p=5.678e-01`, `chi2=0.33, p=5.676e-01`) | 120/65 (`p=6.404e-05`, `chi2=15.76, p=7.182e-05`) |
| Unchecked_Low_Level_Calls | 42/19 (`p=4.444e-03`, `chi2=7.93, p=4.850e-03`) | 63/27 (`p=1.878e-04`, `chi2=13.61, p=2.249e-04`) |
| Denial_of_Service | 128/61 (`p=1.237e-06`, `chi2=23.05, p=1.580e-06`) | 96/56 (`p=1.476e-03`, `chi2=10.01, p=1.560e-03`) |
| Bad_Randomness | 16/4 (`p=1.182e-02`, `chi2=6.05, p=1.391e-02`) | 12/4 (`p=7.681e-02`, `chi2=3.06, p=8.012e-02`) |
| Front_Running | 16/32 (`p=2.930e-02`, `chi2=4.69, p=3.038e-02`) | 17/42 (`p=1.547e-03`, `chi2=9.76, p=1.781e-03`) |
| Time_Manipulation | 57/27 (`p=1.404e-03`, `chi2=10.01, p=1.555e-03`) | 62/39 (`p=2.809e-02`, `chi2=4.79, p=2.859e-02`) |
