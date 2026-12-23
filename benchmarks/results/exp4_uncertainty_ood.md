# Experiment 4: Calibration Reliability Bins, Risk-Coverage Abstention & OOD Disagreement

Executed in `1.95s` via pure inference on canonical `cal_csnet_ondevice.pkl` (`A1b`, `n = 4,466`).

## 1. 10-Bin Pooled Calibration Reliability (`35,728` Probability Predictions)

| Bin | Interval | Raw Conf | Raw Acc | Raw Count | Isotonic Conf | Isotonic Acc | Platt Conf | Platt Acc | Platt Count |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [0.0, 0.1] | 0.0139 | 0.0102 | 20707 | 0.0110 | 0.0132 | 0.0116 | 0.0120 | 21206 |
| 2 | [0.1, 0.2] | 0.1454 | 0.1434 | 1862 | 0.1387 | 0.1763 | 0.1464 | 0.1717 | 1648 |
| 3 | [0.2, 0.3] | 0.2449 | 0.2407 | 1209 | 0.2539 | 0.2397 | 0.2444 | 0.2497 | 997 |
| 4 | [0.3, 0.4] | 0.3491 | 0.3289 | 760 | 0.3497 | 0.3500 | 0.3484 | 0.3333 | 675 |
| 5 | [0.4, 0.5] | 0.4489 | 0.4493 | 710 | 0.4409 | 0.3994 | 0.4476 | 0.4185 | 607 |
| 6 | [0.5, 0.6] | 0.5508 | 0.5988 | 643 | 0.5602 | 0.5681 | 0.5493 | 0.5818 | 593 |
| 7 | [0.6, 0.7] | 0.6500 | 0.6811 | 646 | 0.6533 | 0.6587 | 0.6493 | 0.6644 | 599 |
| 8 | [0.7, 0.8] | 0.7501 | 0.7847 | 757 | 0.7581 | 0.7498 | 0.7508 | 0.7514 | 700 |
| 9 | [0.8, 0.9] | 0.8565 | 0.9025 | 1190 | 0.8677 | 0.8816 | 0.8549 | 0.8735 | 996 |
| 10 | [0.9, 1.0] | 0.9789 | 0.9880 | 7244 | 0.9865 | 0.9859 | 0.9819 | 0.9840 | 7707 |

## 2. Selective Prediction Risk-Coverage Curve (`DIVE Test`, Margin vs. Entropy Abstention)

| Criterion | Coverage (%) | Retained N | Macro-F1 (%) | Micro-F1 (%) | Exact Match (%) | Hamming Error |
|---|---:|---:|---:|---:|---:|---:|
| Min_Threshold_Margin | 100% | 4,466 | 81.64 | 90.00 | 66.50 | 0.0613 |
| Min_Threshold_Margin | 95% | 4,243 | 82.73 | 90.72 | 68.49 | 0.0561 |
| Min_Threshold_Margin | 90% | 4,019 | 83.46 | 91.44 | 70.84 | 0.0511 |
| Min_Threshold_Margin | 85% | 3,796 | 84.55 | 92.24 | 73.34 | 0.0455 |
| Min_Threshold_Margin | 80% | 3,573 | 85.62 | 93.01 | 75.65 | 0.0405 |
| Min_Threshold_Margin | 75% | 3,350 | 86.50 | 93.71 | 77.97 | 0.0359 |
| Min_Threshold_Margin | 70% | 3,126 | 88.05 | 94.59 | 80.61 | 0.0306 |
| Min_Threshold_Margin | 60% | 2,680 | 90.39 | 96.12 | 85.63 | 0.0217 |
| Min_Threshold_Margin | 50% | 2,233 | 90.31 | 96.49 | 87.28 | 0.0191 |
| Mean_Binary_Confidence_1_minus_H | 100% | 4,466 | 81.64 | 90.00 | 66.50 | 0.0613 |
| Mean_Binary_Confidence_1_minus_H | 95% | 4,243 | 83.15 | 91.23 | 69.50 | 0.0523 |
| Mean_Binary_Confidence_1_minus_H | 90% | 4,019 | 83.29 | 92.18 | 72.31 | 0.0455 |
| Mean_Binary_Confidence_1_minus_H | 85% | 3,796 | 84.32 | 92.94 | 74.66 | 0.0401 |
| Mean_Binary_Confidence_1_minus_H | 80% | 3,573 | 84.40 | 93.61 | 76.97 | 0.0356 |
| Mean_Binary_Confidence_1_minus_H | 75% | 3,350 | 85.89 | 94.31 | 79.31 | 0.0312 |
| Mean_Binary_Confidence_1_minus_H | 70% | 3,126 | 87.24 | 95.02 | 81.64 | 0.0268 |
| Mean_Binary_Confidence_1_minus_H | 60% | 2,680 | 89.49 | 96.35 | 85.67 | 0.0196 |
| Mean_Binary_Confidence_1_minus_H | 50% | 2,233 | 88.11 | 97.39 | 89.16 | 0.0143 |

## 3. Cross-Paradigm Epistemic Disagreement `sigma(x)` OOD Detection

| Comparison (ID vs OOD) | N_ID | N_OOD | ID Mean `sigma` | OOD Mean `sigma` | OOD AUROC (%) | OOD AUPRC (%) | Baseline OOD Prev (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DIVE Test (ID) vs SmartBugs-Curated (OOD) | 4,466 | 143 | 0.0297 | 0.0843 | 85.31 | 28.61 | 3.10 |
| DIVE Test (ID) vs SolidiFI-Benchmark (OOD) | 4,466 | 400 | 0.0297 | 0.0647 | 83.78 | 22.94 | 8.22 |
| DIVE Test (ID) vs SmartBugs+SolidiFI Combined (OOD) | 4,466 | 543 | 0.0297 | 0.0699 | 84.18 | 35.18 | 10.84 |
| DIVE Test (ID) vs VeriSmart-Benchmarks (OOD) | 4,466 | 412 | 0.0297 | 0.0556 | 78.60 | 17.94 | 8.45 |
| DIVE Test <=0.6.x (ID) vs DIVE Test >=0.7.x (Compiler Shift) | 1,964 | 2,502 | 0.0400 | 0.0217 | 29.23 | 43.57 | 56.02 |
