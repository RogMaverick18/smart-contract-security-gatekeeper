# Experiment 1: >=2-Tool Consensus-Filtered DIVE Training -> Zero-Shot Transfer

Executed in `2.97s` on identical DIVE split (`Train=14514, Val=3350, Test=4466`) across the **7 multi-tool DASP classes** (`Front_Running` excluded; Mythril-only).

## 1. DIVE Label Prevalence Shift (`Y_std` vs. `Y^(>=2)`)

| Class | Standard Positives | Standard Prev (%) | `>=2`-Tool Positives | `>=2`-Tool Prev (%) |
|---|---:|---:|---:|---:|
| Reentrancy | 11,400 | 51.05% | 2,142 | 9.59% |
| Access_Control | 16,723 | 74.89% | 9,523 | 42.65% |
| Arithmetic | 9,542 | 42.73% | 1,689 | 7.56% |
| Unchecked_Low_Level_Calls | 5,911 | 26.47% | 2,344 | 10.50% |
| Denial_of_Service | 3,781 | 16.93% | 694 | 3.11% |
| Bad_Randomness | 634 | 2.84% | 99 | 0.44% |
| Time_Manipulation | 6,322 | 28.31% | 4,116 | 18.43% |

## 2. Evaluation on DIVE Consensus Test Labels `Y_test^(>=2)` (`n = 4,466`, 7 Classes)

| Model | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-Spec (%) | Macro-MCC | ECE(W) | Brier | Access_Ctrl Spec (%) | Reentrancy Spec (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard DIVE A1b (Y_std) | 40.29 | 29.10 | 84.16 | 71.14 | 0.3462 | 0.2273 | 0.2069 | 31.25 | 51.01 |
| >=2-Tool Consensus A1b (Y^(>=2)) | 70.55 | 77.49 | 66.20 | 97.32 | 0.6812 | 0.0072 | 0.0338 | 90.65 | 96.71 |

## 3. Zero-Shot Cross-Dataset Comparison (7 Multi-Tool Classes)

| Dataset | Model | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-Spec (%) | Macro-MCC | ECE(W) | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SmartBugs-Curated | >=2-Tool Consensus A1b (Y^(>=2)) | 19.58 | 18.11 | 28.09 | 87.71 | 0.1180 | 0.1307 | 0.1331 |
| SmartBugs-Curated | Standard DIVE A1b (Y_std) | 26.82 | 20.02 | 49.84 | 67.86 | 0.1230 | 0.2736 | 0.2279 |
| SolidiFI-Benchmark | >=2-Tool Consensus A1b (Y^(>=2)) | 36.56 | 33.90 | 65.80 | 69.90 | 0.2792 | 0.2135 | 0.1911 |
| SolidiFI-Benchmark | Standard DIVE A1b (Y_std) | 33.84 | 21.97 | 89.40 | 40.67 | 0.2200 | 0.4691 | 0.4074 |
| VeriSmart-Benchmarks | >=2-Tool Consensus A1b (Y^(>=2)) | 0.00 | 0.00 | 0.00 | 100.00 | 0.0000 | 0.7946 | 0.7883 |
| VeriSmart-Benchmarks | Standard DIVE A1b (Y_std) | 51.27 | 80.53 | 37.60 | 62.07 | -0.0027 | 0.4096 | 0.3401 |
| Pooled External (All 5 Benchmarks) | >=2-Tool Consensus A1b (Y^(>=2)) | 29.18 | 32.25 | 39.14 | 80.57 | 0.1689 | 0.1820 | 0.1890 |
| Pooled External (All 5 Benchmarks) | Standard DIVE A1b (Y_std) | 37.46 | 27.58 | 63.81 | 57.68 | 0.1677 | 0.3000 | 0.2831 |

## 4. Per-Class `Access_Control` & `Reentrancy` Specificity Zero-Shot Shift

| Dataset | Class | Eval | Model | Prec (%) | Rec (%) | Spec (%) | F1 (%) | MCC |
|---|---|---|---|---:|---:|---:|---:|---:|
| pooled_external | Access_Control | two_class (176/475) | >=2-Tool Consensus A1b (Y^(>=2)) | 20.47 | 39.20 | 43.58 | 26.90 | -0.1530 |
| pooled_external | Access_Control | two_class (176/475) | Standard DIVE A1b (Y_std) | 27.67 | 92.61 | 10.32 | 42.61 | 0.0443 |
| pooled_external | Reentrancy | two_class (98/466) | >=2-Tool Consensus A1b (Y^(>=2)) | 36.62 | 53.06 | 80.69 | 43.33 | 0.2946 |
| pooled_external | Reentrancy | two_class (98/466) | Standard DIVE A1b (Y_std) | 23.31 | 77.55 | 46.35 | 35.85 | 0.1834 |
| smartbugs_curated | Access_Control | two_class (18/125) | >=2-Tool Consensus A1b (Y^(>=2)) | 5.00 | 11.11 | 69.60 | 6.90 | -0.1425 |
| smartbugs_curated | Access_Control | two_class (18/125) | Standard DIVE A1b (Y_std) | 11.00 | 61.11 | 28.80 | 18.64 | -0.0730 |
| smartbugs_curated | Reentrancy | two_class (31/112) | >=2-Tool Consensus A1b (Y^(>=2)) | 14.29 | 6.45 | 89.29 | 8.89 | -0.0591 |
| smartbugs_curated | Reentrancy | two_class (31/112) | Standard DIVE A1b (Y_std) | 18.46 | 38.71 | 52.68 | 25.00 | -0.0713 |
| solidifi_benchmark | Access_Control | two_class (50/350) | >=2-Tool Consensus A1b (Y^(>=2)) | 13.86 | 74.00 | 34.29 | 23.34 | 0.0582 |
| solidifi_benchmark | Access_Control | two_class (50/350) | Standard DIVE A1b (Y_std) | 12.92 | 100.00 | 3.71 | 22.88 | 0.0693 |
| solidifi_benchmark | Reentrancy | two_class (50/350) | >=2-Tool Consensus A1b (Y^(>=2)) | 38.10 | 96.00 | 77.71 | 54.55 | 0.5248 |
| solidifi_benchmark | Reentrancy | two_class (50/350) | Standard DIVE A1b (Y_std) | 20.58 | 100.00 | 44.86 | 34.13 | 0.3038 |
| verismart_benchmarks | Access_Control | recall_only (104/0) | >=2-Tool Consensus A1b (Y^(>=2)) | N/A | 27.88 | N/A | N/A | N/A |
| verismart_benchmarks | Access_Control | recall_only (104/0) | Standard DIVE A1b (Y_std) | N/A | 96.15 | N/A | N/A | N/A |
