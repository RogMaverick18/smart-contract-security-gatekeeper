# Experiment 1: >=2-Tool Consensus Training & Zero-Shot Transfer Audit

- **Consensus Bundle:** `cal_csnet_consensus2_ondevice.pkl` (`7` multi-tool DASP classes; `Front_Running` excluded since only Mythril covers it)
- **Exact Split:** Train `14,514` / Val `3,350` / Test `4,466` (identical `seed=42` indices & `StandardScaler` as `cal_csnet_ondevice.pkl`)

## 1. DIVE Label Reconstruction (`N = 22,330`): Before vs. After `>=2`-Tool Filtering

| DASP Class | Included | Original `N_pos` | `>=2`-Filtered `N_pos` | Raw Tool `>=2` `N_pos` | Retention | Orig Prev | Cons Prev | `tau*` (Cons) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | YES | 11,400 | 1,715 | 2,142 | 15.04% | 51.05% | 7.68% | 0.495 |
| Access_Control | YES | 16,723 | 8,399 | 9,523 | 50.22% | 74.89% | 37.61% | 0.456 |
| Arithmetic | YES | 9,542 | 1,687 | 1,689 | 17.68% | 42.73% | 7.55% | 0.379 |
| Unchecked_Low_Level_Calls | YES | 5,911 | 2,112 | 2,344 | 35.73% | 26.47% | 9.46% | 0.369 |
| Denial_of_Service | YES | 3,781 | 597 | 694 | 15.79% | 16.93% | 2.67% | 0.301 |
| Bad_Randomness | YES | 634 | 86 | 99 | 13.56% | 2.84% | 0.39% | 0.117 |
| Front_Running | NO (1 tool) | 606 | 0 | 0 | 0.00% | 2.71% | 0.00% | excl. |
| Time_Manipulation | YES | 6,322 | 4,116 | 4,116 | 65.11% | 28.31% | 18.43% | 0.485 |

## 2. Standard DIVE A1b (7-Class) vs. `>=2`-Tool Consensus A1b Across DIVE & External Corpora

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
