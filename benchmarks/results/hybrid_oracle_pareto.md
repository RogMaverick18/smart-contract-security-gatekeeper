# Hybrid CAL-CSNet -> Slither Oracle Pareto Frontier (SmartBugs-Curated, N=143)

- **Base Model Regime (Explicit per Exp 3 Regime Law):** SmartBugs routing rows (`cal_csnet_only` and `hybrid_*`) use Protocol B small-sample regime winner **`A4b` (`CAL-CSNet (Platt, tau*)`, cost-sensitive)** because 6/8 SmartBugs classes have `<=10` mean train positives/fold; unweighted canonical **`cal_csnet_a1b_only` (`A1b`)** is listed explicitly alongside it for zero hidden switching.
- **All-7-Class Routing (`hybrid_*`):** `MANUAL_REVIEW -> Slither` when `|p - tau*| <= delta` on any Slither-supported class (excludes `Front_Running`).
- **Class-Targeted Syntactic Routing (`hybrid_syntactic_*`):** `MANUAL_REVIEW -> Slither` ONLY on Slither's high-precision syntactic classes (`Reentrancy`, `Unchecked_Low_Level_Calls`, `Time_Manipulation`), exposing sub-50% escalation knees.
- **Latency Calibration:** ML-only median = `17.218 ms`, Slither median (`n=140`) = `1266.2 ms`.

| Policy | `delta` | Esc. Contracts (%) | Mean Latency (ms, Formula) | Mean Latency (ms, Measured) | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-MCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slither_only` | -- | 100.0% | 1266.2 | 1383.2 | 35.13 +/- 0.00% | 29.70% | 49.71% | 0.3175 |
| `cal_csnet_a1b_only` | 0.00 | 0.0% | 17.2 | 17.2 | 38.87 +/- 1.96% | 37.58% | 51.90% | 0.3279 |
| `cal_csnet_only` | 0.00 | 0.0% | 17.2 | 17.2 | 40.60 +/- 3.29% | 38.35% | 56.76% | 0.3501 |
| `hybrid_or_merge` | 0.005 | 13.8% | 191.4 | 206.4 | 40.64 +/- 3.16% | 38.34% | 56.89% | 0.3505 |
| `hybrid_defer_slither` | 0.005 | 13.8% | 191.4 | 206.4 | 41.26 +/- 3.52% | 38.90% | 56.89% | 0.3584 |
| `hybrid_syntactic_or` | 0.005 | 1.4% | 34.9 | 44.2 | 40.68 +/- 3.19% | 38.37% | 56.89% | 0.3510 |
| `hybrid_syntactic_defer` | 0.005 | 1.4% | 34.9 | 44.2 | 40.71 +/- 3.22% | 38.44% | 56.89% | 0.3516 |
| `hybrid_or_merge` | 0.01 | 37.8% | 495.3 | 549.5 | 40.50 +/- 3.17% | 38.15% | 56.89% | 0.3488 |
| `hybrid_defer_slither` | 0.01 | 37.8% | 495.3 | 549.5 | 42.49 +/- 2.87% | 39.82% | 56.09% | 0.3732 |
| `hybrid_syntactic_or` | 0.01 | 10.3% | 147.1 | 167.5 | 40.62 +/- 3.26% | 38.26% | 56.89% | 0.3503 |
| `hybrid_syntactic_defer` | 0.01 | 10.3% | 147.1 | 167.5 | 41.26 +/- 2.46% | 38.75% | 56.89% | 0.3571 |
| `hybrid_or_merge` | 0.02 | 56.4% | 731.5 | 793.2 | 40.49 +/- 3.15% | 38.09% | 56.97% | 0.3486 |
| `hybrid_defer_slither` | 0.02 | 56.4% | 731.5 | 793.2 | 43.35 +/- 1.71% | 41.11% | 53.98% | 0.3823 |
| `hybrid_syntactic_or` | 0.02 | 14.0% | 194.3 | 223.9 | 40.64 +/- 3.25% | 38.21% | 56.97% | 0.3504 |
| `hybrid_syntactic_defer` | 0.02 | 14.0% | 194.3 | 223.9 | 41.62 +/- 2.24% | 39.08% | 56.97% | 0.3609 |
| `hybrid_or_merge` | 0.03 | 70.6% | 911.5 | 989.2 | 40.49 +/- 2.75% | 38.00% | 57.66% | 0.3496 |
| `hybrid_defer_slither` | 0.03 | 70.6% | 911.5 | 989.2 | 42.34 +/- 2.06% | 40.35% | 52.72% | 0.3718 |
| `hybrid_syntactic_or` | 0.03 | 20.0% | 271.0 | 305.6 | 40.58 +/- 3.22% | 38.16% | 56.97% | 0.3498 |
| `hybrid_syntactic_defer` | 0.03 | 20.0% | 271.0 | 305.6 | 41.58 +/- 2.22% | 39.04% | 56.97% | 0.3605 |
| `hybrid_or_merge` | 0.05 | 84.1% | 1082.7 | 1180.4 | 40.89 +/- 2.21% | 37.98% | 59.46% | 0.3556 |
| `hybrid_defer_slither` | 0.05 | 84.1% | 1082.7 | 1180.4 | 43.17 +/- 1.07% | 41.22% | 54.29% | 0.3835 |
| `hybrid_syntactic_or` | 0.05 | 26.1% | 347.8 | 391.3 | 40.79 +/- 3.15% | 38.00% | 58.02% | 0.3533 |
| `hybrid_syntactic_defer` | 0.05 | 26.1% | 347.8 | 391.3 | 42.04 +/- 2.17% | 39.17% | 58.02% | 0.3667 |
| `hybrid_or_merge` | 0.10 | 92.8% | 1191.9 | 1299.0 | 41.92 +/- 2.81% | 38.15% | 62.39% | 0.3700 |
| `hybrid_defer_slither` | 0.10 | 92.8% | 1191.9 | 1299.0 | 44.40 +/- 1.61% | 42.81% | 54.97% | 0.3996 |
| `hybrid_syntactic_or` | 0.10 | 38.0% | 498.3 | 565.5 | 41.17 +/- 3.42% | 37.86% | 59.44% | 0.3593 |
| `hybrid_syntactic_defer` | 0.10 | 38.0% | 498.3 | 565.5 | 42.94 +/- 2.90% | 39.71% | 59.44% | 0.3786 |
| `hybrid_or_merge` | 0.15 | 96.5% | 1239.1 | 1355.3 | 41.25 +/- 2.68% | 36.84% | 62.93% | 0.3622 |
| `hybrid_defer_slither` | 0.15 | 96.5% | 1239.1 | 1355.3 | 44.40 +/- 1.75% | 42.43% | 55.52% | 0.3991 |
| `hybrid_syntactic_or` | 0.15 | 51.3% | 666.5 | 767.1 | 40.60 +/- 3.28% | 37.05% | 59.52% | 0.3533 |
| `hybrid_syntactic_defer` | 0.15 | 51.3% | 666.5 | 767.1 | 42.45 +/- 3.02% | 38.98% | 59.52% | 0.3735 |
| `hybrid_or_merge` | 0.20 | 99.8% | 1280.4 | 1397.4 | 41.21 +/- 2.48% | 36.15% | 64.42% | 0.3629 |
| `hybrid_defer_slither` | 0.20 | 99.8% | 1280.4 | 1397.4 | 43.67 +/- 1.28% | 41.31% | 55.51% | 0.3925 |
| `hybrid_syntactic_or` | 0.20 | 64.6% | 834.8 | 942.8 | 40.80 +/- 3.20% | 37.04% | 60.08% | 0.3563 |
| `hybrid_syntactic_defer` | 0.20 | 64.6% | 834.8 | 942.8 | 42.76 +/- 2.67% | 39.18% | 60.08% | 0.3785 |
| `hybrid_or_merge` | 0.25 | 99.8% | 1280.4 | 1397.4 | 41.00 +/- 2.50% | 35.55% | 64.87% | 0.3601 |
| `hybrid_defer_slither` | 0.25 | 99.8% | 1280.4 | 1397.4 | 42.69 +/- 1.96% | 40.71% | 54.43% | 0.3821 |
| `hybrid_syntactic_or` | 0.25 | 74.8% | 964.6 | 1080.5 | 40.78 +/- 3.25% | 36.90% | 60.30% | 0.3561 |
| `hybrid_syntactic_defer` | 0.25 | 74.8% | 964.6 | 1080.5 | 42.71 +/- 2.96% | 39.03% | 60.30% | 0.3783 |
| `hybrid_or_merge` | 0.30 | 100.0% | 1283.4 | 1400.4 | 41.10 +/- 2.67% | 35.27% | 66.15% | 0.3617 |
| `hybrid_defer_slither` | 0.30 | 100.0% | 1283.4 | 1400.4 | 42.20 +/- 2.83% | 40.58% | 54.55% | 0.3788 |
| `hybrid_syntactic_or` | 0.30 | 82.1% | 1056.1 | 1172.6 | 41.01 +/- 3.41% | 36.83% | 61.35% | 0.3593 |
| `hybrid_syntactic_defer` | 0.30 | 82.1% | 1056.1 | 1172.6 | 42.87 +/- 2.85% | 38.97% | 61.35% | 0.3817 |
| `hybrid_or_merge` | 0.40 | 100.0% | 1283.4 | 1400.4 | 40.86 +/- 2.62% | 34.15% | 68.73% | 0.3621 |
| `hybrid_defer_slither` | 0.40 | 100.0% | 1283.4 | 1400.4 | 41.22 +/- 1.87% | 39.51% | 55.05% | 0.3708 |
| `hybrid_syntactic_or` | 0.40 | 93.0% | 1194.8 | 1312.2 | 41.09 +/- 3.26% | 36.34% | 62.71% | 0.3620 |
| `hybrid_syntactic_defer` | 0.40 | 93.0% | 1194.8 | 1312.2 | 43.21 +/- 2.85% | 38.78% | 62.71% | 0.3873 |
| `hybrid_or_merge` | 0.50 | 100.0% | 1283.4 | 1400.4 | 40.56 +/- 2.50% | 32.61% | 74.06% | 0.3668 |
| `hybrid_defer_slither` | 0.50 | 100.0% | 1283.4 | 1400.4 | 39.72 +/- 2.61% | 35.04% | 59.04% | 0.3568 |
| `hybrid_syntactic_or` | 0.50 | 100.0% | 1283.4 | 1400.4 | 41.05 +/- 3.12% | 35.47% | 66.37% | 0.3682 |
| `hybrid_syntactic_defer` | 0.50 | 100.0% | 1283.4 | 1400.4 | 43.26 +/- 2.44% | 37.83% | 66.37% | 0.3939 |
| `hybrid_or_merge` | 1.00 | 100.0% | 1283.4 | 1400.4 | 40.63 +/- 2.51% | 32.57% | 74.46% | 0.3681 |
| `hybrid_defer_slither` | 1.00 | 100.0% | 1283.4 | 1400.4 | 35.97 +/- 0.13% | 29.92% | 55.96% | 0.3171 |
| `hybrid_syntactic_or` | 1.00 | 100.0% | 1283.4 | 1400.4 | 41.10 +/- 3.15% | 35.44% | 66.53% | 0.3692 |
| `hybrid_syntactic_defer` | 1.00 | 100.0% | 1283.4 | 1400.4 | 43.35 +/- 2.41% | 37.86% | 66.53% | 0.3953 |
