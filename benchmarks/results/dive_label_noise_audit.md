# Blind Spot A4: DIVE Silver-Standard Label Noise & Multi-Tool Consensus Audit

## 1. Dataset Reconciliation (`Tool_Results.csv` vs. `DIVE_Labels.csv`)
- **Archive:** `kaggle\DIVE_Labels.zip` (`Labels/Tool_Results.csv`: **26,071** rows across **22,330** unique `contractID`s with **3,741** split multi-pass duplicate `contractID` rows; `Labels/DIVE_Labels.csv`: **22,330** unique contracts).
- **Deduplicated Alignment:** Consolidating split tool logs per `contractID` (preserving `NaN` for unexecuted tools) yields an exact 1-to-1 join on **`N = 22,330`** contracts.
- **Aggregate Consensus Across All 54,919 Positive Label Assignments:** **36,198 (65.91%)** are supported by **only 1 tool**, while **18,712 (34.07%)** have >=2-tool consensus (the remaining **9** / **0.02%** zero-tool `Y=1` assignments all sit in `Time_Manipulation`, where `2,197 + 4,116 = 6,313` vs. `6,322` total, and aggregate `36,198 + 18,712 + 9 = 54,919` = `100.00%`).
- **Macro Inter-Rater Reliability (7 Multi-Tool Classes; `Front_Running` has only Mythril):** Mean Pairwise Cohen's $\kappa$ = **0.0753**, Complete-Subset Fleiss' $\kappa$ = **-0.0060**, Nominal Krippendorff's $\alpha$ = **0.0279**.

## 2. DIVE Ground-Truth Prevalence, Consensus & Inter-Rater Agreement

| DASP Class | DIVE Pos (%) | SmartBugs Pos (%) | Applicable Tools | Single-Tool Y=1 (%) | >=2-Tool Consensus Y=1 (%) | OR-Union Match (%) | Mean Pairwise $\kappa$ | Fleiss' $\kappa$ (Complete n) | Krippendorff $\alpha$ |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | 51.05% | 21.68% | 4 | 84.96% (9,685) | 15.04% (1,715) | 88.42% | -0.0094 | -0.1109 (13,244) | -0.1116 |
| Access_Control | 74.89% | 12.59% | 6 | 49.78% (8,324) | 50.22% (8,399) | 90.64% | 0.0298 | -0.0920 (3,713) | -0.0989 |
| Arithmetic | 42.73% | 10.49% | 4 | 82.32% (7,855) | 17.68% (1,687) | 97.80% | 0.0031 | -0.2110 (4,352) | -0.0853 |
| Unchecked_Low_Level_Calls | 26.47% | 36.36% | 3 | 64.27% (3,799) | 35.73% (2,112) | 96.06% | 0.1952 | 0.1433 (13,272) | 0.2693 |
| Denial_of_Service | 16.93% | 4.20% | 4 | 84.21% (3,184) | 15.79% (597) | 89.75% | 0.0227 | 0.0141 (12,273) | 0.0012 |
| Bad_Randomness | 2.84% | 5.59% | 4 | 86.44% (548) | 13.56% (86) | 99.72% | 0.1114 | 0.0999 (13,244) | 0.1056 |
| Front_Running | 2.71% | 2.80% | 1 | 100.00% (606) | 0.00% (0) | 100.00% | N/A (1 tool) | N/A | N/A |
| Time_Manipulation | 28.31% | 3.50% | 4 | 34.75% (2,197) | 65.11% (4,116) | 80.45% | 0.1741 | 0.1148 (13,244) | 0.1149 |

## 3. Per-Class Tool Coverage & Positive Rates (`MAIAN`, `Mythril`, `Semgrep`, `Slither`, `Solhint`, `VeriSmart`)

| DASP Class | Tool | Coverage (%) | Positives | Pos Rate Given Cov (%) | Prec vs DIVE GT (%) | Exclusive Single-Tool Y=1 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Reentrancy | Mythril | 75.64% | 2,951 | 17.47% | 97.93% | 17.64% (2,011) |
| Reentrancy | Semgrep | 99.55% | 753 | 3.39% | 7.70% | 0.00% (0) |
| Reentrancy | Slither | 85.08% | 11,279 | 59.37% | 80.37% | 65.06% (7,417) |
| Reentrancy | Solhint | 91.56% | 1,376 | 6.73% | 96.22% | 2.25% (257) |
| Reentrancy | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |
| Access_Control | MAIAN | 91.63% | 129 | 0.63% | 98.45% | 0.01% (1) |
| Access_Control | Mythril | 75.64% | 968 | 5.73% | 96.38% | 0.42% (71) |
| Access_Control | Semgrep | 99.55% | 36 | 0.16% | 100.00% | 0.01% (1) |
| Access_Control | Slither | 85.08% | 9,559 | 50.31% | 84.96% | 4.02% (673) |
| Access_Control | Solhint | 91.56% | 17,476 | 85.47% | 90.35% | 45.24% (7,565) |
| Access_Control | VeriSmart | 26.90% | 1,536 | 25.57% | 96.22% | 0.08% (13) |
| Arithmetic | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Arithmetic | Mythril | 75.64% | 2,088 | 12.36% | 98.23% | 16.45% (1,570) |
| Arithmetic | Semgrep | 99.55% | 9 | 0.04% | 33.33% | 0.00% (0) |
| Arithmetic | Slither | 85.08% | 4,273 | 22.49% | 92.02% | 25.26% (2,410) |
| Arithmetic | Solhint | 0.00% | 0 | N/A | N/A | 0.00% |
| Arithmetic | VeriSmart | 26.90% | 5,369 | 89.39% | 97.95% | 40.61% (3,875) |
| Unchecked_Low_Level_Calls | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Unchecked_Low_Level_Calls | Mythril | 75.64% | 149 | 0.88% | 95.97% | 0.07% (4) |
| Unchecked_Low_Level_Calls | Semgrep | 0.00% | 0 | N/A | N/A | 0.00% |
| Unchecked_Low_Level_Calls | Slither | 85.08% | 6,481 | 34.11% | 86.73% | 59.72% (3,530) |
| Unchecked_Low_Level_Calls | Solhint | 91.56% | 2,595 | 12.69% | 90.52% | 4.48% (265) |
| Unchecked_Low_Level_Calls | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |
| Denial_of_Service | MAIAN | 91.63% | 1,185 | 5.79% | 5.23% | 0.00% (0) |
| Denial_of_Service | Mythril | 75.64% | 1,117 | 6.61% | 95.26% | 15.82% (598) |
| Denial_of_Service | Semgrep | 0.00% | 0 | N/A | N/A | 0.00% |
| Denial_of_Service | Slither | 85.08% | 3,174 | 16.71% | 82.07% | 59.30% (2,242) |
| Denial_of_Service | Solhint | 91.56% | 1,356 | 6.63% | 52.73% | 9.10% (344) |
| Denial_of_Service | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |
| Bad_Randomness | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Bad_Randomness | Mythril | 75.64% | 380 | 2.25% | 97.11% | 52.84% (335) |
| Bad_Randomness | Semgrep | 99.55% | 20 | 0.09% | 10.00% | 0.00% (0) |
| Bad_Randomness | Slither | 85.08% | 301 | 1.58% | 84.72% | 28.23% (179) |
| Bad_Randomness | Solhint | 91.56% | 109 | 0.53% | 92.66% | 5.36% (34) |
| Bad_Randomness | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |
| Front_Running | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Front_Running | Mythril | 75.64% | 606 | 3.59% | 100.00% | 100.00% (606) |
| Front_Running | Semgrep | 0.00% | 0 | N/A | N/A | 0.00% |
| Front_Running | Slither | 0.00% | 0 | N/A | N/A | 0.00% |
| Front_Running | Solhint | 0.00% | 0 | N/A | N/A | 0.00% |
| Front_Running | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |
| Time_Manipulation | MAIAN | 0.00% | 0 | N/A | N/A | 0.00% |
| Time_Manipulation | Mythril | 75.64% | 1,675 | 9.92% | 99.88% | 0.43% (27) |
| Time_Manipulation | Semgrep | 99.55% | 0 | 0.00% | N/A (0 pos) | 0.00% (0) |
| Time_Manipulation | Slither | 85.08% | 3,839 | 20.21% | 99.77% | 2.53% (160) |
| Time_Manipulation | Solhint | 91.56% | 10,448 | 51.10% | 58.41% | 31.79% (2,010) |
| Time_Manipulation | VeriSmart | 0.00% | 0 | N/A | N/A | 0.00% |

## 4. Pairwise Cohen's $\kappa$ Between Applicable Tools

| DASP Class | Tool Pair | Overlap `n` | Cohen's $\kappa$ | Raw Agreement (%) | Both Pos | Only A | Only B |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | `Mythril` vs `Semgrep` | 16,857 | -0.0110 | 80.93% | 45 | 2,903 | 312 |
| Reentrancy | `Mythril` vs `Slither` | 14,205 | -0.1198 | 35.54% | 825 | 1,335 | 7,822 |
| Reentrancy | `Mythril` vs `Solhint` | 15,318 | 0.0175 | 77.03% | 238 | 2,666 | 852 |
| Reentrancy | `Semgrep` vs `Slither` | 18,900 | -0.0024 | 41.23% | 418 | 309 | 10,798 |
| Reentrancy | `Semgrep` vs `Solhint` | 20,349 | -0.0253 | 90.18% | 21 | 666 | 1,332 |
| Reentrancy | `Slither` vs `Solhint` | 17,854 | 0.0846 | 47.68% | 1,062 | 9,319 | 22 |
| Access_Control | `MAIAN` vs `Mythril` | 15,564 | 0.1309 | 94.19% | 75 | 38 | 867 |
| Access_Control | `MAIAN` vs `Semgrep` | 20,461 | 0.0099 | 99.22% | 1 | 128 | 31 |
| Access_Control | `MAIAN` vs `Slither` | 17,339 | 0.0063 | 49.90% | 84 | 28 | 8,659 |
| Access_Control | `MAIAN` vs `Solhint` | 18,983 | 0.0002 | 15.56% | 110 | 18 | 16,012 |
| Access_Control | `MAIAN` vs `VeriSmart` | 5,231 | 0.0034 | 75.09% | 3 | 0 | 1,303 |
| Access_Control | `Mythril` vs `Semgrep` | 16,857 | 0.0021 | 94.19% | 2 | 965 | 15 |
| Access_Control | `Mythril` vs `Slither` | 14,205 | 0.0496 | 52.57% | 566 | 216 | 6,522 |
| Access_Control | `Mythril` vs `Solhint` | 15,318 | -0.0039 | 19.50% | 763 | 170 | 12,161 |
| Access_Control | `Mythril` vs `VeriSmart` | 4,408 | 0.0080 | 71.23% | 32 | 64 | 1,204 |
| Access_Control | `Semgrep` vs `Slither` | 18,900 | 0.0024 | 49.77% | 29 | 6 | 9,487 |
| Access_Control | `Semgrep` vs `Solhint` | 20,349 | 0.0003 | 14.64% | 30 | 2 | 17,367 |
| Access_Control | `Semgrep` vs `VeriSmart` | 5,937 | -0.0020 | 74.33% | 1 | 9 | 1,515 |
| Access_Control | `Slither` vs `Solhint` | 17,854 | 0.0702 | 54.73% | 8,385 | 855 | 7,227 |
| Access_Control | `Slither` vs `VeriSmart` | 5,956 | 0.1491 | 60.63% | 849 | 1,676 | 669 |
| Access_Control | `Solhint` vs `VeriSmart` | 5,826 | 0.0212 | 30.57% | 1,396 | 3,974 | 71 |
| Arithmetic | `Mythril` vs `Semgrep` | 16,857 | 0.0006 | 87.62% | 1 | 2,085 | 2 |
| Arithmetic | `Mythril` vs `Slither` | 14,205 | -0.0292 | 69.84% | 320 | 1,334 | 2,950 |
| Arithmetic | `Mythril` vs `VeriSmart` | 4,408 | 0.0007 | 12.14% | 178 | 15 | 3,858 |
| Arithmetic | `Semgrep` vs `Slither` | 18,900 | -0.0010 | 77.43% | 0 | 9 | 4,257 |
| Arithmetic | `Semgrep` vs `VeriSmart` | 5,937 | 0.0001 | 10.21% | 2 | 0 | 5,331 |
| Arithmetic | `Slither` vs `VeriSmart` | 5,956 | 0.0474 | 30.51% | 1,220 | 28 | 4,111 |
| Unchecked_Low_Level_Calls | `Mythril` vs `Slither` | 14,205 | 0.0347 | 69.28% | 119 | 10 | 4,354 |
| Unchecked_Low_Level_Calls | `Mythril` vs `Solhint` | 15,318 | 0.1168 | 90.38% | 112 | 32 | 1,441 |
| Unchecked_Low_Level_Calls | `Slither` vs `Solhint` | 17,854 | 0.4342 | 78.28% | 2,293 | 3,820 | 58 |
| Denial_of_Service | `MAIAN` vs `Mythril` | 15,564 | -0.0336 | 86.77% | 40 | 1,014 | 1,045 |
| Denial_of_Service | `MAIAN` vs `Slither` | 17,339 | -0.0396 | 78.86% | 92 | 885 | 2,780 |
| Denial_of_Service | `MAIAN` vs `Solhint` | 18,983 | -0.0330 | 88.08% | 34 | 969 | 1,293 |
| Denial_of_Service | `Mythril` vs `Slither` | 14,205 | 0.0925 | 81.90% | 265 | 577 | 1,994 |
| Denial_of_Service | `Mythril` vs `Solhint` | 15,318 | 0.1508 | 88.39% | 241 | 834 | 944 |
| Denial_of_Service | `Slither` vs `Solhint` | 17,854 | -0.0007 | 79.81% | 163 | 2,765 | 839 |
| Bad_Randomness | `Mythril` vs `Semgrep` | 16,857 | 0.0086 | 97.69% | 2 | 377 | 12 |
| Bad_Randomness | `Mythril` vs `Slither` | 14,205 | 0.0744 | 96.61% | 24 | 302 | 179 |
| Bad_Randomness | `Mythril` vs `Solhint` | 15,318 | 0.0565 | 97.20% | 15 | 355 | 74 |
| Bad_Randomness | `Semgrep` vs `Slither` | 18,900 | 0.0742 | 98.45% | 12 | 4 | 289 |
| Bad_Randomness | `Semgrep` vs `Solhint` | 20,349 | 0.1226 | 99.44% | 8 | 12 | 101 |
| Bad_Randomness | `Slither` vs `Solhint` | 17,854 | 0.3320 | 98.55% | 66 | 225 | 34 |
| Time_Manipulation | `Mythril` vs `Semgrep` | 16,857 | 0.0000 | 90.07% | 0 | 1,674 | 0 |
| Time_Manipulation | `Mythril` vs `Slither` | 14,205 | 0.4960 | 86.73% | 1,200 | 93 | 1,792 |
| Time_Manipulation | `Mythril` vs `Solhint` | 15,318 | 0.1979 | 58.81% | 1,623 | 10 | 6,299 |
| Time_Manipulation | `Semgrep` vs `Slither` | 18,900 | 0.0000 | 79.73% | 0 | 0 | 3,831 |
| Time_Manipulation | `Semgrep` vs `Solhint` | 20,349 | 0.0000 | 48.80% | 0 | 0 | 10,418 |
| Time_Manipulation | `Slither` vs `Solhint` | 17,854 | 0.3507 | 65.84% | 3,647 | 27 | 6,072 |

## 5. Empirical Root Cause of `Access_Control` Inflation (74.89% DIVE vs. 12.59% SmartBugs)

1. **Linter & Style-Rule Hyper-Sensitivity (`Solhint` + `Slither`):** Inside DIVE's 22,330 contracts, `Solhint_2` covers **91.56%** of contracts and flags **85.47%** (**17,476** contracts) positive for Access Control, with **90.35%** accepted into `DIVE_Labels` (`45.24%` / `7,565` of all DIVE `Access_Control` positives rest on `Solhint` alone). Similarly, `Slither_2` covers **85.08%** and flags **50.31%** positive (`4.02%` single-tool Y=1 share).
2. **Low-Specificity Linting vs. True Exploitable Access Control:** Meanwhile, symbolic/verification analyzers on the exact same contracts flag far fewer access-control bugs: `MAIAN_2` = **0.63%**, `Semgrep_2` = **0.16%**, `Mythril_2` = **5.73%**, and `VeriSmart_2` = **25.57%** (covered `26.90%`).
3. **Weak-Supervision Union / Near-Zero Inter-Rater Agreement:** Nearly half (**49.78%**, `8,324/16,723`) of DIVE `Access_Control` positives have **only one tool** firing (`90.64%` raw OR-union agreement), while inter-rater reliability across the 6 tools is near chance: mean pairwise Cohen's $\kappa$ = **0.0298**, Fleiss' $\kappa$ = **-0.0920** (`n=3,713` complete-coverage intersection), Krippendorff's $\alpha$ = **-0.0989**. Consequently, a model trained on DIVE inherits `Solhint`/`Slither` over-flagging and predicts high Access-Control risk on human-curated benchmarks where true exploit prevalence is only **12.59%** (`18/143`).
