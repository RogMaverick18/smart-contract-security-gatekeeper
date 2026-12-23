# Slither Static Analysis Baseline on SmartBugs-Curated (143 Contracts)

## 1. Execution & Compilation Accounting
- **Tool:** Trail of Bits `slither` (`0.11.6`, isolated scratch venv) paired with `~/.solcx/solc-v*` binaries (`30s` per-contract timeout).
- **Outcome:** **140 / 143 (97.9%)** succeeded; **3** failed (**0** timeouts, **3** compiler/parser errors).
- **Latency (Succeeded Contracts, `n=140`):** Mean = **1307.4 +/- 286.9 ms**, Median = **1266.2 ms**, p95 = **1498.0 ms**, p99 = **2029.2 ms**.

## 2. Deterministic Slither Detector -> DASP-8 Mapping

| DASP Class | Mapped Slither Detectors |
| :--- | :--- |
| Reentrancy | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-events`, `reentrancy-balance` |
| Access_Control | `suicidal`, `arbitrary-send-eth`, `arbitrary-send-erc20`, `arbitrary-send-erc20-permit`, `tx-origin`, `controlled-delegatecall`, `protected-vars`, `unprotected-upgrade` |
| Arithmetic | `divide-before-multiply`, `incorrect-exp`, `incorrect-unary` |
| Unchecked_Low_Level_Calls | `unchecked-lowlevel`, `unchecked-send`, `unchecked-transfer`, `unused-return` |
| Denial_of_Service | `calls-loop`, `msg-value-loop`, `delegatecall-loop`, `locked-ether`, `return-bomb`, `costly-loop` |
| Bad_Randomness | `weak-prng`, `gelato-unprotected-randomness` |
| Front_Running | *None (no Slither detector exists)* |
| Time_Manipulation | `timestamp` |

## 3. Detection Performance on SmartBugs-Curated (`All 143` vs. `Compiled-Only`)

- **All 143 Contracts:** Macro-F1 = **35.13%**, Macro-Precision = **29.70%**, Macro-Recall = **49.71%**, Macro-MCC = **0.3175**, Micro-F1 = **59.33%**.
- **Compiled-Only (`n=140`):** Macro-F1 = **35.50%**, Macro-Precision = **29.70%**, Macro-Recall = **50.77%**, Macro-MCC = **0.3230**.

| DASP Class | Positives | Pred+ | TP / FP / FN | Precision (%) | Recall (%) | F1 (%) | MCC |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| Reentrancy | 31 | 39 | 29 / 10 / 2 | 74.36% | 93.55% | 82.86% | 0.7829 |
| Access_Control | 18 | 32 | 6 / 26 / 12 | 18.75% | 33.33% | 24.00% | 0.0998 |
| Arithmetic | 15 | 3 | 0 / 3 / 15 | 0.00% | 0.00% | 0.00% | -0.0501 |
| Unchecked_Low_Level_Calls | 52 | 58 | 52 / 6 / 0 | 89.66% | 100.00% | 94.55% | 0.9151 |
| Denial_of_Service | 6 | 20 | 2 / 18 / 4 | 10.00% | 33.33% | 15.38% | 0.1167 |
| Bad_Randomness | 8 | 13 | 3 / 10 / 5 | 23.08% | 37.50% | 28.57% | 0.2406 |
| Front_Running | 4 | 0 | 0 / 0 / 4 | 0.00% | 0.00% | 0.00% | 0.0000 |
| Time_Manipulation | 5 | 23 | 5 / 18 / 0 | 21.74% | 100.00% | 35.71% | 0.4348 |
