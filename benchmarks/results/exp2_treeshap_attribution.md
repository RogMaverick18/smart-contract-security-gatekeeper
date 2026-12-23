# Experiment 2: Exact Native TreeSHAP Attribution & Forensic Explanation

- **Canonical Bundle:** `cal_csnet_ondevice.pkl` (`A1b (Unweighted Ensemble + Platt + Post-Hoc Bayes tau*)`, `210` pre-deployment features)
- **TreeSHAP Weights (Log-Odds Margin Space):** `w_xgb = 0.40 / 0.75 = 0.5333`, `w_lgb = 0.35 / 0.75 = 0.4667`
- **Evaluation Corpus:** Exact DIVE stratified test split (`n = 4,466`)
- **Exactness Check (Max Additivity Error):** `8.58e-06` (DIVE test), `1.43e-06` (`ProductionTreasury_Hardened.sol`)

## 1. Per-Class Modality Attribution Share (% of Total `|phi|`)

| DASP Class | Compiler/Opt (2) | Source/AST (30) | ABI (15) | Bytecode/Opcodes (163) | Sum |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Reentrancy | 0.00% | 35.88% | 2.95% | 61.17% | 100.00% |
| Access_Control | 0.01% | 51.64% | 4.90% | 43.46% | 100.00% |
| Arithmetic | 0.00% | 35.32% | 6.01% | 58.67% | 100.00% |
| Unchecked_Low_Level_Calls | 0.00% | 37.90% | 5.31% | 56.80% | 100.00% |
| Denial_of_Service | 0.03% | 29.58% | 8.82% | 61.57% | 100.00% |
| Bad_Randomness | 0.01% | 15.66% | 7.56% | 76.77% | 100.00% |
| Front_Running | 0.07% | 23.31% | 5.98% | 70.64% | 100.00% |
| Time_Manipulation | 0.12% | 17.27% | 4.22% | 78.39% | 100.00% |
| **Macro Average** | **0.03%** | **30.82%** | **5.72%** | **63.43%** | **100.00%** |

## 2. Per-Class Top-10 Signed TreeSHAP Drivers (`n = 4,466`)

### Reentrancy

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `Payable Functions` | Source/AST (30) | 0.8880 | 12.67% | -0.0497 | +0.5942 | `+` | +0.3584 |
| 2 | `CALL_Distribution` | Bytecode/Opcodes (163) | 0.8087 | 11.54% | -0.0443 | +0.5373 | `+` | +0.2570 |
| 3 | `GAS_Distribution` | Bytecode/Opcodes (163) | 0.5010 | 7.15% | -0.0453 | +0.5739 | `+` | +0.2186 |
| 4 | `Logic Contracts` | Source/AST (30) | 0.2762 | 3.94% | +0.0839 | +0.4700 | `+` | +0.2097 |
| 5 | `Transfers ETH` | Source/AST (30) | 0.2740 | 3.91% | -0.0235 | +0.9498 | `+` | +0.5001 |
| 6 | `STATICCALL_Distribution` | Bytecode/Opcodes (163) | 0.2479 | 3.54% | +0.0806 | +0.4831 | `+` | +0.0760 |
| 7 | `nSLOC` | Source/AST (30) | 0.2205 | 3.15% | -0.0138 | +0.5191 | `+` | +0.3169 |
| 8 | `PublicStateVariables` | Source/AST (30) | 0.2105 | 3.00% | -0.0159 | +0.7938 | `+` | +0.3919 |
| 9 | `External Functions` | Source/AST (30) | 0.1193 | 1.70% | +0.0214 | +0.6419 | `+` | +0.3724 |
| 10 | `StateVariablesTotal` | Source/AST (30) | 0.1112 | 1.59% | -0.0064 | +0.8651 | `+` | +0.5575 |

### Access_Control

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `StateVariablesTotal` | Source/AST (30) | 1.3366 | 18.68% | +0.2919 | +0.8010 | `+` | +0.5264 |
| 2 | `SLT_Distribution` | Bytecode/Opcodes (163) | 0.5894 | 8.24% | +0.1887 | +0.6161 | `+` | -0.1184 |
| 3 | `nSLOC` | Source/AST (30) | 0.3734 | 5.22% | -0.0445 | +0.4616 | `+` | +0.4173 |
| 4 | `Logic Contracts` | Source/AST (30) | 0.2992 | 4.18% | -0.0010 | +0.6538 | `+` | +0.4980 |
| 5 | `Interfaces` | Source/AST (30) | 0.2635 | 3.68% | +0.0779 | +0.7834 | `+` | +0.3708 |
| 6 | `Abstract` | Source/AST (30) | 0.2611 | 3.65% | +0.1311 | +0.6670 | `+` | +0.3012 |
| 7 | `Payable Functions` | Source/AST (30) | 0.2584 | 3.61% | +0.0901 | +0.6559 | `+` | +0.3246 |
| 8 | `Public Functions` | Source/AST (30) | 0.1645 | 2.30% | +0.0723 | -0.3549 | `-` | +0.4368 |
| 9 | `PublicStateVariables` | Source/AST (30) | 0.1326 | 1.85% | -0.0709 | -0.6780 | `-` | +0.3638 |
| 10 | `avg_ConstantPerFunction` | ABI (15) | 0.1149 | 1.61% | +0.0598 | -0.7708 | `-` | +0.0969 |

### Arithmetic

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `View Functions` | Source/AST (30) | 0.6980 | 13.62% | -0.0028 | +0.6316 | `+` | +0.3313 |
| 2 | `Pure Functions` | Source/AST (30) | 0.3157 | 6.16% | +0.0443 | +0.6392 | `+` | +0.3113 |
| 3 | `CALLVALUE_Distribution` | Bytecode/Opcodes (163) | 0.1319 | 2.57% | +0.0059 | -0.5862 | `-` | -0.1431 |
| 4 | `PublicStateVariables` | Source/AST (30) | 0.1173 | 2.29% | +0.0127 | +0.7764 | `+` | +0.2780 |
| 5 | `StateVariablesTotal` | Source/AST (30) | 0.1049 | 2.05% | +0.0239 | +0.7267 | `+` | +0.3552 |
| 6 | `Public Functions` | Source/AST (30) | 0.1004 | 1.96% | -0.0383 | +0.6336 | `+` | +0.3604 |
| 7 | `MLOAD_Distribution` | Bytecode/Opcodes (163) | 0.0926 | 1.81% | +0.0003 | -0.4306 | `-` | -0.1275 |
| 8 | `DUP6_Distribution` | Bytecode/Opcodes (163) | 0.0900 | 1.76% | -0.0026 | -0.7693 | `-` | -0.0091 |
| 9 | `DUP3_Distribution` | Bytecode/Opcodes (163) | 0.0860 | 1.68% | +0.0024 | +0.6235 | `+` | +0.1910 |
| 10 | `INVALID_Distribution` | Bytecode/Opcodes (163) | 0.0801 | 1.56% | -0.0127 | +0.5892 | `+` | -0.0200 |

### Unchecked_Low_Level_Calls

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `Internal Functions` | Source/AST (30) | 0.7614 | 10.77% | +0.0054 | +0.7833 | `+` | +0.5428 |
| 2 | `CALL_Distribution` | Bytecode/Opcodes (163) | 0.4527 | 6.40% | -0.1343 | +0.6361 | `+` | +0.0459 |
| 3 | `DelegateCall` | Source/AST (30) | 0.3766 | 5.32% | +0.0111 | +0.9921 | `+` | +0.4103 |
| 4 | `GAS_Distribution` | Bytecode/Opcodes (163) | 0.3724 | 5.27% | -0.0612 | +0.6131 | `+` | +0.1382 |
| 5 | `PublicStateVariables` | Source/AST (30) | 0.2022 | 2.86% | -0.0373 | +0.7930 | `+` | +0.4097 |
| 6 | `EXTCODESIZE_Distribution` | Bytecode/Opcodes (163) | 0.1988 | 2.81% | +0.0347 | -0.4514 | `-` | +0.0640 |
| 7 | `External Functions` | Source/AST (30) | 0.1708 | 2.41% | +0.0559 | +0.7284 | `+` | +0.5304 |
| 8 | `RETURNDATACOPY_Distribution` | Bytecode/Opcodes (163) | 0.1643 | 2.32% | +0.0042 | -0.6668 | `-` | +0.0596 |
| 9 | `MLOAD_Distribution` | Bytecode/Opcodes (163) | 0.1473 | 2.08% | -0.0185 | +0.7208 | `+` | +0.0729 |
| 10 | `Low-Level Calls` | Source/AST (30) | 0.1427 | 2.02% | -0.0227 | +0.9944 | `+` | +0.1773 |

### Denial_of_Service

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `Payable Functions` | Source/AST (30) | 0.8394 | 15.45% | -0.3940 | +0.5292 | `+` | +0.1698 |
| 2 | `SELFBALANCE_Distribution` | Bytecode/Opcodes (163) | 0.3252 | 5.99% | -0.0644 | -0.7536 | `-` | -0.1787 |
| 3 | `Complex. Score` | Source/AST (30) | 0.2987 | 5.50% | -0.0096 | +0.5299 | `+` | +0.1721 |
| 4 | `EXTCODESIZE_Distribution` | Bytecode/Opcodes (163) | 0.2509 | 4.62% | -0.0170 | +0.7107 | `+` | +0.2284 |
| 5 | `avg_FunctionLength` | ABI (15) | 0.1960 | 3.61% | -0.0332 | +0.5934 | `+` | +0.1318 |
| 6 | `LT_Distribution` | Bytecode/Opcodes (163) | 0.1544 | 2.84% | -0.0191 | +0.7690 | `+` | +0.1219 |
| 7 | `GAS_Distribution` | Bytecode/Opcodes (163) | 0.1485 | 2.73% | -0.0173 | +0.7449 | `+` | +0.1230 |
| 8 | `CALL_Distribution` | Bytecode/Opcodes (163) | 0.1289 | 2.37% | -0.0265 | +0.6679 | `+` | +0.2309 |
| 9 | `RETURNDATACOPY_Distribution` | Bytecode/Opcodes (163) | 0.1049 | 1.93% | -0.0070 | -0.6115 | `-` | +0.0171 |
| 10 | `DUP9_Distribution` | Bytecode/Opcodes (163) | 0.1013 | 1.86% | -0.0143 | +0.1320 | `+` | +0.1385 |

### Bad_Randomness

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `NUMBER_Distribution` | Bytecode/Opcodes (163) | 0.7819 | 11.98% | -0.2966 | +0.7951 | `+` | +0.2784 |
| 2 | `MOD_Distribution` | Bytecode/Opcodes (163) | 0.3929 | 6.02% | -0.1158 | +0.7314 | `+` | +0.1530 |
| 3 | `LOG3_Distribution` | Bytecode/Opcodes (163) | 0.2624 | 4.02% | -0.0972 | -0.8373 | `-` | -0.1011 |
| 4 | `avg_FunctionLength` | ABI (15) | 0.2427 | 3.72% | -0.0736 | +0.6457 | `+` | +0.0662 |
| 5 | `StateVariablesTotal` | Source/AST (30) | 0.2119 | 3.24% | -0.0871 | +0.5609 | `+` | +0.0980 |
| 6 | `Block Information Operation count` | Bytecode/Opcodes (163) | 0.1691 | 2.59% | -0.0734 | +0.6441 | `+` | +0.0980 |
| 7 | `PublicStateVariables` | Source/AST (30) | 0.1527 | 2.34% | -0.0514 | +0.7775 | `+` | +0.0995 |
| 8 | `Stop Operation count` | Bytecode/Opcodes (163) | 0.1504 | 2.30% | -0.0065 | -0.7986 | `-` | -0.0145 |
| 9 | `CODECOPY_Distribution` | Bytecode/Opcodes (163) | 0.1478 | 2.26% | -0.0218 | -0.3187 | `-` | +0.0121 |
| 10 | `Complex. Score` | Source/AST (30) | 0.1283 | 1.96% | -0.0213 | +0.5205 | `+` | +0.0748 |

### Front_Running

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `Transfers ETH` | Source/AST (30) | 1.0069 | 16.37% | -0.4265 | +0.9828 | `+` | +0.1672 |
| 2 | `BALANCE_Distribution` | Bytecode/Opcodes (163) | 0.5492 | 8.93% | -0.1822 | +0.5723 | `+` | +0.2404 |
| 3 | `CALL_Distribution` | Bytecode/Opcodes (163) | 0.2495 | 4.06% | -0.1102 | +0.6155 | `+` | +0.2475 |
| 4 | `SHL_Distribution` | Bytecode/Opcodes (163) | 0.2447 | 3.98% | -0.1447 | -0.6884 | `-` | -0.1297 |
| 5 | `DUP9_Distribution` | Bytecode/Opcodes (163) | 0.1756 | 2.85% | -0.0717 | +0.5484 | `+` | +0.2237 |
| 6 | `JUMP_Distribution` | Bytecode/Opcodes (163) | 0.1687 | 2.74% | -0.0940 | -0.6776 | `-` | -0.1358 |
| 7 | `avg_PayablePerFunction` | ABI (15) | 0.1564 | 2.54% | -0.0059 | +0.5307 | `+` | +0.1303 |
| 8 | `CALLVALUE_Distribution` | Bytecode/Opcodes (163) | 0.1107 | 1.80% | -0.0661 | +0.7270 | `+` | +0.1767 |
| 9 | `PUSH9_Distribution` | Bytecode/Opcodes (163) | 0.0906 | 1.47% | -0.0156 | -0.6082 | `-` | -0.0020 |
| 10 | `RETURN_Distribution` | Bytecode/Opcodes (163) | 0.0882 | 1.43% | -0.0436 | +0.6422 | `+` | +0.1064 |

### Time_Manipulation

| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | `TIMESTAMP_Distribution` | Bytecode/Opcodes (163) | 2.4305 | 36.72% | -0.5786 | +0.6713 | `+` | +0.4798 |
| 2 | `StateVariablesTotal` | Source/AST (30) | 0.1984 | 3.00% | -0.0067 | +0.6046 | `+` | +0.1700 |
| 3 | `PublicStateVariables` | Source/AST (30) | 0.1857 | 2.81% | -0.0138 | +0.7692 | `+` | +0.2956 |
| 4 | `PUSH0_Distribution` | Bytecode/Opcodes (163) | 0.1857 | 2.81% | -0.0235 | +0.7951 | `+` | +0.0866 |
| 5 | `Private Functions` | Source/AST (30) | 0.1307 | 1.98% | -0.0052 | -0.8528 | `-` | -0.0059 |
| 6 | `Logic Contracts` | Source/AST (30) | 0.1279 | 1.93% | -0.0168 | +0.2030 | `+` | +0.1208 |
| 7 | `Arithmetic Operation count` | Bytecode/Opcodes (163) | 0.1101 | 1.66% | -0.0119 | +0.6967 | `+` | +0.2467 |
| 8 | `nSLOC` | Source/AST (30) | 0.0940 | 1.42% | -0.0098 | +0.6608 | `+` | +0.2310 |
| 9 | `SELFBALANCE_Distribution` | Bytecode/Opcodes (163) | 0.0853 | 1.29% | +0.0164 | -0.7491 | `-` | +0.0171 |
| 10 | `Comment Lines` | Source/AST (30) | 0.0848 | 1.28% | +0.0012 | +0.1912 | `+` | +0.1767 |

## 3. Forensic TreeSHAP Explanation: `ProductionTreasury_Hardened.sol`

- **Compilation:** `solc 0.8.20` | `nSLOC = 37` | `noOfOpcodes = 614`
- **Flagged Classes (`p_platt >= tau*`):** `['Access_Control', 'Unchecked_Low_Level_Calls']`

| DASP Class | `p_xgb` | `p_lgb` | `p_deep` | `p_raw` | `p_platt` | `tau*` | Flagged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Reentrancy | 0.1933 | 0.3593 | 0.0178 | 0.2075 | **0.1957** | 0.495 | no |
| Access_Control | 0.9823 | 0.9812 | 1.0000 | 0.9863 | **0.9909** | 0.447 | YES |
| Arithmetic | 0.4898 | 0.4106 | 0.0002 | 0.3397 | **0.3164** | 0.456 | no |
| Unchecked_Low_Level_Calls | 0.5107 | 0.4901 | 0.9460 | 0.6123 | **0.7139** | 0.456 | YES |
| Denial_of_Service | 0.0279 | 0.0361 | 0.0000 | 0.0238 | **0.0121** | 0.418 | no |
| Bad_Randomness | 0.0005 | 0.0002 | 0.0000 | 0.0003 | **0.0004** | 0.359 | no |
| Front_Running | 0.0253 | 0.0216 | 0.0005 | 0.0178 | **0.0203** | 0.224 | no |
| Time_Manipulation | 0.0060 | 0.0056 | 0.0022 | 0.0049 | **0.0028** | 0.544 | no |

### Forensic Top-5 Signed Drivers — `Access_Control` (`p_platt = 0.9909`, `tau* = 0.447`)

| Feature | Modality | Raw Value | Scaled `z` | SHAP `phi` | DIVE `y=1` Mean | DIVE `y=0` Mean | DIVE `corr(x, y)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Payable Functions` | Source/AST (30) | 1 | -0.210 | **+0.5029** | 1.86 | 0.286 | +0.3246 |
| `avg_ConstantPerFunction` | ABI (15) | 0 | -0.786 | **+0.4807** | 0.2524 | 0.1863 | +0.0969 |
| `SLT_Distribution` | Bytecode/Opcodes (163) | 0.003257 | +1.265 | **+0.3536** | 0.001084 | 0.001512 | -0.1184 |
| `Logic Contracts` | Source/AST (30) | 1 | -0.855 | **-0.3507** | 5.075 | 1.015 | +0.4980 |
| `StateVariablesTotal` | Source/AST (30) | 3 | -0.888 | **-0.3456** | 19.95 | 3.023 | +0.5264 |

### Forensic Top-5 Signed Drivers — `Unchecked_Low_Level_Calls` (`p_platt = 0.7139`, `tau* = 0.456`)

| Feature | Modality | Raw Value | Scaled `z` | SHAP `phi` | DIVE `y=1` Mean | DIVE `y=0` Mean | DIVE `corr(x, y)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CALL_Distribution` | Bytecode/Opcodes (163) | 0.001629 | +0.841 | **+0.8224** | 0.0008464 | 0.0007533 | +0.0459 |
| `GAS_Distribution` | Bytecode/Opcodes (163) | 0.001629 | +0.756 | **+0.6411** | 0.001085 | 0.0007816 | +0.1382 |
| `EXTCODESIZE_Distribution` | Bytecode/Opcodes (163) | 0 | -0.552 | **+0.4525** | 0.0005771 | 0.0004565 | +0.0640 |
| `Internal Functions` | Source/AST (30) | 0 | -0.844 | **-0.3823** | 60.6 | 19.49 | +0.5428 |
| `ISZERO_Distribution` | Bytecode/Opcodes (163) | 0.01303 | -1.253 | **+0.2521** | 0.02166 | 0.02429 | -0.1406 |

### Forensic Top-5 Signed Drivers — `Reentrancy` (`p_platt = 0.1957`, `tau* = 0.495`)

| Feature | Modality | Raw Value | Scaled `z` | SHAP `phi` | DIVE `y=1` Mean | DIVE `y=0` Mean | DIVE `corr(x, y)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CALL_Distribution` | Bytecode/Opcodes (163) | 0.001629 | +0.841 | **+0.9269** | 0.001003 | 0.0005434 | +0.2570 |
| `nSLOC` | Source/AST (30) | 37 | -0.775 | **-0.4609** | 313.1 | 152 | +0.3169 |
| `Payable Functions` | Source/AST (30) | 1 | -0.210 | **+0.4136** | 2.204 | 0.6959 | +0.3584 |
| `GAS_Distribution` | Bytecode/Opcodes (163) | 0.001629 | +0.756 | **+0.4057** | 0.001062 | 0.0006539 | +0.2186 |
| `PUSH22_Distribution` | Bytecode/Opcodes (163) | 0.001629 | +4.720 | **-0.2791** | 6.968e-05 | 8.544e-05 | -0.0144 |
