# Experiment 2: Exact Native TreeSHAP Attribution & Modality Diagnostics

Computed exact blended TreeSHAP (`XGB 0.40/0.75 + LGB 0.35/0.75`) over all `n = 4,466` DIVE test contracts in `12.26s`.

## 1. Per-Class Modality Attribution Share (`% of total |phi|`)

| Vulnerability Class | Compiler/Opt (2) | AST/Source (30) | ABI (15) | Bytecode/Opcodes (163) |
|---|---:|---:|---:|---:|
| Reentrancy | 0.00% | 35.88% | 2.95% | 61.17% |
| Access_Control | 0.01% | 51.64% | 4.90% | 43.46% |
| Arithmetic | 0.00% | 35.32% | 6.01% | 58.67% |
| Unchecked_Low_Level_Calls | 0.00% | 37.90% | 5.31% | 56.80% |
| Denial_of_Service | 0.03% | 29.58% | 8.82% | 61.57% |
| Bad_Randomness | 0.01% | 15.66% | 7.56% | 76.77% |
| Front_Running | 0.07% | 23.31% | 5.98% | 70.64% |
| Time_Manipulation | 0.12% | 17.27% | 4.22% | 78.39% |

## 2. Forensic TreeSHAP Explanation: `ProductionTreasury_Hardened.sol`

- **Flagged classes (`A1b Platt`):** Access_Control, Unchecked_Low_Level_Calls

### Access_Control (`p_platt = 0.9909`, `p_raw = 0.9863`, `tau* = 0.4467`)

| Rank | Feature | Modality | Raw Value | Scaled z | TreeSHAP `phi` |
|---:|---|---|---:|---:|---:|
| 1 | `Payable Functions` | AST_Source_30 | 1.0000 | -0.21 | +0.5029 |
| 2 | `avg_ConstantPerFunction` | ABI_15 | 0.0000 | -0.79 | +0.4807 |
| 3 | `SLT_Distribution` | Bytecode_Opcodes_163 | 0.0033 | 1.27 | +0.3536 |
| 4 | `Transfers ETH` | AST_Source_30 | 1.0000 | 1.01 | +0.3015 |
| 5 | `ORIGIN_Distribution` | Bytecode_Opcodes_163 | 0.0016 | 0.50 | +0.2330 |

### Unchecked_Low_Level_Calls (`p_platt = 0.7139`, `p_raw = 0.6123`, `tau* = 0.4564`)

| Rank | Feature | Modality | Raw Value | Scaled z | TreeSHAP `phi` |
|---:|---|---|---:|---:|---:|
| 1 | `CALL_Distribution` | Bytecode_Opcodes_163 | 0.0016 | 0.84 | +0.8224 |
| 2 | `GAS_Distribution` | Bytecode_Opcodes_163 | 0.0016 | 0.76 | +0.6411 |
| 3 | `EXTCODESIZE_Distribution` | Bytecode_Opcodes_163 | 0.0000 | -0.55 | +0.4525 |
| 4 | `ISZERO_Distribution` | Bytecode_Opcodes_163 | 0.0130 | -1.25 | +0.2521 |
| 5 | `PUSH29_Distribution` | Bytecode_Opcodes_163 | 0.0000 | -0.47 | +0.1843 |

## 3. Top-5 Signed TreeSHAP Drivers per Class (`mean(|phi|)` & `corr(phi, x)`)

### Reentrancy
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `Payable Functions` | AST_Source_30 | 0.8880 | 12.67% | +0.594 | risk_increasing (+) |
| 2 | `CALL_Distribution` | Bytecode_Opcodes_163 | 0.8087 | 11.54% | +0.537 | risk_increasing (+) |
| 3 | `GAS_Distribution` | Bytecode_Opcodes_163 | 0.5010 | 7.15% | +0.574 | risk_increasing (+) |
| 4 | `Logic Contracts` | AST_Source_30 | 0.2762 | 3.94% | +0.470 | risk_increasing (+) |
| 5 | `Transfers ETH` | AST_Source_30 | 0.2740 | 3.91% | +0.950 | risk_increasing (+) |

### Access_Control
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `StateVariablesTotal` | AST_Source_30 | 1.3366 | 18.68% | +0.801 | risk_increasing (+) |
| 2 | `SLT_Distribution` | Bytecode_Opcodes_163 | 0.5894 | 8.24% | +0.616 | risk_increasing (+) |
| 3 | `nSLOC` | AST_Source_30 | 0.3734 | 5.22% | +0.462 | risk_increasing (+) |
| 4 | `Logic Contracts` | AST_Source_30 | 0.2992 | 4.18% | +0.654 | risk_increasing (+) |
| 5 | `Interfaces` | AST_Source_30 | 0.2635 | 3.68% | +0.783 | risk_increasing (+) |

### Arithmetic
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `View Functions` | AST_Source_30 | 0.6980 | 13.62% | +0.632 | risk_increasing (+) |
| 2 | `Pure Functions` | AST_Source_30 | 0.3157 | 6.16% | +0.639 | risk_increasing (+) |
| 3 | `CALLVALUE_Distribution` | Bytecode_Opcodes_163 | 0.1319 | 2.57% | -0.586 | risk_mitigating (-) |
| 4 | `PublicStateVariables` | AST_Source_30 | 0.1173 | 2.29% | +0.776 | risk_increasing (+) |
| 5 | `StateVariablesTotal` | AST_Source_30 | 0.1049 | 2.05% | +0.727 | risk_increasing (+) |

### Unchecked_Low_Level_Calls
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `Internal Functions` | AST_Source_30 | 0.7614 | 10.77% | +0.783 | risk_increasing (+) |
| 2 | `CALL_Distribution` | Bytecode_Opcodes_163 | 0.4527 | 6.40% | +0.636 | risk_increasing (+) |
| 3 | `DelegateCall` | AST_Source_30 | 0.3766 | 5.32% | +0.992 | risk_increasing (+) |
| 4 | `GAS_Distribution` | Bytecode_Opcodes_163 | 0.3724 | 5.27% | +0.613 | risk_increasing (+) |
| 5 | `PublicStateVariables` | AST_Source_30 | 0.2022 | 2.86% | +0.793 | risk_increasing (+) |

### Denial_of_Service
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `Payable Functions` | AST_Source_30 | 0.8394 | 15.45% | +0.529 | risk_increasing (+) |
| 2 | `SELFBALANCE_Distribution` | Bytecode_Opcodes_163 | 0.3252 | 5.99% | -0.754 | risk_mitigating (-) |
| 3 | `Complex. Score` | AST_Source_30 | 0.2987 | 5.50% | +0.530 | risk_increasing (+) |
| 4 | `EXTCODESIZE_Distribution` | Bytecode_Opcodes_163 | 0.2509 | 4.62% | +0.711 | risk_increasing (+) |
| 5 | `avg_FunctionLength` | ABI_15 | 0.1960 | 3.61% | +0.593 | risk_increasing (+) |

### Bad_Randomness
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `NUMBER_Distribution` | Bytecode_Opcodes_163 | 0.7819 | 11.98% | +0.795 | risk_increasing (+) |
| 2 | `MOD_Distribution` | Bytecode_Opcodes_163 | 0.3929 | 6.02% | +0.731 | risk_increasing (+) |
| 3 | `LOG3_Distribution` | Bytecode_Opcodes_163 | 0.2624 | 4.02% | -0.837 | risk_mitigating (-) |
| 4 | `avg_FunctionLength` | ABI_15 | 0.2427 | 3.72% | +0.646 | risk_increasing (+) |
| 5 | `StateVariablesTotal` | AST_Source_30 | 0.2119 | 3.24% | +0.561 | risk_increasing (+) |

### Front_Running
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `Transfers ETH` | AST_Source_30 | 1.0069 | 16.37% | +0.983 | risk_increasing (+) |
| 2 | `BALANCE_Distribution` | Bytecode_Opcodes_163 | 0.5492 | 8.93% | +0.572 | risk_increasing (+) |
| 3 | `CALL_Distribution` | Bytecode_Opcodes_163 | 0.2495 | 4.06% | +0.616 | risk_increasing (+) |
| 4 | `SHL_Distribution` | Bytecode_Opcodes_163 | 0.2447 | 3.98% | -0.688 | risk_mitigating (-) |
| 5 | `DUP9_Distribution` | Bytecode_Opcodes_163 | 0.1756 | 2.85% | +0.548 | risk_increasing (+) |

### Time_Manipulation
| Rank | Feature | Modality | Mean |phi| | Share (%) | corr(phi, x) | Direction |
|---:|---|---|---:|---:|---:|---|
| 1 | `TIMESTAMP_Distribution` | Bytecode_Opcodes_163 | 2.4305 | 36.72% | +0.671 | risk_increasing (+) |
| 2 | `StateVariablesTotal` | AST_Source_30 | 0.1984 | 3.00% | +0.605 | risk_increasing (+) |
| 3 | `PublicStateVariables` | AST_Source_30 | 0.1857 | 2.81% | +0.769 | risk_increasing (+) |
| 4 | `PUSH0_Distribution` | Bytecode_Opcodes_163 | 0.1857 | 2.81% | +0.795 | risk_increasing (+) |
| 5 | `Private Functions` | AST_Source_30 | 0.1307 | 1.98% | -0.853 | risk_mitigating (-) |
