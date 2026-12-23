# Experiment 5: Benign Hardened-Contract Admission Audit (N = 20 Solidity 0.8.20 Patterns)

- **Corpus:** `20/20` distinct production-style Solidity `0.8.20` contracts compiled cleanly via `feature_extractor.py`.
- **Ground-Truth Verification (Slither):** `0/20` High/Medium findings and `0/20` DASP-mapped findings across all 20 contracts.

## ML-Only Zero-Circularity Benign Admission Progression (Regimes 1–3)

| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Regime 1: Canonical DIVE A1b (Zero-Shot)** | 1/20 | **5.0%** | 0/20 | 0.0% | 19/20 | **95.0%** | 8 DASP classes, raw Platt + tau* |
| **Regime 2: DIVE A1b + Saerens (SmartBugs Prior, tau=0.5)** | 5/20 | **25.0%** | 1/20 | 5.0% | 14/20 | **70.0%** | Closed-form prior-odds shift pi_t=SmartBugs |
| **Regime 3: >=2-Tool Consensus A1b (7 Multi-Tool Classes)** | 11/20 | **55.0%** | 6/20 | 30.0% | 3/20 | **15.0%** | Retrained on Y^(>=2) eliminating single-tool Solhint noise |

## Syntactic Second-Stage Confirmation Upper Bound (Regime 4)

| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Regime 4: Selective Hybrid (CAL-CSNet A1b -> Slither)** | 20/20 | **100.0%** | 0/20 | 0.0% | 0/20 | **0.0%** | Syntactic second-stage confirmation upper bound (19/20 deferred; Slither-clean ground truth) |

> **Scope & Non-Circularity Note:** Regimes 1–3 quantify pure ML false-positive mitigation (`95.0% -> 70.0% -> 15.0%` FP block; `5.0% -> 25.0% -> 55.0%` ALLOW) without invoking Slither. Regime 4 (`100.0%` ALLOW / `0.0%` FP block) represents a syntactic second-stage confirmation upper bound because the `N=20` corpus was audited as Slither-clean (`0/20` High/Medium), and in production Slither confirmation must be restricted strictly to Slither-supported syntactic classes (`Reentrancy`, `Unchecked_Low_Level_Calls`, `Access_Control`, `Time_Manipulation`) rather than overriding semantic ML verdicts on `Arithmetic` or `Front_Running`.

## Per-Contract Breakdown

| Contract | nSLOC | Regime 1 (DIVE A1b) | R1 Flagged | Regime 2 (Saerens) | Regime 3 (>=2-Tool) | Regime 4 (Hybrid) | Slither Deferred? |
|---|---:|---|---|---|---|---|---|
| `01_MinimalCounter.sol` | 23 | ALLOW | `-` | ALLOW | ALLOW | **ALLOW** | False |
| `02_ERC20StandardToken.sol` | 48 | BLOCK | `Access_Control` | ALLOW | ALLOW | **ALLOW** | True |
| `03_OwnableEtherVault.sol` | 49 | BLOCK | `Access_Control|Unchecked_Low_Level_Calls` | BLOCK | ALLOW | **ALLOW** | True |
| `04_ReentrancyGuardCEITreasury.sol` | 48 | BLOCK | `Access_Control` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `05_PullPaymentAuction.sol` | 61 | BLOCK | `Reentrancy|Access_Control` | BLOCK | BLOCK | **ALLOW** | True |
| `06_CommitRevealBounty.sol` | 74 | BLOCK | `Reentrancy|Access_Control|Bad_Randomness` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `07_MultiSigTimelock.sol` | 66 | BLOCK | `Access_Control` | MANUAL_REVIEW | ALLOW | **ALLOW** | True |
| `08_LinearVestingWallet.sol` | 49 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | BLOCK | **ALLOW** | True |
| `09_StakingPoolSafe.sol` | 71 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `10_EscrowMilestone.sol` | 64 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | ALLOW | **ALLOW** | True |
| `11_MerkleAirdrop.sol` | 50 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | ALLOW | **ALLOW** | True |
| `12_ConstantProductPoolSafe.sol` | 52 | BLOCK | `Access_Control` | ALLOW | ALLOW | **ALLOW** | True |
| `13_VotingGovernorTimelock.sol` | 84 | BLOCK | `Access_Control` | ALLOW | ALLOW | **ALLOW** | True |
| `14_RoyaltyMarketplaceCEI.sol` | 60 | BLOCK | `Access_Control` | BLOCK | BLOCK | **ALLOW** | True |
| `15_CrowdfundRefundPull.sol` | 54 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls|Bad_Randomness` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `16_ETHSplitterPull.sol` | 59 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `17_CollateralLendingCEI.sol` | 65 | BLOCK | `Access_Control|Unchecked_Low_Level_Calls` | BLOCK | ALLOW | **ALLOW** | True |
| `18_PausableCircuitBreaker.sol` | 45 | BLOCK | `Access_Control|Unchecked_Low_Level_Calls` | BLOCK | ALLOW | **ALLOW** | True |
| `19_SubscriptionPullVault.sol` | 81 | BLOCK | `Reentrancy|Access_Control|Unchecked_Low_Level_Calls` | BLOCK | MANUAL_REVIEW | **ALLOW** | True |
| `20_RoleBasedAccessRegistry.sol` | 43 | BLOCK | `Access_Control` | ALLOW | ALLOW | **ALLOW** | True |
