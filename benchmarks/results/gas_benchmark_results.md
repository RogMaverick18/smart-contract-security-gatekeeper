# CAL-CSNet Wave 1 Gatekeeper Gas Decomposition & L1/L2 Cost Matrix

Compiled with `solc 0.8.20` (`--via-ir --optimize --optimize-runs 200`) and executed on `PyEVMBackend` (`eth-tester`).
Cost matrix uses ETH = **$2,500** across **L2 Rollup (0.1 Gwei)** and **Ethereum L1 (10 / 30 / 100 Gwei)**.

## 1. 4-Way Gas Decomposition Summary (Yul Calldata + Post-CREATE Runtime Scan)

| Contract Tier | Creation / Runtime (B) | Raw CREATE | Attest-Only Warm | Guardian Yul Warm | Pre-Wave-1 Solidity Loop | Yul Overhead Reduction vs. Pre-Wave-1 | Yul Scan Marginal Gas | Overhead vs Raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** | 983 / 954 | 259,700 | 368,855 | **525,132** | 649,146 | **-27.64%** (total -19.10%) | +156,277 | +102.21% |
| **Medium** | 5009 / 4980 | 1,130,382 | 1,241,131 | **2,026,832** | 2,649,721 | **-40.24%** (total -23.51%) | +785,701 | +79.31% |
| **Large** | 16436 / 16407 | 3,601,853 | 3,717,450 | **6,263,404** | 8,353,338 | **-43.74%** (total -25.02%) | +2,545,954 | +73.89% |

## 2. Multi-Oracle `t-of-n` Quorum Scaling (Medium Tier, 5,009 B)

- **1-of-1 Warm**: `2,026,858` gas
- **2-of-3 Warm**: `2,034,902` gas (`+8,044` gas over 1-of-1)
- **3-of-5 Warm**: `2,042,975` gas (`+8,073` gas per additional sorted signer)

## 3. Full Benchmark & L1/L2 USD Cost Matrix

| Section | Benchmark | Tier | Init/RT (B) | Gas Used | Delta vs Raw/Base | Overhead % | L2 (0.1 Gwei) | L1 (10 Gwei) | L1 (30 Gwei) | L1 (100 Gwei) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| infrastructure | Deploy VulnerabilityRegistry | infra | 3214/3101 | 771,069 | - | - | $0.1928 | $19.28 | $57.83 | $192.77 | One-time Wave 1 deployment |
| infrastructure | Deploy SecureDeployerGuardian | infra | 7174/6823 | 1,577,390 | - | - | $0.3943 | $39.43 | $118.30 | $394.35 | One-time Wave 1 deployment |
| infrastructure | Deploy MockDeFiLendingPool | infra | 1349/1209 | 339,259 | - | - | $0.0848 | $8.48 | $25.44 | $84.81 | One-time Wave 1 deployment |
| tier_deploy | Raw CREATE | Small | 983/954 | 259,700 | +0 | 0.00% | $0.0649 | $6.49 | $19.48 | $64.92 | Baseline EOA CREATE |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Small | 983/954 | 385,929 | +126,229 | 48.61% | $0.0965 | $9.65 | $28.94 | $96.48 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Small | 983/954 | 368,855 | +109,155 | 42.03% | $0.0922 | $9.22 | $27.66 | $92.21 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Small | 983/954 | 542,208 | +282,508 | 108.78% | $0.1356 | $13.56 | $40.67 | $135.55 | Yul calldata + post-CREATE runtime scan |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Small | 983/954 | 525,132 | +265,432 | 102.21% | $0.1313 | $13.13 | $39.38 | $131.28 | Yul scan delta=156277 gas; overhead reduction vs Solidity loop=27.64% |
| revert_gas | Revert: DeploymentBlocked | Small | 983/954 | 70,680 | -189,020 | -72.78% | $0.0177 | $1.77 | $5.30 | $17.67 | Valid sig, isSafe=False |
| revert_gas | Revert: InvalidOracleSignature | Small | 983/954 | 70,650 | -189,050 | -72.80% | $0.0177 | $1.77 | $5.30 | $17.66 | Forged signer |
| revert_gas | Revert: ForbiddenSelfDestruct | Small | 1072/954 | 154,287 | -105,413 | -40.59% | $0.0386 | $3.86 | $11.57 | $38.57 | Yul calldata scan caught 0xFF |
| tier_deploy | Raw CREATE | Medium | 5009/4980 | 1,130,382 | +0 | 0.00% | $0.2826 | $28.26 | $84.78 | $282.60 | Baseline EOA CREATE |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Medium | 5009/4980 | 1,258,231 | +127,849 | 11.31% | $0.3146 | $31.46 | $94.37 | $314.56 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Medium | 5009/4980 | 1,241,131 | +110,749 | 9.80% | $0.3103 | $31.03 | $93.08 | $310.28 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Medium | 5009/4980 | 2,043,958 | +913,576 | 80.82% | $0.5110 | $51.10 | $153.30 | $510.99 | Yul calldata + post-CREATE runtime scan |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Medium | 5009/4980 | 2,026,832 | +896,450 | 79.31% | $0.5067 | $50.67 | $152.01 | $506.71 | Yul scan delta=785701 gas; overhead reduction vs Solidity loop=40.24% |
| revert_gas | Revert: DeploymentBlocked | Medium | 5009/4980 | 231,780 | -898,602 | -79.50% | $0.0579 | $5.79 | $17.38 | $57.95 | Valid sig, isSafe=False |
| revert_gas | Revert: InvalidOracleSignature | Medium | 5009/4980 | 231,780 | -898,602 | -79.50% | $0.0579 | $5.79 | $17.38 | $57.95 | Forged signer |
| revert_gas | Revert: ForbiddenSelfDestruct | Medium | 5113/4980 | 535,901 | -594,481 | -52.59% | $0.1340 | $13.40 | $40.19 | $133.98 | Yul calldata scan caught 0xFF |
| tier_deploy | Raw CREATE | Large | 16436/16407 | 3,601,853 | +0 | 0.00% | $0.9005 | $90.05 | $270.14 | $900.46 | Baseline EOA CREATE |
| tier_deploy | Attestation-Only Cold (1-of-1, 0->1) | Large | 16436/16407 | 3,734,564 | +132,711 | 3.68% | $0.9336 | $93.36 | $280.09 | $933.64 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Attestation-Only Warm (1-of-1, 1->2) | Large | 16436/16407 | 3,717,450 | +115,597 | 3.21% | $0.9294 | $92.94 | $278.81 | $929.36 | EIP-712 + 3-Slot Registry, no bytecode scan |
| tier_deploy | Guardian Yul Cold (1-of-1, 0->1) | Large | 16436/16407 | 6,280,478 | +2,678,625 | 74.37% | $1.5701 | $157.01 | $471.04 | $1570.12 | Yul calldata + post-CREATE runtime scan |
| tier_deploy | Guardian Yul Warm (1-of-1, 1->2) | Large | 16436/16407 | 6,263,404 | +2,661,551 | 73.89% | $1.5659 | $156.59 | $469.76 | $1565.85 | Yul scan delta=2545954 gas; overhead reduction vs Solidity loop=43.74% |
| revert_gas | Revert: DeploymentBlocked | Large | 16436/16407 | 688,650 | -2,913,203 | -80.88% | $0.1722 | $17.22 | $51.65 | $172.16 | Valid sig, isSafe=False |
| revert_gas | Revert: InvalidOracleSignature | Large | 16436/16407 | 688,620 | -2,913,233 | -80.88% | $0.1722 | $17.22 | $51.65 | $172.16 | Forged signer |
| revert_gas | Revert: ForbiddenSelfDestruct | Large | 16525/16407 | 1,599,712 | -2,002,141 | -55.59% | $0.3999 | $39.99 | $119.98 | $399.93 | Yul calldata scan caught 0xFF |
| quorum_scaling | Quorum 1-of-1 Cold (0->1) | Medium | 5009/4980 | 2,043,958 | +913,576 | 80.82% | $0.5110 | $51.10 | $153.30 | $510.99 | threshold=1 |
| quorum_scaling | Quorum 1-of-1 Warm (1->2) | Medium | 5009/4980 | 2,026,858 | +896,476 | 79.31% | $0.5067 | $50.67 | $152.01 | $506.71 | threshold=1 |
| quorum_scaling | Quorum 2-of-3 Cold (0->1) | Medium | 5009/4980 | 2,051,990 | +921,608 | 81.53% | $0.5130 | $51.30 | $153.90 | $513.00 | threshold=2 |
| quorum_scaling | Quorum 2-of-3 Warm (1->2) | Medium | 5009/4980 | 2,034,902 | +904,520 | 80.02% | $0.5087 | $50.87 | $152.62 | $508.73 | threshold=2 |
| quorum_scaling | Quorum 3-of-5 Cold (0->1) | Medium | 5009/4980 | 2,060,037 | +929,655 | 82.24% | $0.5150 | $51.50 | $154.50 | $515.01 | threshold=3 |
| quorum_scaling | Quorum 3-of-5 Warm (1->2) | Medium | 5009/4980 | 2,042,975 | +912,593 | 80.73% | $0.5107 | $51.07 | $153.22 | $510.74 | threshold=3 |
| revert_gas | Revert: DuplicateOrUnsortedSigner (2-of-3) | Medium | 5009/4980 | 234,660 | -895,722 | -79.24% | $0.0587 | $5.87 | $17.60 | $58.66 | Duplicate signer blocked |
| revert_gas | Revert: Post-CREATE Runtime 0xFF (XOR) | Obfuscated | 13/1 | 107,417 | - | - | $0.0269 | $2.69 | $8.06 | $26.85 | Caught after CREATE via extcodecopy Yul scan |
| payable_args | Raw CREATE (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378/173 | 137,604 | +0 | 0.00% | $0.0344 | $3.44 | $10.32 | $34.40 | 314 + 64 (378 B) initCode + 2.5 ETH |
| payable_args | Guardian Cold (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378/173 | 308,086 | +170,482 | 123.89% | $0.0770 | $7.70 | $23.11 | $77.02 | 314 + 64 (378 B) initCode + 2.5 ETH |
| payable_args | Guardian Warm (PayableVaultWithArgs + 2.5 ETH) | PayableArgs | 378/173 | 290,986 | +153,382 | 111.47% | $0.0727 | $7.27 | $21.82 | $72.75 | 314 + 64 (378 B) initCode + 2.5 ETH |
| registry_defi | VulnerabilityRegistry.recordAudit (cold counter 0->1) | Registry | 0/0 | 118,520 | - | - | $0.0296 | $2.96 | $8.89 | $29.63 | 3-slot 96B AuditReport + counter 0->1 |
| registry_defi | VulnerabilityRegistry.recordAudit (steady-state 3 slots) | Registry | 0/0 | 101,420 | - | - | $0.0254 | $2.54 | $7.61 | $25.36 | 3-slot 96B AuditReport + warm counter |
| registry_defi | VulnerabilityRegistry.revokeAudit (direct oracle) | Registry | 0/0 | 32,120 | - | - | $0.0080 | $0.80 | $2.41 | $8.03 | Slot-2 1-byte revoked=true SSTORE + AuditRevoked |
| registry_defi | SecureDeployerGuardian.revokeAuditWithQuorum (2-of-3) | Registry | 0/0 | 78,740 | - | - | $0.0197 | $1.97 | $5.91 | $19.68 | EIP-712 2-of-3 quorum + revokeAudit |
| registry_defi | DeFiConsumer.baselineDeposit (no registry check) | Composability | 0/0 | 29,203 | +0 | 0.00% | $0.0073 | $0.73 | $2.19 | $7.30 | Warm state-write baseline |
| registry_defi | DeFiConsumer.gatedDeposit (integrateProtocolVault) | Composability | 0/0 | 46,194 | +16,991 | 58.18% | $0.0115 | $1.15 | $3.46 | $11.55 | STATICCALL + SLOAD (!revoked && isSafe) |
| registry_defi | DeFiConsumer.riskBudgetedDeposit (with maxRisk) | Composability | 0/0 | 46,747 | +17,544 | 60.08% | $0.0117 | $1.17 | $3.51 | $11.69 | STATICCALL + SLOAD + maxRisk threshold |
