# Live L2 Testnet Deployment & 5-Transaction Validation

- **Network:** `Arbitrum Sepolia` (`chainId = 421614`)
- **Timestamp (UTC):** `2026-12-26T11:34:14.547716+00:00`
- **Compiler:** `solc 0.8.20` (`--via-ir --optimize --optimize-runs 200`, zero Solidity edits)
- **Quorum Config:** `2-of-3` sorted ascending EIP-712 oracle signers (`deployer = 0xdDD8201D4b0FDD36c128f23171869ECB55d96E96`)
- **Reference Price:** `ETH = $2,500` | **Fee Model:** `arbitrum_gasUsedForL1`

## Deployed Contracts

| Contract | Address | Deploy Gas | Total Fee (ETH) | USD (Ref) | Tx Hash |
|---|---|---:|---:|---:|---|
| `VulnerabilityRegistry` | `0x8516810a52F41bdfd7936F3B940720cA34D416aD` | 771,069 | 0.00001621 | $0.04052 | [`0x01b9b92e2d...`](https://sepolia.arbiscan.io/tx/0x01b9b92e2d402a276d3c886e82f31401fdcc3a6d84545545bfcce2fede79bcd3) |
| `SecureDeployerGuardian` | `0xE7aFd74ba92d6AC25795FD7c670718dBD246D1b7` | 1,577,390 | 0.00003313 | $0.08281 | [`0x2be8e59813...`](https://sepolia.arbiscan.io/tx/0x2be8e59813defd3d0770250c4fb23af34ff5685948e317e0a205fd93f657b080) |
| `MockDeFiLendingPool` | `0xc8752B8341A532D47dEdcCBAa81B9DBD0a662d29` | 339,259 | 0.00000722 | $0.01806 | [`0x90e1559cf4...`](https://sepolia.arbiscan.io/tx/0x90e1559cf41b6018c376998ba75271d4cbe0eae6579ff60c61f98510d500fa28) |

## 5-Transaction On-Chain Validation Receipts

| # | Validation Transaction | Status | Block | Gas Used | L2 Exec Gas | L1 DA Gas | Eff. Gwei | Fee (ETH) | USD (Ref) | Confirm (ms) | Revert / Note | Tx Hash |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | **Admit MinimalCounter (2-of-3 Yul)** | `1` | 341200782 | 408,573 | 408,573 | 0 | 0.02212 | 0.00000904 | $0.02260 | 1154 | Deployed `0x53E636166da2cEbFF8371093C5C7d29f425F1376`; DeFiPool approved | [`0x3718168714...`](https://sepolia.arbiscan.io/tx/0x371816871455645317523db26f20c65b5eac7916d15047737461f93a356975aa) |
| 2 | **Revert BombVault (0xFF Calldata Scan)** | `0` | 341200800 | 76,270 | 76,270 | 0 | 0.02134 | 0.00000163 | $0.00407 | 1162 | 0x4b912a8d (ForbiddenSelfDestruct()) | [`0x4ba428af2f...`](https://sepolia.arbiscan.io/tx/0x4ba428af2f7b3050eff74ad2470e5cc1d35bb54e10324fe27fae0fc40dd338b8) |
| 3 | **Revert XOR-0xFF (Post-CREATE extcodecopy)** | `0` | 341200818 | 90,317 | 90,317 | 0 | 0.02102 | 0.00000190 | $0.00475 | 828 | 0x4b912a8d (ForbiddenSelfDestruct()); nonce & registry count rolled back | [`0xa4e0e74d50...`](https://sepolia.arbiscan.io/tx/0xa4e0e74d50e223d206530415c9b36ca346fdb3d92208d0ae78df6a87710a1d16) |
| 4 | **revokeAuditWithQuorum (2-of-3)** | `1` | 341200838 | 61,678 | 61,678 | 0 | 0.02100 | 0.00000130 | $0.00324 | 821 | Slot-2 `revoked=true`; historical fields intact | [`0x13e61176d0...`](https://sepolia.arbiscan.io/tx/0x13e61176d0af3f755993f2d96f8037a9d4f906ec9e9bcf50e8cfa00bea40d5d7) |
| 5 | **MockDeFiLendingPool Reject (Post-Revoke)** | `0` | 341200853 | 29,766 | 29,766 | 0 | 0.02103 | 0.00000063 | $0.00156 | 866 | REJECTED (`!revoked && isSafe` failed) | [`0xaa42e671e3...`](https://sepolia.arbiscan.io/tx/0xaa42e671e3c269be7569eb0d49e658fd3ac1c72be6e2ad64593d9cee7d98d59e) |

## Post-Run State Verification

- `minimal_counter_address`: `0x53E636166da2cEbFF8371093C5C7d29f425F1376`
- `pre_revoke_defi_status`: `DeFiPool: Target verified SAFE by CAL-CSNet Oracle. Liquidity integration approved!`
- `post_revoke_is_revoked`: `True`
- `post_revoke_is_contract_safe`: `False`
- `post_revoke_historical_fields_preserved`: `True`
- `post_xor_nonce_unchanged`: `True`
- `post_xor_registry_count_unchanged`: `True`
- `post_revoke_defi_call_error`: `('execution reverted: DeFiPool: Integration REJECTED! Target contract not verified safe in Vulnerabi`
