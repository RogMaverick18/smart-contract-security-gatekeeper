# CAL-CSNet 6-Stage End-to-End Latency Benchmark Results

- **Compiled External Contracts Measured:** `992` total (`1` warmup excluded + `991` warm steady-state; `5` uncompilable skipped)
- **Py-EVM Transaction Sample:** `50` contracts (`Admit` across synthetic deployable Small/Medium/Large tiers vs. `DeploymentBlocked` revert on real external bytecode)
- **Calibrator Regime:** `platt` (`Stage 6a` rotates Small `983 B`, Medium `5009 B`, Large `16436 B` deployable contracts so external constructor assumptions never skew `status=1` admit timings)
- **Cold-Start Initialization:** Model bundle + CPU init = `2320.54 ms` | Gatekeeper compile + Py-EVM setup = `8300.32 ms` | Total = `10621.37 ms`
- **Cold First Contract (`smartbugs_curated::dataset/access_control/FibonacciBalance.sol`):** Off-chain total = `143.96 ms` (solc `96.28`, extract `19.39`, infer `17.65`, calib `1.66`, EIP-712 `8.99`)

## Warm Steady-State Latency Breakdown (ms)

| Pipeline Stage | N | Median (ms) | Mean ± Std (ms) | p95 (ms) | p99 (ms) | Min / Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1: solc Compilation (solcx) | 991 | 230.227 | 272.003 ± 244.743 | 598.575 | 1112.795 | 39.927 / 2792.434 |
| Stage 2: AST + ABI + Opcodes + 210-D Scaling | 991 | 4.352 | 4.997 ± 3.097 | 11.136 | 16.221 | 0.8 / 20.816 |
| Stage 3: CAL-CSNet Ensemble CPU Inference | 991 | 10.974 | 11.576 ± 5.778 | 14.745 | 22.424 | 7.393 / 112.906 |
| Stage 4: Platt Calib + tau* + Bitmask Pack | 991 | 1.744 | 1.914 ± 0.906 | 2.809 | 4.232 | 1.18 / 24.188 |
| Stage 5: EIP-712 AuditAttestation Sign | 991 | 8.299 | 8.441 ± 1.434 | 9.611 | 10.693 | 6.599 / 48.133 |
| Subtotal: ML-Only (Stages 2+3+4) | 991 | 17.218 | 18.487 ± 7.079 | 25.551 | 36.057 | 10.951 / 126.275 |
| Subtotal: Off-Chain Audit Total (Stages 1-5) | 991 | 254.662 | 298.931 ± 246.81 | 632.145 | 1145.901 | 63.256 / 2832.914 |
| Stage 6a: Py-EVM Guardian Admit Tx (All Tiers) | 50 | 415.638 | 615.686 ± 526.281 | 1528.287 | 1664.42 | 115.992 / 1709.319 |
| Stage 6a-Small: Py-EVM Admit (983 B) | 17 | 123.567 | 127.145 ± 11.757 | 147.053 | 161.732 | 115.992 / 165.401 |
| Stage 6a-Medium: Py-EVM Admit (5009 B) | 17 | 417.794 | 419.244 ± 11.698 | 438.68 | 439.974 | 401.03 / 440.298 |
| Stage 6a-Large: Py-EVM Admit (16436 B) | 16 | 1284.794 | 1343.48 ± 158.915 | 1640.597 | 1695.574 | 1200.1 / 1709.319 |
| Stage 6b: Py-EVM DeploymentBlocked Revert Tx (status=0) | 50 | 42.504 | 43.638 ± 3.495 | 50.506 | 53.962 | 39.966 / 56.535 |
