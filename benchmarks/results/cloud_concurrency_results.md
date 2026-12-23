# CAL-CSNet FastAPI Concurrency & Throughput Stress Benchmark

- **Calibrator Regime:** `platt` | **Workload Size:** `6` contracts
- **Thread-Safety Mechanisms:** Per-call `solcx.compile_standard(..., solc_version=...)` with `_SOLC_INSTALL_LOCK` + `_PYEVM_TX_LOCK` around Py-EVM nonce & `eth_send_transaction`.

| Regime | Clients (C) | Requests (N) | Errors | Throughput (contracts/s) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Compile + Audit + Py-EVM Gate | 1 | 16 | 0 (0.0%) | **4.22** | 236.63 | 227.05 | 297.24 | 308.69 | 475.45 |
| Full Compile + Audit + Py-EVM Gate | 4 | 16 | 0 (0.0%) | **5.44** | 700.72 | 720.30 | 860.57 | 887.84 | 478.50 |
| Full Compile + Audit + Py-EVM Gate | 8 | 16 | 0 (0.0%) | **6.38** | 1080.81 | 1096.76 | 1496.68 | 1602.01 | 486.82 |
| Full Compile + Audit + Py-EVM Gate | 16 | 32 | 0 (0.0%) | **6.14** | 2209.86 | 2269.41 | 3163.20 | 3369.65 | 500.95 |
| ML Inference + Platt Calib + EIP-712 Sign | 1 | 64 | 0 (0.0%) | **41.40** | 24.09 | 23.44 | 26.56 | 30.27 | 500.26 |
| ML Inference + Platt Calib + EIP-712 Sign | 4 | 64 | 0 (0.0%) | **48.80** | 81.16 | 79.86 | 98.65 | 107.83 | 504.08 |
| ML Inference + Platt Calib + EIP-712 Sign | 8 | 64 | 0 (0.0%) | **45.87** | 170.27 | 155.18 | 355.56 | 393.44 | 512.77 |
| ML Inference + Platt Calib + EIP-712 Sign | 16 | 128 | 0 (0.0%) | **45.70** | 341.41 | 243.78 | 937.96 | 1301.83 | 529.41 |
