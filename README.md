# CAL-CSNet: Smart Contract Security Gatekeeper

On-device **CAL-CSNet** smart contract vulnerability detection (210-D pre-deployment schema, Platt calibration, post-hoc Bayes `tau*(lambda)`), **EIP-712 `t-of-n` quorum** audit attestation with Yul calldata + post-`CREATE` runtime scanning, selective **Slither** escalation, and dynamic **Py-EVM** exploit verification with an interactive dashboard.

## Repository Structure
```text
├── server.py                  # FastAPI backend (210-D inference, EIP-712 signing, Py-EVM exploit lab)
├── requirements.txt           # Exact pinned Python dependencies
├── contracts/                 # Vulnerable, attacker, hardened, custom, and gatekeeper Solidity contracts
├── dashboard/                 # Web dashboard UI and demo screenshots
├── model_weights/             # Canonical 210-D Platt weights (A1b), consensus2 bundle, and JSON metadata
├── kaggle/                    # Archived legacy 212-D prototype notebook (DIVE zips excluded)
├── benchmarks/                # Benchmark, Slither, TreeSHAP, calibration, OOD, latency, gas & concurrency scripts
│   ├── contracts/benign_suite/ # 20 clean Solidity 0.8.20 production patterns (Exp 5)
│   ├── datasets/*/manifest.*  # SHA-256-merged dataset manifests (raw third-party .sol repos excluded)
│   └── results/               # Frozen CSV, JSON, Markdown, and LaTeX tables
└── .gitignore
```

## Quick Start
```bash
pip install -r requirements.txt
python server.py
```
Then open `http://localhost:8000` to interact with the Live Security Gate & Attack Lab.

## Reproducibility
- See [benchmarks/DATASET_PROVENANCE.md](benchmarks/DATASET_PROVENANCE.md) for upstream URLs, licenses, and SHA-256 duplicate-group merges (`solidifi_base_22_36`, 4 `Arithmetic: null` VeriSmart CVE pairs).
- See [benchmarks/FEATURE_ALIGNMENT.md](benchmarks/FEATURE_ALIGNMENT.md) for the exact 210-D compiler-backed extraction pipeline.
- Run `python benchmarks/reproduce_all.py --quick` for fast smoke verification, or `--full` for the full pipeline including `Exp 1–5`.

## Notes
- Raw third-party benchmark datasets (`benchmarks/datasets/*/` except `manifest.{json,csv}`), `benchmarks/results/extracted_cache/`, `kaggle/*.zip`, virtual environments, and `.env` files are excluded via `.gitignore`.
- Upstream `not_so_smart_contracts` carries an AGPL-3.0 license and is linked rather than re-hosted.
