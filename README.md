# CAL-CSNet: Smart Contract Security Gatekeeper

On-device **CAL-CSNet** smart contract vulnerability detection, **EIP-712** audit attestation, and dynamic **Py-EVM** exploit verification with an interactive dashboard.

## Repository Structure
```text
├── server.py                  # FastAPI backend (210-D inference, EIP-712 signing, Py-EVM exploit lab)
├── requirements.txt           # Python dependencies
├── contracts/                 # Vulnerable, attacker, hardened, custom, and gatekeeper Solidity contracts
├── dashboard/                 # Web dashboard UI and demo screenshots
├── model_weights/             # Trained CAL-CSNet model weights and metadata
├── kaggle/                    # Training / evaluation notebook
├── benchmarks/                # Benchmark, Slither baseline, TreeSHAP, calibration, latency & gas scripts
│   └── results/               # Markdown benchmark reports
└── .gitignore
```

## Quick Start
```bash
pip install -r requirements.txt
python server.py
```
Then open the dashboard served at `http://localhost:8000` (or check console output for the configured port).

## Notes
- Large raw benchmark datasets (`benchmarks/datasets/`), cached arrays, and `kaggle/*.zip` archives are excluded from version control.
