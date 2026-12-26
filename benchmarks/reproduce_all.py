"""End-to-End Reproducibility Runner for CAL-CSNet Benchmarks & Security Suite.

Usage:
    python reproduce_all.py --quick   # Fast verification preserving full N=991 latency & concurrency CSV/MD artifacts
    python reproduce_all.py --full    # Full Stages 1-6 pipeline end-to-end (Wave 1 + Wave 2)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent.parent


def _run_step(label: str, cmd: List[str], cwd: Path) -> Tuple[str, int, float]:
    print(f"\n=== [{label}] ===")
    print("CMD:", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd))
    dt = time.perf_counter() - t0
    status = "PASS" if proc.returncode == 0 else f"FAIL (exit={proc.returncode})"
    print(f"--- [{label}] {status} in {dt:.2f}s ---")
    return label, proc.returncode, dt


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce CAL-CSNet benchmarks and Py-EVM security tests.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Run fast smoke verification suite (default).")
    mode.add_argument("--full", action="store_true", help="Run complete Stages 1-6 benchmark suite.")
    parser.add_argument(
        "--skip-slither",
        action="store_true",
        help="In --full mode, skip run_slither_smartbugs.py (useful if no isolated Slither binary is installed).",
    )
    args = parser.parse_args()

    py = sys.executable
    if args.full:
        steps: List[Tuple[str, List[str]]] = [
            ("Stage 1a: Blind Spot A4 DIVE Label Noise Audit", [py, str(BENCHMARKS_DIR / "dive_label_noise_audit.py")]),
            ("Stage 1b: DIVE 210-D Platt Suite & Ablations", [py, str(BENCHMARKS_DIR / "run_dive_210_suite.py")]),
        ]
        if not args.skip_slither and (BENCHMARKS_DIR / "run_slither_smartbugs.py").exists():
            steps.append(
                ("Stage 2: Isolated Slither SmartBugs Baseline", [py, str(BENCHMARKS_DIR / "run_slither_smartbugs.py")])
            )
        cross_cmd = [py, str(BENCHMARKS_DIR / "run_cross_dataset_eval.py"), "--force-extract"]
        if args.skip_slither:
            cross_cmd.append("--skip-slither")
        steps.extend(
            [
                ("Stage 3: Solidity 16/16 Security (V00-V15), Yul & Quorum", [py, str(BENCHMARKS_DIR / "test_solidity_security.py")]),
                ("Stage 4a: Py-EVM 4-Way Gas & Quorum Benchmark", [py, str(BENCHMARKS_DIR / "benchmark_gas.py")]),
                ("Stage 4b: Full Corpus Tiered Latency Benchmark", [py, str(BENCHMARKS_DIR / "benchmark_latency.py")]),
                ("Stage 4c: FastAPI Concurrency Stress Benchmark", [py, str(BENCHMARKS_DIR / "benchmark_cloud_concurrency.py")]),
                ("Stage 5a: Real Py-EVM Attack Lab & Fail-Closed Audit", [py, str(BENCHMARKS_DIR / "test_attack_lab_real.py")]),
                ("Stage 5b: Cross-Dataset 210-D Platt, Saerens, Few-Shot & Pareto", cross_cmd),
                ("Stage 5c: Blind Spot A1 Adversarial Evasion Suite", [py, str(BENCHMARKS_DIR / "run_adversarial_evasion_test.py")]),
                ("Stage 6a: Exp 1 >=2-Tool Consensus Training & Transfer", [py, str(BENCHMARKS_DIR / "run_exp1_consensus_training.py")]),
                ("Stage 6b: Exp 2 Native TreeSHAP Attribution & Forensics", [py, str(BENCHMARKS_DIR / "run_exp2_treeshap.py")]),
                ("Stage 6c: Exp 3 Protocol B A1b vs A4b Regime Parity", [py, str(BENCHMARKS_DIR / "run_exp3_regime_parity.py")]),
                ("Stage 6d: Exp 4 Calibration Bins, Abstention & OOD", [py, str(BENCHMARKS_DIR / "run_exp4_calibration_ood.py")]),
                ("Stage 6e: Exp 5 Benign Hardened-Contract Admission (N=20)", [py, str(BENCHMARKS_DIR / "run_exp5_benign_admission.py")]),
                ("Stage 6f: Final Unified Reports, LaTeX & Summary Sync", [py, str(BENCHMARKS_DIR / "run_cross_dataset_eval.py"), "--reports-only"]),
            ]
        )
    else:
        steps = [
            ("Label Noise Audit: DIVE A4 Tool Consensus", [py, str(BENCHMARKS_DIR / "dive_label_noise_audit.py")]),
            ("Security: Solidity 16/16 (V00-V15) Yul, Quorum & Revoke", [py, str(BENCHMARKS_DIR / "test_solidity_security.py")]),
            ("Attack Lab: 9/9 Py-EVM & Fail-Closed Review", [py, str(BENCHMARKS_DIR / "test_attack_lab_real.py")]),
            ("Gas Benchmark: Py-EVM 4-Way & Quorum Overhead", [py, str(BENCHMARKS_DIR / "benchmark_gas.py")]),
            ("Reports Sync: Unified Markdown, LaTeX & JSON", [py, str(BENCHMARKS_DIR / "run_cross_dataset_eval.py"), "--reports-only"]),
            ("Latency Smoke: 6-Stage Pipeline (--limit 5)", [py, str(BENCHMARKS_DIR / "benchmark_latency.py"), "--limit", "5"]),
            ("Concurrency Smoke: FastAPI Stress (--http-mult 1 --ml-reqs 16)", [py, str(BENCHMARKS_DIR / "benchmark_cloud_concurrency.py"), "--http-mult", "1", "--ml-reqs", "16"]),
        ]

    summary: List[Tuple[str, int, float]] = []
    # In --quick mode, preserve full-corpus N=991 latency and C={1,4,8,16} concurrency
    # artifacts so smoke runs verify execution without overwriting full benchmark tables.
    preserved_files: Dict[Path, bytes] = {}
    if not args.full:
        results_dir = BENCHMARKS_DIR / "results"
        for fname in (
            "latency_benchmark_results.csv",
            "latency_benchmark_results.md",
            "latency_benchmark_per_contract.csv",
            "cloud_concurrency_results.csv",
            "cloud_concurrency_results.json",
            "cloud_concurrency_results.md",
        ):
            fp = results_dir / fname
            if fp.exists():
                preserved_files[fp] = fp.read_bytes()

    t_start = time.perf_counter()
    try:
        for label, cmd in steps:
            res = _run_step(label, cmd, cwd=REPO_ROOT)
            summary.append(res)
            if res[1] != 0:
                print(f"\n[ABORT] Step '{label}' failed with exit code {res[1]}")
                return res[1]
    finally:
        for fp, raw in preserved_files.items():
            fp.write_bytes(raw)
        if preserved_files:
            print(f"[*] Restored {len(preserved_files)} full-corpus latency & concurrency artifacts after --quick smoke verification.")

    total_s = time.perf_counter() - t_start
    print("\n=== REPRODUCIBILITY SUMMARY ===")
    for label, rc, dt in summary:
        print(f"  [{'OK' if rc == 0 else 'ERR'}] {label:58s} | {dt:6.2f}s")
    print(f"Total elapsed: {total_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
