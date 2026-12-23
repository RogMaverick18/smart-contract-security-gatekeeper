"""
Cloud / FastAPI Concurrency Stress Benchmark for CAL-CSNet Gatekeeper (Addition #5).

Exercises real concurrent HTTP clients (`C in {1, 4, 8, 16}`) against the live
FastAPI `server.app` ASGI server (via `uvicorn` on loopback) and separates:
  - **Regime A (Full Compile + 210-D Audit + EIP-712 Sign + Py-EVM Gate)** via `POST /api/audit`
    (exercising thread-safe per-call `solcx` compilation + `_PYEVM_TX_LOCK` nonce sequencing)
  - **Regime B (Pure ML Inference + Platt Calibration + EIP-712 Sign)** across `C` threads
    (isolating CPU inference & signing capacity without `solc` subprocess / Py-EVM serialization)

Reports throughput (`contracts/sec`), latency percentiles (`p50`, `p95`, `p99`, `mean` ms),
error rate (`0%` target), and memory footprint (`baseline_rss_mb`, `peak_rss_mb` via `psutil`).

Outputs:
  - `bc project/benchmarks/results/cloud_concurrency_results.csv`
  - `bc project/benchmarks/results/cloud_concurrency_results.json`
  - `bc project/benchmarks/results/cloud_concurrency_results.md`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import requests
import uvicorn

BENCHMARKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARKS_DIR.parent
CONTRACTS_DIR = PROJECT_DIR / "contracts"
RESULTS_DIR = BENCHMARKS_DIR / "results"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import server  # noqa: E402


CONCURRENCY_LEVELS = (1, 4, 8, 16)

CLEAN_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract CleanConcurrencyVault {
    uint256 public counter;
    function bump(uint256 x) external returns (uint256) {
        counter += x + 1;
        return counter;
    }
}
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_workload() -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = [("CleanConcurrencyVault.sol", CLEAN_VAULT_SRC)]
    vuln_dir = CONTRACTS_DIR / "vulnerable"
    if vuln_dir.exists():
        for p in sorted(vuln_dir.glob("*.sol"))[:4]:
            items.append((p.name, p.read_text(encoding="utf-8", errors="ignore")))
    hard_path = CONTRACTS_DIR / "hardened" / "ProductionTreasury_Hardened.sol"
    if hard_path.exists():
        items.append((hard_path.name, hard_path.read_text(encoding="utf-8", errors="ignore")))
    return items


def _pct_stats(latencies_ms: List[float], wall_sec: float, errors: int, total: int, rss_samples: List[float]) -> Dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([0.0])
    ok_count = len(latencies_ms)
    return {
        "requests": total,
        "succeeded": ok_count,
        "errors": errors,
        "error_rate_pct": round((errors / max(1, total)) * 100.0, 3),
        "wall_sec": round(wall_sec, 4),
        "throughput_contracts_per_sec": round(ok_count / max(wall_sec, 1e-6), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "baseline_rss_mb": round(float(rss_samples[0]), 2) if rss_samples else 0.0,
        "peak_rss_mb": round(float(max(rss_samples)), 2) if rss_samples else 0.0,
    }


def _sample_rss_loop(proc: psutil.Process, stop_evt: threading.Event, out_samples: List[float]) -> None:
    while not stop_evt.is_set():
        out_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))
        stop_evt.wait(0.05)


def run_http_full_audit_stress(
    base_url: str,
    workload: List[Tuple[str, str]],
    concurrency: int,
    total_requests: int,
    proc: psutil.Process,
) -> Dict[str, Any]:
    rss_samples: List[float] = [proc.memory_info().rss / (1024.0 * 1024.0)]
    stop_evt = threading.Event()
    sampler = threading.Thread(target=_sample_rss_loop, args=(proc, stop_evt, rss_samples), daemon=True)
    sampler.start()

    latencies: List[float] = []
    errors = 0
    local_sess = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(local_sess, "sess", None)
        if sess is None:
            sess = requests.Session()
            local_sess.sess = sess
        return sess

    def _one(req_idx: int) -> Tuple[bool, float]:
        fname, code = workload[req_idx % len(workload)]
        payload = {
            "filename": fname,
            "code": code,
            "enableScan": True,
            "enableSlitherEscalation": False,
        }
        t0 = time.perf_counter()
        try:
            resp = _get_session().post(f"{base_url}/api/audit", json=payload, timeout=60)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return False, dt_ms
            data = resp.json()
            if data.get("featureVectorDim") != 210 or not data.get("txHash", "").startswith("0x"):
                return False, dt_ms
            return True, dt_ms
        except Exception:
            return False, (time.perf_counter() - t0) * 1000.0

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one, i) for i in range(total_requests)]
        for fut in as_completed(futs):
            ok, dt = fut.result()
            if ok:
                latencies.append(dt)
            else:
                errors += 1
    wall_sec = time.perf_counter() - t_wall0
    stop_evt.set()
    sampler.join(timeout=1.0)
    rss_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))

    stats = _pct_stats(latencies, wall_sec, errors, total_requests, rss_samples)
    stats.update({"regime": "Full Compile + Audit + Py-EVM Gate", "concurrency": concurrency})
    return stats


def run_ml_sign_stress(
    precomputed_vectors: List[Tuple[str, np.ndarray, bytes]],
    concurrency: int,
    total_requests: int,
    proc: psutil.Process,
) -> Dict[str, Any]:
    rss_samples: List[float] = [proc.memory_info().rss / (1024.0 * 1024.0)]
    stop_evt = threading.Event()
    sampler = threading.Thread(target=_sample_rss_loop, args=(proc, stop_evt, rss_samples), daemon=True)
    sampler.start()

    latencies: List[float] = []
    errors = 0
    dummy_code = b"\x60\x00\x60\x00"

    def _one(req_idx: int) -> Tuple[bool, float]:
        _, x_vec, audit_hash = precomputed_vectors[req_idx % len(precomputed_vectors)]
        t0 = time.perf_counter()
        try:
            _, cal_probs, _, _, _, _ = server.run_ondevice_cal_csnet(x_vec)
            bitmask = 0
            for c, tau in enumerate(server.optimal_thresholds):
                if float(cal_probs[c]) >= float(tau):
                    bitmask |= 1 << c
            packed_probs = server._pack_probs(cal_probs)
            risk_score = int(max(0, min(1000, round(float(np.max(cal_probs)) * 1000.0))))
            server._sign_eip712_attestation(
                deployer_addr=server.deployer_account,
                creation_code=dummy_code,
                constructor_args=b"",
                audit_hash_bytes=audit_hash,
                is_safe=(bitmask == 0),
                bitmask=bitmask,
                risk_score=risk_score,
                packed_probs=packed_probs,
                reliability_mask=server.RELIABILITY_MASK,
                allow_delegate_call=False,
                nonce=req_idx + 1,
                deadline=2_000_000_000,
            )
            return True, (time.perf_counter() - t0) * 1000.0
        except Exception:
            return False, (time.perf_counter() - t0) * 1000.0

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one, i) for i in range(total_requests)]
        for fut in as_completed(futs):
            ok, dt = fut.result()
            if ok:
                latencies.append(dt)
            else:
                errors += 1
    wall_sec = time.perf_counter() - t_wall0
    stop_evt.set()
    sampler.join(timeout=1.0)
    rss_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))

    stats = _pct_stats(latencies, wall_sec, errors, total_requests, rss_samples)
    stats.update({"regime": "ML Inference + Platt Calib + EIP-712 Sign", "concurrency": concurrency})
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="FastAPI /api/audit Concurrency Stress Benchmark")
    parser.add_argument("--http-mult", type=int, default=2, help="Requests per HTTP concurrency level = max(16, C * http_mult)")
    parser.add_argument("--ml-reqs", type=int, default=64, help="Requests per ML+Sign concurrency level")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    workload = _load_workload()

    # Pre-extract 210-D vectors for Regime B (ML + Sign stress)
    precomputed: List[Tuple[str, np.ndarray, bytes]] = []
    for fname, code in workload:
        out = server.audit_source_with_210d_model(code, filename=fname)
        h = hashlib.sha256(f"{fname}:{code}".encode()).digest()
        precomputed.append((fname, out["X_vec"], h))

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    uvi_server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=uvi_server.run, daemon=True)
    srv_thread.start()

    # Wait for HTTP readiness
    for _ in range(100):
        try:
            r = requests.get(f"{base_url}/", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    # Warmup single HTTP audit
    requests.post(
        f"{base_url}/api/audit",
        json={"filename": workload[0][0], "code": workload[0][1], "enableSlitherEscalation": False},
        timeout=30,
    ).raise_for_status()

    rows: List[Dict[str, Any]] = []
    try:
        for c in CONCURRENCY_LEVELS:
            n_http = max(16, c * args.http_mult)
            print(f"[*] Stress-testing Full Compile+Audit+Gate at C={c} (N={n_http} requests)...")
            r_http = run_http_full_audit_stress(base_url, workload, c, n_http, proc)
            rows.append(r_http)
            print(
                f"    -> {r_http['throughput_contracts_per_sec']:.2f} contracts/s | "
                f"p50={r_http['p50_ms']}ms p95={r_http['p95_ms']}ms p99={r_http['p99_ms']}ms | "
                f"err={r_http['errors']}/{r_http['requests']} | peakRSS={r_http['peak_rss_mb']} MB"
            )

        for c in CONCURRENCY_LEVELS:
            n_ml = max(args.ml_reqs, c * 8)
            print(f"[*] Stress-testing Pure ML+Platt+Sign at C={c} (N={n_ml} requests)...")
            r_ml = run_ml_sign_stress(precomputed, c, n_ml, proc)
            rows.append(r_ml)
            print(
                f"    -> {r_ml['throughput_contracts_per_sec']:.2f} contracts/s | "
                f"p50={r_ml['p50_ms']}ms p95={r_ml['p95_ms']}ms p99={r_ml['p99_ms']}ms | "
                f"err={r_ml['errors']}/{r_ml['requests']} | peakRSS={r_ml['peak_rss_mb']} MB"
            )
    finally:
        uvi_server.should_exit = True
        srv_thread.join(timeout=3.0)

    csv_path = RESULTS_DIR / "cloud_concurrency_results.csv"
    fieldnames = [
        "regime", "concurrency", "requests", "succeeded", "errors", "error_rate_pct",
        "wall_sec", "throughput_contracts_per_sec", "mean_ms", "p50_ms", "p95_ms", "p99_ms",
        "baseline_rss_mb", "peak_rss_mb",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    json_path = RESULTS_DIR / "cloud_concurrency_results.json"
    json_path.write_text(json.dumps({"calibrator_type": server.CALIBRATOR_TYPE, "results": rows}, indent=2), encoding="utf-8")

    md_lines = [
        "# CAL-CSNet FastAPI Concurrency & Throughput Stress Benchmark",
        "",
        f"- **Calibrator Regime:** `{server.CALIBRATOR_TYPE}` | **Workload Size:** `{len(workload)}` contracts",
        "- **Thread-Safety Mechanisms:** Per-call `solcx.compile_standard(..., solc_version=...)` with `_SOLC_INSTALL_LOCK` + `_PYEVM_TX_LOCK` around Py-EVM nonce & `eth_send_transaction`.",
        "",
        "| Regime | Clients (C) | Requests (N) | Errors | Throughput (contracts/s) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Peak RSS (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['regime']} | {r['concurrency']} | {r['requests']} | {r['errors']} ({r['error_rate_pct']}%) | "
            f"**{r['throughput_contracts_per_sec']:.2f}** | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['peak_rss_mb']:.2f} |"
        )
    md_path = RESULTS_DIR / "cloud_concurrency_results.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    total_errors = sum(int(r["errors"]) for r in rows)
    assert total_errors == 0, f"Concurrency benchmark observed {total_errors} errors!"
    print(f"\n[OK] Saved concurrency stress results (0% errors) -> {csv_path}, {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
