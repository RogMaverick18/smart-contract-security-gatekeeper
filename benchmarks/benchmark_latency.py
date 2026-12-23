"""
6-Stage End-to-End Latency Benchmark for CAL-CSNet + EIP-712 + Py-EVM Gatekeeper.

Measures high-resolution `time.perf_counter()` wall-clock latency across external `.sol` manifests:
  Stage 1: `solc` Compilation (`solcx`)
  Stage 2: AST + ABI + EVM Opcode Disassembly + 210-D Scaling (`feature_extractor.py`)
  Stage 3: CAL-CSNet Ensemble CPU Inference (XGBoost + LightGBM + DeepResidualNet)
  Stage 4: Per-Class Platt / Isotonic Calibration + `tau*` Bitmask + `packedProbs` / `reliabilityMask`
  Stage 5: EIP-712 `AuditAttestation` Signing (`eth_account`)
  Stage 6: Py-EVM `SecureDeployerGuardian.deployContractIfSafe` Execution (`admit` & `DeploymentBlocked` revert)

Captures cold-start initialization + first-contract latency separately from warm steady-state
(`Median`, `Mean +/- Std`, `p95`, `p99` ms).

Usage:
  Smoke test:  python benchmark_latency.py --limit 5
  Full run:    python benchmark_latency.py
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore")

import eth_abi
import joblib
import numpy as np
import solcx
import torch
import torch.nn as nn
from eth_account import Account
from web3 import EthereumTesterProvider, Web3

ROOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent
CONTRACTS_DIR = PROJECT_DIR / "contracts"
DATASETS_DIR = ROOT_DIR / "datasets"
RESULTS_DIR = ROOT_DIR / "results"
BUNDLE_PATH = PROJECT_DIR / "model_weights" / "cal_csnet_ondevice.pkl"
WEIGHTS_JSON_PATH = PROJECT_DIR / "model_weights" / "cal_csnet_weights.json"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from feature_extractor import (  # noqa: E402
    DEFAULT_OPTIMIZER_ENABLED,
    DEFAULT_OPTIMIZER_RUNS,
    _apply_scaler,
    _compile_with_solcx,
    _extract_abi_metrics,
    _extract_ast_metrics,
    _extract_opcode_metrics,
    _sanitize_bytecode_bytes,
    _select_main_contract,
    _strip_comments_preserve_lines,
    extract_pragma,
)

MANIFEST_ORDER = [
    "smartbugs_curated",
    "solidifi_benchmark",
    "verismart_benchmarks",
    "esc_gnnsc",
    "not_so_smart_contracts",
]


class DeepResidualMultiLabelNet(nn.Module):
    def __init__(self, input_dim: int = 210, num_classes: int = 8, hidden_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h0 = self.in_proj(x)
        h1 = self.block1(h0) + h0
        h2 = self.block2(h1) + h1
        return self.head(h2)


def _default_abi_val(abi_type: str, components: list, default_addr: str):
    m_fixed = re.match(r"^(.*)\[(\d+)\]$", abi_type)
    if m_fixed:
        base_t, count = m_fixed.group(1), int(m_fixed.group(2))
        return [_default_abi_val(base_t, components, default_addr) for _ in range(count)]
    if abi_type.endswith("[]"):
        return []
    if abi_type == "tuple":
        return tuple(_default_abi_val(c["type"], c.get("components", []), default_addr) for c in components)
    if abi_type == "address":
        return default_addr
    if abi_type == "bool":
        return False
    if abi_type == "string":
        return ""
    if abi_type == "bytes":
        return b""
    if abi_type.startswith("bytes"):
        n = int(abi_type[5:]) if len(abi_type) > 5 else 32
        return b"\x00" * n
    if abi_type.startswith("uint") or abi_type.startswith("int"):
        return 0
    return 0


def _encode_default_ctor_args(abi: list, default_addr: str) -> bytes:
    ctor = next((item for item in abi if item.get("type") == "constructor"), None)
    if not ctor or not ctor.get("inputs"):
        return b""
    types_list, values_list = [], []
    for inp in ctor["inputs"]:
        t = inp["type"]
        types_list.append(t)
        values_list.append(_default_abi_val(t, inp.get("components", []), default_addr))
    try:
        return eth_abi.encode(types_list, values_list)
    except Exception:
        return b""


def _compute_stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0, "median_ms": "", "mean_ms": "", "std_ms": "", "p95_ms": "", "p99_ms": "", "min_ms": "", "max_ms": ""}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _load_external_contracts(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for ds_name in MANIFEST_ORDER:
        mpath = DATASETS_DIR / ds_name / "manifest.json"
        if not mpath.exists():
            continue
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for rec in manifest["contracts"]:
            sol_path = DATASETS_DIR / ds_name / rec["rel_path"]
            items.append({
                "dataset": ds_name,
                "contract_id": rec["contract_id"],
                "file_name": rec["file_name"],
                "sol_path": sol_path,
                "compiler_hint": rec.get("compiler_hint"),
            })
    if limit is not None and limit > 0:
        # Take round-robin / front slice up to limit
        items = items[:limit]
    return items


def main():
    parser = argparse.ArgumentParser(description="CAL-CSNet 6-Stage End-to-End Latency Benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of external contracts (e.g. 5 for smoke test)")
    parser.add_argument("--evm-sample", type=int, default=50, help="Number of compiled contracts for Py-EVM admit/revert tx timing")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Cold-Start Initialization Timing
    # =========================================================================
    t_init0 = time.perf_counter()
    t_b0 = time.perf_counter()
    bundle = joblib.load(BUNDLE_PATH)
    numeric_features: List[str] = list(bundle["numeric_features"])
    input_dim = int(bundle["input_dim"])
    targets = list(bundle["target_vulnerabilities"])
    scaler = bundle["scaler"]
    scaler_means = np.asarray(scaler.mean_, dtype=np.float32)
    xgb_models = bundle["xgb_models"]
    lgb_models = bundle["lgb_models"]
    calibrator_type = str(bundle.get("calibrator_type", "isotonic")).lower()
    platt_calibrators = bundle.get("platt_calibrators")
    isotonic_calibrators = bundle.get("isotonic_calibrators")
    taus = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)
    for m in xgb_models:
        try:
            m.set_params(device="cpu")
        except Exception:
            pass
    deep_net = DeepResidualMultiLabelNet(input_dim, len(targets)).to("cpu")
    deep_net.load_state_dict(bundle["deep_net_state_dict"])
    deep_net.eval()
    cold_model_load_ms = (time.perf_counter() - t_b0) * 1000.0

    # Reliability mask (DIVE 210-D PR-AUC >= 0.80)
    reliability_mask = 0b10001111
    if WEIGHTS_JSON_PATH.exists():
        try:
            pr_map = json.loads(WEIGHTS_JSON_PATH.read_text(encoding="utf-8")).get("performance_pr_auc", {})
            m_val = 0
            for idx, cls_name in enumerate(targets):
                if float(pr_map.get(cls_name, 0.0)) >= 0.80:
                    m_val |= 1 << idx
            if m_val > 0:
                reliability_mask = m_val
        except Exception:
            pass

    # Compile & deploy Gatekeeper on Py-EVM
    t_evm_init0 = time.perf_counter()
    solcx.install_solc("0.8.20")
    compiled_gate = solcx.compile_files(
        [
            str(CONTRACTS_DIR / "VulnerabilityRegistry.sol"),
            str(CONTRACTS_DIR / "SecureDeployerGuardian.sol"),
            str(CONTRACTS_DIR / "gatekeeper" / "MockDeFiLendingPool.sol"),
        ],
        output_values=["abi", "bin"],
        solc_version="0.8.20",
        optimize=True,
        optimize_runs=200,
        via_ir=True,
        allow_paths=str(CONTRACTS_DIR),
    )

    def _get_entry(name: str):
        for k, v in compiled_gate.items():
            if k.endswith(f":{name}"):
                return v
        raise KeyError(name)

    w3 = Web3(EthereumTesterProvider())
    owner_acct = w3.eth.accounts[0]
    deployer_acct = w3.eth.accounts[1]
    oracle_signer = Account.create("cal_csnet_latency_oracle_v1")

    reg_spec = _get_entry("VulnerabilityRegistry")
    grd_spec = _get_entry("SecureDeployerGuardian")
    reg_addr = w3.eth.wait_for_transaction_receipt(
        w3.eth.contract(abi=reg_spec["abi"], bytecode=reg_spec["bin"]).constructor().transact({"from": owner_acct})
    )["contractAddress"]
    registry = w3.eth.contract(address=reg_addr, abi=reg_spec["abi"])

    grd_addr = w3.eth.wait_for_transaction_receipt(
        w3.eth.contract(abi=grd_spec["abi"], bytecode=grd_spec["bin"]).constructor(reg_addr, 1).transact({"from": owner_acct})
    )["contractAddress"]
    guardian = w3.eth.contract(address=grd_addr, abi=grd_spec["abi"])

    registry.functions.setOracleAuthorization(grd_addr, True).transact({"from": owner_acct})
    registry.functions.setOracleAuthorization(oracle_signer.address, True).transact({"from": owner_acct})
    chain_id = int(w3.eth.chain_id)

    # Deployable Small / Medium / Large sample vaults for Stage 6a Admit latency (L11b)
    def _build_clean_tier_bin(tier_name: str, n_ops: int) -> bytes:
        lines = [
            "// SPDX-License-Identifier: MIT",
            "pragma solidity ^0.8.20;",
            f"contract CleanLatency{tier_name} {{",
            "    uint256 public checksum;",
        ]
        for j in range(n_ops):
            lines.append(f"    function op{j}(uint256 x) external returns (uint256) {{ checksum = x + {j + 1}; return checksum; }}")
        lines.append("}")
        comp_t = solcx.compile_source(
            "\n".join(lines), output_values=["bin"], solc_version="0.8.20", optimize=True, optimize_runs=200
        )
        return bytes.fromhex(comp_t[f"<stdin>:CleanLatency{tier_name}"]["bin"])

    tier_admit_bins = {
        "Small": _build_clean_tier_bin("Small", 17),
        "Medium": _build_clean_tier_bin("Medium", 105),
        "Large": _build_clean_tier_bin("Large", 361),
    }
    clean_sample_bin = tier_admit_bins["Small"]
    cold_evm_init_ms = (time.perf_counter() - t_evm_init0) * 1000.0
    cold_total_init_ms = (time.perf_counter() - t_init0) * 1000.0

    # EIP-712 schema setup
    eip712_domain = {
        "name": "CAL-CSNet SecureDeployerGuardian",
        "version": "1",
        "chainId": chain_id,
        "verifyingContract": Web3.to_checksum_address(grd_addr),
    }
    eip712_types = {
        "AuditAttestation": [
            {"name": "deployer", "type": "address"},
            {"name": "initCodeHash", "type": "bytes32"},
            {"name": "auditHash", "type": "bytes32"},
            {"name": "isSafe", "type": "bool"},
            {"name": "vulnerabilityBitmask", "type": "uint8"},
            {"name": "riskScore", "type": "uint16"},
            {"name": "packedProbs", "type": "uint64"},
            {"name": "reliabilityMask", "type": "uint8"},
            {"name": "allowDelegateCall", "type": "bool"},
            {"name": "scanOpcodes", "type": "bool"},
            {"name": "nonce", "type": "uint256"},
            {"name": "deadline", "type": "uint256"},
        ],
    }

    def run_pyevm_tx(creation_code: bytes, ctor_args: bytes, audit_hash: bytes, is_safe: bool, bitmask: int, risk_score: int, packed_probs: int):
        latest_ts = int(w3.eth.get_block("latest")["timestamp"])
        deadline = latest_ts + 3600
        nonce = int(guardian.functions.nonces(deployer_acct).call())
        msg = {
            "deployer": Web3.to_checksum_address(deployer_acct),
            "initCodeHash": Web3.keccak(creation_code + ctor_args),
            "auditHash": audit_hash,
            "isSafe": bool(is_safe),
            "vulnerabilityBitmask": int(bitmask),
            "riskScore": int(risk_score),
            "packedProbs": int(packed_probs),
            "reliabilityMask": int(reliability_mask),
            "allowDelegateCall": False,
            "scanOpcodes": True,
            "nonce": nonce,
            "deadline": deadline,
        }
        signed = Account.sign_typed_data(oracle_signer.key, eip712_domain, eip712_types, msg)
        calldata = guardian.encode_abi(
            "deployContractIfSafe",
            args=[
                creation_code, ctor_args, audit_hash, bool(is_safe), int(bitmask),
                int(risk_score), int(packed_probs), int(reliability_mask), False,
                deadline,
                [int(signed.v)],
                [signed.r.to_bytes(32, "big")],
                [signed.s.to_bytes(32, "big")],
            ],
        )
        t_tx0 = time.perf_counter()
        tx_hash = w3.eth.send_transaction({"from": deployer_acct, "to": grd_addr, "data": calldata, "gas": 12_000_000})
        rcpt = w3.eth.wait_for_transaction_receipt(tx_hash)
        tx_ms = (time.perf_counter() - t_tx0) * 1000.0
        return tx_ms, int(rcpt["status"]), int(rcpt["gasUsed"])

    # =========================================================================
    # Load Contracts & Run 6-Stage Benchmark
    # =========================================================================
    contracts = _load_external_contracts(limit=args.limit)
    print(f"[*] Benchmarking {len(contracts)} external contracts (cold init={cold_total_init_ms:.1f} ms)...")

    per_contract_rows: List[Dict[str, Any]] = []
    cold_first_row: Optional[Dict[str, Any]] = None

    # Warmup Py-EVM once before steady-state EVM timing
    run_pyevm_tx(clean_sample_bin, b"", Web3.keccak(text="warmup"), True, 0, 10, 0)

    compiled_count = 0
    failed_count = 0
    evm_sample_records: List[Dict[str, Any]] = []

    for idx, item in enumerate(contracts):
        sol_path = item["sol_path"]
        source = sol_path.read_text(encoding="utf-8", errors="ignore")
        code_only, total_lines, n_lines, n_sloc, comment_lines = _strip_comments_preserve_lines(source)

        # Stage 1: solc compilation
        t1_0 = time.perf_counter()
        compile_ok, compile_mode, solc_ver, std_out, err_msg = _compile_with_solcx(
            sol_path,
            source,
            code_only,
            optimizer_enabled=DEFAULT_OPTIMIZER_ENABLED,
            optimizer_runs=DEFAULT_OPTIMIZER_RUNS,
            auto_install=False,
            compiler_hint=item["compiler_hint"],
        )
        t1_ms = (time.perf_counter() - t1_0) * 1000.0

        if not compile_ok or std_out is None:
            failed_count += 1
            continue

        # Stage 2: AST + ABI + Opcode disassembly + 210-D scaling
        t2_0 = time.perf_counter()
        feat_map = {col: float(scaler_means[i]) for i, col in enumerate(numeric_features)}
        feat_map["Lines"] = float(total_lines)
        feat_map["nLines"] = float(n_lines)
        feat_map["nSLOC"] = float(n_sloc)
        feat_map["Comment Lines"] = float(comment_lines)
        feat_map["OptimizationUsed"] = 1.0 if DEFAULT_OPTIMIZER_ENABLED else 0.0
        feat_map["Runs"] = float(DEFAULT_OPTIMIZER_RUNS)

        unit_name = sol_path.name
        sources_out = std_out.get("sources") or {}
        ast_root = (sources_out.get(unit_name) or {}).get("ast")
        if ast_root is None and sources_out:
            ast_root = next(iter(sources_out.values())).get("ast")
        if ast_root:
            feat_map.update(_extract_ast_metrics(ast_root))

        contracts_out = (std_out.get("contracts") or {}).get(unit_name) or {}
        if not contracts_out and std_out.get("contracts"):
            contracts_out = next(iter(std_out["contracts"].values()))
        main_name, main_obj = _select_main_contract(contracts_out, sol_path.stem)

        abi = list((main_obj or {}).get("abi") or [])
        if main_obj is not None:
            feat_map.update(_extract_abi_metrics(abi))
            bc_hex = ((main_obj.get("evm") or {}).get("bytecode") or {}).get("object", "") or ""
            if bc_hex:
                op_feats, _ = _extract_opcode_metrics(bc_hex, numeric_features)
                feat_map.update(op_feats)
                if op_feats.get("SELFDESTRUCT_Distribution", 0.0) > 0:
                    feat_map["Has Destroyable Contracts"] = 1.0
        else:
            bc_hex = ""

        x_raw = np.array([feat_map.get(col, 0.0) for col in numeric_features], dtype=np.float32)
        x_scaled = _apply_scaler(x_raw, scaler).reshape(1, -1)
        t2_ms = (time.perf_counter() - t2_0) * 1000.0

        # Stage 3: CAL-CSNet Ensemble CPU Inference
        t3_0 = time.perf_counter()
        p_xgb = np.column_stack([m.predict_proba(x_scaled)[:, 1] for m in xgb_models])
        p_lgb = np.column_stack([m.predict_proba(x_scaled)[:, 1] for m in lgb_models])
        with torch.no_grad():
            logits_deep = deep_net(torch.tensor(x_scaled, dtype=torch.float32)).numpy()
            p_deep = 1.0 / (1.0 + np.exp(-logits_deep))
        raw_ens = (0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_deep)[0]
        t3_ms = (time.perf_counter() - t3_0) * 1000.0

        # Stage 4: Platt/Isotonic Calibration + tau* Bitmask + packedProbs/reliabilityMask
        t4_0 = time.perf_counter()
        cal_probs = np.empty(len(targets), dtype=np.float64)
        clipped_ens = np.clip(raw_ens, 1e-6, 1.0 - 1e-6)
        logits_ens = np.log(clipped_ens / (1.0 - clipped_ens))
        bitmask = 0
        packed_probs = 0
        for c in range(len(targets)):
            if calibrator_type == "platt" and platt_calibrators is not None:
                cal_c = platt_calibrators[c]
                cp = float(cal_c.predict_proba([[logits_ens[c]]])[0, 1]) if hasattr(cal_c, "coef_") else float(raw_ens[c])
            elif isotonic_calibrators is not None:
                cp = float(isotonic_calibrators[c].predict([raw_ens[c]])[0])
            else:
                cp = float(raw_ens[c])
            cp = float(np.clip(cp, 0.0, 1.0))
            cal_probs[c] = cp
            if cp >= taus[c]:
                bitmask |= 1 << c
            q = max(0, min(255, int(round(cp * 255.0))))
            packed_probs |= q << (c * 8)
        risk_score = int(max(0, min(1000, round(float(np.max(cal_probs)) * 1000.0))))
        is_safe = (bitmask == 0)
        t4_ms = (time.perf_counter() - t4_0) * 1000.0

        # Stage 5: EIP-712 AuditAttestation Signing
        creation_bytes = _sanitize_bytecode_bytes(bc_hex) if bc_hex else b""
        ctor_args = _encode_default_ctor_args(abi, owner_acct) if bc_hex else b""
        audit_hash = hashlib.sha256(f"{item['contract_id']}:{bitmask}".encode()).digest()
        t5_0 = time.perf_counter()
        _ = Account.sign_typed_data(
            oracle_signer.key,
            eip712_domain,
            eip712_types,
            {
                "deployer": Web3.to_checksum_address(deployer_acct),
                "initCodeHash": Web3.keccak(creation_bytes + ctor_args),
                "auditHash": audit_hash,
                "isSafe": bool(is_safe),
                "vulnerabilityBitmask": int(bitmask),
                "riskScore": int(risk_score),
                "packedProbs": int(packed_probs),
                "reliabilityMask": int(reliability_mask),
                "allowDelegateCall": False,
                "scanOpcodes": True,
                "nonce": compiled_count + 1,
                "deadline": 2_000_000_000,
            },
        )
        t5_ms = (time.perf_counter() - t5_0) * 1000.0

        compiled_count += 1
        offchain_total_ms = t1_ms + t2_ms + t3_ms + t4_ms + t5_ms
        ml_only_ms = t2_ms + t3_ms + t4_ms

        row = {
            "idx": compiled_count,
            "is_warmup": compiled_count == 1,
            "dataset": item["dataset"],
            "contract_id": item["contract_id"],
            "solc_version": solc_ver or "",
            "has_bytecode": bool(bc_hex),
            "creation_bytes": len(creation_bytes),
            "stage1_solc_compile_ms": round(t1_ms, 4),
            "stage2_ast_abi_opcode_scale_ms": round(t2_ms, 4),
            "stage3_ensemble_inference_ms": round(t3_ms, 4),
            "stage4_calibration_bitmask_pack_ms": round(t4_ms, 4),
            "stage5_eip712_sign_ms": round(t5_ms, 4),
            "ml_only_ms": round(ml_only_ms, 4),
            "offchain_total_ms": round(offchain_total_ms, 4),
        }

        if compiled_count == 1:
            cold_first_row = row
        else:
            per_contract_rows.append(row)

        if bc_hex and len(creation_bytes) > 0 and compiled_count > 1:
            evm_sample_records.append({
                "dataset": item["dataset"],
                "contract_id": item["contract_id"],
                "creation_bytes": creation_bytes,
                "ctor_args": ctor_args,
                "audit_hash": audit_hash,
                "risk_score": risk_score,
                "packed_probs": packed_probs,
            })

    # Balanced stratified subsample up to `args.evm_sample` across datasets
    if len(evm_sample_records) > args.evm_sample:
        by_ds: Dict[str, List[Dict[str, Any]]] = {}
        for r in evm_sample_records:
            by_ds.setdefault(r["dataset"], []).append(r)
        picked: List[Dict[str, Any]] = []
        round_idx = 0
        while len(picked) < args.evm_sample:
            added = False
            for ds_key in MANIFEST_ORDER:
                ds_list = by_ds.get(ds_key, [])
                if round_idx < len(ds_list):
                    picked.append(ds_list[round_idx])
                    added = True
                    if len(picked) >= args.evm_sample:
                        break
            if not added:
                break
            round_idx += 1
        evm_sample_records = picked

    # Stage 6: Py-EVM deployContractIfSafe timing (Small/Medium/Large Admit vs DeploymentBlocked Revert)
    pyevm_admit_ms: List[float] = []
    pyevm_admit_by_tier: Dict[str, List[float]] = {"Small": [], "Medium": [], "Large": []}
    pyevm_revert_ms: List[float] = []
    tier_cycle = ["Small", "Medium", "Large"]
    for idx_rec, rec in enumerate(evm_sample_records):
        # 6b. Revert path (DeploymentBlocked: bitmask=0x01, isSafe=False) on actual external bytecode
        ms_rev, st_rev, gas_rev = run_pyevm_tx(
            rec["creation_bytes"], rec["ctor_args"], rec["audit_hash"], False, 0x01, rec["risk_score"], rec["packed_probs"]
        )
        assert st_rev == 0 and gas_rev >= 21_000
        pyevm_revert_ms.append(ms_rev)

        # 6a. Admit path rotated across Small (~983 B), Medium (~5 KB), Large (~16.4 KB) deployable tiers (L11b)
        t_name = tier_cycle[idx_rec % len(tier_cycle)]
        ms_adm, st_adm, gas_adm = run_pyevm_tx(
            tier_admit_bins[t_name], b"", rec["audit_hash"], True, 0, 15, rec["packed_probs"]
        )
        assert st_adm == 1 and gas_adm >= 21_000
        pyevm_admit_by_tier[t_name].append(ms_adm)
        pyevm_admit_ms.append(ms_adm)

    # Save per-contract raw CSV
    per_contract_csv = RESULTS_DIR / "latency_benchmark_per_contract.csv"
    all_raw = ([cold_first_row] if cold_first_row else []) + per_contract_rows
    if all_raw:
        with open(per_contract_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_raw[0].keys()))
            writer.writeheader()
            writer.writerows(all_raw)

    # Aggregate warm steady-state summary table
    stage_specs = [
        ("Stage 1: solc Compilation (solcx)", [r["stage1_solc_compile_ms"] for r in per_contract_rows]),
        ("Stage 2: AST + ABI + Opcodes + 210-D Scaling", [r["stage2_ast_abi_opcode_scale_ms"] for r in per_contract_rows]),
        ("Stage 3: CAL-CSNet Ensemble CPU Inference", [r["stage3_ensemble_inference_ms"] for r in per_contract_rows]),
        (f"Stage 4: {calibrator_type.title()} Calib + tau* + Bitmask Pack", [r["stage4_calibration_bitmask_pack_ms"] for r in per_contract_rows]),
        ("Stage 5: EIP-712 AuditAttestation Sign", [r["stage5_eip712_sign_ms"] for r in per_contract_rows]),
        ("Subtotal: ML-Only (Stages 2+3+4)", [r["ml_only_ms"] for r in per_contract_rows]),
        ("Subtotal: Off-Chain Audit Total (Stages 1-5)", [r["offchain_total_ms"] for r in per_contract_rows]),
        ("Stage 6a: Py-EVM Guardian Admit Tx (All Tiers)", pyevm_admit_ms),
        (f"Stage 6a-Small: Py-EVM Admit ({len(tier_admit_bins['Small'])} B)", pyevm_admit_by_tier["Small"]),
        (f"Stage 6a-Medium: Py-EVM Admit ({len(tier_admit_bins['Medium'])} B)", pyevm_admit_by_tier["Medium"]),
        (f"Stage 6a-Large: Py-EVM Admit ({len(tier_admit_bins['Large'])} B)", pyevm_admit_by_tier["Large"]),
        ("Stage 6b: Py-EVM DeploymentBlocked Revert Tx (status=0)", pyevm_revert_ms),
    ]

    summary_rows = []
    for label, vals in stage_specs:
        st = _compute_stats(vals)
        summary_rows.append({"stage": label, **st})

    summary_csv = RESULTS_DIR / "latency_benchmark_results.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# CAL-CSNet 6-Stage End-to-End Latency Benchmark Results",
        "",
        f"- **Compiled External Contracts Measured:** `{compiled_count}` total (`1` warmup excluded + `{len(per_contract_rows)}` warm steady-state; `{failed_count}` uncompilable skipped)",
        f"- **Py-EVM Transaction Sample:** `{len(evm_sample_records)}` contracts (`Admit` across synthetic deployable Small/Medium/Large tiers vs. `DeploymentBlocked` revert on real external bytecode)",
        f"- **Calibrator Regime:** `{calibrator_type}` (`Stage 6a` rotates Small `{len(tier_admit_bins['Small'])} B`, Medium `{len(tier_admit_bins['Medium'])} B`, Large `{len(tier_admit_bins['Large'])} B` deployable contracts so external constructor assumptions never skew `status=1` admit timings)",
        f"- **Cold-Start Initialization:** Model bundle + CPU init = `{cold_model_load_ms:.2f} ms` | Gatekeeper compile + Py-EVM setup = `{cold_evm_init_ms:.2f} ms` | Total = `{cold_total_init_ms:.2f} ms`",
    ]
    if cold_first_row:
        md_lines.append(
            f"- **Cold First Contract (`{cold_first_row['contract_id']}`):** Off-chain total = `{cold_first_row['offchain_total_ms']:.2f} ms` "
            f"(solc `{cold_first_row['stage1_solc_compile_ms']:.2f}`, extract `{cold_first_row['stage2_ast_abi_opcode_scale_ms']:.2f}`, "
            f"infer `{cold_first_row['stage3_ensemble_inference_ms']:.2f}`, calib `{cold_first_row['stage4_calibration_bitmask_pack_ms']:.2f}`, "
            f"EIP-712 `{cold_first_row['stage5_eip712_sign_ms']:.2f}`)"
        )
    md_lines += [
        "",
        "## Warm Steady-State Latency Breakdown (ms)",
        "",
        "| Pipeline Stage | N | Median (ms) | Mean ± Std (ms) | p95 (ms) | p99 (ms) | Min / Max (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sr in summary_rows:
        if sr["n"] == 0:
            md_lines.append(f"| {sr['stage']} | 0 | — | — | — | — | — |")
        else:
            md_lines.append(
                f"| {sr['stage']} | {sr['n']} | {sr['median_ms']} | {sr['mean_ms']} ± {sr['std_ms']} | "
                f"{sr['p95_ms']} | {sr['p99_ms']} | {sr['min_ms']} / {sr['max_ms']} |"
            )

    md_path = RESULTS_DIR / "latency_benchmark_results.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[OK] Saved {summary_csv}, {per_contract_csv}, and {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
