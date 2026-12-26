"""
Live L2 Testnet Deployment & 5-Transaction Validation Script for CAL-CSNet.

Compiles the EXACT frozen Solidity 0.8.20 gatekeeper contracts (`via_ir=True`,
`optimize=True`, `optimize_runs=200` — zero Solidity edits), deploys them to a
live L2 testnet (Arbitrum Sepolia, Base Sepolia, or Optimism Sepolia), and
executes 5 real on-chain validation transactions using a real 2-of-3 EIP-712
multi-oracle quorum (3 fresh ephemeral off-chain signing EOAs; 1 funded testnet
wallet pays gas):

  Tx 1: Admit MinimalCounter (deployContractIfSafe, status=1) + DeFi approve check
  Tx 2: Revert BombVault 0xFF SELFDESTRUCT (Yul calldata scan, status=0)
  Tx 3: Revert XOR-Obfuscated 0xFF post-CREATE (extcodecopy scan, status=0)
  Tx 4: revokeAuditWithQuorum (2-of-3 EIP-712 RevokeAttestation, status=1)
  Tx 5: MockDeFiLendingPool.integrateProtocolVault rejection (status=0)

Captures real RPC confirmation latency, L2 execution gas, Arbitrum `gasUsedForL1`
or OP-Stack `l1Fee`/`l1GasUsed`, USD cost (@ ETH_USD_REF, default $2,500), and
block-explorer URLs into:
  - `bc project/benchmarks/results/l2_testnet_validation.json`
  - `bc project/benchmarks/results/l2_testnet_validation.md`

Usage:
  python benchmarks/deploy_l2_testnet.py --dry-run-local   # Verify on Py-EVM (0 ETH)
  python benchmarks/deploy_l2_testnet.py                   # Broadcast using .env / env vars
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import solcx
from eth_account import Account
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.logs import DISCARD
from web3.providers.eth_tester import EthereumTesterProvider


BENCHMARKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARKS_DIR.parent
CONTRACTS_DIR = PROJECT_DIR / "contracts"
GATEKEEPER_DIR = CONTRACTS_DIR / "gatekeeper"
RESULTS_DIR = BENCHMARKS_DIR / "results"
MINIMAL_COUNTER_PATH = BENCHMARKS_DIR / "contracts" / "benign_suite" / "01_MinimalCounter.sol"

EXPLORERS = {
    421614: ("Arbitrum Sepolia", "https://sepolia.arbiscan.io"),
    84532: ("Base Sepolia", "https://sepolia.basescan.org"),
    11155420: ("Optimism Sepolia", "https://sepolia-optimism.etherscan.io"),
    11155111: ("Ethereum Sepolia", "https://sepolia.etherscan.io"),
}

BOMB_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract BombVault {
    function boom(address payable to) external {
        selfdestruct(to);
    }
}
"""

# Constructor: PUSH1 0x55; PUSH1 0xAA; XOR; PUSH1 0; MSTORE8; PUSH1 1; PUSH1 0; RETURN
# Synthesizes runtime [0xFF] without 0xFF appearing anywhere in creationCode!
XOR_INIT_FF = bytes.fromhex("605560aa1860005360016000f3")


def _load_dotenv(env_path: Path) -> None:
    """Minimal stdlib .env loader (does not overwrite already-set env vars)."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _parse_int_field(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return int(val, 16) if val.startswith("0x") else int(val)
    try:
        return int(val)
    except Exception:
        return None


def _error_selector(sig: str) -> bytes:
    return Web3.keccak(text=sig)[:4]


def _extract_revert_hex(exc: Exception) -> str:
    data_attr = getattr(exc, "data", None)
    if isinstance(data_attr, str) and data_attr.startswith("0x"):
        return data_attr
    for arg in getattr(exc, "args", ()):
        if isinstance(arg, dict) and isinstance(arg.get("data"), str):
            return arg["data"]
        if isinstance(arg, bytes):
            return "0x" + arg.hex()
        if isinstance(arg, str) and "0x" in arg:
            idx = arg.find("0x")
            hex_part = "".join(c for c in arg[idx + 2 :] if c in "0123456789abcdefABCDEF")
            if len(hex_part) >= 8:
                return "0x" + hex_part
    return ""


def _compile_frozen_contracts() -> Tuple[dict, dict, dict, dict, dict]:
    solcx.set_solc_version("0.8.20")
    compiled = solcx.compile_files(
        [
            str(CONTRACTS_DIR / "VulnerabilityRegistry.sol"),
            str(CONTRACTS_DIR / "SecureDeployerGuardian.sol"),
            str(GATEKEEPER_DIR / "MockDeFiLendingPool.sol"),
        ],
        output_values=["abi", "bin"],
        solc_version="0.8.20",
        optimize=True,
        optimize_runs=200,
        via_ir=True,
        allow_paths=str(CONTRACTS_DIR),
    )

    def _get(rel: str, cname: str) -> dict:
        for k, v in compiled.items():
            if k.endswith(f":{cname}") and rel.replace("\\", "/") in k.replace("\\", "/"):
                return v
        raise KeyError(f"Missing compiled artifact for {rel}:{cname}")

    reg_art = _get("contracts/VulnerabilityRegistry.sol", "VulnerabilityRegistry")
    guard_art = _get("contracts/SecureDeployerGuardian.sol", "SecureDeployerGuardian")
    pool_art = _get("contracts/gatekeeper/MockDeFiLendingPool.sol", "MockDeFiLendingPool")

    clean_src = MINIMAL_COUNTER_PATH.read_text(encoding="utf-8")
    clean_out = solcx.compile_source(clean_src, output_values=["abi", "bin"], solc_version="0.8.20", optimize=True, optimize_runs=200)
    clean_art = clean_out["<stdin>:MinimalCounter"]

    bomb_out = solcx.compile_source(BOMB_VAULT_SRC, output_values=["abi", "bin"], solc_version="0.8.20", optimize=True, optimize_runs=200)
    bomb_art = bomb_out["<stdin>:BombVault"]
    return reg_art, guard_art, pool_art, clean_art, bomb_art


def _sign_attestation(
    oracle_acct: Account,
    chain_id: int,
    guardian_addr: str,
    deployer_addr: str,
    init_code_hash: bytes,
    audit_hash: bytes,
    is_safe: bool,
    vuln_bitmask: int,
    risk_score: int,
    packed_probs: int,
    reliability_mask: int,
    allow_delegate_call: bool,
    nonce: int,
    deadline: int,
    scan_opcodes: bool = True,
) -> Tuple[int, bytes, bytes]:
    typed = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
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
        },
        "primaryType": "AuditAttestation",
        "domain": {
            "name": "CAL-CSNet SecureDeployerGuardian",
            "version": "1",
            "chainId": chain_id,
            "verifyingContract": guardian_addr,
        },
        "message": {
            "deployer": deployer_addr,
            "initCodeHash": init_code_hash,
            "auditHash": audit_hash,
            "isSafe": is_safe,
            "vulnerabilityBitmask": vuln_bitmask,
            "riskScore": risk_score,
            "packedProbs": packed_probs,
            "reliabilityMask": reliability_mask,
            "allowDelegateCall": allow_delegate_call,
            "scanOpcodes": scan_opcodes,
            "nonce": nonce,
            "deadline": deadline,
        },
    }
    signed = oracle_acct.sign_typed_data(full_message=typed)
    return signed.v, signed.r.to_bytes(32, "big"), signed.s.to_bytes(32, "big")


def _sign_revoke(
    oracle_acct: Account,
    chain_id: int,
    guardian_addr: str,
    target_addr: str,
    reason_hash: bytes,
    nonce: int,
    deadline: int,
) -> Tuple[int, bytes, bytes]:
    typed = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "RevokeAttestation": [
                {"name": "target", "type": "address"},
                {"name": "reasonHash", "type": "bytes32"},
                {"name": "nonce", "type": "uint256"},
                {"name": "deadline", "type": "uint256"},
            ],
        },
        "primaryType": "RevokeAttestation",
        "domain": {
            "name": "CAL-CSNet SecureDeployerGuardian",
            "version": "1",
            "chainId": chain_id,
            "verifyingContract": guardian_addr,
        },
        "message": {
            "target": target_addr,
            "reasonHash": reason_hash,
            "nonce": nonce,
            "deadline": deadline,
        },
    }
    signed = oracle_acct.sign_typed_data(full_message=typed)
    return signed.v, signed.r.to_bytes(32, "big"), signed.s.to_bytes(32, "big")


def _collect_sorted(signers: List[Account], sign_fn: Callable[[Account], Tuple[int, bytes, bytes]]):
    ordered = sorted(signers, key=lambda a: int(a.address, 16))
    vs, rs, ss = [], [], []
    for acct in ordered:
        v, r, s = sign_fn(acct)
        vs.append(v)
        rs.append(r)
        ss.append(s)
    return vs, rs, ss, [a.address for a in ordered]


def _fee_fields(w3: Web3, is_local: bool) -> Dict[str, int]:
    if is_local:
        return {"gasPrice": int(w3.eth.gas_price)}
    try:
        latest = w3.eth.get_block("latest")
        base_fee = latest.get("baseFeePerGas")
        if base_fee is not None:
            try:
                tip = int(w3.eth.max_priority_fee)
            except Exception:
                tip = int(0.01 * 1e9)  # 0.01 Gwei fallback on Arbitrum/Base L2
            tip = max(tip, 1_000_000)  # >= 0.001 Gwei
            return {
                "maxPriorityFeePerGas": tip,
                "maxFeePerGas": int(base_fee * 2 + tip),
            }
    except Exception:
        pass
    return {"gasPrice": int(w3.eth.gas_price)}


def _extract_fee_metrics(receipt: Any, eth_usd: float) -> Dict[str, Any]:
    gas_used = int(receipt["gasUsed"])
    eff_price = _parse_int_field(receipt.get("effectiveGasPrice")) or 0
    l2_fee_wei = gas_used * eff_price

    # Arbitrum Nitro receipt field (`gasUsedForL1` included inside `gasUsed`)
    arb_l1_gas = _parse_int_field(receipt.get("gasUsedForL1"))
    # OP-Stack (Base / Optimism) receipt fields (`l1Fee` in wei added ON TOP of `l2_fee_wei`)
    op_l1_fee_wei = _parse_int_field(receipt.get("l1Fee"))
    op_l1_gas = _parse_int_field(receipt.get("l1GasUsed"))

    if op_l1_fee_wei is not None:
        total_fee_wei = l2_fee_wei + op_l1_fee_wei
        l2_exec_gas = gas_used
        l1_da_gas = op_l1_gas
        l1_fee_eth = op_l1_fee_wei / 1e18
        fee_model = "op_stack_l1Fee"
    elif arb_l1_gas is not None:
        total_fee_wei = l2_fee_wei
        l2_exec_gas = max(0, gas_used - arb_l1_gas)
        l1_da_gas = arb_l1_gas
        l1_fee_eth = (arb_l1_gas * eff_price) / 1e18
        fee_model = "arbitrum_gasUsedForL1"
    else:
        total_fee_wei = l2_fee_wei
        l2_exec_gas = gas_used
        l1_da_gas = None
        l1_fee_eth = None
        fee_model = "evm_standard"

    total_fee_eth = total_fee_wei / 1e18
    return {
        "gas_used": gas_used,
        "l2_exec_gas": l2_exec_gas,
        "l1_da_gas": l1_da_gas,
        "effective_gas_price_gwei": round(eff_price / 1e9, 6),
        "l1_fee_eth": round(l1_fee_eth, 10) if l1_fee_eth is not None else None,
        "total_fee_eth": round(total_fee_eth, 10),
        "total_usd_ref": round(total_fee_eth * eth_usd, 6),
        "fee_model": fee_model,
    }


def _send_tx(
    w3: Web3,
    sender_addr: str,
    sender_key: Optional[str],
    tx_build: Any,
    gas_limit: Optional[int],
    is_local: bool,
    chain_id: int,
    label: str,
    eth_usd: float,
    expect_status: int = 1,
    explorer_base: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    nonce = int(w3.eth.get_transaction_count(sender_addr, "pending"))
    fees = _fee_fields(w3, is_local=is_local)
    tx_params: Dict[str, Any] = {
        "from": sender_addr,
        "nonce": nonce,
        "chainId": chain_id,
        **fees,
    }
    if gas_limit is not None:
        tx_params["gas"] = gas_limit
    else:
        est = int(tx_build.estimate_gas({"from": sender_addr}))
        tx_params["gas"] = int(est * 1.25) + 25_000

    t0 = time.perf_counter()
    if is_local:
        tx_dict = tx_build.build_transaction(tx_params)
        tx_hash = w3.eth.send_transaction({k: v for k, v in tx_dict.items() if k != "chainId"})
    else:
        assert sender_key is not None
        tx_dict = tx_build.build_transaction(tx_params)
        signed = Account.sign_transaction(tx_dict, sender_key)
        tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    rcpt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
    confirm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    status = int(rcpt["status"])
    assert status == expect_status, f"[{label}] Expected receipt status={expect_status}, got {status} (tx={tx_hash.hex()})"
    tx_hex = tx_hash.hex()
    if not tx_hex.startswith("0x"):
        tx_hex = "0x" + tx_hex

    fee_info = _extract_fee_metrics(rcpt, eth_usd=eth_usd)
    record: Dict[str, Any] = {
        "step": label,
        "tx_hash": tx_hex,
        "block_number": int(rcpt["blockNumber"]),
        "status": status,
        "confirm_latency_ms": confirm_ms,
        **fee_info,
        "explorer_url": f"{explorer_base}/tx/{tx_hex}" if explorer_base else None,
    }
    print(
        f"  [OK] {label} | status={status} | block={record['block_number']} | "
        f"gas={record['gas_used']:,} (L2={record['l2_exec_gas']:,}, L1={record['l1_da_gas']}) | "
        f"fee={record['total_fee_eth']:.8f} ETH (${record['total_usd_ref']:.5f}) | {confirm_ms:.0f} ms | {tx_hex}"
    )
    return rcpt, record


def _check_revert_selector(w3: Web3, tx_fn: Any, sender: str, expected_sig: str) -> str:
    sel = _error_selector(expected_sig).hex()
    try:
        tx_fn.call({"from": sender, "gas": 2_000_000})
    except Exception as exc:
        rev_hex = _extract_revert_hex(exc).lower()
        if rev_hex and len(rev_hex) >= 10:
            got_sel = rev_hex[2:10]
            assert got_sel == sel.lower(), f"Expected selector 0x{sel} ({expected_sig}), got 0x{got_sel}"
            return f"0x{got_sel} ({expected_sig})"
        return f"{expected_sig} (eth_call reverted: {str(exc)[:80]})"
    raise AssertionError(f"Expected eth_call revert {expected_sig}, but call succeeded!")


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# Live L2 Testnet Deployment & 5-Transaction Validation",
        "",
        f"- **Network:** `{payload['network_name']}` (`chainId = {payload['chain_id']}`)",
        f"- **Timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Compiler:** `solc 0.8.20` (`--via-ir --optimize --optimize-runs 200`, zero Solidity edits)",
        f"- **Quorum Config:** `2-of-3` sorted ascending EIP-712 oracle signers (`deployer = {payload['deployer_address']}`)",
        f"- **Reference Price:** `ETH = ${payload['eth_usd_ref']:,.0f}` | **Fee Model:** `{payload['fee_model_observed']}`",
        "",
        "## Deployed Contracts",
        "",
        "| Contract | Address | Deploy Gas | Total Fee (ETH) | USD (Ref) | Tx Hash |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dep in payload["deployments"]:
        tx_cell = f"[`{dep['tx_hash'][:12]}...`]({dep['explorer_url']})" if dep.get("explorer_url") else f"`{dep['tx_hash']}`"
        lines.append(
            f"| `{dep['contract']}` | `{dep['address']}` | {dep['gas_used']:,} | "
            f"{dep['total_fee_eth']:.8f} | ${dep['total_usd_ref']:.5f} | {tx_cell} |"
        )
    lines.extend([
        "",
        "## 5-Transaction On-Chain Validation Receipts",
        "",
        "| # | Validation Transaction | Status | Block | Gas Used | L2 Exec Gas | L1 DA Gas | Eff. Gwei | Fee (ETH) | USD (Ref) | Confirm (ms) | Revert / Note | Tx Hash |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for i, tx in enumerate(payload["validation_txs"], 1):
        l1_s = f"{tx['l1_da_gas']:,}" if tx.get("l1_da_gas") is not None else "n/a"
        tx_cell = f"[`{tx['tx_hash'][:12]}...`]({tx['explorer_url']})" if tx.get("explorer_url") else f"`{tx['tx_hash']}`"
        lines.append(
            f"| {i} | **{tx['step']}** | `{tx['status']}` | {tx['block_number']} | {tx['gas_used']:,} | "
            f"{tx['l2_exec_gas']:,} | {l1_s} | {tx['effective_gas_price_gwei']:.5f} | "
            f"{tx['total_fee_eth']:.8f} | ${tx['total_usd_ref']:.5f} | {tx['confirm_latency_ms']:.0f} | "
            f"{tx.get('note', '')} | {tx_cell} |"
        )
    lines.extend([
        "",
        "## Post-Run State Verification",
        "",
    ])
    for k, v in payload["post_checks"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy frozen CAL-CSNet contracts & run 5-tx validation on L2 testnet.")
    parser.add_argument("--dry-run-local", action="store_true", help="Execute exact script against in-memory Py-EVM without writing live artifacts.")
    parser.add_argument("--rpc-url", type=str, default=None, help="Override RPC_URL env var.")
    args = parser.parse_args()

    _load_dotenv(PROJECT_DIR / ".env")
    eth_usd = float(os.environ.get("ETH_USD_REF", "2500"))

    reg_art, guard_art, pool_art, clean_art, bomb_art = _compile_frozen_contracts()
    print("[*] Compiled frozen VulnerabilityRegistry, SecureDeployerGuardian, MockDeFiLendingPool, MinimalCounter, BombVault (solc 0.8.20, via_ir).")

    if args.dry_run_local:
        tester = EthereumTester(PyEVMBackend())
        w3 = Web3(EthereumTesterProvider(tester))
        deployer_addr = w3.eth.accounts[0]
        deployer_key = None
        is_local = True
        network_name = "Py-EVM Dry-Run (Local)"
        explorer_base = None
    else:
        rpc_url = args.rpc_url or os.environ.get("RPC_URL", "").strip()
        priv_key = os.environ.get("PRIVATE_KEY", "").strip()
        if not rpc_url or not priv_key or "YOUR_THROW_AWAY" in priv_key:
            print("[ERROR] Missing RPC_URL or PRIVATE_KEY. Copy bc project/.env.example -> bc project/.env and set a funded throwaway testnet key.")
            return 2
        w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 60}))
        if not w3.is_connected():
            print("[ERROR] Failed to connect to RPC_URL.")
            return 2
        acct = Account.from_key(priv_key)
        deployer_addr = acct.address
        deployer_key = priv_key
        is_local = False
        chain_id_chk = int(w3.eth.chain_id)
        network_name, explorer_base = EXPLORERS.get(chain_id_chk, (f"EVM Chain {chain_id_chk}", None))
        bal_eth = float(w3.from_wei(w3.eth.get_balance(deployer_addr), "ether"))
        print(f"[*] Connected: {network_name} (chainId={chain_id_chk}) | deployer={deployer_addr} | balance={bal_eth:.6f} ETH")
        if bal_eth < 0.002:
            print("[WARN] Balance is very low (< 0.002 ETH); deployment may fail for insufficient funds.")

    chain_id = int(w3.eth.chain_id)

    # 3 fresh ephemeral off-chain signing EOAs for real 2-of-3 quorum (no ETH needed for signers)
    oracles = sorted(
        [Account.from_key(secrets.token_bytes(32)) for _ in range(3)],
        key=lambda a: int(a.address, 16),
    )
    print(f"[*] Ephemeral 2-of-3 oracle signer addresses: {[o.address for o in oracles]}")

    deployments: List[Dict[str, Any]] = []

    def _deploy(cname: str, art: dict, *ctor_args):
        c = w3.eth.contract(abi=art["abi"], bytecode=art["bin"])
        rcpt, rec = _send_tx(
            w3, deployer_addr, deployer_key, c.constructor(*ctor_args),
            gas_limit=None, is_local=is_local, chain_id=chain_id,
            label=f"Deploy {cname}", eth_usd=eth_usd, expect_status=1, explorer_base=explorer_base,
        )
        addr = rcpt["contractAddress"]
        deployments.append({"contract": cname, "address": addr, **rec})
        return w3.eth.contract(address=addr, abi=art["abi"])

    print("\n=== Step 1: Deploy Frozen Infrastructure ===")
    registry = _deploy("VulnerabilityRegistry", reg_art)
    guardian = _deploy("SecureDeployerGuardian", guard_art, registry.address, 2)
    pool = _deploy("MockDeFiLendingPool", pool_art, registry.address)

    print("\n=== Step 2: Authorize Guardian & 3 Oracle Signers (quorum=2-of-3) ===")
    setup_recs = []
    for lbl, fn in [
        ("Authorize Guardian", registry.functions.setOracleAuthorization(guardian.address, True)),
        ("Authorize Oracle 0", registry.functions.setOracleAuthorization(oracles[0].address, True)),
        ("Authorize Oracle 1", registry.functions.setOracleAuthorization(oracles[1].address, True)),
        ("Authorize Oracle 2", registry.functions.setOracleAuthorization(oracles[2].address, True)),
    ]:
        _, srec = _send_tx(
            w3, deployer_addr, deployer_key, fn,
            gas_limit=120_000, is_local=is_local, chain_id=chain_id,
            label=lbl, eth_usd=eth_usd, expect_status=1, explorer_base=explorer_base,
        )
        setup_recs.append(srec)

    def _deadline() -> int:
        return int(w3.eth.get_block("latest")["timestamp"]) + 3600

    packed_probs_clean = int.from_bytes(bytes([2, 1, 0, 1, 0, 0, 0, 1]), "little")
    validation_txs: List[Dict[str, Any]] = []

    print("\n=== Step 3: Execute 5 Real On-Chain Validation Transactions ===")
    # Tx 1: Admit MinimalCounter (status=1)
    clean_code = bytes.fromhex(clean_art["bin"])
    audit_clean = Web3.keccak(text="l2-validation-minimal-counter")
    nonce_1 = int(guardian.functions.nonces(deployer_addr).call())
    dl_1 = _deadline()
    vs1, rs1, ss1, signers1 = _collect_sorted(
        [oracles[0], oracles[2]],
        lambda a: _sign_attestation(
            a, chain_id, guardian.address, deployer_addr, Web3.keccak(clean_code), audit_clean,
            True, 0, 50, packed_probs_clean, 0x8F, False, nonce_1, dl_1, scan_opcodes=True,
        ),
    )
    tx1_fn = guardian.functions.deployContractIfSafe(
        clean_code, b"", audit_clean, True, 0, 50, packed_probs_clean, 0x8F, False, dl_1, vs1, rs1, ss1
    )
    rcpt1, rec1 = _send_tx(
        w3, deployer_addr, deployer_key, tx1_fn,
        gas_limit=None, is_local=is_local, chain_id=chain_id,
        label="Admit MinimalCounter (2-of-3 Yul)", eth_usd=eth_usd, expect_status=1, explorer_base=explorer_base,
    )
    clean_addr = guardian.events.ContractSafelyDeployed().process_receipt(rcpt1, errors=DISCARD)[0]["args"]["newContract"]
    assert registry.functions.isContractSafe(clean_addr).call() is True
    approve_msg = pool.functions.integrateProtocolVault(clean_addr).call()
    assert "approved" in approve_msg.lower()
    rec1["note"] = f"Deployed `{clean_addr}`; DeFiPool approved"
    rec1["signers"] = signers1
    validation_txs.append(rec1)

    # Tx 2: Revert BombVault (0xFF SELFDESTRUCT caught by Yul calldata scan, status=0)
    bomb_code = bytes.fromhex(bomb_art["bin"])
    audit_bomb = Web3.keccak(text="l2-validation-bomb-vault")
    nonce_2 = int(guardian.functions.nonces(deployer_addr).call())
    dl_2 = _deadline()
    vs2, rs2, ss2, _ = _collect_sorted(
        [oracles[0], oracles[1]],
        lambda a: _sign_attestation(
            a, chain_id, guardian.address, deployer_addr, Web3.keccak(bomb_code), audit_bomb,
            True, 0, 100, packed_probs_clean, 0x8F, True, nonce_2, dl_2, scan_opcodes=True,
        ),
    )
    tx2_fn = guardian.functions.deployContractIfSafe(
        bomb_code, b"", audit_bomb, True, 0, 100, packed_probs_clean, 0x8F, True, dl_2, vs2, rs2, ss2
    )
    rev2 = _check_revert_selector(w3, tx2_fn, deployer_addr, "ForbiddenSelfDestruct()")
    _, rec2 = _send_tx(
        w3, deployer_addr, deployer_key, tx2_fn,
        gas_limit=600_000, is_local=is_local, chain_id=chain_id,
        label="Revert BombVault (0xFF Calldata Scan)", eth_usd=eth_usd, expect_status=0, explorer_base=explorer_base,
    )
    rec2["note"] = rev2
    validation_txs.append(rec2)

    # Tx 3: Revert XOR-Obfuscated 0xFF post-CREATE (extcodecopy scan, status=0)
    assert 0xFF not in XOR_INIT_FF and 0xF4 not in XOR_INIT_FF
    pre_dc, pre_sd = guardian.functions.scanDangerousOpcodes(XOR_INIT_FF).call()
    assert not pre_dc and not pre_sd
    total_before_xor = int(registry.functions.totalAuditedContracts().call())
    nonce_3 = int(guardian.functions.nonces(deployer_addr).call())
    assert nonce_3 == nonce_2  # Reverted Tx 2 must not consume nonce
    dl_3 = _deadline()
    vs3, rs3, ss3, _ = _collect_sorted(
        [oracles[1], oracles[2]],
        lambda a: _sign_attestation(
            a, chain_id, guardian.address, deployer_addr, Web3.keccak(XOR_INIT_FF), audit_bomb,
            True, 0, 40, packed_probs_clean, 0x8F, True, nonce_3, dl_3, scan_opcodes=True,
        ),
    )
    tx3_fn = guardian.functions.deployContractIfSafe(
        XOR_INIT_FF, b"", audit_bomb, True, 0, 40, packed_probs_clean, 0x8F, True, dl_3, vs3, rs3, ss3
    )
    rev3 = _check_revert_selector(w3, tx3_fn, deployer_addr, "ForbiddenSelfDestruct()")
    _, rec3 = _send_tx(
        w3, deployer_addr, deployer_key, tx3_fn,
        gas_limit=500_000, is_local=is_local, chain_id=chain_id,
        label="Revert XOR-0xFF (Post-CREATE extcodecopy)", eth_usd=eth_usd, expect_status=0, explorer_base=explorer_base,
    )
    assert int(registry.functions.totalAuditedContracts().call()) == total_before_xor
    assert int(guardian.functions.nonces(deployer_addr).call()) == nonce_3
    rec3["note"] = f"{rev3}; nonce & registry count rolled back"
    validation_txs.append(rec3)

    # Tx 4: revokeAuditWithQuorum (2-of-3 EIP-712, status=1)
    report_before = registry.functions.auditReports(clean_addr).call()
    reason_hash = Web3.keccak(text="l2-testnet-cve-drill")
    nonce_4 = int(guardian.functions.nonces(deployer_addr).call())
    dl_4 = _deadline()
    vs4, rs4, ss4, signers4 = _collect_sorted(
        [oracles[0], oracles[2]],
        lambda a: _sign_revoke(a, chain_id, guardian.address, clean_addr, reason_hash, nonce_4, dl_4),
    )
    tx4_fn = guardian.functions.revokeAuditWithQuorum(clean_addr, reason_hash, dl_4, vs4, rs4, ss4)
    _, rec4 = _send_tx(
        w3, deployer_addr, deployer_key, tx4_fn,
        gas_limit=None, is_local=is_local, chain_id=chain_id,
        label="revokeAuditWithQuorum (2-of-3)", eth_usd=eth_usd, expect_status=1, explorer_base=explorer_base,
    )
    report_after = registry.functions.auditReports(clean_addr).call()
    assert report_after[:10] == report_before[:10] and report_after[10] is True
    assert registry.functions.isAuditRevoked(clean_addr).call() is True
    assert registry.functions.isContractSafe(clean_addr).call() is False
    rec4["note"] = "Slot-2 `revoked=true`; historical fields intact"
    rec4["signers"] = signers4
    validation_txs.append(rec4)

    # Tx 5: Downstream MockDeFiLendingPool rejection (real status=0 revert tx)
    tx5_fn = pool.functions.integrateProtocolVault(clean_addr)
    try:
        tx5_fn.call({"from": deployer_addr, "gas": 200_000})
        raise AssertionError("Expected MockDeFiLendingPool rejection after revocation!")
    except Exception as exc:
        defi_rev_msg = str(exc)[:100]
    _, rec5 = _send_tx(
        w3, deployer_addr, deployer_key, tx5_fn,
        gas_limit=150_000, is_local=is_local, chain_id=chain_id,
        label="MockDeFiLendingPool Reject (Post-Revoke)", eth_usd=eth_usd, expect_status=0, explorer_base=explorer_base,
    )
    rec5["note"] = "REJECTED (`!revoked && isSafe` failed)"
    validation_txs.append(rec5)

    fee_models = sorted({r["fee_model"] for r in validation_txs})
    payload: Dict[str, Any] = {
        "network_name": network_name,
        "chain_id": chain_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "eth_usd_ref": eth_usd,
        "deployer_address": deployer_addr,
        "oracle_signer_addresses": [o.address for o in oracles],
        "quorum_threshold": 2,
        "fee_model_observed": ", ".join(fee_models),
        "deployments": deployments,
        "setup_txs": setup_recs,
        "validation_txs": validation_txs,
        "post_checks": {
            "minimal_counter_address": clean_addr,
            "pre_revoke_defi_status": approve_msg,
            "post_revoke_is_revoked": True,
            "post_revoke_is_contract_safe": False,
            "post_revoke_historical_fields_preserved": True,
            "post_xor_nonce_unchanged": True,
            "post_xor_registry_count_unchanged": True,
            "post_revoke_defi_call_error": defi_rev_msg,
        },
    }

    if args.dry_run_local:
        print("\n[DRY-RUN PASS] All 5 validation transactions + 2-of-3 quorum + history checks succeeded locally on Py-EVM.")
        return 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "l2_testnet_validation.json"
    md_path = RESULTS_DIR / "l2_testnet_validation.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"\n[DONE] Saved live L2 testnet validation receipts -> {json_path} & {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
