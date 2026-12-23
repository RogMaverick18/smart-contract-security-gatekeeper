"""
Comprehensive 4-Way Gas Decomposition & L1/L2 Cost Benchmark (Wave 1).

Measures exact Py-EVM execution gas across:
  1. Infrastructure setup (VulnerabilityRegistry, SecureDeployerGuardian, MockDeFiLendingPool)
  2. 4-Way Gas Decomposition across Small (~990 B), Medium (~5 KB), and Large (~16.4 KB):
       - Tier 1: Raw CREATE baseline
       - Tier 2: EIP-712 + 3-Slot Registry Only (`deployWithAttestationOnly`) [Cold & Warm]
       - Tier 3: EIP-712 + Yul Calldata & Post-CREATE Runtime Scan (`deployContractIfSafe`) [Cold & Warm]
       - Tier 4: t-of-n Sorted Multi-Oracle Quorum Scaling (1-of-1, 2-of-3, 3-of-5) [Cold & Warm]
  3. Yul Calldata + Runtime Scan Reduction vs. Pre-Wave-1 Solidity Memory-Loop Baseline
  4. Payable + Multi-Arg Constructor (`PayableVaultWithArgs` 314 + 64 = 378 B consistent size)
  5. Adversarial Revert Gas (`DeploymentBlocked`, `InvalidOracleSignature`, `ForbiddenSelfDestruct`,
     `DuplicateOrUnsortedSigner`, and XOR-obfuscated post-CREATE runtime `0xFF` rollback)
  6. Lifecycle & DeFi Composability (`recordAudit`, `revokeAudit`, `revokeAuditWithQuorum`,
     and `DeFiConsumerHarness` STATICCALL + SLOAD overhead)
  7. L1 (`10 / 30 / 100 Gwei @ $2,500/ETH`) vs. L2 Rollup (`0.1 Gwei @ $2,500/ETH`) Cost Matrix

Outputs:
  - `bc project/benchmarks/results/gas_benchmark_results.csv`
  - `bc project/benchmarks/results/gas_benchmark_results.md`
"""

from __future__ import annotations

import csv
import os
import sys
import warnings
from dataclasses import dataclass, asdict
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning, module="eth_utils.functional")

import solcx
from eth_account import Account
from eth_abi import encode as abi_encode
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONTRACTS_DIR = os.path.join(ROOT_DIR, "contracts")
GATEKEEPER_DIR = os.path.join(CONTRACTS_DIR, "gatekeeper")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

ETH_PRICE_USD = 2500.0
L2_GWEI = 0.1
L1_LOW_GWEI = 10.0
L1_STD_GWEI = 30.0
L1_PEAK_GWEI = 100.0

# Pre-Wave-1 Raw & Warm Guardian gas (Solidity memory loop, 1-of-1 ECDSA) measured prior to Yul upgrade:
PRE_WAVE1_RAW_GAS = {
    "Small": 282325,
    "Medium": 1149551,
    "Large": 3622330,
}
PRE_WAVE1_WARM_GAS = {
    "Small": 649146,
    "Medium": 2649721,
    "Large": 8353338,
}


def gas_to_usd(gas: int, gwei: float, eth_price: float = ETH_PRICE_USD) -> float:
    return (gas * gwei * 1e-9) * eth_price


def build_vault_source(contract_name: str, num_ops: int, include_selfdestruct: bool = False) -> str:
    lines = [
        "// SPDX-License-Identifier: MIT",
        "pragma solidity ^0.8.20;",
        f"contract {contract_name} {{",
        "    uint256 public checksum;",
    ]
    for i in range(num_ops):
        lines.append(f"    function op{i}(uint256 x) external returns (uint256) {{")
        lines.append(f"        checksum = x + {i + 1};")
        lines.append("        return checksum;")
        lines.append("    }")
    if include_selfdestruct:
        lines.append("    function emergencyDestroy(address payable to) external { selfdestruct(to); }")
    lines.append("}")
    return "\n".join(lines)


PAYABLE_VAULT_ARGS_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract PayableVaultWithArgs {
    address public vaultOwner;
    uint256 public depositCap;
    constructor(address _owner, uint256 _cap) payable {
        vaultOwner = _owner;
        depositCap = _cap;
    }
}
"""

DEFI_CONSUMER_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IMockPool {
    function integrateProtocolVault(address targetVault) external view returns (string memory);
    function integrateProtocolVaultWithRisk(address targetVault, uint16 maxRisk) external view returns (string memory);
}

contract DeFiConsumerHarness {
    IMockPool public pool;
    uint256 public totalDeposited;
    string public lastStatus;

    constructor(address _pool) {
        pool = IMockPool(_pool);
    }

    function baselineDeposit(uint256 amount) external {
        totalDeposited += amount;
        lastStatus = "OK";
    }

    function gatedDeposit(address targetVault, uint256 amount) external {
        pool.integrateProtocolVault(targetVault);
        totalDeposited += amount;
        lastStatus = "OK";
    }

    function riskBudgetedDeposit(address targetVault, uint16 maxRisk, uint256 amount) external {
        pool.integrateProtocolVaultWithRisk(targetVault, maxRisk);
        totalDeposited += amount;
        lastStatus = "OK";
    }
}
"""


@dataclass
class BenchRow:
    section: str
    benchmark: str
    tier: str
    creation_bytes: int
    runtime_bytes: int
    gas_used: int
    baseline_gas: str
    delta_gas: str
    overhead_pct: str
    usd_l2_0_1gwei: float
    usd_10gwei: float
    usd_30gwei: float
    usd_100gwei: float
    notes: str = ""


def make_row(
    section: str,
    benchmark: str,
    tier: str,
    creation_bytes: int,
    runtime_bytes: int,
    gas_used: int,
    baseline_gas: int | None = None,
    notes: str = "",
) -> BenchRow:
    if baseline_gas is not None:
        delta = gas_used - baseline_gas
        pct = (delta / baseline_gas) * 100.0
        b_str = str(baseline_gas)
        d_str = str(delta)
        p_str = f"{pct:.2f}"
    else:
        b_str = ""
        d_str = ""
        p_str = ""
    return BenchRow(
        section=section,
        benchmark=benchmark,
        tier=tier,
        creation_bytes=creation_bytes,
        runtime_bytes=runtime_bytes,
        gas_used=gas_used,
        baseline_gas=b_str,
        delta_gas=d_str,
        overhead_pct=p_str,
        usd_l2_0_1gwei=round(gas_to_usd(gas_used, L2_GWEI), 6),
        usd_10gwei=round(gas_to_usd(gas_used, L1_LOW_GWEI), 4),
        usd_30gwei=round(gas_to_usd(gas_used, L1_STD_GWEI), 4),
        usd_100gwei=round(gas_to_usd(gas_used, L1_PEAK_GWEI), 4),
        notes=notes,
    )


def sign_attestation(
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
):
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


def sign_revoke(
    oracle_acct: Account,
    chain_id: int,
    guardian_addr: str,
    target_addr: str,
    reason_hash: bytes,
    nonce: int,
    deadline: int,
):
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


def sorted_sigs(signers: list[Account], fn) -> tuple[list[int], list[bytes], list[bytes]]:
    ordered = sorted(signers, key=lambda a: int(a.address, 16))
    vs, rs, ss = [], [], []
    for a in ordered:
        v, r, s = fn(a)
        vs.append(v)
        rs.append(r)
        ss.append(s)
    return vs, rs, ss


def measure_revert(w3: Web3, tx_fn: Any, sender: str, expected_sig: str) -> int:
    sel = Web3.keccak(text=expected_sig)[:4]
    reverted = False
    try:
        tx_fn.call({"from": sender, "gas": 12_000_000})
    except Exception as exc:
        err_bytes = b""
        for arg in getattr(exc, "args", ()):
            if isinstance(arg, bytes):
                err_bytes = arg
                break
            if isinstance(arg, str) and "0x" in arg:
                idx = arg.find("0x")
                hx = "".join(c for c in arg[idx + 2 :] if c in "0123456789abcdefABCDEF")
                if len(hx) >= 8:
                    err_bytes = bytes.fromhex(hx[:8])
                    break
        if err_bytes:
            assert err_bytes[:4] == sel, f"Expected {expected_sig} ({sel.hex()}), got {err_bytes[:4].hex()}"
        reverted = True
    assert reverted, f"Expected revert {expected_sig}"
    rcpt = w3.eth.wait_for_transaction_receipt(tx_fn.transact({"from": sender, "gas": 12_000_000}))
    assert rcpt["status"] == 0
    return int(rcpt["gasUsed"])


def compile_contracts() -> tuple[dict, dict]:
    solcx.set_solc_version("0.8.20")
    core = solcx.compile_files(
        [
            os.path.join(CONTRACTS_DIR, "VulnerabilityRegistry.sol"),
            os.path.join(CONTRACTS_DIR, "SecureDeployerGuardian.sol"),
            os.path.join(GATEKEEPER_DIR, "MockDeFiLendingPool.sol"),
        ],
        output_values=["abi", "bin", "bin-runtime"],
        optimize=True,
        optimize_runs=200,
        via_ir=True,
    )

    artifacts = {}
    for k, v in core.items():
        name = k.split(":")[-1]
        if name in ("VulnerabilityRegistry", "SecureDeployerGuardian", "MockDeFiLendingPool"):
            artifacts[name] = v

    targets = {}
    for tier, n_ops in [("Small", 17), ("Medium", 105), ("Large", 361)]:
        safe_src = build_vault_source(f"{tier}Vault", n_ops, include_selfdestruct=False)
        sd_src = build_vault_source(f"{tier}VaultBomb", n_ops, include_selfdestruct=True)
        c_safe = solcx.compile_source(safe_src, output_values=["abi", "bin", "bin-runtime"], optimize=True, optimize_runs=200)
        c_sd = solcx.compile_source(sd_src, output_values=["abi", "bin", "bin-runtime"], optimize=True, optimize_runs=200)
        targets[tier] = {
            "safe": c_safe[f"<stdin>:{tier}Vault"],
            "bomb": c_sd[f"<stdin>:{tier}VaultBomb"],
        }

    c_pargs = solcx.compile_source(PAYABLE_VAULT_ARGS_SRC, output_values=["abi", "bin", "bin-runtime"], optimize=True, optimize_runs=200)
    targets["PayableVaultWithArgs"] = c_pargs["<stdin>:PayableVaultWithArgs"]

    c_cons = solcx.compile_source(DEFI_CONSUMER_SRC, output_values=["abi", "bin"], optimize=True, optimize_runs=200)
    targets["DeFiConsumerHarness"] = c_cons["<stdin>:DeFiConsumerHarness"]

    return artifacts, targets


def run_benchmark() -> tuple[list[BenchRow], dict[str, Any]]:
    artifacts, targets = compile_contracts()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tester = EthereumTester(PyEVMBackend())
    w3 = Web3(EthereumTesterProvider(tester))
    chain_id = w3.eth.chain_id
    accounts = w3.eth.accounts
    owner = accounts[0]
    raw_deployer = accounts[1]

    # Separate EOA deployers for independent cold/warm measurements without cross-contamination
    att_cold_warm_EOA = accounts[2]
    yul_cold_warm_EOA = accounts[3]
    quorum_EOAs = {1: accounts[4], 2: accounts[5], 3: accounts[6]}
    direct_oracle_EOA = accounts[7]
    extra_user = accounts[8]

    oracles = sorted([Account.create(f"cal-csnet-bench-oracle-{i}") for i in range(5)], key=lambda a: int(a.address, 16))
    rogue_oracle = Account.create("cal-csnet-bench-rogue")

    rows: list[BenchRow] = []

    # 1. Infrastructure deployment
    def deploy_infra(name: str, *args):
        art = artifacts[name]
        c = w3.eth.contract(abi=art["abi"], bytecode=art["bin"])
        rcpt = w3.eth.wait_for_transaction_receipt(c.constructor(*args).transact({"from": owner, "gas": 6_000_000}))
        assert rcpt["status"] == 1
        inst = w3.eth.contract(address=rcpt["contractAddress"], abi=art["abi"])
        c_bytes = len(bytes.fromhex(art["bin"]))
        r_bytes = len(bytes.fromhex(art.get("bin-runtime", "")))
        rows.append(
            make_row(
                "infrastructure",
                f"Deploy {name}",
                "infra",
                c_bytes,
                r_bytes,
                int(rcpt["gasUsed"]),
                notes="One-time Wave 1 deployment",
            )
        )
        return inst

    registry = deploy_infra("VulnerabilityRegistry")
    guardian = deploy_infra("SecureDeployerGuardian", registry.address, 1)
    pool = deploy_infra("MockDeFiLendingPool", registry.address)

    # Consumer harness setup
    c_har = w3.eth.contract(abi=targets["DeFiConsumerHarness"]["abi"], bytecode=targets["DeFiConsumerHarness"]["bin"])
    rcpt_har = w3.eth.wait_for_transaction_receipt(c_har.constructor(pool.address).transact({"from": owner, "gas": 3_000_000}))
    assert rcpt_har["status"] == 1
    consumer = w3.eth.contract(address=rcpt_har["contractAddress"], abi=targets["DeFiConsumerHarness"]["abi"])

    # Authorize guardian, direct oracle EOA, and all 5 quorum ECDSA keys
    w3.eth.wait_for_transaction_receipt(registry.functions.setOracleAuthorization(guardian.address, True).transact({"from": owner}))
    w3.eth.wait_for_transaction_receipt(registry.functions.setOracleAuthorization(direct_oracle_EOA, True).transact({"from": owner}))
    for o in oracles:
        w3.eth.wait_for_transaction_receipt(registry.functions.setOracleAuthorization(o.address, True).transact({"from": owner}))

    # Prime totalAuditedContracts (0->1) on an independent dummy target so tier deploys compare steady-state registry overhead cleanly?
    # Keep first audit untouched first so we ALSO measure direct recordAudit cold 0->1 cleanly BEFORE tier deploys?
    # Wait: let's measure direct recordAudit FIRST on accounts[9] target address, OR measure cold 0->1 first in registry_defi!
    packed_probs = int.from_bytes(bytes([1, 2, 0, 4, 0, 1, 0, 2]), "little")
    audit_hash = Web3.keccak(text="cal-csnet-wave1-bench")

    # Direct Registry recordAudit (cold totalAuditedContracts 0->1 vs steady-state) & revokeAudit
    dummy_target_1 = Account.create("dummy-t1").address
    dummy_target_2 = Account.create("dummy-t2").address
    rcpt_rec1 = w3.eth.wait_for_transaction_receipt(
        registry.functions.recordAudit(
            dummy_target_1, True, 120, 0, packed_probs, 0xFF, False, audit_hash
        ).transact({"from": direct_oracle_EOA, "gas": 500_000})
    )
    rcpt_rec2 = w3.eth.wait_for_transaction_receipt(
        registry.functions.recordAudit(
            dummy_target_2, True, 120, 0, packed_probs, 0xFF, False, audit_hash
        ).transact({"from": direct_oracle_EOA, "gas": 500_000})
    )
    rcpt_rev_direct = w3.eth.wait_for_transaction_receipt(
        registry.functions.revokeAudit(dummy_target_2, Web3.keccak(text="post-deploy-cve")).transact(
            {"from": direct_oracle_EOA, "gas": 300_000}
        )
    )

    def dl_ts() -> int:
        return int(w3.eth.get_block("latest")["timestamp"]) + 3600

    summary_stats: dict[str, Any] = {"tiers": {}, "quorum": {}}

    # 2. 4-Way Gas Decomposition across Small, Medium, Large
    for tier in ["Small", "Medium", "Large"]:
        safe_art = targets[tier]["safe"]
        bomb_art = targets[tier]["bomb"]
        c_code = bytes.fromhex(safe_art["bin"])
        r_len = len(bytes.fromhex(safe_art["bin-runtime"]))
        c_len = len(c_code)
        bomb_code = bytes.fromhex(bomb_art["bin"])
        bomb_len = len(bomb_code)

        # (1) Raw CREATE
        rcpt_raw = w3.eth.wait_for_transaction_receipt(
            w3.eth.send_transaction({"from": raw_deployer, "data": c_code, "gas": 12_000_000})
        )
        assert rcpt_raw["status"] == 1
        raw_gas = int(rcpt_raw["gasUsed"])
        rows.append(make_row("tier_deploy", "Raw CREATE", tier, c_len, r_len, raw_gas, raw_gas, "Baseline EOA CREATE"))

        # (2) EIP-712 + 3-Slot Registry Only (AttestationOnly) - Cold & Warm
        pk_att = Account.create(f"att-pk-{tier}").key.hex()
        acct_att = tester.add_account(pk_att)
        w3.eth.wait_for_transaction_receipt(
            w3.eth.send_transaction({"from": owner, "to": acct_att, "value": Web3.to_wei(5, "ether")})
        )

        # AttestationOnly Cold (nonce 0->1)
        n_att = guardian.functions.nonces(acct_att).call()
        assert n_att == 0
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_att, Web3.keccak(c_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_att, dl, scan_opcodes=False),
        )
        rcpt_att_cold = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployWithAttestationOnly(
                c_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss
            ).transact({"from": acct_att, "gas": 12_000_000})
        )
        assert rcpt_att_cold["status"] == 1
        att_cold_gas = int(rcpt_att_cold["gasUsed"])

        # AttestationOnly Warm (nonce 1->2)
        n_att = guardian.functions.nonces(acct_att).call()
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_att, Web3.keccak(c_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_att, dl, scan_opcodes=False),
        )
        rcpt_att_warm = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployWithAttestationOnly(
                c_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss
            ).transact({"from": acct_att, "gas": 12_000_000})
        )
        assert rcpt_att_warm["status"] == 1
        att_warm_gas = int(rcpt_att_warm["gasUsed"])

        rows.append(make_row("tier_deploy", "Attestation-Only Cold (1-of-1, 0->1)", tier, c_len, r_len, att_cold_gas, raw_gas, "EIP-712 + 3-Slot Registry, no bytecode scan"))
        rows.append(make_row("tier_deploy", "Attestation-Only Warm (1-of-1, 1->2)", tier, c_len, r_len, att_warm_gas, raw_gas, "EIP-712 + 3-Slot Registry, no bytecode scan"))

        # (3) Full Yul Calldata & Post-CREATE Runtime Scan (`deployContractIfSafe`) - Cold & Warm
        pk_yul = Account.create(f"yul-pk-{tier}").key.hex()
        acct_yul = tester.add_account(pk_yul)
        w3.eth.wait_for_transaction_receipt(
            w3.eth.send_transaction({"from": owner, "to": acct_yul, "value": Web3.to_wei(5, "ether")})
        )
        n_yul = guardian.functions.nonces(acct_yul).call()
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_yul, Web3.keccak(c_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_yul, dl),
        )
        rcpt_yul_cold = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployContractIfSafe(
                c_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss
            ).transact({"from": acct_yul, "gas": 12_000_000})
        )
        assert rcpt_yul_cold["status"] == 1
        yul_cold_gas = int(rcpt_yul_cold["gasUsed"])

        n_yul = guardian.functions.nonces(acct_yul).call()
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_yul, Web3.keccak(c_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_yul, dl),
        )
        rcpt_yul_warm = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployContractIfSafe(
                c_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss
            ).transact({"from": acct_yul, "gas": 12_000_000})
        )
        assert rcpt_yul_warm["status"] == 1
        yul_warm_gas = int(rcpt_yul_warm["gasUsed"])
        deployed_yul_addr = guardian.events.ContractSafelyDeployed().process_receipt(rcpt_yul_warm)[0]["args"]["newContract"]

        yul_scan_delta = yul_warm_gas - att_warm_gas
        old_warm = PRE_WAVE1_WARM_GAS[tier]
        old_overhead = old_warm - PRE_WAVE1_RAW_GAS[tier]
        new_overhead = yul_warm_gas - raw_gas
        overhead_reduction_pct = ((old_overhead - new_overhead) / old_overhead) * 100.0
        total_gas_reduction_pct = ((old_warm - yul_warm_gas) / old_warm) * 100.0

        rows.append(
            make_row(
                "tier_deploy",
                "Guardian Yul Cold (1-of-1, 0->1)",
                tier,
                c_len,
                r_len,
                yul_cold_gas,
                raw_gas,
                "Yul calldata + post-CREATE runtime scan",
            )
        )
        rows.append(
            make_row(
                "tier_deploy",
                "Guardian Yul Warm (1-of-1, 1->2)",
                tier,
                c_len,
                r_len,
                yul_warm_gas,
                raw_gas,
                f"Yul scan delta={yul_scan_delta} gas; overhead reduction vs Solidity loop={overhead_reduction_pct:.2f}%",
            )
        )

        # Save last deployed address for Medium DeFi consumer checks
        if tier == "Medium":
            medium_deployed_addr = deployed_yul_addr

        summary_stats["tiers"][tier] = {
            "creation_bytes": c_len,
            "runtime_bytes": r_len,
            "raw_gas": raw_gas,
            "att_warm_gas": att_warm_gas,
            "yul_cold_gas": yul_cold_gas,
            "yul_warm_gas": yul_warm_gas,
            "yul_scan_delta": yul_scan_delta,
            "old_warm_gas": old_warm,
            "overhead_reduction_pct": overhead_reduction_pct,
            "total_gas_reduction_pct": total_gas_reduction_pct,
            "new_overhead_pct": ((yul_warm_gas - raw_gas) / raw_gas) * 100.0,
        }

        # Reverting cases per tier
        n_rev = guardian.functions.nonces(acct_yul).call()
        dl = dl_ts()
        vs_b, rs_b, ss_b = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_yul, Web3.keccak(c_code), audit_hash, False, 0x01, 8800, packed_probs, 0xFF, False, n_rev, dl),
        )
        g_blk = measure_revert(
            w3,
            guardian.functions.deployContractIfSafe(c_code, b"", audit_hash, False, 0x01, 8800, packed_probs, 0xFF, False, dl, vs_b, rs_b, ss_b),
            acct_yul,
            "DeploymentBlocked(bytes32,uint8,uint8)",
        )
        vs_r, rs_r, ss_r = sorted_sigs(
            [rogue_oracle],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_yul, Web3.keccak(c_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_rev, dl),
        )
        g_sig = measure_revert(
            w3,
            guardian.functions.deployContractIfSafe(c_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs_r, rs_r, ss_r),
            acct_yul,
            "InvalidOracleSignature(address)",
        )
        vs_sd, rs_sd, ss_sd = sorted_sigs(
            [oracles[0]],
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_yul, Web3.keccak(bomb_code), audit_hash, True, 0, 120, packed_probs, 0xFF, True, n_rev, dl),
        )
        g_sd = measure_revert(
            w3,
            guardian.functions.deployContractIfSafe(bomb_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, True, dl, vs_sd, rs_sd, ss_sd),
            acct_yul,
            "ForbiddenSelfDestruct()",
        )
        rows.append(make_row("revert_gas", "Revert: DeploymentBlocked", tier, c_len, r_len, g_blk, raw_gas, "Valid sig, isSafe=False"))
        rows.append(make_row("revert_gas", "Revert: InvalidOracleSignature", tier, c_len, r_len, g_sig, raw_gas, "Forged signer"))
        rows.append(make_row("revert_gas", "Revert: ForbiddenSelfDestruct", tier, bomb_len, r_len, g_sd, raw_gas, "Yul calldata scan caught 0xFF"))

    # 3. (4) t-of-n Quorum Scaling (1-of-1, 2-of-3, 3-of-5) on Medium Tier
    med_code = bytes.fromhex(targets["Medium"]["safe"]["bin"])
    med_rlen = len(bytes.fromhex(targets["Medium"]["safe"]["bin-runtime"]))
    med_raw = summary_stats["tiers"]["Medium"]["raw_gas"]

    for t_val, label, signers in [
        (1, "Quorum 1-of-1", [oracles[0]]),
        (2, "Quorum 2-of-3", [oracles[0], oracles[2]]),
        (3, "Quorum 3-of-5", [oracles[0], oracles[2], oracles[4]]),
    ]:
        w3.eth.wait_for_transaction_receipt(guardian.functions.setQuorumThreshold(t_val).transact({"from": owner}))
        pk_q = Account.create(f"quorum-pk-{t_val}").key.hex()
        acct_q = tester.add_account(pk_q)
        w3.eth.wait_for_transaction_receipt(w3.eth.send_transaction({"from": owner, "to": acct_q, "value": Web3.to_wei(5, "ether")}))

        # Cold 0->1
        nq = guardian.functions.nonces(acct_q).call()
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            signers,
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_q, Web3.keccak(med_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, nq, dl),
        )
        rcpt_qc = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployContractIfSafe(med_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss).transact({"from": acct_q, "gas": 12_000_000})
        )
        assert rcpt_qc["status"] == 1
        qc_gas = int(rcpt_qc["gasUsed"])

        # Warm 1->2
        nq = guardian.functions.nonces(acct_q).call()
        dl = dl_ts()
        vs, rs, ss = sorted_sigs(
            signers,
            lambda a: sign_attestation(a, chain_id, guardian.address, acct_q, Web3.keccak(med_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, nq, dl),
        )
        rcpt_qw = w3.eth.wait_for_transaction_receipt(
            guardian.functions.deployContractIfSafe(med_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, vs, rs, ss).transact({"from": acct_q, "gas": 12_000_000})
        )
        assert rcpt_qw["status"] == 1
        qw_gas = int(rcpt_qw["gasUsed"])

        rows.append(make_row("quorum_scaling", f"{label} Cold (0->1)", "Medium", len(med_code), med_rlen, qc_gas, med_raw, f"threshold={t_val}"))
        rows.append(make_row("quorum_scaling", f"{label} Warm (1->2)", "Medium", len(med_code), med_rlen, qw_gas, med_raw, f"threshold={t_val}"))
        summary_stats["quorum"][t_val] = {"cold": qc_gas, "warm": qw_gas}

    # Quorum-specific reverts + XOR-obfuscated post-CREATE revert
    w3.eth.wait_for_transaction_receipt(guardian.functions.setQuorumThreshold(2).transact({"from": owner}))
    n_qrev = guardian.functions.nonces(extra_user).call()
    dl = dl_ts()
    v0, r0, s0 = sign_attestation(oracles[0], chain_id, guardian.address, extra_user, Web3.keccak(med_code), audit_hash, True, 0, 120, packed_probs, 0xFF, False, n_qrev, dl)
    g_dup = measure_revert(
        w3,
        guardian.functions.deployContractIfSafe(med_code, b"", audit_hash, True, 0, 120, packed_probs, 0xFF, False, dl, [v0, v0], [r0, r0], [s0, s0]),
        extra_user,
        "DuplicateOrUnsortedSigner(address,address)",
    )
    rows.append(make_row("revert_gas", "Revert: DuplicateOrUnsortedSigner (2-of-3)", "Medium", len(med_code), med_rlen, g_dup, med_raw, "Duplicate signer blocked"))

    xor_init_ff = bytes.fromhex("605560aa1860005360016000f3")
    vs_x, rs_x, ss_x = sorted_sigs(
        [oracles[0], oracles[1]],
        lambda a: sign_attestation(a, chain_id, guardian.address, extra_user, Web3.keccak(xor_init_ff), audit_hash, True, 0, 40, packed_probs, 0xFF, True, n_qrev, dl),
    )
    g_xor = measure_revert(
        w3,
        guardian.functions.deployContractIfSafe(xor_init_ff, b"", audit_hash, True, 0, 40, packed_probs, 0xFF, True, dl, vs_x, rs_x, ss_x),
        extra_user,
        "ForbiddenSelfDestruct()",
    )
    rows.append(make_row("revert_gas", "Revert: Post-CREATE Runtime 0xFF (XOR)", "Obfuscated", len(xor_init_ff), 1, g_xor, None, "Caught after CREATE via extcodecopy Yul scan"))

    # RevokeAuditWithQuorum (2-of-3) & 1-of-1
    dl = dl_ts()
    reason_h = Web3.keccak(text="bench-revoke")
    n_rev_q = guardian.functions.nonces(extra_user).call()
    vs_rv, rs_rv, ss_rv = sorted_sigs([oracles[0], oracles[1]], lambda a: sign_revoke(a, chain_id, guardian.address, dummy_target_1, reason_h, n_rev_q, dl))
    rcpt_rv_q2 = w3.eth.wait_for_transaction_receipt(
        guardian.functions.revokeAuditWithQuorum(dummy_target_1, reason_h, dl, vs_rv, rs_rv, ss_rv).transact({"from": extra_user, "gas": 500_000})
    )
    assert rcpt_rv_q2["status"] == 1

    # Reset quorum to 1 for PayableArgs benchmark
    w3.eth.wait_for_transaction_receipt(guardian.functions.setQuorumThreshold(1).transact({"from": owner}))

    # 4. PayableArgs Vault (314 + 64 = 378 B consistent byte length across Raw & Guardian)
    pargs_art = targets["PayableVaultWithArgs"]
    pargs_code = bytes.fromhex(pargs_art["bin"])
    pargs_rlen = len(bytes.fromhex(pargs_art["bin-runtime"]))
    pargs_enc = abi_encode(["address", "uint256"], [extra_user, 50_000])
    total_pargs_len = len(pargs_code) + len(pargs_enc)  # 314 + 64 = 378 B
    eth_val = Web3.to_wei(2.5, "ether")

    rcpt_pargs_raw = w3.eth.wait_for_transaction_receipt(
        w3.eth.send_transaction({"from": raw_deployer, "data": pargs_code + pargs_enc, "value": eth_val, "gas": 3_000_000})
    )
    assert rcpt_pargs_raw["status"] == 1
    pargs_raw_gas = int(rcpt_pargs_raw["gasUsed"])

    pk_pa = Account.create("pargs-pk").key.hex()
    acct_pa = tester.add_account(pk_pa)
    w3.eth.wait_for_transaction_receipt(w3.eth.send_transaction({"from": owner, "to": acct_pa, "value": Web3.to_wei(10, "ether")}))

    n_pa = guardian.functions.nonces(acct_pa).call()
    dl = dl_ts()
    vs_pa, rs_pa, ss_pa = sorted_sigs(
        [oracles[0]],
        lambda a: sign_attestation(a, chain_id, guardian.address, acct_pa, Web3.keccak(pargs_code + pargs_enc), audit_hash, True, 0, 150, packed_probs, 0xFF, False, n_pa, dl),
    )
    rcpt_pa_cold = w3.eth.wait_for_transaction_receipt(
        guardian.functions.deployContractIfSafe(pargs_code, pargs_enc, audit_hash, True, 0, 150, packed_probs, 0xFF, False, dl, vs_pa, rs_pa, ss_pa).transact(
            {"from": acct_pa, "value": eth_val, "gas": 3_000_000}
        )
    )
    assert rcpt_pa_cold["status"] == 1

    n_pa = guardian.functions.nonces(acct_pa).call()
    dl = dl_ts()
    vs_pa, rs_pa, ss_pa = sorted_sigs(
        [oracles[0]],
        lambda a: sign_attestation(a, chain_id, guardian.address, acct_pa, Web3.keccak(pargs_code + pargs_enc), audit_hash, True, 0, 150, packed_probs, 0xFF, False, n_pa, dl),
    )
    rcpt_pa_warm = w3.eth.wait_for_transaction_receipt(
        guardian.functions.deployContractIfSafe(pargs_code, pargs_enc, audit_hash, True, 0, 150, packed_probs, 0xFF, False, dl, vs_pa, rs_pa, ss_pa).transact(
            {"from": acct_pa, "value": eth_val, "gas": 3_000_000}
        )
    )
    assert rcpt_pa_warm["status"] == 1

    size_note = f"{len(pargs_code)} + {len(pargs_enc)} ({total_pargs_len} B) initCode + 2.5 ETH"
    rows.append(make_row("payable_args", "Raw CREATE (PayableVaultWithArgs + 2.5 ETH)", "PayableArgs", total_pargs_len, pargs_rlen, pargs_raw_gas, pargs_raw_gas, size_note))
    rows.append(make_row("payable_args", "Guardian Cold (PayableVaultWithArgs + 2.5 ETH)", "PayableArgs", total_pargs_len, pargs_rlen, int(rcpt_pa_cold["gasUsed"]), pargs_raw_gas, size_note))
    rows.append(make_row("payable_args", "Guardian Warm (PayableVaultWithArgs + 2.5 ETH)", "PayableArgs", total_pargs_len, pargs_rlen, int(rcpt_pa_warm["gasUsed"]), pargs_raw_gas, size_note))

    # 5. Registry Lifecycle & DeFi Composability Delta
    rows.append(make_row("registry_defi", "VulnerabilityRegistry.recordAudit (cold counter 0->1)", "Registry", 0, 0, int(rcpt_rec1["gasUsed"]), notes="3-slot 96B AuditReport + counter 0->1"))
    rows.append(make_row("registry_defi", "VulnerabilityRegistry.recordAudit (steady-state 3 slots)", "Registry", 0, 0, int(rcpt_rec2["gasUsed"]), notes="3-slot 96B AuditReport + warm counter"))
    rows.append(make_row("registry_defi", "VulnerabilityRegistry.revokeAudit (direct oracle)", "Registry", 0, 0, int(rcpt_rev_direct["gasUsed"]), notes="Slot-2 1-byte revoked=true SSTORE + AuditRevoked"))
    rows.append(make_row("registry_defi", "SecureDeployerGuardian.revokeAuditWithQuorum (2-of-3)", "Registry", 0, 0, int(rcpt_rv_q2["gasUsed"]), notes="EIP-712 2-of-3 quorum + revokeAudit"))

    # Warm DeFi consumer baseline & gated deltas
    w3.eth.wait_for_transaction_receipt(consumer.functions.baselineDeposit(100).transact({"from": extra_user}))
    rcpt_base = w3.eth.wait_for_transaction_receipt(consumer.functions.baselineDeposit(100).transact({"from": extra_user}))
    base_defi_gas = int(rcpt_base["gasUsed"])

    w3.eth.wait_for_transaction_receipt(consumer.functions.gatedDeposit(medium_deployed_addr, 100).transact({"from": extra_user}))
    rcpt_gate = w3.eth.wait_for_transaction_receipt(consumer.functions.gatedDeposit(medium_deployed_addr, 100).transact({"from": extra_user}))

    w3.eth.wait_for_transaction_receipt(consumer.functions.riskBudgetedDeposit(medium_deployed_addr, 5000, 100).transact({"from": extra_user}))
    rcpt_risk = w3.eth.wait_for_transaction_receipt(consumer.functions.riskBudgetedDeposit(medium_deployed_addr, 5000, 100).transact({"from": extra_user}))

    rows.append(make_row("registry_defi", "DeFiConsumer.baselineDeposit (no registry check)", "Composability", 0, 0, base_defi_gas, base_defi_gas, "Warm state-write baseline"))
    rows.append(make_row("registry_defi", "DeFiConsumer.gatedDeposit (integrateProtocolVault)", "Composability", 0, 0, int(rcpt_gate["gasUsed"]), base_defi_gas, "STATICCALL + SLOAD (!revoked && isSafe)"))
    rows.append(make_row("registry_defi", "DeFiConsumer.riskBudgetedDeposit (with maxRisk)", "Composability", 0, 0, int(rcpt_risk["gasUsed"]), base_defi_gas, "STATICCALL + SLOAD + maxRisk threshold"))

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "gas_benchmark_results.csv")
    fieldnames = list(BenchRow.__dataclass_fields__.keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    # Write Markdown report
    md_path = os.path.join(RESULTS_DIR, "gas_benchmark_results.md")
    md_lines = [
        "# CAL-CSNet Wave 1 Gatekeeper Gas Decomposition & L1/L2 Cost Matrix",
        "",
        "Compiled with `solc 0.8.20` (`--via-ir --optimize --optimize-runs 200`) and executed on `PyEVMBackend` (`eth-tester`).",
        f"Cost matrix uses ETH = **${ETH_PRICE_USD:,.0f}** across **L2 Rollup ({L2_GWEI} Gwei)** and **Ethereum L1 ({L1_LOW_GWEI:.0f} / {L1_STD_GWEI:.0f} / {L1_PEAK_GWEI:.0f} Gwei)**.",
        "",
        "## 1. 4-Way Gas Decomposition Summary (Yul Calldata + Post-CREATE Runtime Scan)",
        "",
        "| Contract Tier | Creation / Runtime (B) | Raw CREATE | Attest-Only Warm | Guardian Yul Warm | Pre-Wave-1 Solidity Loop | Yul Overhead Reduction vs. Pre-Wave-1 | Yul Scan Marginal Gas | Overhead vs Raw |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ["Small", "Medium", "Large"]:
        s = summary_stats["tiers"][tier]
        md_lines.append(
            f"| **{tier}** | {s['creation_bytes']} / {s['runtime_bytes']} | {s['raw_gas']:,} | {s['att_warm_gas']:,} | "
            f"**{s['yul_warm_gas']:,}** | {s['old_warm_gas']:,} | **-{s['overhead_reduction_pct']:.2f}%** (total -{s['total_gas_reduction_pct']:.2f}%) | "
            f"+{s['yul_scan_delta']:,} | +{s['new_overhead_pct']:.2f}% |"
        )

    q1 = summary_stats["quorum"][1]["warm"]
    q2 = summary_stats["quorum"][2]["warm"]
    q3 = summary_stats["quorum"][3]["warm"]
    md_lines.extend(
        [
            "",
            f"## 2. Multi-Oracle `t-of-n` Quorum Scaling (Medium Tier, {summary_stats['tiers']['Medium']['creation_bytes']:,} B)",
            "",
            f"- **1-of-1 Warm**: `{q1:,}` gas",
            f"- **2-of-3 Warm**: `{q2:,}` gas (`+{q2 - q1:,}` gas over 1-of-1)",
            f"- **3-of-5 Warm**: `{q3:,}` gas (`+{q3 - q2:,}` gas per additional sorted signer)",
            "",
            "## 3. Full Benchmark & L1/L2 USD Cost Matrix",
            "",
            "| Section | Benchmark | Tier | Init/RT (B) | Gas Used | Delta vs Raw/Base | Overhead % | L2 (0.1 Gwei) | L1 (10 Gwei) | L1 (30 Gwei) | L1 (100 Gwei) | Notes |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        pct_s = f"{r.overhead_pct}%" if r.overhead_pct else "-"
        delta_s = f"{int(r.delta_gas):+,}" if r.delta_gas else "-"
        md_lines.append(
            f"| {r.section} | {r.benchmark} | {r.tier} | {r.creation_bytes}/{r.runtime_bytes} | "
            f"{r.gas_used:,} | {delta_s} | {pct_s} | ${r.usd_l2_0_1gwei:.4f} | ${r.usd_10gwei:.2f} | "
            f"${r.usd_30gwei:.2f} | ${r.usd_100gwei:.2f} | {r.notes} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Wrote {len(rows)} benchmark rows to:")
    print(f"  - bc project/benchmarks/results/gas_benchmark_results.csv")
    print(f"  - bc project/benchmarks/results/gas_benchmark_results.md")
    print("\n--- 4-Way Decomposition Highlights ---")
    for tier in ["Small", "Medium", "Large"]:
        s = summary_stats["tiers"][tier]
        print(
            f"  {tier} ({s['creation_bytes']} B): Raw={s['raw_gas']:,} | AttestOnly(Warm)={s['att_warm_gas']:,} | "
            f"Yul(Warm)={s['yul_warm_gas']:,} (+{s['new_overhead_pct']:.2f}% vs Raw) | "
            f"PreWave1={s['old_warm_gas']:,} -> Overhead Reduction=-{s['overhead_reduction_pct']:.2f}% "
            f"(Total Gas -{s['total_gas_reduction_pct']:.2f}%, YulScan=+{s['yul_scan_delta']:,})"
        )
    print(f"  Quorum Warm (Medium): 1-of-1={q1:,} | 2-of-3={q2:,} (+{q2-q1:,}) | 3-of-5={q3:,} (+{q3-q2:,})")
    return rows, summary_stats


if __name__ == "__main__":
    run_benchmark()
    sys.exit(0)
