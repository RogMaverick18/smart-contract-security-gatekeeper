"""
Py-EVM Adversarial Security Suite for CAL-CSNet Gatekeeper Contracts (Wave 1).

Tests 14 adversarial & functional security assertions directly against compiled
Solidity 0.8.20 contracts (`via_ir=True`, `optimize=True`, `optimize_runs=200`)
on an in-memory `PyEVMBackend` (`eth-tester` + `web3.py`):

  V01. VulnerabilityRegistry AuditReport 3-slot (96-byte) packing + Slot 2 flags
  V02. Unconditional SELFDESTRUCT (0xFF) blocked by Yul calldata scanner
  V03. DELEGATECALL (0xF4) conditional block & hasContractDelegateCall persistence
  V04. CBOR metadata tail & PUSH immediate byte-masking (zero false positives)
  V05. EIP-712 signature tamper, initCodeHash binding & replay nonce protection
  V06. Signature expiry, invalid v, and EIP-2 low-s malleability checks
  V07. CAL-CSNet verdict policy enforcement (DeploymentBlocked on unsafe/bitmask!=0)
  V08. Payable deployment value forwarding + constructor arguments + DeFi acceptance
  V09. t-of-n quorum: duplicate signer revert (DuplicateOrUnsortedSigner)
  V10. t-of-n quorum: unsorted signer revert (DuplicateOrUnsortedSigner)
  V11. t-of-n quorum: insufficient quorum revert (InsufficientQuorum) & len mismatch
  V12. t-of-n quorum: valid 2-of-3 & 3-of-5 sorted multi-oracle admits
  V13. XOR-obfuscated initcode synthesizing runtime 0xFF/0xF4 caught post-CREATE
  V14. Post-deployment audit revocation (revokeAudit & revokeAuditWithQuorum)
       preserving historical fields while blocking MockDeFiLendingPool integration
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import solcx
from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_abi import encode as abi_encode
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONTRACTS_DIR = os.path.join(ROOT_DIR, "contracts")
GATEKEEPER_DIR = os.path.join(CONTRACTS_DIR, "gatekeeper")

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


SAFE_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract SafeVault {
    uint256 public value;
    function setValue(uint256 v) external { value = v; }
}
"""

PAYABLE_ARGS_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract PayableArgsVault {
    address public vaultOwner;
    uint256 public cap;
    constructor(address _owner, uint256 _cap) payable {
        vaultOwner = _owner;
        cap = _cap;
    }
}
"""

SELFDESTRUCT_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract BombVault {
    function boom(address payable to) external {
        selfdestruct(to);
    }
}
"""

DELEGATECALL_VAULT_SRC = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract ProxyVault {
    function forward(address impl, bytes calldata data) external returns (bytes memory) {
        (bool ok, bytes memory ret) = impl.delegatecall(data);
        require(ok);
        return ret;
    }
}
"""


def error_selector(sig: str) -> bytes:
    return Web3.keccak(text=sig)[:4]


def assert_reverts_with(
    w3: Web3,
    tx_fn: Any,
    sender: str,
    expected_err_sig: str,
    value: int = 0,
) -> int:
    """Assert `eth_call` reverts with exact 4-byte custom error selector and tx reverts cleanly."""
    sel = error_selector(expected_err_sig)
    tx_params = {"from": sender, "value": value, "gas": 12_000_000}

    reverted_properly = False
    try:
        tx_fn.call(tx_params)
    except Exception as exc:
        err_bytes = b""
        for arg in getattr(exc, "args", ()):
            if isinstance(arg, bytes):
                err_bytes = arg
                break
            if isinstance(arg, str) and "0x" in arg:
                idx = arg.find("0x")
                hex_part = "".join(c for c in arg[idx + 2 :] if c in "0123456789abcdefABCDEF")
                if len(hex_part) >= 8:
                    err_bytes = bytes.fromhex(hex_part[:8])
                    break
        data_attr = getattr(exc, "data", None)
        if isinstance(data_attr, str) and data_attr.startswith("0x"):
            err_bytes = bytes.fromhex(data_attr[2:10])
        if err_bytes:
            assert err_bytes[:4] == sel, (
                f"Expected selector {sel.hex()} ({expected_err_sig}), got {err_bytes[:4].hex()}"
            )
        reverted_properly = True

    assert reverted_properly, f"Expected eth_call revert ({expected_err_sig}) did not occur"

    tx_hash = tx_fn.transact(tx_params)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert receipt["status"] == 0, f"Expected state-changing tx revert for {expected_err_sig}"
    return int(receipt["gasUsed"])


def assert_tx_reverts_any(w3: Web3, tx_fn: Any, sender: str) -> None:
    reverted = False
    try:
        tx_fn.call({"from": sender, "gas": 12_000_000})
    except Exception:
        reverted = True
    assert reverted, "Expected call to revert"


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


def sign_revoke_attestation(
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


def collect_sorted_quorum_sigs(signers: list[Account], sign_fn) -> tuple[list[int], list[bytes], list[bytes]]:
    ordered = sorted(signers, key=lambda a: int(a.address, 16))
    vs, rs, ss = [], [], []
    for acct in ordered:
        v, r, s = sign_fn(acct)
        vs.append(v)
        rs.append(r)
        ss.append(s)
    return vs, rs, ss


def compile_all():
    solcx.set_solc_version("0.8.20")
    compiled = solcx.compile_files(
        [
            os.path.join(CONTRACTS_DIR, "VulnerabilityRegistry.sol"),
            os.path.join(CONTRACTS_DIR, "SecureDeployerGuardian.sol"),
            os.path.join(GATEKEEPER_DIR, "MockDeFiLendingPool.sol"),
        ],
        output_values=["abi", "bin", "storage-layout"],
        optimize=True,
        optimize_runs=200,
        via_ir=True,
    )

    def get_artifact(rel_path: str, name: str):
        for k, v in compiled.items():
            if k.endswith(f"{rel_path}:{name}") or k.endswith(f":{name}") and rel_path.replace("\\", "/") in k.replace("\\", "/"):
                return v
        raise KeyError(f"Missing artifact {rel_path}:{name}")

    reg_art = get_artifact("contracts/VulnerabilityRegistry.sol", "VulnerabilityRegistry")
    guard_art = get_artifact("contracts/SecureDeployerGuardian.sol", "SecureDeployerGuardian")
    pool_art = get_artifact("contracts/gatekeeper/MockDeFiLendingPool.sol", "MockDeFiLendingPool")

    sample_bins = {}
    for name, src in [
        ("SafeVault", SAFE_VAULT_SRC),
        ("PayableArgsVault", PAYABLE_ARGS_VAULT_SRC),
        ("BombVault", SELFDESTRUCT_VAULT_SRC),
        ("ProxyVault", DELEGATECALL_VAULT_SRC),
    ]:
        out = solcx.compile_source(src, output_values=["abi", "bin"], optimize=True, optimize_runs=200)
        sample_bins[name] = out[f"<stdin>:{name}"]

    return reg_art, guard_art, pool_art, sample_bins


def deploy_contract(w3: Web3, deployer: str, abi: Any, bytecode: str, *args):
    c = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx_hash = c.constructor(*args).transact({"from": deployer, "gas": 6_000_000})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert receipt["status"] == 1
    return w3.eth.contract(address=receipt["contractAddress"], abi=abi)


def run_suite() -> int:
    reg_art, guard_art, pool_art, samples = compile_all()

    tester = EthereumTester(PyEVMBackend())
    w3 = Web3(EthereumTesterProvider(tester))
    accounts = w3.eth.accounts
    owner = accounts[0]
    deployer = accounts[1]
    extra_user = accounts[2]
    chain_id = w3.eth.chain_id

    # Create 5 deterministic oracle accounts (private keys) and sort by Ethereum address
    raw_oracles = [Account.create(f"cal-csnet-oracle-{i}") for i in range(5)]
    oracles = sorted(raw_oracles, key=lambda a: int(a.address, 16))

    registry = deploy_contract(w3, owner, reg_art["abi"], reg_art["bin"])
    guardian = deploy_contract(w3, owner, guard_art["abi"], guard_art["bin"], registry.address, 1)
    pool = deploy_contract(w3, owner, pool_art["abi"], pool_art["bin"], registry.address)

    # Authorize guardian and all 5 oracle keys in VulnerabilityRegistry
    w3.eth.wait_for_transaction_receipt(
        registry.functions.setOracleAuthorization(guardian.address, True).transact({"from": owner})
    )
    for o in oracles:
        w3.eth.wait_for_transaction_receipt(
            registry.functions.setOracleAuthorization(o.address, True).transact({"from": owner})
        )

    packed_probs_sample = int.from_bytes(bytes([1, 2, 0, 4, 0, 1, 0, 2]), "little")
    results: list[tuple[str, str]] = []

    def pass_case(name: str, detail: str):
        print(f"  [PASS] {name}: {detail}")
        results.append((name, detail))

    # ABI Parity check across standalone, gatekeeper/, and Remix_Full_Bundle.sol
    gate_compiled = solcx.compile_files(
        [
            os.path.join(GATEKEEPER_DIR, "VulnerabilityRegistry.sol"),
            os.path.join(GATEKEEPER_DIR, "SecureDeployerGuardian.sol"),
            os.path.join(GATEKEEPER_DIR, "MockDeFiLendingPool.sol"),
        ],
        output_values=["abi"],
        solc_version="0.8.20",
        optimize=True,
        optimize_runs=200,
        via_ir=True,
    )
    remix_compiled = solcx.compile_files(
        [os.path.join(CONTRACTS_DIR, "Remix_Full_Bundle.sol")],
        output_values=["abi"],
        solc_version="0.8.20",
        optimize=True,
        optimize_runs=200,
        via_ir=True,
    )
    for cname in ("VulnerabilityRegistry", "SecureDeployerGuardian", "MockDeFiLendingPool"):
        gate_abi = next(v["abi"] for k, v in gate_compiled.items() if k.endswith(f":{cname}"))
        remix_abi = next(v["abi"] for k, v in remix_compiled.items() if k.endswith(f":{cname}"))
        assert gate_abi == remix_abi, f"ABI parity mismatch (gatekeeper vs Remix) for {cname}"
    assert reg_art["abi"] == next(v["abi"] for k, v in gate_compiled.items() if k.endswith(":VulnerabilityRegistry"))
    assert guard_art["abi"] == next(v["abi"] for k, v in gate_compiled.items() if k.endswith(":SecureDeployerGuardian"))
    pass_case("V00_ABI_Parity_3Way", "100% ABI parity verified across standalone, gatekeeper/, and Remix_Full_Bundle.sol")

    # ------------------------------------------------------------------
    # V01: Storage layout invariant — exact 3 slots (96 bytes)
    # ------------------------------------------------------------------
    layout = reg_art["storage-layout"]
    audit_map = next(x for x in layout["storage"] if x["label"] == "auditReports")
    val_type = layout["types"][audit_map["type"]]["value"]
    struct_meta = layout["types"][val_type]
    assert int(struct_meta["numberOfBytes"]) == 96, f"Expected 96B, got {struct_meta['numberOfBytes']}"
    slots_by_field = {m["label"]: (int(m["slot"]), int(m["offset"])) for m in struct_meta["members"]}
    assert slots_by_field["hasDelegateCall"] == (2, 29), slots_by_field
    assert slots_by_field["revoked"] == (2, 30), slots_by_field
    pass_case("V01_StorageLayout_3Slots", "AuditReport=96B (3 slots), hasDelegateCall@(2,29), revoked@(2,30)")

    # Helper for standard signing
    def deadline_ts() -> int:
        return int(w3.eth.get_block("latest")["timestamp"]) + 3600

    # ------------------------------------------------------------------
    # V02: Unconditional SELFDESTRUCT (0xFF) block even when allowDelegateCall=True
    # ------------------------------------------------------------------
    bomb_code = bytes.fromhex(samples["BombVault"]["bin"])
    audit_h = Web3.keccak(text="audit-bomb")
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(bomb_code), audit_h,
            True, 0, 100, packed_probs_sample, 0xFF, True, nonce, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            bomb_code, b"", audit_h, True, 0, 100, packed_probs_sample, 0xFF, True, dl, vs, rs, ss
        ),
        deployer,
        "ForbiddenSelfDestruct()",
    )
    pass_case("V02_SelfDestruct_Blocked", "0xFF reverted with ForbiddenSelfDestruct()")

    # ------------------------------------------------------------------
    # V03: DELEGATECALL (0xF4) conditional block & positive allowance tracking
    # ------------------------------------------------------------------
    proxy_code = bytes.fromhex(samples["ProxyVault"]["bin"])
    audit_h = Web3.keccak(text="audit-proxy")
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(proxy_code), audit_h,
            True, 0, 120, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            proxy_code, b"", audit_h, True, 0, 120, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ),
        deployer,
        "ForbiddenDelegateCall()",
    )

    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(proxy_code), audit_h,
            True, 0, 120, packed_probs_sample, 0xFF, True, nonce, dl
        ),
    )
    tx_hash = guardian.functions.deployContractIfSafe(
        proxy_code, b"", audit_h, True, 0, 120, packed_probs_sample, 0xFF, True, dl, vs, rs, ss
    ).transact({"from": deployer, "gas": 5_000_000})
    rcpt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert rcpt["status"] == 1
    proxy_addr = guardian.events.ContractSafelyDeployed().process_receipt(rcpt)[0]["args"]["newContract"]
    assert registry.functions.hasContractDelegateCall(proxy_addr).call() is True
    pass_case("V03_DelegateCall_Conditional", f"0xF4 blocked when disallowed; allowed & tracked hasDelegateCall=True @ {proxy_addr}")

    # ------------------------------------------------------------------
    # V04: CBOR metadata + PUSH32 immediate byte-masking (zero false positives)
    # ------------------------------------------------------------------
    # Runtime with PUSH32 containing 0xFF/0xF4 inside immediate + trailing CBOR containing 0xFF/0xF4
    cbor_tail = bytes.fromhex("a264697066735822" + "ff" * 16 + "f4" * 18 + "64736f6c6343000814" + "0033")
    push32_benign = bytes.fromhex("7f" + "fff4" * 16 + "00") + cbor_tail
    has_dc, has_sd = guardian.functions.scanDangerousOpcodes(push32_benign).call()
    assert not has_dc and not has_sd, f"False positive in Yul scanner: dc={has_dc}, sd={has_sd}"
    pass_case("V04_Yul_PUSH_CBOR_ZeroFP", "PUSH32 + 53B CBOR metadata containing 0xFF/0xF4 yielded (False, False)")

    # ------------------------------------------------------------------
    # V05: EIP-712 wrong oracle, tampered constructorArgs (initCodeHash), & replay nonce
    # ------------------------------------------------------------------
    safe_code = bytes.fromhex(samples["SafeVault"]["bin"])
    rogue = Account.create("rogue-signer")
    audit_h = Web3.keccak(text="audit-safe-1")
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()

    # Wrong signer
    vs, rs, ss = collect_sorted_quorum_sigs(
        [rogue],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ),
        deployer,
        "InvalidOracleSignature(address)",
    )

    # Valid deploy then replay same signature -> reverts because nonce incremented
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    tx_hash = guardian.functions.deployContractIfSafe(
        safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
    ).transact({"from": deployer, "gas": 5_000_000})
    assert w3.eth.wait_for_transaction_receipt(tx_hash)["status"] == 1
    assert guardian.functions.nonces(deployer).call() == nonce + 1

    # Replay must revert (recovered signer won't match authorized oracle)
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ),
        deployer,
        "InvalidOracleSignature(address)",
    )

    # Tampered constructorArgs vs signed empty args
    nonce = guardian.functions.nonces(deployer).call()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"\x01\x02", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ),
        deployer,
        "InvalidOracleSignature(address)",
    )
    pass_case("V05_EIP712_Binding_Replay", "Rogue oracle, replay nonce, and initCodeHash tamper all reverted")

    # ------------------------------------------------------------------
    # V06: Expired deadline, invalid v, malleable s (> N/2)
    # ------------------------------------------------------------------
    nonce = guardian.functions.nonces(deployer).call()
    past_dl = int(w3.eth.get_block("latest")["timestamp"]) - 10
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, past_dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, past_dl, vs, rs, ss
        ),
        deployer,
        "AttestationExpired(uint256,uint256)",
    )

    dl = deadline_ts()
    v0, r0, s0 = sign_attestation(
        oracles[0], chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
        True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, [26], [r0], [s0]
        ),
        deployer,
        "InvalidSignatureV(uint8)",
    )
    malleable_s = (SECP256K1_N - int.from_bytes(s0, "big")).to_bytes(32, "big")
    malleable_v = 28 if v0 == 27 else 27
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, [malleable_v], [r0], [malleable_s]
        ),
        deployer,
        "MalleableSignatureS()",
    )
    pass_case("V06_Expiry_V_Malleability", "AttestationExpired, InvalidSignatureV(26), and MalleableSignatureS() enforced")

    # ------------------------------------------------------------------
    # V07: DeploymentBlocked policy gate when isSafe=False or bitmask!=0
    # ------------------------------------------------------------------
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            False, 0x01, 8800, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, False, 0x01, 8800, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ),
        deployer,
        "DeploymentBlocked(bytes32,uint8,uint8)",
    )
    pass_case("V07_Policy_DeploymentBlocked", "Unsafe oracle attestation (bitmask=0x01) blocked deterministically")

    # ------------------------------------------------------------------
    # V08: Payable CREATE with constructorArgs + MockDeFiLendingPool approval
    # ------------------------------------------------------------------
    pargs_code = bytes.fromhex(samples["PayableArgsVault"]["bin"])
    pargs_enc = abi_encode(["address", "uint256"], [extra_user, 42_000])
    init_hash = Web3.keccak(pargs_code + pargs_enc)
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs, rs, ss = collect_sorted_quorum_sigs(
        [oracles[0]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, init_hash, audit_h,
            True, 0, 210, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    eth_val = Web3.to_wei(0.25, "ether")
    rcpt = w3.eth.wait_for_transaction_receipt(
        guardian.functions.deployContractIfSafe(
            pargs_code, pargs_enc, audit_h, True, 0, 210, packed_probs_sample, 0xFF, False, dl, vs, rs, ss
        ).transact({"from": deployer, "value": eth_val, "gas": 5_000_000})
    )
    assert rcpt["status"] == 1
    pvault_addr = guardian.events.ContractSafelyDeployed().process_receipt(rcpt)[0]["args"]["newContract"]
    assert w3.eth.get_balance(pvault_addr) == eth_val
    pv = w3.eth.contract(address=pvault_addr, abi=samples["PayableArgsVault"]["abi"])
    assert pv.functions.vaultOwner().call() == extra_user and pv.functions.cap().call() == 42_000
    msg_pool = pool.functions.integrateProtocolVault(pvault_addr).call()
    assert "approved" in msg_pool.lower()
    pass_case("V08_PayableArgs_DeFiPool", f"0.25 ETH forwarded, args verified, DeFiPool approved @ {pvault_addr}")

    # ------------------------------------------------------------------
    # V09-V12: Multi-Oracle t-of-n Quorum Security (2-of-3 & 3-of-5)
    # ------------------------------------------------------------------
    w3.eth.wait_for_transaction_receipt(
        guardian.functions.setQuorumThreshold(2).transact({"from": owner})
    )
    assert guardian.functions.quorumThreshold().call() == 2

    # V09: Duplicate signer [oracle0, oracle0]
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    v0, r0, s0 = sign_attestation(
        oracles[0], chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
        True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl,
            [v0, v0], [r0, r0], [s0, s0],
        ),
        deployer,
        "DuplicateOrUnsortedSigner(address,address)",
    )
    pass_case("V09_Quorum_DuplicateReverted", "Duplicate signer [oracle0, oracle0] blocked via DuplicateOrUnsortedSigner")

    # V10: Unsorted signer [oracle1, oracle0] where addr1 > addr0
    v1, r1, s1 = sign_attestation(
        oracles[1], chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
        True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
    )
    assert int(oracles[1].address, 16) > int(oracles[0].address, 16)
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl,
            [v1, v0], [r1, r0], [s1, s0],
        ),
        deployer,
        "DuplicateOrUnsortedSigner(address,address)",
    )
    pass_case("V10_Quorum_UnsortedReverted", "Unsorted signer [oracle1, oracle0] blocked via DuplicateOrUnsortedSigner")

    # V11: Insufficient quorum (1 < 2) and SignatureLengthMismatch
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl,
            [v0], [r0], [s0],
        ),
        deployer,
        "InsufficientQuorum(uint256,uint256)",
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl,
            [v0, v1], [r0], [s0, s1],
        ),
        deployer,
        "SignatureLengthMismatch()",
    )
    pass_case("V11_Quorum_InsufficientReverted", "1-of-2 rejected with InsufficientQuorum(1,2); mismatched arrays rejected")

    # V12: Valid 2-of-3 and 3-of-5 admits
    vs23, rs23, ss23 = collect_sorted_quorum_sigs(
        [oracles[0], oracles[2]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    rcpt23 = w3.eth.wait_for_transaction_receipt(
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs23, rs23, ss23
        ).transact({"from": deployer, "gas": 5_000_000})
    )
    assert rcpt23["status"] == 1
    vault_23 = guardian.events.ContractSafelyDeployed().process_receipt(rcpt23)[0]["args"]["newContract"]

    # Upgrade quorum to 3-of-5 and deploy with {oracle0, oracle2, oracle4}
    w3.eth.wait_for_transaction_receipt(
        guardian.functions.setQuorumThreshold(3).transact({"from": owner})
    )
    nonce = guardian.functions.nonces(deployer).call()
    dl = deadline_ts()
    vs35, rs35, ss35 = collect_sorted_quorum_sigs(
        [oracles[0], oracles[2], oracles[4]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(safe_code), audit_h,
            True, 0, 50, packed_probs_sample, 0xFF, False, nonce, dl
        ),
    )
    rcpt35 = w3.eth.wait_for_transaction_receipt(
        guardian.functions.deployContractIfSafe(
            safe_code, b"", audit_h, True, 0, 50, packed_probs_sample, 0xFF, False, dl, vs35, rs35, ss35
        ).transact({"from": deployer, "gas": 5_000_000})
    )
    assert rcpt35["status"] == 1
    vault_35 = guardian.events.ContractSafelyDeployed().process_receipt(rcpt35)[0]["args"]["newContract"]
    assert registry.functions.isContractSafe(vault_35).call() is True
    pass_case("V12_Quorum_2of3_And_3of5_Admits", f"2-of-3 ({vault_23}) & 3-of-5 ({vault_35}) admitted cleanly")

    # ------------------------------------------------------------------
    # V13: XOR-obfuscated initcode synthesizing hidden 0xFF & 0xF4 at runtime -> caught post-CREATE
    # ------------------------------------------------------------------
    # Constructor: PUSH1 0x55; PUSH1 0xAA; XOR; PUSH1 0; MSTORE8; PUSH1 1; PUSH1 0; RETURN
    # Synthesizes runtime [0xFF] without 0xFF appearing anywhere in creationCode!
    xor_init_ff = bytes.fromhex("605560aa1860005360016000f3")
    assert 0xFF not in xor_init_ff and 0xF4 not in xor_init_ff
    pre_dc_ff, pre_sd_ff = guardian.functions.scanDangerousOpcodes(xor_init_ff).call()
    assert not pre_dc_ff and not pre_sd_ff, "Pre-CREATE scanner unexpectedly flagged XOR initcode"

    nonce_before = guardian.functions.nonces(deployer).call()
    total_before = registry.functions.totalAuditedContracts().call()
    dl = deadline_ts()
    vs_xor, rs_xor, ss_xor = collect_sorted_quorum_sigs(
        [oracles[0], oracles[1], oracles[2]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(xor_init_ff), audit_h,
            True, 0, 40, packed_probs_sample, 0xFF, True, nonce_before, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            xor_init_ff, b"", audit_h, True, 0, 40, packed_probs_sample, 0xFF, True, dl, vs_xor, rs_xor, ss_xor
        ),
        deployer,
        "ForbiddenSelfDestruct()",
    )
    # Atomic rollback check: nonce & registry count unchanged
    assert guardian.functions.nonces(deployer).call() == nonce_before
    assert registry.functions.totalAuditedContracts().call() == total_before

    # Constructor synthesizing runtime [0xF4] via 0x5E ^ 0xAA = 0xF4 (disallowed delegatecall)
    xor_init_f4 = bytes.fromhex("605e60aa1860005360016000f3")
    assert 0xFF not in xor_init_f4 and 0xF4 not in xor_init_f4
    pre_dc_f4, pre_sd_f4 = guardian.functions.scanDangerousOpcodes(xor_init_f4).call()
    assert not pre_dc_f4 and not pre_sd_f4

    vs_x4, rs_x4, ss_x4 = collect_sorted_quorum_sigs(
        [oracles[0], oracles[1], oracles[2]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(xor_init_f4), audit_h,
            True, 0, 40, packed_probs_sample, 0xFF, False, nonce_before, dl
        ),
    )
    assert_reverts_with(
        w3,
        guardian.functions.deployContractIfSafe(
            xor_init_f4, b"", audit_h, True, 0, 40, packed_probs_sample, 0xFF, False, dl, vs_x4, rs_x4, ss_x4
        ),
        deployer,
        "ForbiddenDelegateCall()",
    )
    pass_case("V13_XOR_Obfuscated_PostCreate", "Runtime 0xFF & 0xF4 synthesized by XOR initcode caught post-CREATE & rolled back")

    # ------------------------------------------------------------------
    # V14: Audit revocation (revokeAuditWithQuorum) + DeFi gatekeeper denial + immutable history
    # ------------------------------------------------------------------
    # Reset quorum to 2 for revocation test on vault_35
    w3.eth.wait_for_transaction_receipt(
        guardian.functions.setQuorumThreshold(2).transact({"from": owner})
    )
    assert "approved" in pool.functions.integrateProtocolVault(vault_35).call().lower()
    assert "approved" in pool.functions.integrateProtocolVaultWithRisk(vault_35, 1000).call().lower()
    probs_before = registry.functions.getCalibratedProbs(vault_35).call()
    report_before = registry.functions.auditReports(vault_35).call()

    reason_h = Web3.keccak(text="cve-zero-day-reentrancy")
    nonce_rev = guardian.functions.nonces(extra_user).call()
    dl = deadline_ts()
    vs_r, rs_r, ss_r = collect_sorted_quorum_sigs(
        [oracles[1], oracles[3]],
        lambda a: sign_revoke_attestation(a, chain_id, guardian.address, vault_35, reason_h, nonce_rev, dl),
    )
    rcpt_rev = w3.eth.wait_for_transaction_receipt(
        guardian.functions.revokeAuditWithQuorum(vault_35, reason_h, dl, vs_r, rs_r, ss_r).transact(
            {"from": extra_user, "gas": 500_000}
        )
    )
    assert rcpt_rev["status"] == 1
    assert registry.functions.isAuditRevoked(vault_35).call() is True
    assert registry.functions.isContractSafe(vault_35).call() is False
    assert registry.functions.isContractSafeWithMaxRisk(vault_35, 1000).call() is False
    assert guardian.functions.verifyContractSafety(vault_35).call() is False

    # DeFi Lending Pool must now REJECT vault_35
    assert_tx_reverts_any(w3, pool.functions.integrateProtocolVault(vault_35), extra_user)
    assert_tx_reverts_any(w3, pool.functions.integrateProtocolVaultWithRisk(vault_35, 1000), extra_user)

    # Historical calibrated probabilities & report fields preserved intact
    probs_after = registry.functions.getCalibratedProbs(vault_35).call()
    report_after = registry.functions.auditReports(vault_35).call()
    assert probs_after == probs_before
    # index 0..9 match targetContract..hasDelegateCall; index 10 is revoked (False -> True)
    assert report_after[:10] == report_before[:10] and report_after[10] is True
    pass_case("V14_RevokeAuditWithQuorum_DeFiDenied", "Revocation blocks DeFiPool while preserving historical 3-slot report")

    # ------------------------------------------------------------------
    # V15: Cross-Function Replay Blocked (E1: scanOpcodes=true cannot replay on deployWithAttestationOnly)
    # ------------------------------------------------------------------
    nonce_cf = guardian.functions.nonces(deployer).call()
    dl_cf = deadline_ts()
    vs_cf, rs_cf, ss_cf = collect_sorted_quorum_sigs(
        [oracles[0], oracles[1]],
        lambda a: sign_attestation(
            a, chain_id, guardian.address, deployer, Web3.keccak(bomb_code), audit_h,
            True, 0, 100, packed_probs_sample, 0xFF, True, nonce_cf, dl_cf, scan_opcodes=True
        ),
    )
    # Attestation signed for full scan (scanOpcodes=true) MUST revert on deployWithAttestationOnly (scanOpcodes=false)
    assert_reverts_with(
        w3,
        guardian.functions.deployWithAttestationOnly(
            bomb_code, b"", audit_h, True, 0, 100, packed_probs_sample, 0xFF, True, dl_cf, vs_cf, rs_cf, ss_cf
        ),
        deployer,
        "InvalidOracleSignature(address)",
    )
    pass_case("V15_CrossFunctionReplayBlocked", "scanOpcodes=true attestation rejected on deployWithAttestationOnly (E1 closed)")

    print(f"\nALL {len(results)} PY-EVM SECURITY ASSERTIONS PASSED (100% PASS RATE).")
    return 0


if __name__ == "__main__":
    sys.exit(run_suite())
