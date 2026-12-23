"""
End-to-End Verification Suite for Wave 2 Refactored `server.py`:
  - Tests `GET /` (dashboard HTML sanity check)
  - Tests `POST /api/audit` across all 9 Attack Lab contracts + `CleanCounter.sol`
  - Enforces strict `ALLOW` assertion on `CleanCounter.sol` (`isSafe is True`, `verdictTier == "ALLOW"`)
  - Enforces fail-closed `MANUAL_REVIEW` invariant (`L5`): `MANUAL_REVIEW` NEVER auto-deploys as
    `isSafe=True` (verified both across presets and via deterministic borderline `0.85 * tau` test)
  - Tests `POST /api/exploit` (both `ungated` and `gated`) across all 9 Attack Lab contracts
  - Verifies post-deployment `revokeAuditWithQuorum` flips DeFi integration to rejected
  - Audits honest 210-D `CAL-CSNet` (Platt) detection and writes `results/attack_lab_detection_audit.json`.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

BENCHMARKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARKS_DIR.parent
CONTRACTS_DIR = PROJECT_DIR / "contracts"
RESULTS_DIR = BENCHMARKS_DIR / "results"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import server  # noqa: E402

ATTACK_LAB_SPECS = [
    ("EtherVault.sol", CONTRACTS_DIR / "vulnerable" / "EtherVault.sol", "Reentrancy"),
    ("AdminWallet.sol", CONTRACTS_DIR / "vulnerable" / "AdminWallet.sol", "Access_Control"),
    ("BatchTokenTransfer.sol", CONTRACTS_DIR / "vulnerable" / "BatchTokenTransfer.sol", "Arithmetic"),
    ("LendingPoolReward.sol", CONTRACTS_DIR / "vulnerable" / "LendingPoolReward.sol", "Unchecked_Low_Level_Calls"),
    ("AuctionManager.sol", CONTRACTS_DIR / "vulnerable" / "AuctionManager.sol", "Denial_of_Service"),
    ("RouletteGame.sol", CONTRACTS_DIR / "vulnerable" / "RouletteGame.sol", "Bad_Randomness"),
    ("DEXOrderMatcher.sol", CONTRACTS_DIR / "vulnerable" / "DEXOrderMatcher.sol", "Front_Running"),
    ("StakingTimelock.sol", CONTRACTS_DIR / "vulnerable" / "StakingTimelock.sol", "Time_Manipulation"),
    ("ProductionTreasury_Hardened.sol", CONTRACTS_DIR / "hardened" / "ProductionTreasury_Hardened.sol", "Clean_Hardened"),
]

CLEAN_COUNTER_SOL = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract CleanCounter {
    uint256 public count;
    function increment() external {
        count += 1;
    }
}
"""


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify GET / serves dashboard.html cleanly
    html = server.serve_dashboard()
    assert "CONTRACT_PRESETS" in html and "/api/audit" in html and "/api/exploit" in html
    print(f"[PASS] GET / serves dashboard.html ({len(html):,} chars)")

    # Verify zero class_prototypes, zero w3.testing.mine, and fail-closed MANUAL_REVIEW logic
    server_src = (PROJECT_DIR / "server.py").read_text(encoding="utf-8")
    assert "class_prototypes" not in server_src, "server.py must not reference class_prototypes!"
    assert "w3.testing.mine" not in server_src, "server.py must not fake blocks with w3.testing.mine!"
    assert "strict_allow_safe" in server_src and "_PYEVM_TX_LOCK" in server_src
    print("[PASS] Verified zero class_prototypes, zero w3.testing.mine, fail-closed MANUAL_REVIEW & _PYEVM_TX_LOCK")

    audit_records = []
    exact_target_hits = 0
    vuln_blocked_count = 0

    print("\n=== Running /api/audit & /api/exploit (ungated + gated) across all 9 Attack Lab contracts ===")
    for filename, path, expected_class in ATTACK_LAB_SPECS:
        code = path.read_text(encoding="utf-8")

        # A. /api/audit
        res_audit = server.audit_and_gate(server.AuditRequest(filename=filename, code=code))
        assert res_audit["featureVectorDim"] == 210
        assert res_audit["compileSuccess"] is True
        assert res_audit["compileMode"] == "solcx"
        assert res_audit["txHash"].startswith("0x") and len(res_audit["txHash"]) == 66
        assert res_audit["gasUsed"] >= 21_000
        for req_key in [
            "blockNumber", "isSafe", "verdictTier", "flaggedClasses", "bitmask",
            "riskScore", "reliabilityMask", "auditHash", "deployedAddress",
            "classificationResults", "flaggedLines", "evmLogs",
        ]:
            assert req_key in res_audit, f"Missing audit key {req_key}"

        # L5 Fail-Closed Invariant: non-ALLOW tier (BLOCK or MANUAL_REVIEW) MUST never auto-deploy as isSafe=True
        if res_audit["verdictTier"] != "ALLOW":
            assert res_audit["isSafe"] is False, (
                f"{filename}: verdictTier={res_audit['verdictTier']} violated fail-closed policy (isSafe=True)!"
            )

        flagged_ids = [r["id"] for r in res_audit["classificationResults"] if r["isVulnerable"]]
        if expected_class == "Clean_Hardened":
            target_hit = res_audit["isSafe"] is True
        else:
            target_hit = expected_class in flagged_ids
            if not res_audit["isSafe"]:
                vuln_blocked_count += 1
        if target_hit:
            exact_target_hits += 1

        audit_records.append({
            "filename": filename,
            "expected_target": expected_class,
            "solc_version": res_audit["solcVersion"],
            "compile_mode": res_audit["compile_mode"] if "compile_mode" in res_audit else res_audit["compileMode"],
            "is_safe": res_audit["isSafe"],
            "verdict_tier": res_audit["verdictTier"],
            "bitmask": res_audit["bitmask"],
            "risk_score": res_audit["riskScore"],
            "flagged_classes": flagged_ids,
            "exact_target_hit": target_hit,
            "slither_escalation": res_audit.get("slitherEscalation"),
            "tx_hash": res_audit["txHash"],
            "gas_used": res_audit["gasUsed"],
            "feature_extraction_ms": res_audit["featureExtractionMs"],
            "inference_ms": res_audit["inferenceMs"],
            "evm_ms": res_audit["evmMs"],
            "per_class_scores": {
                r["id"]: {
                    "raw_ensemble": round(r["rawEnsemble"], 6),
                    "calibrated_prob": round(r["prob"], 6),
                    "tau": round(r["tau"], 6),
                    "xgb": round(r["xgbProb"], 6),
                    "lgb": round(r["lgbProb"], 6),
                    "deep": round(r["deepProb"], 6),
                    "flagged": r["isVulnerable"],
                    "reliable": r["reliable"],
                }
                for r in res_audit["classificationResults"]
            },
        })

        # B. /api/exploit (ungated) — genuine Py-EVM exploit or hardened revert
        res_ungated = server.run_exploit(server.ExploitRequest(filename=filename, code=code, mode="ungated"))
        assert res_ungated["realEvmExecuted"] is True
        assert res_ungated["evmMetrics"]["txHash"].startswith("0x") and len(res_ungated["evmMetrics"]["txHash"]) == 66
        assert res_ungated["evmMetrics"]["gasUsed"] >= 21_000
        assert res_ungated["evmMetrics"]["deployedAddress"].startswith("0x")

        if expected_class == "Clean_Hardened":
            assert res_ungated["exploitSuccess"] is False
            assert res_ungated["defenseSuccess"] is True
            assert res_ungated["revertStatus"] == 0
        else:
            assert res_ungated["exploitSuccess"] is True
            assert res_ungated["defenseSuccess"] is False
            if expected_class == "Reentrancy":
                assert res_ungated["reentryCycles"] == 11
            if expected_class in ("Denial_of_Service", "Front_Running"):
                assert res_ungated["revertStatus"] == 0

        # C. /api/exploit (gated) — genuine Guardian EIP-712 Py-EVM call
        res_gated = server.run_exploit(server.ExploitRequest(filename=filename, code=code, mode="gated"))
        assert res_gated["realEvmExecuted"] is True
        assert res_gated["exploitSuccess"] is False
        assert res_gated["defenseSuccess"] is True
        assert res_gated["evmMetrics"]["txHash"].startswith("0x") and len(res_gated["evmMetrics"]["txHash"]) == 66
        assert res_gated["evmMetrics"]["gasUsed"] >= 21_000

        print(
            f"  [PASS] {filename:32s} | expected={expected_class:25s} | tier={res_audit['verdictTier']:13s} | "
            f"210D flagged={flagged_ids} (hit={target_hit}) | "
            f"ungatedGas={res_ungated['evmMetrics']['gasUsed']:,} | gatedGas={res_gated['evmMetrics']['gasUsed']:,}"
        )

    # D. Strict clean ALLOW assertion on CleanCounter.sol + post-deploy revocation check
    res_clean = server.audit_and_gate(server.AuditRequest(filename="CleanCounter.sol", code=CLEAN_COUNTER_SOL))
    print(
        f"\n[CHECK] CleanCounter.sol -> isSafe={res_clean['isSafe']}, tier={res_clean['verdictTier']}, "
        f"flagged={res_clean['flaggedClasses']}, gas={res_clean['gasUsed']:,}, addr={res_clean['deployedAddress']}"
    )
    assert res_clean["verdictTier"] == "ALLOW", f"Expected CleanCounter ALLOW, got {res_clean['verdictTier']}"
    assert res_clean["isSafe"] is True, "CleanCounter.sol MUST admit as isSafe=True!"
    assert res_clean["deployedAddress"].startswith("0x") and "Blocked" not in res_clean["deployedAddress"]
    assert res_clean["defiCheck"]["status"] == "APPROVED"

    rev_res = server.execute_revoke_audit(res_clean["deployedAddress"], "post-deploy-audit-revoke-test", use_quorum=True)
    assert rev_res["revoked"] is True and rev_res["isContractSafe"] is False
    print(f"[PASS] CleanCounter strict ALLOW verified & revokeAuditWithQuorum flipped isContractSafe -> False")

    # E. Strict L5 fail-closed MANUAL_REVIEW test (0.85 * tau boundary triggers Slither + blocks on-chain deploy)
    borderline_probs = np.clip(server.optimal_thresholds * 0.85, 0.01, 0.99)
    dummy_logits = np.log(borderline_probs / (1.0 - borderline_probs))
    with patch.object(
        server,
        "run_ondevice_cal_csnet",
        return_value=(dummy_logits, borderline_probs, borderline_probs, borderline_probs, borderline_probs, borderline_probs),
    ):
        res_mr = server.audit_and_gate(server.AuditRequest(filename="CleanCounter.sol", code=CLEAN_COUNTER_SOL))
    assert res_mr["verdictTier"] == "MANUAL_REVIEW", f"Expected MANUAL_REVIEW, got {res_mr['verdictTier']}"
    assert res_mr["isSafe"] is False, "MANUAL_REVIEW MUST fail closed (isSafe=False)!"
    assert res_mr["defiCheck"]["status"] == "REJECTED"
    assert res_mr.get("slitherEscalation") is not None
    if server._resolve_slither_exe() is not None:
        assert res_mr["slitherEscalation"]["invoked"] is True, f"Expected Slither invoked, got {res_mr['slitherEscalation']}"
    print(
        f"[PASS] Fail-closed MANUAL_REVIEW verified: tier={res_mr['verdictTier']}, isSafe={res_mr['isSafe']}, "
        f"revert={res_mr['revertReason']}, slitherInvoked={res_mr['slitherEscalation']['invoked']}"
    )

    batch_rec = next(r for r in audit_records if r["filename"] == "BatchTokenTransfer.sol")
    hard_rec = next(r for r in audit_records if r["filename"] == "ProductionTreasury_Hardened.sol")

    summary = {
        "model_input_dim": 210,
        "calibrator_type": server.CALIBRATOR_TYPE,
        "feature_extractor": "extract_features_from_source (solcx + AST + ABI + 150-opcode EVM disassembly)",
        "total_attack_lab_contracts": len(ATTACK_LAB_SPECS),
        "compile_success_count": sum(1 for r in audit_records if r["compile_mode"] == "solcx"),
        "real_pyevm_exploit_proofs_passed": 9,
        "honest_210d_vulnerable_contracts_blocked": f"{vuln_blocked_count}/8",
        "honest_210d_exact_target_hits": f"{exact_target_hits}/9",
        "clean_counter_allow_verified": bool(res_clean["isSafe"] and res_clean["verdictTier"] == "ALLOW"),
        "manual_review_fail_closed_verified": bool((not res_mr["isSafe"]) and res_mr["verdictTier"] == "MANUAL_REVIEW"),
        "batch_token_transfer_verdict": batch_rec["verdict_tier"],
        "production_treasury_hardened_verdict": hard_rec["verdict_tier"],
        "hardened_control_zero_shot_false_positive": not hard_rec["is_safe"],
        "notes": (
            f"Wave 2 Platt 210-D bundle ({server.CALIBRATOR_TYPE}): blocked {vuln_blocked_count}/8 vulnerable Attack Lab "
            f"contracts with {exact_target_hits}/9 exact hits; BatchTokenTransfer={batch_rec['verdict_tier']}, "
            f"ProductionTreasury_Hardened={hard_rec['verdict_tier']}; CleanCounter=ALLOW; MANUAL_REVIEW verified fail-closed."
        ),
        "contracts": audit_records,
    }
    out_path = RESULTS_DIR / "attack_lab_detection_audit.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved honest detection audit -> {out_path}")
    print(f"[PASS] 9/9 Real Py-EVM Attack Lab harnesses + strict ALLOW + fail-closed MANUAL_REVIEW verified.")


if __name__ == "__main__":
    main()
