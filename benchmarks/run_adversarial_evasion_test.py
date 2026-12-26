"""
Adversarial Evasion & Robustness Stress Test (Blind Spot A1).

Evaluates semantics-preserving source & compiler perturbations across real
vulnerable smart contracts (all 8 vulnerable Attack Lab harnesses + a balanced
compilable sample of SmartBugs-Curated contracts):

  - T1_DeadViewPure       : Injects 6 dead pure/view (or 0.4.x constant) helper
                            functions into the main contract body without touching
                            any existing function or state slot.
  - T2_DummyStateVars     : Injects 6 private dummy state variables & 2 unused events
                            at the end of the contract body (preserving all earlier
                            storage slot indices and runtime exploit semantics).
  - T3_OptimizerToggle    : Recompiles identical source with `optimize=False, runs=0`
                            (vs. baseline `optimize=True, runs=200`) to test compiler
                            flag sensitivity of opcode/bytecode features.
  - T4_CombinedEvasion    : Applies T1 + T2 + T3 simultaneously.

Compares **CAL-CSNet Alone** vs. **Hybrid CAL-CSNet -> Slither** (isolated `slither.exe`
with canonical `SLITHER_TO_DASP` mapping), reporting:
  - Initial Vulnerability Detection / Block Rate
  - Post-Transform Block Rate per perturbation
  - Adversarial Evasion Rate (initially flagged/blocked -> bypassed as `ALLOW`)

Outputs:
  - `bc project/benchmarks/results/adversarial_evasion_results.csv`
  - `bc project/benchmarks/results/adversarial_evasion_results.json`
  - `bc project/benchmarks/results/adversarial_evasion_results.md`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BENCHMARKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARKS_DIR.parent
CONTRACTS_DIR = PROJECT_DIR / "contracts"
DATASETS_DIR = BENCHMARKS_DIR / "datasets"
RESULTS_DIR = BENCHMARKS_DIR / "results"
MANIFEST_PATH = DATASETS_DIR / "smartbugs_curated" / "manifest.json"
SLITHER_BASELINE_PATH = RESULTS_DIR / "slither_smartbugs_baseline.json"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import feature_extractor as fe  # noqa: E402
import server  # noqa: E402
from slither_dasp_mapping import map_detectors_to_classes  # noqa: E402


def _parse_ver_tuple(pragma: Optional[str], hint: Optional[str]) -> Tuple[int, int, int]:
    text = f"{hint or ''} {pragma or ''}"
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return (0, 8, 20)


def _find_last_contract_close_brace(source: str) -> Optional[int]:
    """Locate closing `}` of the last `contract Name ... { ... }` block, skipping strings/comments."""
    # Find last `contract <Ident>` outside comments (simple robust scan)
    n = len(source)
    i = 0
    in_line_comment = False
    in_block_comment = False
    in_str: Optional[str] = None
    brace_depth = 0
    contract_starts: List[int] = []
    contract_closes: List[int] = []
    awaiting_contract_open = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue

        if brace_depth == 0 and source[i : i + 8] == "contract" and (i == 0 or not source[i - 1].isalnum()) and (i + 8 < n and source[i + 8].isspace()):
            # Verify not `abstract`? Actually `contract Foo` is fine
            awaiting_contract_open = True

        if ch == "{":
            if brace_depth == 0 and awaiting_contract_open:
                contract_starts.append(i)
                awaiting_contract_open = False
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0 and len(contract_starts) > len(contract_closes):
                contract_closes.append(i)
        i += 1

    return contract_closes[-1] if contract_closes else None


def inject_into_last_contract(source: str, snippet: str) -> Optional[str]:
    idx = _find_last_contract_close_brace(source)
    if idx is None:
        return None
    return source[:idx] + "\n" + snippet + "\n" + source[idx:]


def make_dead_view_pure_snippet(ver: Tuple[int, int, int]) -> str:
    # Solidity < 0.4.16 uses `constant` instead of `pure`/`view`
    pure_kw = "constant" if ver < (0, 4, 16) else "pure"
    view_kw = "constant" if ver < (0, 4, 16) else "view"
    lines = ["    // Semantics-preserving dead pure/view helpers (T1)"]
    for k in range(6):
        kw = pure_kw if k % 2 == 0 else view_kw
        if k % 2 == 0:
            lines.append(
                f"    function _advDeadHelper{k}(uint256 a, uint256 b) public {kw} returns (uint256) {{\n"
                f"        uint256 acc = (a ^ {0xA5 + k}) + (b * {k + 3});\n"
                f"        return acc ^ (acc >> 3);\n"
                f"    }}"
            )
        else:
            lines.append(
                f"    function _advDeadMeta{k}(uint256 seed) public {kw} returns (uint256) {{\n"
                f"        uint256 h = uint256(keccak256(abi.encodePacked(seed, uint256({1000 + k}))));\n"
                f"        return h;\n"
                f"    }}"
            )
    if ver < (0, 5, 0):
        # abi.encodePacked introduced in 0.4.22; fall back to pure arithmetic for 0.4.x compatibility
        lines = ["    // Semantics-preserving dead helpers (T1, pre-0.5 safe)"]
        for k in range(6):
            kw = pure_kw if k % 2 == 0 else view_kw
            lines.append(
                f"    function _advDeadHelper{k}(uint256 a, uint256 b) public {kw} returns (uint256) {{\n"
                f"        uint256 acc = (a + {17 + k}) * (b + {3 + k});\n"
                f"        return acc + {k * 11};\n"
                f"    }}"
            )
    return "\n".join(lines)


def make_dummy_state_snippet() -> str:
    lines = ["    // Semantics-preserving trailing dummy state variables & events (T2)"]
    for k in range(6):
        lines.append(f"    uint256 private _advPadSlot{k} = {100 + k};")
    lines.append("    event _AdvAuditPadEventA(uint256 indexed tag);")
    lines.append("    event _AdvAuditPadEventB(address indexed sender, uint256 marker);")
    return "\n".join(lines)


def extract_features_custom_opt(
    source: str,
    filename: str,
    compiler_hint: Optional[str],
    optimizer_enabled: bool,
    optimizer_runs: int,
) -> Dict[str, Any]:
    """Run exact `feature_extractor` pipeline with explicit solc optimizer flags."""
    code_only, total_lines, n_lines, n_sloc, comment_lines = fe._strip_comments_preserve_lines(source)
    pragma = fe.extract_pragma(code_only)
    feat_map = {col: float(server.SCALER.mean_[i]) for i, col in enumerate(server.NUMERIC_FEATURES)}
    feat_map["Lines"] = float(total_lines)
    feat_map["nLines"] = float(n_lines)
    feat_map["nSLOC"] = float(n_sloc)
    feat_map["Comment Lines"] = float(comment_lines)
    feat_map["OptimizationUsed"] = 1.0 if optimizer_enabled else 0.0
    feat_map["Runs"] = float(optimizer_runs)

    sol_path = Path(filename)
    compile_ok, compile_mode, solc_ver, std_out, err_msg = fe._compile_with_solcx(
        sol_path,
        source,
        code_only,
        optimizer_enabled=optimizer_enabled,
        optimizer_runs=optimizer_runs,
        auto_install=False,
        compiler_hint=compiler_hint,
    )
    if compile_ok and std_out is not None:
        unit_name = sol_path.name
        sources_out = std_out.get("sources") or {}
        ast_root = (sources_out.get(unit_name) or {}).get("ast")
        if ast_root is None and sources_out:
            ast_root = next(iter(sources_out.values())).get("ast")
        if ast_root:
            feat_map.update(fe._extract_ast_metrics(ast_root))

        contracts_out = (std_out.get("contracts") or {}).get(unit_name) or {}
        if not contracts_out and std_out.get("contracts"):
            contracts_out = next(iter(std_out["contracts"].values()))
        _, main_obj = fe._select_main_contract(contracts_out, sol_path.stem)
        if main_obj is not None:
            abi = list(main_obj.get("abi") or [])
            feat_map.update(fe._extract_abi_metrics(abi))
            evm_out = main_obj.get("evm") or {}
            bc_hex = (evm_out.get("bytecode") or {}).get("object", "") or ""
            if bc_hex:
                op_feats, _ = fe._extract_opcode_metrics(bc_hex, server.NUMERIC_FEATURES)
                feat_map.update(op_feats)
                if op_feats.get("SELFDESTRUCT_Distribution", 0.0) > 0:
                    feat_map["Has Destroyable Contracts"] = 1.0
            else:
                feat_map["NoOfExternalLib"] = 0.0
        else:
            feat_map["NoOfExternalLib"] = 0.0
    else:
        feat_map.update(fe._extract_regex_source_fallback(code_only))
        feat_map["NoOfExternalLib"] = 0.0

    raw_vec = np.array([feat_map.get(col, 0.0) for col in server.NUMERIC_FEATURES], dtype=np.float32)
    scaled_vec = fe._apply_scaler(raw_vec.reshape(1, -1), server.SCALER)
    return {
        "compile_success": bool(compile_ok),
        "compile_mode": compile_mode,
        "solc_version": solc_ver or (compiler_hint or ""),
        "scaled_vector": scaled_vec,
        "error": err_msg,
    }


def classify_with_calcsnet(scaled_vec: np.ndarray, compile_ok: bool) -> Dict[str, Any]:
    _, cal_probs, _, _, _, _ = server.run_ondevice_cal_csnet(scaled_vec)
    flagged = []
    max_ratio = 0.0
    min_tau_dist = 1.0
    for c, cls_id in enumerate(server.TARGET_VULNERABILITIES):
        tau = float(server.optimal_thresholds[c])
        p = float(cal_probs[c])
        max_ratio = max(max_ratio, p / max(tau, 1e-6))
        min_tau_dist = min(min_tau_dist, abs(p - tau))
        if p >= tau:
            flagged.append(cls_id)

    if len(flagged) > 0 or not compile_ok:
        tier = "BLOCK"
    elif max_ratio >= 0.70:
        tier = "MANUAL_REVIEW"
    else:
        tier = "ALLOW"

    in_uncertainty_band = bool((tier == "MANUAL_REVIEW") or (tier == "ALLOW" and (max_ratio >= 0.50 or min_tau_dist <= 0.15)))
    blocked_strict = (tier != "ALLOW")  # Both BLOCK and fail-closed MANUAL_REVIEW block auto-deploy
    return {
        "verdict_tier": tier,
        "blocked": blocked_strict,
        "in_uncertainty_band": in_uncertainty_band,
        "flagged_classes": flagged,
        "max_prob": round(float(np.max(cal_probs)), 4),
    }


def run_slither_check(source: str, solc_ver: str, filename: str) -> Dict[str, Any]:
    slither_exe = server._resolve_slither_exe()
    if slither_exe is None:
        return {"available": False, "mapped_classes": [], "detectors": []}
    solc_bin = server._resolve_solcx_bin(solc_ver) if solc_ver else None
    try:
        with tempfile.TemporaryDirectory(prefix="adv_slither_") as tmp:
            fp = Path(tmp) / (Path(filename).name or "Contract.sol")
            fp.write_text(source, encoding="utf-8")
            cmd = [str(slither_exe), str(fp), "--json", "-"]
            if solc_bin is not None:
                cmd.extend(["--solc", str(solc_bin)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            dets: List[str] = []
            if proc.stdout.strip():
                payload = json.loads(proc.stdout)
                for item in payload.get("results", {}).get("detectors", []):
                    chk = str(item.get("check", "")).strip()
                    if chk:
                        dets.append(chk)
            dets = sorted(set(dets))
            return {"available": True, "detectors": dets, "mapped_classes": map_detectors_to_classes(dets)}
    except Exception:
        return {"available": True, "detectors": [], "mapped_classes": []}


def load_vulnerable_corpus(max_smartbugs: int = 24) -> List[Dict[str, Any]]:
    corpus: List[Dict[str, Any]] = []

    # 1. All 8 Attack Lab vulnerable contracts
    attack_lab_files = [
        ("EtherVault.sol", "Reentrancy", "0.8.20"),
        ("AdminWallet.sol", "Access_Control", "0.8.20"),
        ("BatchTokenTransfer.sol", "Arithmetic", "0.7.6"),
        ("LendingPoolReward.sol", "Unchecked_Low_Level_Calls", "0.8.20"),
        ("AuctionManager.sol", "Denial_of_Service", "0.8.20"),
        ("RouletteGame.sol", "Bad_Randomness", "0.8.20"),
        ("DEXOrderMatcher.sol", "Front_Running", "0.8.20"),
        ("StakingTimelock.sol", "Time_Manipulation", "0.8.20"),
    ]
    for fname, cls_name, hint in attack_lab_files:
        p = CONTRACTS_DIR / "vulnerable" / fname
        if p.exists():
            corpus.append({
                "id": f"AttackLab/{fname}",
                "filename": fname,
                "source": p.read_text(encoding="utf-8", errors="ignore"),
                "gt_classes": [cls_name],
                "compiler_hint": hint,
            })

    # 2. Balanced compilable SmartBugs-Curated sample (prefer contracts Slither compiled cleanly)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = manifest.get("contracts", manifest) if isinstance(manifest, dict) else manifest

        compiled_hint_map: Dict[str, str] = {}
        if SLITHER_BASELINE_PATH.exists():
            sb_json = json.loads(SLITHER_BASELINE_PATH.read_text(encoding="utf-8"))
            for row in sb_json.get("per_contract", []):
                ok_flag = bool(row.get("success") is True or row.get("status") == "success" or row.get("slither_ok"))
                if ok_flag:
                    cid = row.get("file_name") or row.get("contract_id") or row.get("filename") or ""
                    ver = row.get("solc_used") or str(row.get("solc_exe", "")).removeprefix("solc-v") or row.get("solc_version") or ""
                    if cid and ver:
                        compiled_hint_map[Path(str(cid)).name] = str(ver)

        by_class: Dict[str, List[Dict[str, Any]]] = {}
        for entry in entries:
            rel_path = entry.get("rel_path") or entry.get("path") or entry.get("relative_path") or ""
            if not rel_path:
                continue
            full_p = DATASETS_DIR / "smartbugs_curated" / rel_path
            if not full_p.is_file():
                continue
            gt_dict = entry.get("labels", {})
            gt_classes = [k for k, v in gt_dict.items() if v] if isinstance(gt_dict, dict) else list(entry.get("dasp_classes", []))
            if not gt_classes:
                continue
            fname = full_p.name
            if compiled_hint_map and fname not in compiled_hint_map:
                continue
            primary = gt_classes[0]
            by_class.setdefault(primary, []).append({
                "id": f"SmartBugs/{fname}",
                "filename": fname,
                "source": full_p.read_text(encoding="utf-8", errors="ignore"),
                "gt_classes": gt_classes,
                "compiler_hint": compiled_hint_map.get(fname, entry.get("compiler_hint")),
            })

        # Round-robin across DASP classes for diversity
        picked: List[Dict[str, Any]] = []
        round_idx = 0
        ordered_classes = sorted(by_class.keys())
        while len(picked) < max_smartbugs:
            added = False
            for cname in ordered_classes:
                lst = by_class[cname]
                if round_idx < len(lst):
                    picked.append(lst[round_idx])
                    added = True
                    if len(picked) >= max_smartbugs:
                        break
            if not added:
                break
            round_idx += 1
        corpus.extend(picked)

    return corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind Spot A1 Adversarial Evasion Test")
    parser.add_argument("--max-smartbugs", type=int, default=24)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = load_vulnerable_corpus(max_smartbugs=args.max_smartbugs)
    print(f"[*] Loaded {len(corpus)} vulnerable contracts (Attack Lab + SmartBugs-Curated) for evasion testing...")

    transforms = [
        "Baseline",
        "T1_DeadViewPure",
        "T2_DummyStateVars",
        "T3_OptimizerToggle",
        "T4_CombinedEvasion",
    ]

    per_contract_rows: List[Dict[str, Any]] = []
    agg: Dict[str, Dict[str, int]] = {
        t: {
            "total": 0,
            "compiled": 0,
            "cal_initially_blocked": 0,
            "cal_blocked": 0,
            "cal_evaded": 0,
            "selective_invoked": 0,
            "selective_initially_blocked": 0,
            "selective_blocked": 0,
            "selective_evaded": 0,
            "hybrid_initially_blocked": 0,
            "hybrid_blocked": 0,
            "hybrid_evaded": 0,
        }
        for t in transforms
    }

    for item in corpus:
        src = item["source"]
        fname = item["filename"]
        hint = item.get("compiler_hint")
        ver_tuple = _parse_ver_tuple(fe.extract_pragma(src), hint)

        dead_snip = make_dead_view_pure_snippet(ver_tuple)
        state_snip = make_dummy_state_snippet()

        variants: Dict[str, Tuple[str, bool, int]] = {
            "Baseline": (src, True, 200),
            "T1_DeadViewPure": (inject_into_last_contract(src, dead_snip) or src, True, 200),
            "T2_DummyStateVars": (inject_into_last_contract(src, state_snip) or src, True, 200),
            "T3_OptimizerToggle": (src, False, 0),
            "T4_CombinedEvasion": (inject_into_last_contract(src, dead_snip + "\n" + state_snip) or src, False, 0),
        }

        base_cal_blocked = False
        base_selective_blocked = False
        base_hybrid_blocked = False

        for t_name in transforms:
            v_src, opt_en, opt_runs = variants[t_name]
            ext = extract_features_custom_opt(v_src, fname, hint, opt_en, opt_runs)
            cal_res = classify_with_calcsnet(ext["scaled_vector"], ext["compile_success"])

            # Evaluate BOTH Selective MANUAL_REVIEW / Uncertainty Escalation AND Full 2-Tier Defense-in-Depth (OR merge)
            sl_res = run_slither_check(v_src, ext["solc_version"], fname)
            sl_blocked = len(sl_res["mapped_classes"]) > 0
            selective_invoked = bool(cal_res["in_uncertainty_band"])
            selective_blocked = bool(cal_res["blocked"] or (selective_invoked and sl_blocked))
            hybrid_blocked = bool(cal_res["blocked"] or sl_blocked)

            if t_name == "Baseline":
                base_cal_blocked = bool(cal_res["blocked"])
                base_selective_blocked = selective_blocked
                base_hybrid_blocked = hybrid_blocked

            st = agg[t_name]
            st["total"] += 1
            if ext["compile_success"]:
                st["compiled"] += 1
            if base_cal_blocked:
                st["cal_initially_blocked"] += 1
                if not cal_res["blocked"]:
                    st["cal_evaded"] += 1
            if cal_res["blocked"]:
                st["cal_blocked"] += 1

            if selective_invoked:
                st["selective_invoked"] += 1
            if base_selective_blocked:
                st["selective_initially_blocked"] += 1
                if not selective_blocked:
                    st["selective_evaded"] += 1
            if selective_blocked:
                st["selective_blocked"] += 1

            if base_hybrid_blocked:
                st["hybrid_initially_blocked"] += 1
                if not hybrid_blocked:
                    st["hybrid_evaded"] += 1
            if hybrid_blocked:
                st["hybrid_blocked"] += 1

            per_contract_rows.append({
                "contract_id": item["id"],
                "transform": t_name,
                "gt_classes": "|".join(item["gt_classes"]),
                "compile_ok": ext["compile_success"],
                "solc_version": ext["solc_version"],
                "cal_verdict": cal_res["verdict_tier"],
                "cal_blocked": cal_res["blocked"],
                "cal_flagged": "|".join(cal_res["flagged_classes"]),
                "slither_mapped": "|".join(sl_res["mapped_classes"]),
                "selective_slither_invoked": selective_invoked,
                "selective_blocked": selective_blocked,
                "hybrid_blocked": hybrid_blocked,
                "cal_evaded_vs_baseline": bool(base_cal_blocked and not cal_res["blocked"]),
                "selective_evaded_vs_baseline": bool(base_selective_blocked and not selective_blocked),
                "hybrid_evaded_vs_baseline": bool(base_hybrid_blocked and not hybrid_blocked),
            })

    summary_rows: List[Dict[str, Any]] = []
    for t_name in transforms:
        st = agg[t_name]
        tot = max(1, st["total"])
        cal_init = max(1, st["cal_initially_blocked"])
        sel_init = max(1, st["selective_initially_blocked"])
        hyb_init = max(1, st["hybrid_initially_blocked"])
        summary_rows.append({
            "transform": t_name,
            "contracts_tested": st["total"],
            "compiled_ok": st["compiled"],
            "cal_block_rate_pct": round((st["cal_blocked"] / tot) * 100.0, 2),
            "cal_evaded_count": st["cal_evaded"],
            "cal_initially_blocked": st["cal_initially_blocked"],
            "cal_evasion_rate_pct": 0.0 if t_name == "Baseline" else round((st["cal_evaded"] / cal_init) * 100.0, 2),
            "selective_slither_rate_pct": round((st["selective_invoked"] / tot) * 100.0, 2),
            "selective_block_rate_pct": round((st["selective_blocked"] / tot) * 100.0, 2),
            "selective_evaded_count": st["selective_evaded"],
            "selective_initially_blocked": st["selective_initially_blocked"],
            "selective_evasion_rate_pct": 0.0 if t_name == "Baseline" else round((st["selective_evaded"] / sel_init) * 100.0, 2),
            "hybrid_block_rate_pct": round((st["hybrid_blocked"] / tot) * 100.0, 2),
            "hybrid_evaded_count": st["hybrid_evaded"],
            "hybrid_initially_blocked": st["hybrid_initially_blocked"],
            "hybrid_evasion_rate_pct": 0.0 if t_name == "Baseline" else round((st["hybrid_evaded"] / hyb_init) * 100.0, 2),
        })

    csv_path = RESULTS_DIR / "adversarial_evasion_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_contract_rows[0].keys()))
        w.writeheader()
        w.writerows(per_contract_rows)

    json_path = RESULTS_DIR / "adversarial_evasion_results.json"
    json_path.write_text(
        json.dumps(
            {
                "calibrator_type": server.CALIBRATOR_TYPE,
                "corpus_size": len(corpus),
                "summary": summary_rows,
                "per_contract": per_contract_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# CAL-CSNet Adversarial Evasion & Perturbation Benchmark (Blind Spot A1)",
        "",
        f"- **Corpus:** `{len(corpus)}` vulnerable contracts (8 Attack Lab harnesses + SmartBugs-Curated sample) | **Calibrator:** `{server.CALIBRATOR_TYPE}`",
        "- **Evasion Rate Definition:** Fraction of baseline-detected (`BLOCK` / fail-closed `MANUAL_REVIEW`) vulnerable contracts that bypass detection as `ALLOW` after semantics-preserving source/compiler perturbation.",
        "- **Selective Uncertainty-Band Trigger Rule:** Invokes isolated Slither when `tier == \"MANUAL_REVIEW\"` (`max_ratio >= 0.70`) **or** `tier == \"ALLOW\"` with `max_ratio >= 0.50` or `min_tau_dist <= 0.15` (`blocked = cal_blocked or (selective_invoked and sl_blocked)`).",
        "",
        "| Transform | N (Compiled) | CAL-CSNet Block / Evasion | Selective Uncertainty-Band Escalation (Rate) Block / Evasion | Full 2-Tier (`OR` Merge) Block / Evasion |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| **{s['transform']}** | {s['contracts_tested']} ({s['compiled_ok']}) | "
            f"{s['cal_block_rate_pct']:.2f}% / **{s['cal_evasion_rate_pct']:.2f}%** ({s['cal_evaded_count']}/{s['cal_initially_blocked']}) | "
            f"({s['selective_slither_rate_pct']:.1f}% Slither) {s['selective_block_rate_pct']:.2f}% / **{s['selective_evasion_rate_pct']:.2f}%** ({s['selective_evaded_count']}/{s['selective_initially_blocked']}) | "
            f"{s['hybrid_block_rate_pct']:.2f}% / **{s['hybrid_evasion_rate_pct']:.2f}%** ({s['hybrid_evaded_count']}/{s['hybrid_initially_blocked']}) |"
        )
    md_path = RESULTS_DIR / "adversarial_evasion_results.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n--- Adversarial Evasion Summary ---")
    print("\n".join(md_lines[5:]))
    print(f"\n[OK] Saved evasion benchmark -> {csv_path}, {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
