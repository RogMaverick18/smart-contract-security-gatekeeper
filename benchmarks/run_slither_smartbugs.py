"""
Slither Static Analysis Baseline on SmartBugs-Curated (143 Contracts)
=====================================================================

Executes Trail of Bits `slither.exe` (from the isolated scratch venv to avoid
downgrading `web3==8.0.0` in Python 3.12) across all 143 SmartBugs-Curated
contracts using matched `~/.solcx/solc-v*` binaries, maps Slither's detectors
deterministically to the 8 DASP categories, evaluates against SmartBugs ground
truth (including failed contracts honestly as all-zero / failed accounting AND
reporting compiled-only metrics separately), and measures per-contract wall-clock
latency (`mean`, `median`, `p95`, `p99` ms).

Outputs:
- `bc project/benchmarks/results/slither_smartbugs_baseline.json`
- `bc project/benchmarks/results/slither_smartbugs_baseline.md`
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

BENCHMARKS_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BENCHMARKS_DIR / "datasets"
RESULTS_DIR = BENCHMARKS_DIR / "results"
MANIFEST_PATH = DATASETS_DIR / "smartbugs_curated" / "manifest.json"


def _resolve_slither_exe() -> Path:
    env_bin = os.environ.get("SLITHER_BIN")
    if env_bin:
        return Path(env_bin)
    which_bin = shutil.which("slither")
    if which_bin:
        return Path(which_bin)
    local_venv = BENCHMARKS_DIR / ".slither_venv" / ("Scripts/slither.exe" if os.name == "nt" else "bin/slither")
    if local_venv.exists():
        return local_venv
    return Path("slither")


SLITHER_EXE = _resolve_slither_exe()
SOLCX_DIR = Path.home() / ".solcx"

TARGET_VULNERABILITIES = [
    "Reentrancy",
    "Access_Control",
    "Arithmetic",
    "Unchecked_Low_Level_Calls",
    "Denial_of_Service",
    "Bad_Randomness",
    "Front_Running",
    "Time_Manipulation",
]

# Deterministic, semantic Slither detector -> DASP-8 mapping (pre-specified)
SLITHER_TO_DASP: Dict[str, List[str]] = {
    "Reentrancy": [
        "reentrancy-eth",
        "reentrancy-no-eth",
        "reentrancy-benign",
        "reentrancy-events",
        "reentrancy-balance",
    ],
    "Access_Control": [
        "suicidal",
        "arbitrary-send-eth",
        "arbitrary-send-erc20",
        "arbitrary-send-erc20-permit",
        "tx-origin",
        "controlled-delegatecall",
        "protected-vars",
        "unprotected-upgrade",
    ],
    "Arithmetic": [
        "divide-before-multiply",
        "incorrect-exp",
        "incorrect-unary",
    ],
    "Unchecked_Low_Level_Calls": [
        "unchecked-lowlevel",
        "unchecked-send",
        "unchecked-transfer",
        "unused-return",
    ],
    "Denial_of_Service": [
        "calls-loop",
        "msg-value-loop",
        "delegatecall-loop",
        "locked-ether",
        "return-bomb",
        "costly-loop",
    ],
    "Bad_Randomness": [
        "weak-prng",
        "gelato-unprotected-randomness",
    ],
    "Front_Running": [],
    "Time_Manipulation": [
        "timestamp",
    ],
}

DETECTOR_TO_CLASS: Dict[str, str] = {}
for cls_name, det_list in SLITHER_TO_DASP.items():
    for det_id in det_list:
        DETECTOR_TO_CLASS[det_id] = cls_name


def _ver_tuple(v: str) -> Tuple[int, int, int]:
    parts = [int(x) for x in re.findall(r"\d+", v)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)  # type: ignore[return-value]


def discover_solcx_binaries() -> Dict[str, Path]:
    bins: Dict[str, Path] = {}
    if not SOLCX_DIR.exists():
        return bins
    for sub in SOLCX_DIR.iterdir():
        if sub.is_dir() and sub.name.startswith("solc-v"):
            exe = sub / "solc.exe"
            if exe.exists():
                ver = sub.name.replace("solc-v", "")
                bins[ver] = exe
    return dict(sorted(bins.items(), key=lambda kv: _ver_tuple(kv[0])))


def pick_candidate_solcs(
    pragma: Optional[str],
    hint: Optional[str],
    solc_bins: Dict[str, Path],
) -> List[str]:
    """Order installed solc binaries matching pragma / compiler_hint first."""
    installed = list(solc_bins.keys())
    candidates: List[str] = []

    if hint and hint in solc_bins:
        candidates.append(hint)

    if hint:
        ht = _ver_tuple(hint)
        same_minor_ge = [v for v in installed if _ver_tuple(v)[:2] == ht[:2] and _ver_tuple(v) >= ht]
        same_minor_le = [v for v in reversed(installed) if _ver_tuple(v)[:2] == ht[:2] and _ver_tuple(v) < ht]
        for v in same_minor_ge + same_minor_le:
            if v not in candidates:
                candidates.append(v)

    if pragma:
        m = re.search(r"0\.(\d+)\.(\d+)", pragma)
        if m:
            minor = int(m.group(1))
            for v in installed:
                if _ver_tuple(v)[1] == minor and v not in candidates:
                    candidates.append(v)

    for fallback in ["0.4.25", "0.4.24", "0.4.19", "0.4.26", "0.4.11", "0.5.17"]:
        if fallback in solc_bins and fallback not in candidates:
            candidates.append(fallback)
    return candidates[:4]


def run_slither_on_contract(
    sol_path: Path,
    candidate_versions: List[str],
    solc_bins: Dict[str, Path],
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Run slither.exe on a contract, trying candidate solc binaries on compile mismatch."""
    t_total_start = time.perf_counter()
    last_err = ""
    used_solc = ""

    for ver in candidate_versions:
        solc_exe = solc_bins[ver]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(SLITHER_EXE), str(sol_path), "--solc", str(solc_exe), "--json", "-"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            used_solc = ver
            stdout = (proc.stdout or "").strip()
            if stdout:
                try:
                    payload = json.loads(stdout)
                    if payload.get("success") is True:
                        detectors = (payload.get("results") or {}).get("detectors") or []
                        checks = sorted({str(d.get("check", "")) for d in detectors if d.get("check")})
                        return {
                            "success": True,
                            "timeout": False,
                            "solc_used": ver,
                            "latency_ms": elapsed_ms,
                            "total_elapsed_ms": (time.perf_counter() - t_total_start) * 1000.0,
                            "detectors_triggered": checks,
                            "num_findings": len(detectors),
                            "error": "",
                        }
                    last_err = str(payload.get("error") or proc.stderr or "slither json success=false")[:300]
                except json.JSONDecodeError:
                    last_err = (proc.stderr or stdout)[:300]
            else:
                last_err = (proc.stderr or f"returncode={proc.returncode}")[:300]
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "timeout": True,
                "solc_used": ver,
                "latency_ms": timeout_s * 1000.0,
                "total_elapsed_ms": (time.perf_counter() - t_total_start) * 1000.0,
                "detectors_triggered": [],
                "num_findings": 0,
                "error": f"Timeout after {timeout_s}s",
            }

    return {
        "success": False,
        "timeout": False,
        "solc_used": used_solc,
        "latency_ms": (time.perf_counter() - t_total_start) * 1000.0,
        "total_elapsed_ms": (time.perf_counter() - t_total_start) * 1000.0,
        "detectors_triggered": [],
        "num_findings": 0,
        "error": last_err,
    }


def score_predictions(Y_true: np.ndarray, Y_pred: np.ndarray, mask: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    per_class: Dict[str, Any] = {}
    precs, recs, f1s, mccs = [], [], [], []
    for c_idx, cname in enumerate(TARGET_VULNERABILITIES):
        valid = mask[:, c_idx]
        yt = Y_true[valid, c_idx]
        yp = Y_pred[valid, c_idx]
        prec = float(precision_score(yt, yp, zero_division=0))
        rec = float(recall_score(yt, yp, zero_division=0))
        f1 = float(f1_score(yt, yp, zero_division=0))
        mcc = float(matthews_corrcoef(yt, yp)) if (len(np.unique(yt)) > 1 and len(np.unique(yp)) > 1) else 0.0
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        per_class[cname] = {
            "n_covered": int(valid.sum()),
            "positives": int(yt.sum()),
            "predicted_positives": int(yp.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "mcc": mcc,
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        mccs.append(mcc)

    macro = {
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_f1": float(np.mean(f1s)),
        "macro_mcc": float(np.mean(mccs)),
        "micro_f1": float(f1_score(Y_true[mask], Y_pred[mask], zero_division=0)),
    }
    return per_class, macro


def latency_stats(ms_list: List[float]) -> Dict[str, float]:
    if not ms_list:
        return {"count": 0, "mean_ms": 0.0, "std_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(ms_list, dtype=float)
    return {
        "count": int(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=0)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def main() -> None:
    assert SLITHER_EXE.exists(), f"Missing slither.exe at {SLITHER_EXE}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    contracts = manifest["contracts"]
    solc_bins = discover_solcx_binaries()
    print(f"[*] Running Slither across {len(contracts)} SmartBugs-Curated contracts using {len(solc_bins)} solc versions...")

    n = len(contracts)
    c_len = len(TARGET_VULNERABILITIES)
    Y_true = np.zeros((n, c_len), dtype=int)
    mask = np.zeros((n, c_len), dtype=bool)
    Y_pred = np.zeros((n, c_len), dtype=int)
    compiled_flags = np.zeros(n, dtype=bool)

    per_contract_records: List[Dict[str, Any]] = []
    latencies_all: List[float] = []
    latencies_success: List[float] = []

    for i, rec in enumerate(contracts):
        sol_path = Path(rec["abs_path"])
        lbls = rec["labels"]
        for c_idx, cname in enumerate(TARGET_VULNERABILITIES):
            v = lbls.get(cname)
            if v is not None:
                Y_true[i, c_idx] = int(v)
                mask[i, c_idx] = True

        cand_vers = pick_candidate_solcs(rec.get("pragma"), rec.get("compiler_hint"), solc_bins)
        res = run_slither_on_contract(sol_path, cand_vers, solc_bins, timeout_s=30.0)
        compiled_flags[i] = bool(res["success"])
        latencies_all.append(res["latency_ms"])
        if res["success"]:
            latencies_success.append(res["latency_ms"])

        mapped_classes = sorted({
            DETECTOR_TO_CLASS[d] for d in res["detectors_triggered"] if d in DETECTOR_TO_CLASS
        })
        for cname in mapped_classes:
            Y_pred[i, TARGET_VULNERABILITIES.index(cname)] = 1

        per_contract_records.append(
            {
                "contract_id": rec["contract_id"],
                "file_name": rec["file_name"],
                "source_category": rec.get("source_category", ""),
                "pragma": rec.get("pragma"),
                "compiler_hint": rec.get("compiler_hint"),
                **res,
                "mapped_dasp_classes": mapped_classes,
            }
        )
        if (i + 1) % 25 == 0 or (i + 1) == n:
            print(f"    [{i + 1}/{n}] succeeded={int(compiled_flags[:i+1].sum())}, last={rec['file_name']} ({res['latency_ms']:.0f} ms)")

    per_class_all, macro_all = score_predictions(Y_true, Y_pred, mask)
    per_class_ok, macro_ok = score_predictions(Y_true[compiled_flags], Y_pred[compiled_flags], mask[compiled_flags])

    n_success = int(compiled_flags.sum())
    n_timeout = int(sum(1 for r in per_contract_records if r["timeout"]))
    n_fail = n - n_success

    summary = {
        "slither_exe": str(SLITHER_EXE),
        "dataset": "smartbugs_curated",
        "n_total": n,
        "n_succeeded": n_success,
        "n_failed": n_fail,
        "n_timeouts": n_timeout,
        "success_rate_pct": 100.0 * n_success / n,
        "detector_to_dasp_mapping": SLITHER_TO_DASP,
        "latency_succeeded_single_run": latency_stats(latencies_success),
        "latency_all_final_attempt": latency_stats(latencies_all),
        "metrics_all_143": {"macro": macro_all, "per_class": per_class_all},
        "metrics_compiled_only": {"n_contracts": n_success, "macro": macro_ok, "per_class": per_class_ok},
        "failed_contracts": [
            {"contract_id": r["contract_id"], "pragma": r["pragma"], "solc_used": r["solc_used"], "timeout": r["timeout"], "error": r["error"]}
            for r in per_contract_records if not r["success"]
        ],
        "per_contract": per_contract_records,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "slither_smartbugs_baseline.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown summary
    lat_s = summary["latency_succeeded_single_run"]
    md: List[str] = []
    md.append("# Slither Static Analysis Baseline on SmartBugs-Curated (143 Contracts)")
    md.append("")
    md.append("## 1. Execution & Compilation Accounting")
    md.append(f"- **Tool:** Trail of Bits `slither` (`0.11.6`, isolated scratch venv) paired with `~/.solcx/solc-v*` binaries (`30s` per-contract timeout).")
    md.append(f"- **Outcome:** **{n_success} / {n} ({summary['success_rate_pct']:.1f}%)** succeeded; **{n_fail}** failed (**{n_timeout}** timeouts, **{n_fail - n_timeout}** compiler/parser errors).")
    md.append(f"- **Latency (Succeeded Contracts, `n={lat_s['count']}`):** Mean = **{lat_s['mean_ms']:.1f} +/- {lat_s['std_ms']:.1f} ms**, Median = **{lat_s['median_ms']:.1f} ms**, p95 = **{lat_s['p95_ms']:.1f} ms**, p99 = **{lat_s['p99_ms']:.1f} ms**.")
    md.append("")
    md.append("## 2. Deterministic Slither Detector -> DASP-8 Mapping")
    md.append("")
    md.append("| DASP Class | Mapped Slither Detectors |")
    md.append("| :--- | :--- |")
    for cname, dets in SLITHER_TO_DASP.items():
        det_str = ", ".join(f"`{d}`" for d in dets) if dets else "*None (no Slither detector exists)*"
        md.append(f"| {cname} | {det_str} |")
    md.append("")
    md.append("## 3. Detection Performance on SmartBugs-Curated (`All 143` vs. `Compiled-Only`)")
    md.append("")
    md.append(f"- **All 143 Contracts:** Macro-F1 = **{macro_all['macro_f1']*100:.2f}%**, Macro-Precision = **{macro_all['macro_precision']*100:.2f}%**, Macro-Recall = **{macro_all['macro_recall']*100:.2f}%**, Macro-MCC = **{macro_all['macro_mcc']:.4f}**, Micro-F1 = **{macro_all['micro_f1']*100:.2f}%**.")
    md.append(f"- **Compiled-Only (`n={n_success}`):** Macro-F1 = **{macro_ok['macro_f1']*100:.2f}%**, Macro-Precision = **{macro_ok['macro_precision']*100:.2f}%**, Macro-Recall = **{macro_ok['macro_recall']*100:.2f}%**, Macro-MCC = **{macro_ok['macro_mcc']:.4f}**.")
    md.append("")
    md.append("| DASP Class | Positives | Pred+ | TP / FP / FN | Precision (%) | Recall (%) | F1 (%) | MCC |")
    md.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
    for cname in TARGET_VULNERABILITIES:
        rc = per_class_all[cname]
        md.append(
            f"| {cname} | {rc['positives']} | {rc['predicted_positives']} | "
            f"{rc['tp']} / {rc['fp']} / {rc['fn']} | {rc['precision']*100:.2f}% | "
            f"{rc['recall']*100:.2f}% | {rc['f1']*100:.2f}% | {rc['mcc']:.4f} |"
        )
    md.append("")
    md_path = RESULTS_DIR / "slither_smartbugs_baseline.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"\n[+] Slither SmartBugs Summary: {n_success}/{n} succeeded, Macro-F1={macro_all['macro_f1']*100:.2f}%, Macro-MCC={macro_all['macro_mcc']:.4f}, Median={lat_s['median_ms']:.1f} ms")
    print(f"[DONE] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
