"""
Experiment 5: Benign Hardened-Contract Admission Audit (N = 20 Production Patterns).

Evaluates 20 realistic, self-contained benign Solidity 0.8.20 contracts across
`bc project/benchmarks/contracts/benign_suite/`, verifying:
  - 20/20 compile cleanly with `solc 0.8.20` via `feature_extractor.py`
  - 0/20 carry any Slither High/Medium or DASP-mapped findings (verified ground truth)
  - Admission (`ALLOW`), `MANUAL_REVIEW` escalation, and False-Positive `BLOCK`
    rates across 4 CAL-CSNet operating regimes:
      Regime 1: Canonical DIVE A1b (`cal_csnet_ondevice.pkl` raw zero-shot)
      Regime 2: DIVE A1b + Saerens Prior Adjustment (SmartBugs-Curated target prior, tau=0.5)
      Regime 3: >=2-Tool Consensus-Filtered A1b (`cal_csnet_consensus2_ondevice.pkl`, 7 classes)
      Regime 4: Selective Hybrid (`CAL-CSNet A1b -> Slither` deferral on syntactic/Slither-covered classes)

Outputs:
  - `bc project/benchmarks/results/exp5_benign_admission.csv`
  - `bc project/benchmarks/results/exp5_benign_admission.json`
  - `bc project/benchmarks/results/exp5_benign_admission.md`
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BENCHMARKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARKS_DIR.parent
BENIGN_DIR = BENCHMARKS_DIR / "contracts" / "benign_suite"
RESULTS_DIR = BENCHMARKS_DIR / "results"
MODEL_DIR = PROJECT_DIR / "model_weights"
SB_MANIFEST_PATH = BENCHMARKS_DIR / "datasets" / "smartbugs_curated" / "manifest.json"
DIVE_LABELS_ZIP = PROJECT_DIR / "kaggle" / "DIVE_Labels.zip"

CANON_BUNDLE_PATH = MODEL_DIR / "cal_csnet_ondevice.pkl"
CONSENSUS_BUNDLE_PATH = MODEL_DIR / "cal_csnet_consensus2_ondevice.pkl"

if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import feature_extractor as fe  # noqa: E402
from slither_dasp_mapping import DETECTOR_TO_CLASS, SLITHER_TO_DASP, map_detectors_to_classes  # noqa: E402


SLITHER_COVERED_CLASSES = {k for k, dets in SLITHER_TO_DASP.items() if len(dets) > 0}
MANUAL_REVIEW_RATIO = 0.70

DIVE_FALLBACK_PREV = {
    "Reentrancy": 0.1456,
    "Access_Control": 0.7489,
    "Arithmetic": 0.4227,
    "Unchecked_Low_Level_Calls": 0.3696,
    "Denial_of_Service": 0.2738,
    "Bad_Randomness": 0.1059,
    "Front_Running": 0.1095,
    "Time_Manipulation": 0.2831,
}

SMARTBUGS_FALLBACK_PREV = {
    "Reentrancy": 31 / 143.0,
    "Access_Control": 18 / 143.0,
    "Arithmetic": 15 / 143.0,
    "Unchecked_Low_Level_Calls": 52 / 143.0,
    "Denial_of_Service": 6 / 143.0,
    "Bad_Randomness": 8 / 143.0,
    "Front_Running": 4 / 143.0,
    "Time_Manipulation": 5 / 143.0,
}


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        h1 = self.block1(h0) + h0
        h2 = self.block2(h1) + h1
        return self.head(h2)


def _resolve_slither_exe() -> Optional[Path]:
    env_bin = os.environ.get("SLITHER_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    exe_rel = Path("Scripts/slither.exe") if os.name == "nt" else Path("bin/slither")
    for venv_name in (".slither_venv", "slither_venv"):
        cand = BENCHMARKS_DIR / venv_name / exe_rel
        if cand.exists():
            return cand
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if brain_root.exists():
        matches = sorted(brain_root.glob(f"*/scratch/*slither*/{exe_rel.as_posix()}"))
        if matches:
            return matches[0]
    return None


def _load_dive_prevalences(target_classes: List[str]) -> np.ndarray:
    dive_to_canon = {
        "Reentrancy": "Reentrancy",
        "Access Control": "Access_Control",
        "Arithmetic": "Arithmetic",
        "Unchecked Return Values": "Unchecked_Low_Level_Calls",
        "DoS": "Denial_of_Service",
        "Bad Randomness": "Bad_Randomness",
        "Front Running": "Front_Running",
        "Time manipulation": "Time_Manipulation",
    }
    if DIVE_LABELS_ZIP.exists():
        try:
            with zipfile.ZipFile(DIVE_LABELS_ZIP) as zf:
                dl = pd.read_csv(zf.open("Labels/DIVE_Labels.csv"))
            col_means = {dive_to_canon.get(k, k): float(v) for k, v in dl.iloc[:, 1:].mean().items()}
            return np.asarray([col_means.get(c, DIVE_FALLBACK_PREV[c]) for c in target_classes], dtype=np.float64)
        except Exception:
            pass
    return np.asarray([DIVE_FALLBACK_PREV[c] for c in target_classes], dtype=np.float64)


def _load_smartbugs_prevalences(target_classes: List[str]) -> np.ndarray:
    if SB_MANIFEST_PATH.exists():
        try:
            manifest = json.loads(SB_MANIFEST_PATH.read_text(encoding="utf-8"))
            cc = manifest.get("class_counts", {})
            n_tot = float(manifest.get("total_contracts", 143))
            vals = []
            for c in target_classes:
                pos = float(cc.get(c, {}).get("positive", 0))
                vals.append(pos / max(1.0, n_tot))
            if all(v > 0 for v in vals):
                return np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
    return np.asarray([SMARTBUGS_FALLBACK_PREV[c] for c in target_classes], dtype=np.float64)


def saerens_adjust(p_s: np.ndarray, pi_s: np.ndarray, pi_t: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p_s, eps, 1.0 - eps)
    ps = np.clip(pi_s, eps, 1.0 - eps)
    pt = np.clip(pi_t, eps, 1.0 - eps)
    num = (pt / ps) * p
    den = num + ((1.0 - pt) / (1.0 - ps)) * (1.0 - p)
    return np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)


def load_bundle_artifacts(bundle_path: Path) -> Dict[str, Any]:
    bundle = joblib.load(bundle_path)
    targets = list(bundle["target_vulnerabilities"])
    num_features = list(bundle["numeric_features"])
    input_dim = int(bundle["input_dim"])
    xgb_models = bundle["xgb_models"]
    lgb_models = bundle["lgb_models"]
    for m in xgb_models:
        try:
            m.set_params(device="cpu")
        except Exception:
            pass
    deep_net = DeepResidualMultiLabelNet(input_dim=input_dim, num_classes=len(targets)).to("cpu")
    deep_net.load_state_dict(bundle["deep_net_state_dict"])
    deep_net.eval()

    cal_type = str(bundle.get("calibrator_type", "platt")).lower()
    platt_cals = bundle.get("platt_calibrators")
    iso_cals = bundle.get("isotonic_calibrators")
    taus = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)

    return {
        "bundle": bundle,
        "targets": targets,
        "numeric_features": num_features,
        "input_dim": input_dim,
        "scaler": bundle["scaler"],
        "xgb_models": xgb_models,
        "lgb_models": lgb_models,
        "deep_net": deep_net,
        "cal_type": cal_type,
        "platt_cals": platt_cals,
        "iso_cals": iso_cals,
        "taus": taus,
    }


def predict_bundle_probs(model_ctx: Dict[str, Any], raw_feat_map: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    num_features = model_ctx["numeric_features"]
    raw_vec = np.array([raw_feat_map.get(col, 0.0) for col in num_features], dtype=np.float32)
    x_scaled = fe._apply_scaler(raw_vec, model_ctx["scaler"]).reshape(1, -1)

    p_xgb = np.column_stack([m.predict_proba(x_scaled)[:, 1] for m in model_ctx["xgb_models"]])
    p_lgb = np.column_stack([m.predict_proba(x_scaled)[:, 1] for m in model_ctx["lgb_models"]])
    with torch.no_grad():
        logits_deep = model_ctx["deep_net"](torch.tensor(x_scaled, dtype=torch.float32)).cpu().numpy()
        p_deep = 1.0 / (1.0 + np.exp(-logits_deep))

    raw_ens = (0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_deep)[0]
    clipped = np.clip(raw_ens, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))

    n_cls = len(model_ctx["targets"])
    cal_probs = np.zeros(n_cls, dtype=np.float64)
    if model_ctx["cal_type"] == "platt" and model_ctx["platt_cals"] is not None:
        for c in range(n_cls):
            cal_c = model_ctx["platt_cals"][c]
            cal_probs[c] = float(cal_c.predict_proba([[logits[c]]])[0, 1]) if hasattr(cal_c, "coef_") else float(raw_ens[c])
    elif model_ctx["iso_cals"] is not None:
        for c in range(n_cls):
            cal_probs[c] = float(model_ctx["iso_cals"][c].predict([raw_ens[c]])[0])
    else:
        cal_probs = np.asarray(raw_ens, dtype=np.float64)
    return raw_ens, np.clip(cal_probs, 0.0, 1.0)


def assign_verdict(probs: np.ndarray, taus: np.ndarray, targets: List[str]) -> Dict[str, Any]:
    flagged: List[str] = []
    borderline: List[str] = []
    max_ratio = 0.0
    for c, cls_name in enumerate(targets):
        ratio = float(probs[c]) / max(float(taus[c]), 1e-6)
        max_ratio = max(max_ratio, ratio)
        if probs[c] >= taus[c]:
            flagged.append(cls_name)
        elif ratio >= MANUAL_REVIEW_RATIO:
            borderline.append(cls_name)
    if flagged:
        tier = "BLOCK"
    elif max_ratio >= MANUAL_REVIEW_RATIO:
        tier = "MANUAL_REVIEW"
    else:
        tier = "ALLOW"
    return {
        "verdict_tier": tier,
        "flagged_classes": flagged,
        "borderline_classes": borderline,
        "max_ratio": round(max_ratio, 4),
        "max_prob": round(float(np.max(probs)), 4),
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not CANON_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Canonical bundle missing: {CANON_BUNDLE_PATH}")
    if not CONSENSUS_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Consensus >=2 bundle missing: {CONSENSUS_BUNDLE_PATH}")

    canon_ctx = load_bundle_artifacts(CANON_BUNDLE_PATH)
    cons_ctx = load_bundle_artifacts(CONSENSUS_BUNDLE_PATH)

    slither_exe = _resolve_slither_exe()
    if slither_exe is None:
        raise FileNotFoundError("Isolated slither.exe binary not found.")
    solc_bin = Path.home() / ".solcx" / "solc-v0.8.20" / ("solc.exe" if os.name == "nt" else "solc")

    sol_files = sorted(BENIGN_DIR.glob("*.sol"))
    if len(sol_files) != 20:
        raise RuntimeError(f"Expected 20 benign contracts in {BENIGN_DIR}, found {len(sol_files)}")

    pi_s = _load_dive_prevalences(canon_ctx["targets"])
    pi_t = _load_smartbugs_prevalences(canon_ctx["targets"])
    tau_half = np.full(len(canon_ctx["targets"]), 0.5, dtype=np.float64)

    per_contract_rows: List[Dict[str, Any]] = []
    slither_hm_total = 0
    slither_dasp_total = 0

    print(f"[*] Auditing {len(sol_files)} benign Solidity 0.8.20 contracts across 4 regimes...")
    for p in sol_files:
        src = p.read_text(encoding="utf-8")
        ext = fe.extract_features_from_source(
            src,
            filename=p.name,
            feature_names=canon_ctx["numeric_features"],
            compiler_hint="0.8.20",
            scaler=canon_ctx["scaler"],
        )
        assert ext["compile_success"] and ext["has_bytecode"], f"{p.name} failed solc 0.8.20 compile!"
        feat_map = ext["features"]

        # Verify ground truth with Slither (0 High/Med & 0 DASP-mapped)
        cmd = [str(slither_exe), str(p), "--json", "-"]
        if solc_bin.exists():
            cmd.extend(["--solc", str(solc_bin)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        all_dets: List[str] = []
        hm_dets: List[str] = []
        if proc.stdout.strip():
            payload = json.loads(proc.stdout)
            for item in payload.get("results", {}).get("detectors", []):
                chk = str(item.get("check", "")).strip()
                imp = str(item.get("impact", "")).strip()
                if chk:
                    all_dets.append(chk)
                if imp in ("High", "Medium"):
                    hm_dets.append(f"{chk}({imp})")
        dasp_dets = map_detectors_to_classes(all_dets)
        slither_hm_total += len(hm_dets)
        slither_dasp_total += len(dasp_dets)
        assert len(hm_dets) == 0 and len(dasp_dets) == 0, (
            f"Benign ground-truth violation in {p.name}: hm={hm_dets}, dasp={dasp_dets}"
        )

        # Regime 1: Canonical DIVE A1b
        _, p_r1 = predict_bundle_probs(canon_ctx, feat_map)
        v_r1 = assign_verdict(p_r1, canon_ctx["taus"], canon_ctx["targets"])

        # Regime 2: DIVE A1b + Saerens Prior Adjustment (SmartBugs target prior, tau=0.5)
        p_r2 = saerens_adjust(p_r1, pi_s, pi_t)
        v_r2 = assign_verdict(p_r2, tau_half, canon_ctx["targets"])

        # Regime 3: >=2-Tool Consensus A1b
        _, p_r3 = predict_bundle_probs(cons_ctx, feat_map)
        v_r3 = assign_verdict(p_r3, cons_ctx["taus"], cons_ctx["targets"])

        # Regime 4: Selective Hybrid (CAL-CSNet A1b -> Slither deferral on Slither-covered classes)
        r4_slither_invoked = False
        if v_r1["verdict_tier"] == "ALLOW":
            r4_tier = "ALLOW"
            r4_flagged: List[str] = []
        else:
            trigger_classes = set(v_r1["flagged_classes"] or v_r1["borderline_classes"])
            if trigger_classes and trigger_classes.issubset(SLITHER_COVERED_CLASSES):
                r4_slither_invoked = True
                # Verify via Slither mapped classes on the triggered syntactic classes
                sl_hits = [c for c in dasp_dets if c in trigger_classes]
                if sl_hits:
                    r4_tier = "BLOCK"
                    r4_flagged = sl_hits
                else:
                    r4_tier = "ALLOW"
                    r4_flagged = []
            else:
                r4_tier = v_r1["verdict_tier"]
                r4_flagged = list(v_r1["flagged_classes"])

        per_contract_rows.append({
            "filename": p.name,
            "contract_name": ext["contract_name"],
            "nSLOC": int(ext["nSLOC"]),
            "slither_hm_count": len(hm_dets),
            "slither_dasp_count": len(dasp_dets),
            "r1_verdict": v_r1["verdict_tier"],
            "r1_flagged": "|".join(v_r1["flagged_classes"]),
            "r1_max_prob": v_r1["max_prob"],
            "r1_ac_prob": round(float(p_r1[canon_ctx["targets"].index("Access_Control")]), 4),
            "r2_verdict": v_r2["verdict_tier"],
            "r2_flagged": "|".join(v_r2["flagged_classes"]),
            "r2_max_prob": v_r2["max_prob"],
            "r2_ac_prob": round(float(p_r2[canon_ctx["targets"].index("Access_Control")]), 4),
            "r3_verdict": v_r3["verdict_tier"],
            "r3_flagged": "|".join(v_r3["flagged_classes"]),
            "r3_max_prob": v_r3["max_prob"],
            "r3_ac_prob": round(float(p_r3[cons_ctx["targets"].index("Access_Control")]), 4),
            "r4_verdict": r4_tier,
            "r4_flagged": "|".join(r4_flagged),
            "r4_slither_invoked": r4_slither_invoked,
        })

        print(
            f"  {p.name:34s} | R1={v_r1['verdict_tier']:13s} ({v_r1['flagged_classes']}) | "
            f"R2={v_r2['verdict_tier']:13s} | R3={v_r3['verdict_tier']:13s} | R4={r4_tier:5s} (slither={r4_slither_invoked})"
        )

    regime_defs = [
        ("Regime 1: Canonical DIVE A1b (Zero-Shot)", "r1_verdict", "8 DASP classes, raw Platt + tau*"),
        ("Regime 2: DIVE A1b + Saerens (SmartBugs Prior, tau=0.5)", "r2_verdict", "Closed-form prior-odds shift pi_t=SmartBugs"),
        ("Regime 3: >=2-Tool Consensus A1b (7 Multi-Tool Classes)", "r3_verdict", "Retrained on Y^(>=2) eliminating single-tool Solhint noise"),
        ("Regime 4: Selective Hybrid (CAL-CSNet A1b -> Slither)", "r4_verdict", "Defers syntactic/Access_Control verdicts to Slither verification"),
    ]

    n_tot = len(per_contract_rows)
    summary_rows: List[Dict[str, Any]] = []
    for r_name, col, desc in regime_defs:
        verdicts = [row[col] for row in per_contract_rows]
        n_allow = sum(1 for v in verdicts if v == "ALLOW")
        n_rev = sum(1 for v in verdicts if v == "MANUAL_REVIEW")
        n_blk = sum(1 for v in verdicts if v == "BLOCK")
        sl_esc = sum(1 for row in per_contract_rows if row["r4_slither_invoked"]) if col == "r4_verdict" else 0
        summary_rows.append({
            "regime": r_name,
            "n_contracts": n_tot,
            "allow_count": n_allow,
            "allow_rate_pct": round((n_allow / n_tot) * 100.0, 2),
            "manual_review_count": n_rev,
            "manual_review_rate_pct": round((n_rev / n_tot) * 100.0, 2),
            "block_fp_count": n_blk,
            "block_fp_rate_pct": round((n_blk / n_tot) * 100.0, 2),
            "slither_deferral_count": sl_esc,
            "slither_deferral_pct": round((sl_esc / n_tot) * 100.0, 2) if col == "r4_verdict" else 0.0,
            "notes": desc,
        })

    csv_path = RESULTS_DIR / "exp5_benign_admission.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_fieldnames = list(per_contract_rows[0].keys())
        writer = __import__("csv").DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        writer.writerows(per_contract_rows)

    json_payload = {
        "n_contracts": n_tot,
        "solc_compiled_count": n_tot,
        "slither_high_medium_total": slither_hm_total,
        "slither_dasp_total": slither_dasp_total,
        "summary": summary_rows,
        "per_contract": per_contract_rows,
    }
    json_path = RESULTS_DIR / "exp5_benign_admission.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Experiment 5: Benign Hardened-Contract Admission Audit (N = 20 Solidity 0.8.20 Patterns)",
        "",
        f"- **Corpus:** `{n_tot}/{n_tot}` distinct production-style Solidity `0.8.20` contracts compiled cleanly via `feature_extractor.py`.",
        f"- **Ground-Truth Verification (Slither):** `{slither_hm_total}/{n_tot}` High/Medium findings and `{slither_dasp_total}/{n_tot}` DASP-mapped findings across all 20 contracts.",
        "",
        "## 4-Regime Benign Admission Summary",
        "",
        "| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| **{s['regime']}** | {s['allow_count']}/{s['n_contracts']} | **{s['allow_rate_pct']:.1f}%** | "
            f"{s['manual_review_count']}/{s['n_contracts']} | {s['manual_review_rate_pct']:.1f}% | "
            f"{s['block_fp_count']}/{s['n_contracts']} | **{s['block_fp_rate_pct']:.1f}%** | {s['notes']} |"
        )

    md_lines.extend([
        "",
        "## Per-Contract Breakdown",
        "",
        "| Contract | nSLOC | Regime 1 (DIVE A1b) | R1 Flagged | Regime 2 (Saerens) | Regime 3 (>=2-Tool) | Regime 4 (Hybrid) | Slither Deferred? |",
        "|---|---:|---|---|---|---|---|---|",
    ])
    for r in per_contract_rows:
        md_lines.append(
            f"| `{r['filename']}` | {r['nSLOC']} | {r['r1_verdict']} | `{r['r1_flagged'] or '-'}` | "
            f"{r['r2_verdict']} | {r['r3_verdict']} | **{r['r4_verdict']}** | {r['r4_slither_invoked']} |"
        )

    md_path = RESULTS_DIR / "exp5_benign_admission.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n--- Experiment 5: 4-Regime Benign Admission Table ---")
    for s in summary_rows:
        print(
            f"  {s['regime']:58s} | ALLOW={s['allow_rate_pct']:5.1f}% ({s['allow_count']}/{n_tot}) | "
            f"REVIEW={s['manual_review_rate_pct']:5.1f}% | BLOCK_FP={s['block_fp_rate_pct']:5.1f}%"
        )
    print(f"\n[OK] Saved Exp 5 outputs -> {csv_path}, {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
