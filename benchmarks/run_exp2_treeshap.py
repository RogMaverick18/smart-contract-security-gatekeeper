"""
Experiment 2: Exact Native TreeSHAP Attribution & Forensic Explanation
======================================================================

Computes exact native TreeSHAP explanations across the canonical A1b 210-D
ensemble (blended tree weights 0.40/0.75 * XGBoost + 0.35/0.75 * LightGBM)
on the stratified DIVE test split (n = 4,466) and forensically explains the
zero-shot false positive behavior on `ProductionTreasury_Hardened.sol`.

Outputs:
  - `bc project/benchmarks/results/exp2_treeshap_attribution.json`
  - `bc project/benchmarks/results/exp2_treeshap_attribution.csv`
  - `bc project/benchmarks/results/exp2_treeshap_attribution.md`
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import xgboost as xgb
from sklearn.model_selection import train_test_split

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
RESULTS_DIR = BENCHMARKS_DIR / "results"
BUNDLE_PATH = BC_PROJECT_DIR / "model_weights" / "cal_csnet_ondevice.pkl"
TREASURY_SOL_PATH = BC_PROJECT_DIR / "contracts" / "hardened" / "ProductionTreasury_Hardened.sol"

if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import feature_extractor as fe  # noqa: E402
from run_dive_210_suite import (  # noqa: E402
    ABI_15,
    AST_SOURCE_30,
    META_OPT_2,
    TARGET_VULNERABILITIES,
    DeepResidualMultiLabelNet,
    _to_logits,
    load_dive_210,
)

W_XGB = 0.40 / 0.75
W_LGB = 0.35 / 0.75


def build_feature_modality_map(feature_names: List[str]) -> Dict[str, str]:
    """Map each of the 210 features to its mutually exclusive modality group."""
    m: Dict[str, str] = {}
    meta_set = set(META_OPT_2)
    ast_set = set(AST_SOURCE_30)
    abi_set = set(ABI_15)
    for f in feature_names:
        if f in meta_set:
            m[f] = "Compiler/Opt (2)"
        elif f in ast_set:
            m[f] = "Source/AST (30)"
        elif f in abi_set:
            m[f] = "ABI (15)"
        else:
            m[f] = "Bytecode/Opcodes (163)"
    return m


def reproduce_dive_test_split(
    X_raw: np.ndarray,
    Y: np.ndarray,
    scaler: Any,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce exact stratified DIVE train/val/test split (14,514 / 3,350 / 4,466) and scale with bundle scaler."""
    label_signatures = ["".join(map(str, row)) for row in Y]
    unique_sigs, sig_counts = np.unique(label_signatures, return_counts=True)
    common_sigs = {s for s, c in zip(unique_sigs, sig_counts) if c >= 3}
    binned_sigs = [s if s in common_sigs else "rare" for s in label_signatures]

    idx = np.arange(len(X_raw))
    train_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=binned_sigs, random_state=seed)
    X_test_raw = X_raw[test_idx]
    Y_test = Y[test_idx]
    X_test_scaled = np.clip(
        np.nan_to_num(scaler.transform(X_test_raw), nan=0.0, posinf=10.0, neginf=-10.0),
        -10.0,
        10.0,
    ).astype(np.float32)
    return X_test_raw, X_test_scaled, Y_test, test_idx


def safe_pearson(phi_col: np.ndarray, x_col: np.ndarray) -> float:
    """Compute Pearson correlation safely when variance is zero."""
    if np.std(phi_col) < 1e-12 or np.std(x_col) < 1e-12:
        return 0.0
    corr = float(np.corrcoef(phi_col, x_col)[0, 1])
    return 0.0 if np.isnan(corr) else corr


def compute_blended_treeshap(
    bundle: Dict[str, Any],
    X_scaled: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute blended TreeSHAP matrix `(N, 8, 210)` and max additivity error."""
    n_samples, n_features = X_scaled.shape
    num_classes = len(bundle["target_vulnerabilities"])
    phi_blend = np.zeros((n_samples, num_classes, n_features), dtype=np.float64)
    dmat = xgb.DMatrix(X_scaled)
    max_add_err = 0.0

    for c in range(num_classes):
        booster = bundle["xgb_models"][c].get_booster()
        xgb_full = booster.predict(dmat, pred_contribs=True)
        xgb_margin = booster.predict(dmat, output_margin=True)
        max_add_err = max(max_add_err, float(np.max(np.abs(xgb_full.sum(axis=1) - xgb_margin))))

        lgb_full = np.asarray(bundle["lgb_models"][c].predict(X_scaled, pred_contrib=True), dtype=np.float64)
        lgb_margin = np.asarray(bundle["lgb_models"][c].predict(X_scaled, raw_score=True), dtype=np.float64)
        max_add_err = max(max_add_err, float(np.max(np.abs(lgb_full.sum(axis=1) - lgb_margin))))

        phi_blend[:, c, :] = W_XGB * xgb_full[:, :-1] + W_LGB * lgb_full[:, :-1]

    return phi_blend, max_add_err


def predict_bundle_components(bundle: Dict[str, Any], X_scaled: np.ndarray) -> Dict[str, np.ndarray]:
    """Run full A1b ensemble (XGB + LGB + DeepResidualMultiLabelNet + Platt + tau*)."""
    num_classes = len(bundle["target_vulnerabilities"])
    p_xgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in bundle["xgb_models"]])
    p_lgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in bundle["lgb_models"]])

    deep_net = DeepResidualMultiLabelNet(bundle["input_dim"], num_classes, hidden_dim=256)
    deep_net.load_state_dict(bundle["deep_net_state_dict"])
    deep_net.eval()
    with torch.no_grad():
        p_deep = torch.sigmoid(deep_net(torch.tensor(X_scaled, dtype=torch.float32))).numpy()

    p_raw = 0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_deep
    z_raw = _to_logits(p_raw)
    p_platt = np.zeros_like(p_raw, dtype=np.float64)
    for c in range(num_classes):
        p_platt[:, c] = bundle["platt_calibrators"][c].predict_proba(z_raw[:, [c]])[:, 1]
    taus = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)
    preds = (p_platt >= taus[None, :]).astype(int)
    return {
        "p_xgb": p_xgb,
        "p_lgb": p_lgb,
        "p_deep": p_deep,
        "p_raw": p_raw,
        "p_platt": p_platt,
        "taus": taus,
        "preds": preds,
    }


def main() -> None:
    t0 = time.time()
    bundle = joblib.load(BUNDLE_PATH)
    feature_names: List[str] = list(bundle["numeric_features"])
    classes: List[str] = list(bundle["target_vulnerabilities"])
    assert classes == TARGET_VULNERABILITIES
    assert len(feature_names) == 210

    modality_map = build_feature_modality_map(feature_names)
    modality_groups = [
        "Compiler/Opt (2)",
        "Source/AST (30)",
        "ABI (15)",
        "Bytecode/Opcodes (163)",
    ]

    print("[*] Reproducing DIVE 210-D stratified test split (n=4,466)...")
    X_raw, Y, dive_features, _ = load_dive_210()
    assert dive_features == feature_names
    X_test_raw, X_test_scaled, Y_test, _ = reproduce_dive_test_split(X_raw, Y, bundle["scaler"], seed=42)
    assert len(X_test_scaled) == 4466

    print("[*] Computing exact native TreeSHAP on DIVE test (n=4,466 x 8 classes x 210 features)...")
    phi_test, max_add_err = compute_blended_treeshap(bundle, X_test_scaled)
    print(f"    TreeSHAP additivity max error: {max_add_err:.3e}")

    # (a) Per-class Top-10 signed drivers & (b) Per-class modality attribution shares
    top10_by_class: Dict[str, List[Dict[str, Any]]] = {}
    csv_rows: List[Dict[str, Any]] = []
    modality_shares: Dict[str, Dict[str, float]] = {}

    dive_feature_stats: Dict[str, Dict[str, float]] = {}
    for j, fname in enumerate(feature_names):
        col_raw = X_test_raw[:, j]
        dive_feature_stats[fname] = {
            "mean_raw": float(np.mean(col_raw)),
            "median_raw": float(np.median(col_raw)),
            "std_raw": float(np.std(col_raw)),
        }

    for c, cname in enumerate(classes):
        phi_c = phi_test[:, c, :]  # (4466, 210)
        mean_abs = np.mean(np.abs(phi_c), axis=0)
        mean_signed = np.mean(phi_c, axis=0)
        std_phi = np.std(phi_c, axis=0)

        total_abs = float(np.sum(mean_abs))
        mod_dict: Dict[str, float] = {}
        for mg in modality_groups:
            idxs = [j for j, f in enumerate(feature_names) if modality_map[f] == mg]
            share_pct = 100.0 * float(np.sum(mean_abs[idxs])) / total_abs if total_abs > 0 else 0.0
            mod_dict[mg] = share_pct
        modality_shares[cname] = mod_dict

        top_idx = np.argsort(-mean_abs)[:10]
        top_list = []
        for rank, j in enumerate(top_idx, 1):
            fname = feature_names[j]
            corr_px = safe_pearson(phi_c[:, j], X_test_scaled[:, j])
            # Also compute Pearson corr(x_j, y_c) on DIVE test for ground-truth context
            corr_xy = safe_pearson(X_test_scaled[:, j], Y_test[:, c].astype(np.float64))
            direction = "+" if corr_px >= 0 else "-"
            entry = {
                "class": cname,
                "rank": rank,
                "feature": fname,
                "modality_group": modality_map[fname],
                "mean_abs_shap": float(mean_abs[j]),
                "share_of_total_abs_shap_pct": 100.0 * float(mean_abs[j]) / total_abs if total_abs > 0 else 0.0,
                "mean_shap": float(mean_signed[j]),
                "std_shap": float(std_phi[j]),
                "pearson_corr_phi_x": corr_px,
                "pearson_corr_x_y_dive": corr_xy,
                "direction_sign": direction,
            }
            top_list.append(entry)
            csv_rows.append(entry)
        top10_by_class[cname] = top_list

    # Macro modality average
    macro_mod = {
        mg: float(np.mean([modality_shares[c][mg] for c in classes]))
        for mg in modality_groups
    }

    # (c) Forensic SHAP Explanation of ProductionTreasury_Hardened.sol
    print("[*] Extracting features and computing forensic TreeSHAP on ProductionTreasury_Hardened.sol...")
    sol_src = TREASURY_SOL_PATH.read_text(encoding="utf-8")
    fe_res = fe.extract_features_from_source(
        sol_src,
        filename=TREASURY_SOL_PATH.name,
        feature_names=feature_names,
        scaler=bundle["scaler"],
        bundle_path=BUNDLE_PATH,
        auto_install_solc=False,
    )
    assert fe_res["compile_success"], f"Compile failed: {fe_res.get('compile_error')}"
    X_treasury_raw = fe_res["vector"].reshape(1, -1).astype(np.float32)
    X_treasury_scaled = fe_res["scaled_vector"].reshape(1, -1).astype(np.float32)

    pred_tr = predict_bundle_components(bundle, X_treasury_scaled)
    phi_treasury, tr_add_err = compute_blended_treeshap(bundle, X_treasury_scaled)
    phi_tr = phi_treasury[0]  # (8, 210)

    treasury_classes: Dict[str, Any] = {}
    for c, cname in enumerate(classes):
        phi_c = phi_tr[c]
        abs_order = np.argsort(-np.abs(phi_c))[:5]
        pos_order = np.argsort(-phi_c)[:5]
        neg_order = np.argsort(phi_c)[:5]

        def _fmt_drivers(idxs: np.ndarray) -> List[Dict[str, Any]]:
            out = []
            for j in idxs:
                fname = feature_names[j]
                # Compare against DIVE test distribution
                corr_xy_dive = safe_pearson(X_test_scaled[:, j], Y_test[:, c].astype(np.float64))
                pos_mean = float(np.mean(X_test_raw[Y_test[:, c] == 1, j])) if np.any(Y_test[:, c] == 1) else 0.0
                neg_mean = float(np.mean(X_test_raw[Y_test[:, c] == 0, j])) if np.any(Y_test[:, c] == 0) else 0.0
                out.append({
                    "feature": fname,
                    "modality_group": modality_map[fname],
                    "raw_value": float(X_treasury_raw[0, j]),
                    "scaled_z": float(X_treasury_scaled[0, j]),
                    "shap_phi": float(phi_c[j]),
                    "dive_test_mean_raw": dive_feature_stats[fname]["mean_raw"],
                    "dive_pos_mean_raw": pos_mean,
                    "dive_neg_mean_raw": neg_mean,
                    "dive_corr_x_y": corr_xy_dive,
                })
            return out

        treasury_classes[cname] = {
            "p_xgb": float(pred_tr["p_xgb"][0, c]),
            "p_lgb": float(pred_tr["p_lgb"][0, c]),
            "p_deep": float(pred_tr["p_deep"][0, c]),
            "p_raw": float(pred_tr["p_raw"][0, c]),
            "p_platt": float(pred_tr["p_platt"][0, c]),
            "tau_star": float(pred_tr["taus"][c]),
            "flagged": bool(pred_tr["preds"][0, c] == 1),
            "net_blended_tree_shap_sum": float(np.sum(phi_c)),
            "top5_abs_drivers": _fmt_drivers(abs_order),
            "top5_risk_increasing_drivers": _fmt_drivers(pos_order),
            "top5_risk_mitigating_drivers": _fmt_drivers(neg_order),
        }

    elapsed = time.time() - t0
    report = {
        "metadata": {
            "bundle_file": BUNDLE_PATH.name,
            "promoted_variant": bundle.get("promoted_variant"),
            "n_dive_test": int(len(X_test_scaled)),
            "input_dim": 210,
            "tree_blend_weights": {"xgboost": W_XGB, "lightgbm": W_LGB},
            "treeshap_additivity_max_error_dive": max_add_err,
            "treeshap_additivity_max_error_treasury": tr_add_err,
            "elapsed_seconds": round(elapsed, 2),
        },
        "modality_attribution_shares_pct": modality_shares,
        "macro_modality_attribution_shares_pct": macro_mod,
        "per_class_top10_drivers": top10_by_class,
        "production_treasury_hardened_forensics": {
            "contract_file": TREASURY_SOL_PATH.name,
            "solc_version": fe_res.get("solc_version"),
            "nSLOC": fe_res.get("nSLOC"),
            "noOfOpcodes": fe_res.get("noOfOpcodes"),
            "flagged_classes": [c for c in classes if treasury_classes[c]["flagged"]],
            "per_class": treasury_classes,
        },
    }

    json_path = RESULTS_DIR / "exp2_treeshap_attribution.json"
    csv_path = RESULTS_DIR / "exp2_treeshap_attribution.csv"
    md_path = RESULTS_DIR / "exp2_treeshap_attribution.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "class", "rank", "feature", "modality_group",
            "mean_abs_shap", "share_of_total_abs_shap_pct", "mean_shap", "std_shap",
            "pearson_corr_phi_x", "pearson_corr_x_y_dive", "direction_sign",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    md_lines: List[str] = [
        "# Experiment 2: Exact Native TreeSHAP Attribution & Forensic Explanation",
        "",
        f"- **Canonical Bundle:** `{BUNDLE_PATH.name}` (`{bundle.get('promoted_variant')}`, `210` pre-deployment features)",
        f"- **TreeSHAP Weights (Log-Odds Margin Space):** `w_xgb = 0.40 / 0.75 = {W_XGB:.4f}`, `w_lgb = 0.35 / 0.75 = {W_LGB:.4f}`",
        f"- **Evaluation Corpus:** Exact DIVE stratified test split (`n = {len(X_test_scaled):,}`)",
        f"- **Exactness Check (Max Additivity Error):** `{max_add_err:.2e}` (DIVE test), `{tr_add_err:.2e}` (`ProductionTreasury_Hardened.sol`)",
        "",
        "## 1. Per-Class Modality Attribution Share (% of Total `|phi|`)",
        "",
        "| DASP Class | Compiler/Opt (2) | Source/AST (30) | ABI (15) | Bytecode/Opcodes (163) | Sum |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname in classes:
        ms = modality_shares[cname]
        tot = sum(ms.values())
        md_lines.append(
            f"| {cname} | {ms['Compiler/Opt (2)']:.2f}% | {ms['Source/AST (30)']:.2f}% | "
            f"{ms['ABI (15)']:.2f}% | {ms['Bytecode/Opcodes (163)']:.2f}% | {tot:.2f}% |"
        )
    md_lines.append(
        f"| **Macro Average** | **{macro_mod['Compiler/Opt (2)']:.2f}%** | **{macro_mod['Source/AST (30)']:.2f}%** | "
        f"**{macro_mod['ABI (15)']:.2f}%** | **{macro_mod['Bytecode/Opcodes (163)']:.2f}%** | **{sum(macro_mod.values()):.2f}%** |"
    )

    md_lines.extend(["", "## 2. Per-Class Top-10 Signed TreeSHAP Drivers (`n = 4,466`)"])
    for cname in classes:
        md_lines.extend([
            "",
            f"### {cname}",
            "",
            "| Rank | Feature | Modality | Mean `|phi|` | Share | Mean `phi` | `corr(phi, x)` | Dir | `corr(x, y)` |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |",
        ])
        for row in top10_by_class[cname]:
            md_lines.append(
                f"| {row['rank']} | `{row['feature']}` | {row['modality_group']} | "
                f"{row['mean_abs_shap']:.4f} | {row['share_of_total_abs_shap_pct']:.2f}% | "
                f"{row['mean_shap']:+.4f} | {row['pearson_corr_phi_x']:+.4f} | `{row['direction_sign']}` | "
                f"{row['pearson_corr_x_y_dive']:+.4f} |"
            )

    md_lines.extend([
        "",
        "## 3. Forensic TreeSHAP Explanation: `ProductionTreasury_Hardened.sol`",
        "",
        f"- **Compilation:** `solc {fe_res.get('solc_version')}` | `nSLOC = {fe_res.get('nSLOC')}` | `noOfOpcodes = {fe_res.get('noOfOpcodes')}`",
        f"- **Flagged Classes (`p_platt >= tau*`):** `{report['production_treasury_hardened_forensics']['flagged_classes']}`",
        "",
        "| DASP Class | `p_xgb` | `p_lgb` | `p_deep` | `p_raw` | `p_platt` | `tau*` | Flagged |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for cname in classes:
        tc = treasury_classes[cname]
        md_lines.append(
            f"| {cname} | {tc['p_xgb']:.4f} | {tc['p_lgb']:.4f} | {tc['p_deep']:.4f} | "
            f"{tc['p_raw']:.4f} | **{tc['p_platt']:.4f}** | {tc['tau_star']:.3f} | {'YES' if tc['flagged'] else 'no'} |"
        )

    for focus_cls in ["Access_Control", "Unchecked_Low_Level_Calls", "Reentrancy"]:
        tc = treasury_classes[focus_cls]
        md_lines.extend([
            "",
            f"### Forensic Top-5 Signed Drivers — `{focus_cls}` (`p_platt = {tc['p_platt']:.4f}`, `tau* = {tc['tau_star']:.3f}`)",
            "",
            "| Feature | Modality | Raw Value | Scaled `z` | SHAP `phi` | DIVE `y=1` Mean | DIVE `y=0` Mean | DIVE `corr(x, y)` |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for drv in tc["top5_abs_drivers"]:
            md_lines.append(
                f"| `{drv['feature']}` | {drv['modality_group']} | {drv['raw_value']:.4g} | "
                f"{drv['scaled_z']:+.3f} | **{drv['shap_phi']:+.4f}** | "
                f"{drv['dive_pos_mean_raw']:.4g} | {drv['dive_neg_mean_raw']:.4g} | {drv['dive_corr_x_y']:+.4f} |"
            )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Experiment 2 finished in {elapsed:.2f}s -> {json_path.name}, {csv_path.name}, {md_path.name}")


if __name__ == "__main__":
    main()
