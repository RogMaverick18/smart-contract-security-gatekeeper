"""
Experiment 1: >=2-Tool Consensus Target Training & Cross-Dataset Transfer Audit
================================================================================

Reconstructs `Y^(>=2)` multi-tool consensus ground truth from
`DIVE_Labels.zip/Labels/Tool_Results.csv` (filtering DIVE's binary positives
to retain assignments supported by >=2 static/symbolic tools) across the
7 multi-tool DASP classes (`Front_Running` excluded since only Mythril covers it),
trains canonical A1b (Unweighted 3-model ensemble + Platt + tau*) on the exact
14,514 / 3,350 / 4,466 DIVE split, saves `cal_csnet_consensus2_ondevice.pkl`,
and compares Standard DIVE A1b (7 classes) vs >=2-Tool Consensus A1b on:
  (a) DIVE `Y^(>=2)` test labels & DIVE original test labels
  (b) Zero-shot cached `.npz` external corpora (`SmartBugs-Curated`, `SolidiFI`,
      `VeriSmart`, and `Pooled External` across all 5 cached benchmarks)

Outputs:
  - `bc project/model_weights/cal_csnet_consensus2_ondevice.pkl`
  - `bc project/benchmarks/results/exp1_consensus_transfer.json`
  - `bc project/benchmarks/results/exp1_consensus_transfer.csv`
  - `bc project/benchmarks/results/exp1_consensus_transfer.md`
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
KAGGLE_DIR = BC_PROJECT_DIR / "kaggle"
MODEL_WEIGHTS_DIR = BC_PROJECT_DIR / "model_weights"
RESULTS_DIR = BENCHMARKS_DIR / "results"
CACHE_DIR = RESULTS_DIR / "extracted_cache"

STANDARD_BUNDLE_PATH = MODEL_WEIGHTS_DIR / "cal_csnet_ondevice.pkl"
CONSENSUS_BUNDLE_PATH = MODEL_WEIGHTS_DIR / "cal_csnet_consensus2_ondevice.pkl"

if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from run_dive_210_suite import (  # noqa: E402
    DIVE_LABEL_COLUMN_MAP,
    EXCLUDED_DIVE_METADATA_COLS,
    TARGET_VULNERABILITIES,
    DeepResidualMultiLabelNet,
    LabelSpecificThresholdCalibrator,
    PlattCalibrator,
    _to_logits,
    compute_ece_metrics,
    fit_scale_split,
    train_cal_csnet_components,
)

TOOLS: Tuple[str, ...] = ("MAIAN", "Mythril", "Semgrep", "Slither", "Solhint", "VeriSmart")

CONSENSUS_7_CLASSES: List[str] = [
    "Reentrancy",
    "Access_Control",
    "Arithmetic",
    "Unchecked_Low_Level_Calls",
    "Denial_of_Service",
    "Bad_Randomness",
    "Time_Manipulation",
]

DIVE_TOOL_INDEX_MAP: Dict[str, int] = {
    "Reentrancy": 1,
    "Access_Control": 2,
    "Arithmetic": 3,
    "Unchecked_Low_Level_Calls": 4,
    "Denial_of_Service": 5,
    "Bad_Randomness": 6,
    "Front_Running": 7,
    "Time_Manipulation": 8,
}


def load_dive_with_consensus() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[Dict[str, Any]]]:
    """Load DIVE 210-D features, 8-class original labels, and 7-class Y^(>=2) consensus labels."""
    lbl_zip = KAGGLE_DIR / "DIVE_Labels.zip"
    pre_zip = KAGGLE_DIR / "DIVE_Preprocessed_Data.zip"

    with zipfile.ZipFile(lbl_zip) as zf:
        df_lbl = pd.read_csv(zf.open("Labels/DIVE_Labels.csv"))
        tr_raw = pd.read_csv(zf.open("Labels/Tool_Results.csv"))

    with zipfile.ZipFile(pre_zip) as zf:
        with zipfile.ZipFile(io.BytesIO(zf.read("Preprocessed/PRE/PRE_ProcessedData.zip"))) as zf2:
            df_pre = pd.read_csv(zf2.open("PRE_ProcessedData.csv"))

    tr_grouped = tr_raw.groupby("contractID", as_index=False).max()
    merged = df_pre.merge(df_lbl, on="contractID", suffixes=("_feat", "_lbl")).merge(tr_grouped, on="contractID")
    assert len(merged) == 22330, f"Unexpected merged count: {len(merged)}"

    numeric_features = [
        c for c in df_pre.columns
        if c not in EXCLUDED_DIVE_METADATA_COLS and pd.api.types.is_numeric_dtype(df_pre[c])
    ]
    assert len(numeric_features) == 210

    X_raw = merged[numeric_features].values.astype(np.float32)
    Y_orig_8 = np.column_stack([merged[DIVE_LABEL_COLUMN_MAP[t]].values.astype(int) for t in TARGET_VULNERABILITIES])

    consensus_cols = []
    filter_stats: List[Dict[str, Any]] = []
    for cname in TARGET_VULNERABILITIES:
        c_idx = DIVE_TOOL_INDEX_MAP[cname]
        y_orig = merged[DIVE_LABEL_COLUMN_MAP[cname]].to_numpy(dtype=int)
        tcols = [f"{t}_{c_idx}" for t in TOOLS]
        n_pos_tools = (merged[tcols] == 1.0).sum(axis=1).to_numpy(dtype=int)
        y_raw_ge2 = (n_pos_tools >= 2).astype(int)
        y_cons = ((y_orig == 1) & (n_pos_tools >= 2)).astype(int)
        n_orig = int(y_orig.sum())
        n_cons = int(y_cons.sum())
        filter_stats.append({
            "class": cname,
            "included_in_consensus_7": cname != "Front_Running",
            "n_pos_original": n_orig,
            "n_pos_ge2_filtered": n_cons,
            "n_pos_raw_tool_ge2": int(y_raw_ge2.sum()),
            "retention_pct": (100.0 * n_cons / float(n_orig)) if n_orig > 0 else 0.0,
            "orig_prevalence_pct": 100.0 * n_orig / float(len(merged)),
            "consensus_prevalence_pct": 100.0 * n_cons / float(len(merged)),
        })
        if cname != "Front_Running":
            consensus_cols.append(y_cons)

    Y_cons_7 = np.column_stack(consensus_cols).astype(int)
    assert Y_cons_7.shape == (22330, 7)
    return X_raw, Y_orig_8, Y_cons_7, numeric_features, filter_stats


def predict_bundle_platt_subset(
    bundle: Dict[str, Any],
    X_scaled: np.ndarray,
    subset_classes: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict Platt probabilities, thresholds, and binary calls for `subset_classes`."""
    b_classes = list(bundle["target_vulnerabilities"])
    idx_map = [b_classes.index(c) for c in subset_classes]
    num_bundle_classes = len(b_classes)

    p_xgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in bundle["xgb_models"]])
    p_lgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in bundle["lgb_models"]])

    deep_net = DeepResidualMultiLabelNet(bundle["input_dim"], num_bundle_classes, hidden_dim=256)
    deep_net.load_state_dict(bundle["deep_net_state_dict"])
    deep_net.eval()
    with torch.no_grad():
        p_deep = torch.sigmoid(deep_net(torch.tensor(X_scaled, dtype=torch.float32))).numpy()

    p_raw = 0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_deep
    z_raw = _to_logits(p_raw)
    p_platt_all = np.zeros_like(p_raw, dtype=np.float64)
    for c in range(num_bundle_classes):
        p_platt_all[:, c] = np.clip(bundle["platt_calibrators"][c].predict_proba(z_raw[:, [c]])[:, 1], 0.0, 1.0)

    taus_all = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)

    p_sub = p_platt_all[:, idx_map]
    taus_sub = taus_all[idx_map]
    preds_sub = (p_sub >= taus_sub[None, :]).astype(int)
    return p_sub, preds_sub, taus_sub


def evaluate_masked_7class(
    Y_true: np.ndarray,
    M_valid: np.ndarray,
    Y_pred: np.ndarray,
    P_prob: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    """Evaluate two-class covered metrics (Macro-F1, Prec, Rec, Spec, MCC, PR-AUC, ECE(W), Brier)."""
    per_class: Dict[str, Any] = {}
    f1s, precs, recs, specs, mccs, praucs, eces_w, briers = [], [], [], [], [], [], [], []

    for c, cname in enumerate(classes):
        mask = M_valid[:, c]
        if not np.any(mask):
            continue
        yt = Y_true[mask, c].astype(int)
        yp = np.clip(P_prob[mask, c], 1e-7, 1.0 - 1e-7)
        yhat = Y_pred[mask, c].astype(int)
        n_pos = int(yt.sum())
        n_neg = int(len(yt) - n_pos)
        if n_pos == 0 or n_neg == 0:
            # Recall-only subset (no negatives -> Specificity/F1/MCC undefined as 2-class metrics)
            per_class[cname] = {
                "two_class_valid": False,
                "n": int(len(yt)),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "recall_only": float(recall_score(yt, yhat, zero_division=0)) if n_pos > 0 else None,
            }
            continue

        tp = int(np.sum((yt == 1) & (yhat == 1)))
        fp = int(np.sum((yt == 0) & (yhat == 1)))
        tn = int(np.sum((yt == 0) & (yhat == 0)))
        fn = int(np.sum((yt == 1) & (yhat == 0)))

        f1_c = float(f1_score(yt, yhat, zero_division=0))
        prec_c = float(precision_score(yt, yhat, zero_division=0))
        rec_c = float(recall_score(yt, yhat, zero_division=0))
        spec_c = float(tn / float(tn + fp)) if (tn + fp) > 0 else 0.0
        mcc_c = float(matthews_corrcoef(yt, yhat)) if len(np.unique(yhat)) > 1 else 0.0
        prauc_c = float(average_precision_score(yt, yp))
        rocauc_c = float(roc_auc_score(yt, yp))
        ece_w_c, _ = compute_ece_metrics(yt, yp)
        brier_c = float(brier_score_loss(yt, yp))

        f1s.append(f1_c)
        precs.append(prec_c)
        recs.append(rec_c)
        specs.append(spec_c)
        mccs.append(mcc_c)
        praucs.append(prauc_c)
        eces_w.append(ece_w_c)
        briers.append(brier_c)

        per_class[cname] = {
            "two_class_valid": True,
            "n": int(len(yt)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "f1": f1_c,
            "precision": prec_c,
            "recall": rec_c,
            "specificity": spec_c,
            "mcc": mcc_c,
            "pr_auc": prauc_c,
            "roc_auc": rocauc_c,
            "ece_weighted": ece_w_c,
            "brier": brier_c,
        }

    return {
        "n_evaluated_classes": len(f1s),
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "macro_precision": float(np.mean(precs)) if precs else 0.0,
        "macro_recall": float(np.mean(recs)) if recs else 0.0,
        "macro_specificity": float(np.mean(specs)) if specs else 0.0,
        "macro_mcc": float(np.mean(mccs)) if mccs else 0.0,
        "macro_pr_auc": float(np.mean(praucs)) if praucs else 0.0,
        "ece_weighted": float(np.mean(eces_w)) if eces_w else 0.0,
        "brier_score": float(np.mean(briers)) if briers else 0.0,
        "per_class": per_class,
    }


def load_cached_external_corpus(name: str, classes: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached X_scaled, Y_true, M_valid for 7 classes from extracted_cache."""
    npz = np.load(CACHE_DIR / f"{name}.npz", allow_pickle=True)
    meta = json.loads((CACHE_DIR / f"{name}_meta.json").read_text(encoding="utf-8"))
    X_sc = npz["X_scaled"].astype(np.float32)
    n = len(meta)
    k = len(classes)
    Y = np.zeros((n, k), dtype=int)
    M = np.zeros((n, k), dtype=bool)
    for i, rec in enumerate(meta):
        lbls = rec.get("labels") or {}
        for j, cname in enumerate(classes):
            val = lbls.get(cname)
            if val is not None:
                Y[i, j] = int(val)
                M[i, j] = True
    return X_sc, Y, M


def main() -> None:
    t0 = time.time()
    std_bundle = joblib.load(STANDARD_BUNDLE_PATH)
    feature_names_std = list(std_bundle["numeric_features"])

    print("[*] Loading DIVE 210-D corpus and reconstructing Y^(>=2) consensus labels...")
    X_raw, Y_orig_8, Y_cons_7, dive_features, filter_stats = load_dive_with_consensus()
    assert dive_features == feature_names_std

    # Exact same stratified 14,514 / 3,350 / 4,466 split as canonical A1b
    label_signatures = ["".join(map(str, row)) for row in Y_orig_8]
    unique_sigs, sig_counts = np.unique(label_signatures, return_counts=True)
    common_sigs = {s for s, c in zip(unique_sigs, sig_counts) if c >= 3}
    binned_sigs = [s if s in common_sigs else "rare" for s in label_signatures]

    idx = np.arange(len(X_raw))
    train_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=binned_sigs, random_state=42)
    train_sub_sigs = [binned_sigs[i] for i in train_idx]
    train_sub_idx, val_sub_idx = train_test_split(train_idx, test_size=0.1875, stratify=train_sub_sigs, random_state=42)
    assert len(train_sub_idx) == 14514 and len(val_sub_idx) == 3350 and len(test_idx) == 4466

    X_train, X_val, X_test, cons_scaler = fit_scale_split(X_raw[train_sub_idx], X_raw[val_sub_idx], X_raw[test_idx])
    # Verify exact scaler identity with canonical standard bundle
    assert float(np.max(np.abs(cons_scaler.mean_ - std_bundle["scaler"].mean_))) < 1e-6

    Y_cons_tr = Y_cons_7[train_sub_idx]
    Y_cons_va = Y_cons_7[val_sub_idx]
    Y_cons_te = Y_cons_7[test_idx]

    idx_7_in_8 = [TARGET_VULNERABILITIES.index(c) for c in CONSENSUS_7_CLASSES]
    Y_orig_te_7 = Y_orig_8[test_idx][:, idx_7_in_8]

    print("[*] Training A1b (Unweighted XGB + LGB + DeepResidualMultiLabelNet) on 7-class Y^(>=2)...")
    comp_cons = train_cal_csnet_components(X_train, Y_cons_tr, X_val, X_test, seed=42, cost_sensitive=False)

    num_c = len(CONSENSUS_7_CLASSES)
    platt_cons = PlattCalibrator(num_c)
    platt_va = platt_cons.fit_calibration(comp_cons["raw_va"], Y_cons_va)
    tau_platt = platt_cons.optimize_thresholds(platt_va, Y_cons_va, steps=100)

    iso_cons = LabelSpecificThresholdCalibrator(num_c)
    iso_va = iso_cons.fit_calibration(comp_cons["raw_va"], Y_cons_va)
    tau_iso = iso_cons.optimize_thresholds(iso_va, Y_cons_va, steps=100)

    cons_bundle = {
        "target_vulnerabilities": CONSENSUS_7_CLASSES,
        "excluded_classes": ["Front_Running"],
        "numeric_features": dive_features,
        "input_dim": 210,
        "scaler": cons_scaler,
        "xgb_models": comp_cons["xgb_models"],
        "lgb_models": comp_cons["lgb_models"],
        "deep_net_state_dict": comp_cons["deep_net"].state_dict(),
        "calibrator_type": "platt",
        "promoted_variant": "A1b_Consensus2 (Unweighted Ensemble + Platt + Post-Hoc Bayes tau* on Y>=2)",
        "training_cost_sensitive": False,
        "platt_calibrators": platt_cons.platt_calibrators,
        "isotonic_calibrators": iso_cons.isotonic_calibrators,
        "optimal_thresholds": tau_platt,
        "optimal_thresholds_isotonic": tau_iso,
    }
    joblib.dump(cons_bundle, CONSENSUS_BUNDLE_PATH, compress=3)
    print(f"[+] Saved >=2-tool consensus bundle -> {CONSENSUS_BUNDLE_PATH.name} ({CONSENSUS_BUNDLE_PATH.stat().st_size:,} bytes)")

    # Evaluate Standard A1b (7-cls) vs Consensus A1b (7-cls) across DIVE + External corpora
    print("[*] Evaluating Standard A1b (7-cls) vs Consensus A1b across DIVE & external benchmarks...")
    benchmarks: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    m_dive = np.ones_like(Y_cons_te, dtype=bool)
    benchmarks.append(("dive_consensus_test", "DIVE Test (Y>=2 Consensus Labels)", X_test, Y_cons_te, m_dive))
    benchmarks.append(("dive_original_test", "DIVE Test (Original Silver Labels)", X_test, Y_orig_te_7, m_dive))

    ext_names = [
        ("smartbugs_curated", "SmartBugs-Curated (N=143)"),
        ("solidifi_benchmark", "SolidiFI-Benchmark (N=400)"),
        ("verismart_benchmarks", "VeriSmart-Benchmarks (N=412)"),
    ]
    all_ext_5 = ["smartbugs_curated", "solidifi_benchmark", "verismart_benchmarks", "esc_gnnsc", "not_so_smart_contracts"]
    for ek, edisp in ext_names:
        Xs, Ys, Ms = load_cached_external_corpus(ek, CONSENSUS_7_CLASSES)
        benchmarks.append((ek, edisp, Xs, Ys, Ms))

    # Pooled External (All 5 Benchmarks)
    X_pool_list, Y_pool_list, M_pool_list = [], [], []
    for ek in all_ext_5:
        Xs, Ys, Ms = load_cached_external_corpus(ek, CONSENSUS_7_CLASSES)
        X_pool_list.append(Xs)
        Y_pool_list.append(Ys)
        M_pool_list.append(Ms)
    benchmarks.append((
        "pooled_external",
        f"Pooled External (All 5 Benchmarks, N={sum(len(x) for x in X_pool_list)})",
        np.vstack(X_pool_list),
        np.vstack(Y_pool_list),
        np.vstack(M_pool_list),
    ))

    comparison_results: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for bkey, bdisp, Xs, Ys, Ms in benchmarks:
        p_std, pred_std, _ = predict_bundle_platt_subset(std_bundle, Xs, CONSENSUS_7_CLASSES)
        p_cns, pred_cns, _ = predict_bundle_platt_subset(cons_bundle, Xs, CONSENSUS_7_CLASSES)

        res_std = evaluate_masked_7class(Ys, Ms, pred_std, p_std, CONSENSUS_7_CLASSES)
        res_cns = evaluate_masked_7class(Ys, Ms, pred_cns, p_cns, CONSENSUS_7_CLASSES)
        comparison_results[bkey] = {
            "display_name": bdisp,
            "n_contracts": int(len(Xs)),
            "standard_a1b_7cls": res_std,
            "consensus2_a1b_7cls": res_cns,
        }

        for mlabel, rdict in [("Standard_DIVE_A1b_7cls", res_std), ("Consensus2_A1b_7cls", res_cns)]:
            ac_spec = (rdict["per_class"].get("Access_Control") or {}).get("specificity")
            re_spec = (rdict["per_class"].get("Reentrancy") or {}).get("specificity")
            csv_rows.append({
                "benchmark": bkey,
                "display_name": bdisp,
                "n_contracts": int(len(Xs)),
                "model": mlabel,
                "n_evaluated_classes": rdict["n_evaluated_classes"],
                "macro_f1": rdict["macro_f1"],
                "macro_precision": rdict["macro_precision"],
                "macro_recall": rdict["macro_recall"],
                "macro_specificity": rdict["macro_specificity"],
                "macro_mcc": rdict["macro_mcc"],
                "macro_pr_auc": rdict["macro_pr_auc"],
                "ece_weighted": rdict["ece_weighted"],
                "brier_score": rdict["brier_score"],
                "access_control_specificity": ac_spec,
                "reentrancy_specificity": re_spec,
            })

    elapsed = time.time() - t0
    report = {
        "metadata": {
            "consensus_bundle": CONSENSUS_BUNDLE_PATH.name,
            "standard_bundle": STANDARD_BUNDLE_PATH.name,
            "consensus_7_classes": CONSENSUS_7_CLASSES,
            "excluded_classes": ["Front_Running"],
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "optimal_thresholds_consensus": {c: float(t) for c, t in zip(CONSENSUS_7_CLASSES, tau_platt)},
            "elapsed_seconds": round(elapsed, 2),
        },
        "dive_label_filtering_stats": filter_stats,
        "benchmarks": comparison_results,
    }

    json_path = RESULTS_DIR / "exp1_consensus_transfer.json"
    csv_path = RESULTS_DIR / "exp1_consensus_transfer.csv"
    md_path = RESULTS_DIR / "exp1_consensus_transfer.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "benchmark", "display_name", "n_contracts", "model", "n_evaluated_classes",
            "macro_f1", "macro_precision", "macro_recall", "macro_specificity",
            "macro_mcc", "macro_pr_auc", "ece_weighted", "brier_score",
            "access_control_specificity", "reentrancy_specificity",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    md_lines: List[str] = [
        "# Experiment 1: >=2-Tool Consensus Training & Zero-Shot Transfer Audit",
        "",
        f"- **Consensus Bundle:** `{CONSENSUS_BUNDLE_PATH.name}` (`7` multi-tool DASP classes; `Front_Running` excluded since only Mythril covers it)",
        f"- **Exact Split:** Train `14,514` / Val `3,350` / Test `4,466` (identical `seed=42` indices & `StandardScaler` as `{STANDARD_BUNDLE_PATH.name}`)",
        "",
        "## 1. DIVE Label Reconstruction (`N = 22,330`): Before vs. After `>=2`-Tool Filtering",
        "",
        "| DASP Class | Included | Original `N_pos` | `>=2`-Filtered `N_pos` | Raw Tool `>=2` `N_pos` | Retention | Orig Prev | Cons Prev | `tau*` (Cons) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tau_map = report["metadata"]["optimal_thresholds_consensus"]
    for fs in filter_stats:
        cname = fs["class"]
        tau_str = f"{tau_map[cname]:.3f}" if fs["included_in_consensus_7"] else "excl."
        inc = "YES" if fs["included_in_consensus_7"] else "NO (1 tool)"
        md_lines.append(
            f"| {cname} | {inc} | {fs['n_pos_original']:,} | {fs['n_pos_ge2_filtered']:,} | "
            f"{fs['n_pos_raw_tool_ge2']:,} | {fs['retention_pct']:.2f}% | {fs['orig_prevalence_pct']:.2f}% | "
            f"{fs['consensus_prevalence_pct']:.2f}% | {tau_str} |"
        )

    md_lines.extend([
        "",
        "## 2. Standard DIVE A1b (7-Class) vs. `>=2`-Tool Consensus A1b Across DIVE & External Corpora",
        "",
        "| Benchmark | Model | Cls | Macro-F1 | Prec | Rec | Spec | MCC | PR-AUC | ECE(W) | Brier | `Access_Ctrl` Spec | `Reentrancy` Spec |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in csv_rows:
        ac_s = f"{100.0 * row['access_control_specificity']:.2f}%" if row["access_control_specificity"] is not None else "N/A"
        re_s = f"{100.0 * row['reentrancy_specificity']:.2f}%" if row["reentrancy_specificity"] is not None else "N/A"
        md_lines.append(
            f"| {row['display_name']} | {row['model']} | {row['n_evaluated_classes']} | "
            f"{100.0 * row['macro_f1']:.2f}% | {100.0 * row['macro_precision']:.2f}% | "
            f"{100.0 * row['macro_recall']:.2f}% | {100.0 * row['macro_specificity']:.2f}% | "
            f"{row['macro_mcc']:.4f} | {100.0 * row['macro_pr_auc']:.2f}% | "
            f"{row['ece_weighted']:.4f} | {row['brier_score']:.4f} | {ac_s} | {re_s} |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Experiment 1 finished in {elapsed:.2f}s -> {CONSENSUS_BUNDLE_PATH.name}, {json_path.name}, {csv_path.name}, {md_path.name}")


if __name__ == "__main__":
    main()
