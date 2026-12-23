"""
Experiment 4: 10-Bin Reliability, Selective Prediction (Risk-Coverage) &
              Cross-Paradigm Ensemble Disagreement OOD Detection
========================================================================

Pure inference on canonical A1b `cal_csnet_ondevice.pkl` across:
  - DIVE stratified test (`n = 4,466`)
  - DIVE compiler-shifted (`>=0.7.x`)
  - Cached SmartBugs-Curated (`N = 143`) and SolidiFI-Benchmark (`N = 400`)

Outputs:
  - `bc project/benchmarks/results/exp4_calibration_ood.json`
  - `bc project/benchmarks/results/exp4_calibration_ood.csv`
  - `bc project/benchmarks/results/exp4_calibration_ood.md`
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
RESULTS_DIR = BENCHMARKS_DIR / "results"
CACHE_DIR = RESULTS_DIR / "extracted_cache"
BUNDLE_PATH = BC_PROJECT_DIR / "model_weights" / "cal_csnet_ondevice.pkl"

if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from run_dive_210_suite import (  # noqa: E402
    TARGET_VULNERABILITIES,
    DeepResidualMultiLabelNet,
    _to_logits,
    compute_ece_metrics,
    fit_scale_split,
    load_dive_210,
    train_cal_csnet_components,
)


def scale_with_bundle(X_raw: np.ndarray, scaler: Any) -> np.ndarray:
    """Scale raw 210-D features identically to canonical `fit_scale_split`."""
    return np.clip(
        np.nan_to_num(scaler.transform(X_raw), nan=0.0, posinf=10.0, neginf=-10.0),
        -10.0,
        10.0,
    ).astype(np.float32)


def predict_all_regimes(bundle: Dict[str, Any], X_scaled: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute base learner probs, Raw ensemble, Isotonic, and Platt probabilities."""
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
    p_iso = np.zeros_like(p_raw, dtype=np.float64)
    for c in range(num_classes):
        p_platt[:, c] = np.clip(bundle["platt_calibrators"][c].predict_proba(z_raw[:, [c]])[:, 1], 0.0, 1.0)
        p_iso[:, c] = np.clip(bundle["isotonic_calibrators"][c].predict(p_raw[:, c]), 0.0, 1.0)

    # Cross-paradigm epistemic disagreement sigma(x) = mean_c std(p_xgb,c, p_lgb,c, p_deep,c)
    stacked = np.stack([p_xgb, p_lgb, p_deep], axis=0)  # (3, N, 8)
    sigma_per_class = np.std(stacked, axis=0, ddof=0)    # (N, 8)
    sigma_x = np.mean(sigma_per_class, axis=1)           # (N,)

    return {
        "p_xgb": p_xgb,
        "p_lgb": p_lgb,
        "p_deep": p_deep,
        "p_raw": p_raw,
        "p_iso": p_iso,
        "p_platt": p_platt,
        "sigma_x": sigma_x,
        "sigma_per_class": sigma_per_class,
    }


def compute_10bin_reliability(y_true_1d: np.ndarray, y_prob_1d: np.ndarray, regime: str, scope: str) -> Tuple[List[Dict[str, Any]], float, float]:
    """Compute exact 10-bin reliability table matching `compute_ece_metrics` binning."""
    n_bins = 10
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    p_clipped = np.clip(y_prob_1d, 0.0, 1.0)
    bin_ids = np.digitize(p_clipped, bin_edges[1:-1], right=True)
    n = len(y_true_1d)
    rows: List[Dict[str, Any]] = []
    ece_w = 0.0
    u_diffs: List[float] = []
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt > 0:
            mean_conf = float(np.mean(p_clipped[mask]))
            emp_acc = float(np.mean(y_true_1d[mask]))
            gap = abs(emp_acc - mean_conf)
            ece_w += (cnt / float(n)) * gap
            u_diffs.append(gap)
        else:
            mean_conf = float("nan")
            emp_acc = float("nan")
            gap = float("nan")
        rows.append({
            "regime": regime,
            "scope": scope,
            "bin_idx": b,
            "lower": round(lo, 1),
            "upper": round(hi, 1),
            "mean_conf": None if np.isnan(mean_conf) else mean_conf,
            "empirical_acc": None if np.isnan(emp_acc) else emp_acc,
            "abs_gap": None if np.isnan(gap) else gap,
            "bin_count": cnt,
        })
    ece_u = float(np.mean(u_diffs)) if u_diffs else 0.0
    return rows, float(ece_w), ece_u


def compute_macro_10bin_summary(
    Y_true: np.ndarray,
    P_prob: np.ndarray,
    regime: str,
    classes: List[str],
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Aggregate 10-bin counts & weighted-across-classes mean_conf / empirical_acc."""
    n_bins = 10
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_samples, num_classes = Y_true.shape

    per_class_eces_w: List[float] = []
    per_class_eces_u: List[float] = []
    all_rows: List[Dict[str, Any]] = []

    # Macro-aggregated bin statistics over the pooled (N x 8) predictions + macro ECE
    for c, cname in enumerate(classes):
        c_rows, ew, eu = compute_10bin_reliability(Y_true[:, c], P_prob[:, c], regime, cname)
        per_class_eces_w.append(ew)
        per_class_eces_u.append(eu)
        all_rows.extend(c_rows)

    # Also compute pooled Overall across all N*8 pairs
    ov_rows, _, _ = compute_10bin_reliability(Y_true.reshape(-1), P_prob.reshape(-1), regime, "Overall")

    # Compute Macro bin table where each bin averages per-class mean_conf & empirical_acc across classes with non-empty bin
    macro_rows: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        confs, accs, cnts = [], [], []
        for c in range(num_classes):
            r = [x for x in all_rows if x["scope"] == classes[c] and x["bin_idx"] == b][0]
            if r["bin_count"] > 0:
                confs.append(r["mean_conf"])
                accs.append(r["empirical_acc"])
                cnts.append(r["bin_count"])
        total_cnt = int(sum(cnts))
        if total_cnt > 0:
            # Weighted by bin_count across classes (identical to Overall bin conf/acc!) + unweighted class mean
            w_conf = float(np.average(confs, weights=cnts))
            w_acc = float(np.average(accs, weights=cnts))
            m_gap = abs(w_acc - w_conf)
        else:
            w_conf, w_acc, m_gap = None, None, None
        macro_rows.append({
            "regime": regime,
            "scope": "Macro_Pooled",
            "bin_idx": b,
            "lower": round(lo, 1),
            "upper": round(hi, 1),
            "mean_conf": w_conf,
            "empirical_acc": w_acc,
            "abs_gap": m_gap,
            "bin_count": total_cnt,
        })

    out_rows = ov_rows + macro_rows
    for focus in ["Reentrancy", "Access_Control"]:
        out_rows.extend([x for x in all_rows if x["scope"] == focus])
    return out_rows, float(np.mean(per_class_eces_w)), float(np.mean(per_class_eces_u))


def compute_selective_prediction(
    Y_test: np.ndarray,
    p_platt: np.ndarray,
    taus: np.ndarray,
) -> Dict[str, List[Dict[str, Any]]]:
    """Sweep coverage from 100% down to 50% (step 5%) using min-margin and entropy routing."""
    preds_all = (p_platt >= taus[None, :]).astype(int)
    eps = 1e-7
    p_clip = np.clip(p_platt, eps, 1.0 - eps)
    bin_entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))

    # Confidence scores (higher = more certain / kept for auto-admission)
    min_margin = np.min(np.abs(p_platt - taus[None, :]), axis=1)
    neg_max_entropy = -np.max(bin_entropy, axis=1)
    neg_mean_entropy = -np.mean(bin_entropy, axis=1)

    rankings = {
        "min_margin": min_margin,
        "max_entropy": neg_max_entropy,
        "mean_entropy": neg_mean_entropy,
    }

    n_total = len(Y_test)
    coverages = list(range(100, 45, -5))
    curves: Dict[str, List[Dict[str, Any]]] = {}

    for rname, score in rankings.items():
        order = np.argsort(-score, kind="mergesort")  # highest certainty first
        rows: List[Dict[str, Any]] = []
        for cov in coverages:
            k = max(1, int(round((cov / 100.0) * n_total)))
            keep = order[:k]
            yk = Y_test[keep]
            pk = preds_all[keep]
            prob_k = p_platt[keep]
            macro_f1 = float(f1_score(yk, pk, average="macro", zero_division=0))
            h_err = float(hamming_loss(yk, pk))
            exact = float(accuracy_score(yk, pk))
            brier = float(np.mean((prob_k - yk) ** 2))
            rows.append({
                "criterion": rname,
                "target_coverage_pct": cov,
                "actual_coverage_pct": 100.0 * k / float(n_total),
                "n_retained": int(k),
                "n_routed_manual_review": int(n_total - k),
                "macro_f1": macro_f1,
                "hamming_error": h_err,
                "exact_match_ratio": exact,
                "brier": brier,
            })
        curves[rname] = rows
    return curves


def eval_ood_pair(
    key: str,
    name: str,
    sigma_id: np.ndarray,
    sigma_ood: np.ndarray,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Evaluate OOD AUROC and AUPRC separating OOD (1) from In-Domain (0) using sigma(x)."""
    y_ood = np.concatenate([np.zeros(len(sigma_id), dtype=int), np.ones(len(sigma_ood), dtype=int)])
    scores = np.concatenate([sigma_id, sigma_ood])
    auroc = float(roc_auc_score(y_ood, scores))
    auprc = float(average_precision_score(y_ood, scores))
    out = {
        "key": key,
        "comparison": name,
        "n_in_domain": int(len(sigma_id)),
        "n_ood": int(len(sigma_ood)),
        "id_mean_sigma": float(np.mean(sigma_id)),
        "id_std_sigma": float(np.std(sigma_id)),
        "id_median_sigma": float(np.median(sigma_id)),
        "ood_mean_sigma": float(np.mean(sigma_ood)),
        "ood_std_sigma": float(np.std(sigma_ood)),
        "ood_median_sigma": float(np.median(sigma_ood)),
        "sigma_ratio_mean": float(np.mean(sigma_ood) / max(1e-12, float(np.mean(sigma_id)))),
        "ood_auroc": auroc,
        "ood_auprc": auprc,
    }
    if extra:
        out.update(extra)
    return out


def run_true_compiler_shift_ood(
    X_raw: np.ndarray,
    Y: np.ndarray,
    binned_sigs: List[str],
    modern_mask: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train unweighted A1b ensemble strictly on <=0.6.x (80/20 ID split) and test sigma(x) vs unseen >=0.7.x."""
    leg_idx = np.where(~modern_mask)[0]
    mod_idx = np.where(modern_mask)[0]

    leg_sigs = [binned_sigs[i] for i in leg_idx]
    u_ls, c_ls = np.unique(leg_sigs, return_counts=True)
    common_ls = {s for s, cnt in zip(u_ls, c_ls) if cnt >= 2}
    leg_sigs_safe = [s if s in common_ls else "rare" for s in leg_sigs]

    leg_tr_idx, leg_te_idx = train_test_split(
        leg_idx, test_size=0.20, stratify=leg_sigs_safe, random_state=seed
    )
    X_leg_tr, X_leg_te, X_mod_ood, _ = fit_scale_split(
        X_raw[leg_tr_idx], X_raw[leg_te_idx], X_raw[mod_idx]
    )
    comp = train_cal_csnet_components(
        X_leg_tr, Y[leg_tr_idx], X_leg_te, X_mod_ood, seed=seed, cost_sensitive=False
    )

    sigma_id_le06 = np.mean(
        np.std(np.stack([comp["p_va_xgb"], comp["p_va_lgb"], comp["p_va_deep"]], axis=0), axis=0, ddof=0),
        axis=1,
    )
    sigma_ood_ge07 = np.mean(
        np.std(np.stack([comp["p_te_xgb"], comp["p_te_lgb"], comp["p_te_deep"]], axis=0), axis=0, ddof=0),
        axis=1,
    )
    return eval_ood_pair(
        key="true_compiler_shift_le06_to_ge07",
        name=f"True Compiler-Shift OOD (<=0.6.x trained: ID holdout N={len(leg_te_idx)} vs unseen >=0.7.x N={len(mod_idx)})",
        sigma_id=sigma_id_le06,
        sigma_ood=sigma_ood_ge07,
        extra={
            "n_train_le06": int(len(leg_tr_idx)),
            "regime_note": "A1b unweighted ensemble trained strictly on <=0.6.x contracts (zero >=0.7.x exposure).",
        },
    )


def main() -> None:
    t0 = time.time()
    bundle = joblib.load(BUNDLE_PATH)
    classes: List[str] = list(bundle["target_vulnerabilities"])
    assert classes == TARGET_VULNERABILITIES
    taus = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)

    print("[*] Loading DIVE 210-D corpus and reproducing exact stratified split...")
    X_raw, Y, feature_names, compiler_versions = load_dive_210()
    assert feature_names == list(bundle["numeric_features"])

    label_signatures = ["".join(map(str, row)) for row in Y]
    unique_sigs, sig_counts = np.unique(label_signatures, return_counts=True)
    common_sigs = {s for s, c in zip(unique_sigs, sig_counts) if c >= 3}
    binned_sigs = [s if s in common_sigs else "rare" for s in label_signatures]

    idx = np.arange(len(X_raw))
    _, test_idx = train_test_split(idx, test_size=0.20, stratify=binned_sigs, random_state=42)
    X_test_scaled = scale_with_bundle(X_raw[test_idx], bundle["scaler"])
    Y_test = Y[test_idx]

    modern_mask = compiler_versions.str.contains(r"0\.7|0\.8|0\.9", regex=True).values
    mod_idx = np.where(modern_mask)[0]
    X_mod_scaled = scale_with_bundle(X_raw[mod_idx], bundle["scaler"])

    # Held-out test subsets split by compiler version (zero training overlap!)
    test_modern_mask = modern_mask[test_idx]
    test_legacy_mask = ~test_modern_mask

    # Cached external npz matrices
    sb_npz = np.load(CACHE_DIR / "smartbugs_curated.npz", allow_pickle=True)
    sf_npz = np.load(CACHE_DIR / "solidifi_benchmark.npz", allow_pickle=True)
    X_sb_scaled = sb_npz["X_scaled"].astype(np.float32)
    X_sf_scaled = sf_npz["X_scaled"].astype(np.float32)

    print("[*] Running inference for Raw, Isotonic, and Platt regimes on DIVE test (n=4,466)...")
    res_test = predict_all_regimes(bundle, X_test_scaled)
    res_mod = predict_all_regimes(bundle, X_mod_scaled)
    res_sb = predict_all_regimes(bundle, X_sb_scaled)
    res_sf = predict_all_regimes(bundle, X_sf_scaled)

    # (a) 10-Bin Reliability Export
    print("[*] Computing 10-bin reliability tables for Raw, Isotonic, and Platt...")
    rel_rows: List[Dict[str, Any]] = []
    rel_summary: Dict[str, Any] = {}
    for reg_name, probs in [
        ("Raw Ensemble", res_test["p_raw"]),
        ("Isotonic", res_test["p_iso"]),
        ("Platt", res_test["p_platt"]),
    ]:
        rows, macro_ece_w, macro_ece_u = compute_macro_10bin_summary(Y_test, probs, reg_name, classes)
        rel_rows.extend(rows)
        ov_ece_w, ov_ece_u = compute_ece_metrics(Y_test.reshape(-1), probs.reshape(-1))
        rel_summary[reg_name] = {
            "macro_ece_weighted": macro_ece_w,
            "macro_ece_unweighted": macro_ece_u,
            "overall_pooled_ece_weighted": ov_ece_w,
            "overall_pooled_ece_unweighted": ov_ece_u,
            "brier": float(np.mean((probs - Y_test) ** 2)),
        }

    # (b) Selective Prediction (Risk-Coverage Curve)
    print("[*] Computing selective prediction risk-coverage curves (100% -> 50%)...")
    risk_cov_curves = compute_selective_prediction(Y_test, res_test["p_platt"], taus)

    # (c) Ensemble Disagreement OOD Detection
    print("[*] Evaluating cross-paradigm ensemble disagreement OOD detection...")
    sigma_id = res_test["sigma_x"]
    in_dist_sanity_ge07 = eval_ood_pair(
        "in_distribution_sanity_ge07",
        "In-Distribution Sanity Control (stratified >=0.7.x, N=4,466 ID vs N=12,640 >=0.7.x)",
        sigma_id,
        res_mod["sigma_x"],
        extra={"regime_note": "Canonical stratified model saw both <=0.6.x (43.4%) and >=0.7.x (56.6%) in training; NOT compiler-shift OOD."},
    )
    in_dist_sanity_test_split = eval_ood_pair(
        "in_distribution_sanity_test_le06_vs_ge07",
        f"In-Distribution Sanity Control (stratified test <=0.6.x N={int(test_legacy_mask.sum())} vs >=0.7.x N={int(test_modern_mask.sum())})",
        sigma_id[test_legacy_mask],
        sigma_id[test_modern_mask],
        extra={"regime_note": "Held-out stratified test split comparison; >=0.7.x is in-distribution for canonical stratified model."},
    )
    print("[*] Running True Compiler-Shift OOD (<=0.6.x-trained A1b -> unseen >=0.7.x)...")
    true_compiler_shift = run_true_compiler_shift_ood(X_raw, Y, binned_sigs, modern_mask, seed=42)

    ood_smartbugs = eval_ood_pair(
        "smartbugs_curated_ood",
        f"DIVE Test (N=4,466) vs SmartBugs-Curated (N={len(X_sb_scaled)})",
        sigma_id,
        res_sb["sigma_x"],
    )
    ood_solidifi = eval_ood_pair(
        "solidifi_benchmark_ood",
        f"DIVE Test (N=4,466) vs SolidiFI-Benchmark (N={len(X_sf_scaled)})",
        sigma_id,
        res_sf["sigma_x"],
    )

    ood_results = [
        in_dist_sanity_ge07,
        in_dist_sanity_test_split,
        true_compiler_shift,
        ood_smartbugs,
        ood_solidifi,
    ]

    elapsed = time.time() - t0
    report = {
        "metadata": {
            "bundle_file": BUNDLE_PATH.name,
            "promoted_variant": bundle.get("promoted_variant"),
            "n_dive_test": int(len(X_test_scaled)),
            "n_dive_compiler_shift_ge07": int(len(X_mod_scaled)),
            "n_smartbugs": int(len(X_sb_scaled)),
            "n_solidifi": int(len(X_sf_scaled)),
            "elapsed_seconds": round(elapsed, 2),
        },
        "reliability_summary": rel_summary,
        "reliability_10bin": rel_rows,
        "selective_prediction_risk_coverage": risk_cov_curves,
        "in_distribution_sanity_ge07": in_dist_sanity_ge07,
        "true_compiler_shift_le06_to_ge07": true_compiler_shift,
        "ensemble_disagreement_ood": ood_results,
    }

    json_path = RESULTS_DIR / "exp4_calibration_ood.json"
    csv_path = RESULTS_DIR / "exp4_calibration_ood.csv"
    md_path = RESULTS_DIR / "exp4_calibration_ood.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "record_type",
            "regime", "scope", "bin_idx", "lower", "upper",
            "mean_conf", "empirical_acc", "abs_gap", "bin_count",
            "ood_key", "comparison", "n_in_domain", "n_ood",
            "id_mean_sigma", "id_std_sigma", "id_median_sigma",
            "ood_mean_sigma", "ood_std_sigma", "ood_median_sigma",
            "sigma_ratio_mean", "ood_auroc", "ood_auprc",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rel_rows:
            writer.writerow({"record_type": "reliability_10bin", **r})
        for oo in ood_results:
            writer.writerow({
                "record_type": "ood_disagreement",
                "ood_key": oo["key"],
                "comparison": oo["comparison"],
                "n_in_domain": oo["n_in_domain"],
                "n_ood": oo["n_ood"],
                "id_mean_sigma": oo["id_mean_sigma"],
                "id_std_sigma": oo["id_std_sigma"],
                "id_median_sigma": oo["id_median_sigma"],
                "ood_mean_sigma": oo["ood_mean_sigma"],
                "ood_std_sigma": oo["ood_std_sigma"],
                "ood_median_sigma": oo["ood_median_sigma"],
                "sigma_ratio_mean": oo["sigma_ratio_mean"],
                "ood_auroc": oo["ood_auroc"],
                "ood_auprc": oo["ood_auprc"],
            })

    md_lines: List[str] = [
        "# Experiment 4: Calibration Reliability, Selective Prediction & Epistemic OOD Detection",
        "",
        f"- **Canonical Bundle:** `{BUNDLE_PATH.name}` (`{bundle.get('promoted_variant')}`)",
        f"- **In-Domain Reference:** DIVE stratified test (`n = {len(X_test_scaled):,}`)",
        "",
        "## 1. Calibration Regime Summary (`n = 4,466`)",
        "",
        "| Regime | Macro ECE(W) | Macro ECE(U) | Overall Pooled ECE(W) | Brier |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for reg in ["Raw Ensemble", "Isotonic", "Platt"]:
        rs = rel_summary[reg]
        md_lines.append(
            f"| {reg} | {rs['macro_ece_weighted']:.4f} | {rs['macro_ece_unweighted']:.4f} | "
            f"{rs['overall_pooled_ece_weighted']:.4f} | {rs['brier']:.4f} |"
        )

    for scope in ["Overall", "Reentrancy", "Access_Control"]:
        md_lines.extend([
            "",
            f"### 10-Bin Reliability — `{scope}`",
            "",
            "| Bin | Interval | Raw Conf / Acc (`N`) | Isotonic Conf / Acc (`N`) | Platt Conf / Acc (`N`) |",
            "| ---: | :---: | :--- | :--- | :--- |",
        ])
        for b in range(10):
            r_raw = [x for x in rel_rows if x["regime"] == "Raw Ensemble" and x["scope"] == scope and x["bin_idx"] == b][0]
            r_iso = [x for x in rel_rows if x["regime"] == "Isotonic" and x["scope"] == scope and x["bin_idx"] == b][0]
            r_plt = [x for x in rel_rows if x["regime"] == "Platt" and x["scope"] == scope and x["bin_idx"] == b][0]

            def _fmt(r: Dict[str, Any]) -> str:
                if r["bin_count"] == 0:
                    return "`—` (0)"
                return f"{r['mean_conf']:.3f} / {r['empirical_acc']:.3f} ({r['bin_count']})"

            md_lines.append(
                f"| {b} | `[{r_raw['lower']:.1f}, {r_raw['upper']:.1f}]` | {_fmt(r_raw)} | {_fmt(r_iso)} | {_fmt(r_plt)} |"
            )

    md_lines.extend([
        "",
        "## 2. Selective Prediction Risk-Coverage Curve (DIVE Test `n = 4,466`, Platt + `tau*`)",
        "",
        "Routing lowest-certainty contracts to `MANUAL_REVIEW` across `100% -> 50%` retained auto-admission coverage.",
        "",
        "### Criterion A: Min-Margin (`min_c |p_c - tau*_c|`)",
        "",
        "| Coverage | Retained `N` | Routed `MANUAL_REVIEW` | Macro-F1 (%) | Hamming Error | Exact Match (%) | Brier |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in risk_cov_curves["min_margin"]:
        md_lines.append(
            f"| {row['target_coverage_pct']}% | {row['n_retained']:,} | {row['n_routed_manual_review']:,} | "
            f"{100.0 * row['macro_f1']:.2f}% | {row['hamming_error']:.4f} | "
            f"{100.0 * row['exact_match_ratio']:.2f}% | {row['brier']:.4f} |"
        )

    md_lines.extend([
        "",
        "### Criterion B: Max-Binary-Entropy (`max_c H(p_c)`)",
        "",
        "| Coverage | Retained `N` | Routed `MANUAL_REVIEW` | Macro-F1 (%) | Hamming Error | Exact Match (%) | Brier |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in risk_cov_curves["max_entropy"]:
        md_lines.append(
            f"| {row['target_coverage_pct']}% | {row['n_retained']:,} | {row['n_routed_manual_review']:,} | "
            f"{100.0 * row['macro_f1']:.2f}% | {row['hamming_error']:.4f} | "
            f"{100.0 * row['exact_match_ratio']:.2f}% | {row['brier']:.4f} |"
        )

    md_lines.extend([
        "",
        "### Criterion C: Mean-Binary-Entropy (`mean_c H(p_c)`)",
        "",
        "| Coverage | Retained `N` | Routed `MANUAL_REVIEW` | Macro-F1 (%) | Hamming Error | Exact Match (%) | Brier |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in risk_cov_curves["mean_entropy"]:
        md_lines.append(
            f"| {row['target_coverage_pct']}% | {row['n_retained']:,} | {row['n_routed_manual_review']:,} | "
            f"{100.0 * row['macro_f1']:.2f}% | {row['hamming_error']:.4f} | "
            f"{100.0 * row['exact_match_ratio']:.2f}% | {row['brier']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 3. Cross-Paradigm Epistemic Disagreement OOD Detection (`sigma(x) = mean_c std(p_xgb, p_lgb, p_deep)`)",
        "",
        "| ID vs. OOD Evaluation | ID Mean +/- Std (Med) `sigma` | OOD Mean +/- Std (Med) `sigma` | Mean Ratio | OOD AUROC | OOD AUPRC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in ood_results:
        md_lines.append(
            f"| {r['comparison']} | "
            f"{r['id_mean_sigma']:.4f} +/- {r['id_std_sigma']:.4f} ({r['id_median_sigma']:.4f}) | "
            f"{r['ood_mean_sigma']:.4f} +/- {r['ood_std_sigma']:.4f} ({r['ood_median_sigma']:.4f}) | "
            f"{r['sigma_ratio_mean']:.2f}x | **{r['ood_auroc']:.4f}** | **{r['ood_auprc']:.4f}** |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Experiment 4 finished in {elapsed:.2f}s -> {json_path.name}, {csv_path.name}, {md_path.name}")


if __name__ == "__main__":
    main()
