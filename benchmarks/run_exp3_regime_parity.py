#!/usr/bin/env python3
"""
Experiment 3 — Protocol B Unweighted (A1b) vs. Cost-Sensitive (A4b) Regime Parity.

Evaluates whether DIVE's A1b > A4b finding (unweighted base ensemble + Platt +
post-hoc tau* outperforming training-time pw_c / effective-sample weighting)
holds on small-sample external grouped CV (SmartBugs N=143, SolidiFI N=400,
VeriSmart Arithmetic N=300) or shifts on low-positive-count classes (<=10 positives/fold).

Outputs:
  - Updates protocol_b_per_seed.csv, protocol_b_summary.csv, protocol_b_per_class.csv
  - Writes exp3_regime_parity.{json,csv,md}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

import run_cross_dataset_eval as xeval


SEEDS = [42, 101, 2026]
DATASETS_PROTOCOL_B = [
    "smartbugs_curated",
    "solidifi_benchmark",
    "verismart_benchmarks",
]

A1B_MODEL = "CAL-CSNet (Unweighted, Platt + tau*)"
A4B_MODEL = "CAL-CSNet (Platt, tau*)"

PARITY_MODELS = [
    ("CAL-CSNet Ensemble", A1B_MODEL, A4B_MODEL),
    ("CAL-CSNet Ensemble (tau=0.5)", "CAL-CSNet (Unweighted, Platt, tau=0.5)", "CAL-CSNet (Platt, tau=0.5)"),
    ("XGBoost", "XGBoost (Unweighted, Platt + tau*)", "XGBoost (Cost-Sens., Platt + tau*)"),
    ("LightGBM", "LightGBM (Unweighted, Platt + tau*)", "LightGBM (Cost-Sens., Platt + tau*)"),
]

TASK_CONFIGS = [
    ("smartbugs_curated", "smartbugs_curated", None),
    ("solidifi_benchmark", "solidifi_benchmark", None),
    ("verismart_arithmetic", "verismart_benchmarks", "Arithmetic"),
]


def _compute_fold_positive_stats(
    dataset_data: Dict[str, Any],
    target_classes_all: List[str],
    seeds: List[int],
) -> Dict[tuple, Dict[str, float]]:
    """Compute exact train-fold positive counts for every (task_id, class_name)."""
    stats: Dict[tuple, Dict[str, float]] = {}
    task_classes = {
        "smartbugs_curated": list(target_classes_all),
        "solidifi_benchmark": [
            "Reentrancy",
            "Access_Control",
            "Arithmetic",
            "Unchecked_Low_Level_Calls",
            "Front_Running",
            "Time_Manipulation",
        ],
        "verismart_arithmetic": ["Arithmetic"],
    }
    for task_id, ds_name, row_filter in TASK_CONFIGS:
        _, _, meta_df_full = dataset_data[ds_name]
        active_classes = task_classes[task_id]
        Y_full, M_full = xeval.parse_labels_and_mask(meta_df_full, active_classes)
        if row_filter is not None:
            keep = M_full[:, 0]
            meta_df = meta_df_full.loc[keep].reset_index(drop=True)
            Y = Y_full[keep]
        else:
            meta_df = meta_df_full.reset_index(drop=True)
            Y = Y_full

        fold_pos: Dict[str, List[int]] = {c: [] for c in active_classes}
        for seed in seeds:
            splits = xeval._make_protocol_b_splits(task_id, meta_df, Y, seed)
            for tr_idx, _, _ in splits:
                for c_idx, cname in enumerate(active_classes):
                    fold_pos[cname].append(int(Y[tr_idx, c_idx].sum()))

        for cname in active_classes:
            vals = np.asarray(fold_pos[cname], dtype=float)
            stats[(task_id, cname)] = {
                "train_pos_per_fold_mean": float(vals.mean()),
                "train_pos_per_fold_min": int(vals.min()),
                "train_pos_per_fold_max": int(vals.max()),
            }
    return stats


def _winner(delta: float, higher_is_better: bool = True, tol: float = 1e-6) -> str:
    if abs(delta) <= tol:
        return "Tie"
    if higher_is_better:
        return "A1b" if delta > 0 else "A4b"
    return "A1b" if delta < 0 else "A4b"


def build_parity_report(
    df_seed: pd.DataFrame,
    df_sum: pd.DataFrame,
    df_cls_seed: pd.DataFrame,
    fold_stats: Dict[tuple, Dict[str, float]],
) -> Dict[str, Any]:
    """Assemble dataset-level and per-class A1b vs A4b parity tables."""
    dataset_rows: List[Dict[str, Any]] = []
    for task_id, grp_task in df_sum.groupby("task_id", sort=False):
        ds_disp = str(grp_task["dataset_display"].iloc[0])
        n_samples = int(grp_task["n_samples"].iloc[0])
        n_folds = int(grp_task["n_folds"].iloc[0])
        by_model = {str(r["model"]): r for _, r in grp_task.iterrows()}

        for family, m_a1b, m_a4b in PARITY_MODELS:
            if m_a1b not in by_model or m_a4b not in by_model:
                continue
            r1 = by_model[m_a1b]
            r4 = by_model[m_a4b]
            df1 = float(r1["macro_f1_mean"] - r4["macro_f1_mean"])
            dpr = float(r1["macro_pr_auc_mean"] - r4["macro_pr_auc_mean"])
            dmcc = float(r1["macro_mcc_mean"] - r4["macro_mcc_mean"])
            dece = float(r1["mean_ece_weighted_mean"] - r4["mean_ece_weighted_mean"])
            dbrier = float(r1["mean_brier_mean"] - r4["mean_brier_mean"])
            dspec = float(r1["macro_specificity_mean"] - r4["macro_specificity_mean"])

            # Paired seed differences
            s1 = df_seed[(df_seed["task_id"] == task_id) & (df_seed["model"] == m_a1b)].sort_values("seed")
            s4 = df_seed[(df_seed["task_id"] == task_id) & (df_seed["model"] == m_a4b)].sort_values("seed")
            seed_wins = int((s1["macro_f1"].values > s4["macro_f1"].values).sum()) if len(s1) == len(s4) else 0

            dataset_rows.append(
                {
                    "row_type": "dataset_parity",
                    "task_id": task_id,
                    "dataset_display": ds_disp,
                    "n_samples": n_samples,
                    "n_folds": n_folds,
                    "model_family": family,
                    "a1b_model": m_a1b,
                    "a4b_model": m_a4b,
                    "a1b_f1_mean": float(r1["macro_f1_mean"]),
                    "a1b_f1_std": float(r1["macro_f1_std"]),
                    "a4b_f1_mean": float(r4["macro_f1_mean"]),
                    "a4b_f1_std": float(r4["macro_f1_std"]),
                    "delta_f1": df1,
                    "a1b_pr_auc_mean": float(r1["macro_pr_auc_mean"]),
                    "a4b_pr_auc_mean": float(r4["macro_pr_auc_mean"]),
                    "delta_pr_auc": dpr,
                    "a1b_mcc_mean": float(r1["macro_mcc_mean"]),
                    "a4b_mcc_mean": float(r4["macro_mcc_mean"]),
                    "delta_mcc": dmcc,
                    "a1b_ece_mean": float(r1["mean_ece_weighted_mean"]),
                    "a4b_ece_mean": float(r4["mean_ece_weighted_mean"]),
                    "delta_ece": dece,
                    "a1b_brier_mean": float(r1["mean_brier_mean"]),
                    "a4b_brier_mean": float(r4["mean_brier_mean"]),
                    "delta_brier": dbrier,
                    "a1b_spec_mean": float(r1["macro_specificity_mean"]),
                    "a4b_spec_mean": float(r4["macro_specificity_mean"]),
                    "delta_spec": dspec,
                    "f1_seed_wins_a1b": f"{seed_wins}/{len(s1)}",
                    "f1_winner": _winner(df1, higher_is_better=True),
                    "ece_winner": _winner(dece, higher_is_better=False),
                }
            )

    # Per-class parity for CAL-CSNet A1b vs A4b
    cls_sub = df_cls_seed[df_cls_seed["model"].isin([A1B_MODEL, A4B_MODEL])].copy()
    cls_agg = (
        cls_sub.groupby(["task_id", "dataset_display", "class_name", "model"], sort=False)
        .agg(
            n_pos=("n_pos", "first"),
            n_neg=("n_neg", "first"),
            prevalence=("prevalence", "first"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", lambda s: float(np.std(s, ddof=0))),
            pr_auc_mean=("pr_auc", "mean"),
            mcc_mean=("mcc", "mean"),
            ece_mean=("ece_weighted", "mean"),
            brier_mean=("brier", "mean"),
            spec_mean=("specificity", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
        )
        .reset_index()
    )

    per_class_rows: List[Dict[str, Any]] = []
    for (task_id, ds_disp, cname), grp in cls_agg.groupby(["task_id", "dataset_display", "class_name"], sort=False):
        by_m = {str(r["model"]): r for _, r in grp.iterrows()}
        if A1B_MODEL not in by_m or A4B_MODEL not in by_m:
            continue
        r1 = by_m[A1B_MODEL]
        r4 = by_m[A4B_MODEL]
        fstat = fold_stats.get((task_id, cname), {})
        tr_pos_mean = float(fstat.get("train_pos_per_fold_mean", 0.0))
        low_count = tr_pos_mean <= 10.0 or int(r1["n_pos"]) <= 10

        df1 = float(r1["f1_mean"] - r4["f1_mean"])
        dpr = float(r1["pr_auc_mean"] - r4["pr_auc_mean"])
        dmcc = float(r1["mcc_mean"] - r4["mcc_mean"])
        dece = float(r1["ece_mean"] - r4["ece_mean"])
        dbrier = float(r1["brier_mean"] - r4["brier_mean"])
        dspec = float(r1["spec_mean"] - r4["spec_mean"])

        per_class_rows.append(
            {
                "row_type": "per_class_parity",
                "task_id": task_id,
                "dataset_display": ds_disp,
                "class_name": cname,
                "n_pos": int(r1["n_pos"]),
                "n_neg": int(r1["n_neg"]),
                "prevalence": float(r1["prevalence"]),
                "train_pos_per_fold_mean": tr_pos_mean,
                "train_pos_per_fold_min": int(fstat.get("train_pos_per_fold_min", 0)),
                "train_pos_per_fold_max": int(fstat.get("train_pos_per_fold_max", 0)),
                "is_low_pos_count": bool(low_count),
                "a1b_f1_mean": float(r1["f1_mean"]),
                "a1b_f1_std": float(r1["f1_std"]),
                "a4b_f1_mean": float(r4["f1_mean"]),
                "a4b_f1_std": float(r4["f1_std"]),
                "delta_f1": df1,
                "a1b_pr_auc_mean": float(r1["pr_auc_mean"]),
                "a4b_pr_auc_mean": float(r4["pr_auc_mean"]),
                "delta_pr_auc": dpr,
                "a1b_mcc_mean": float(r1["mcc_mean"]),
                "a4b_mcc_mean": float(r4["mcc_mean"]),
                "delta_mcc": dmcc,
                "a1b_ece_mean": float(r1["ece_mean"]),
                "a4b_ece_mean": float(r4["ece_mean"]),
                "delta_ece": dece,
                "a1b_brier_mean": float(r1["brier_mean"]),
                "a4b_brier_mean": float(r4["brier_mean"]),
                "delta_brier": dbrier,
                "a1b_spec_mean": float(r1["spec_mean"]),
                "a4b_spec_mean": float(r4["spec_mean"]),
                "delta_spec": dspec,
                "f1_winner": _winner(df1, higher_is_better=True),
                "ece_winner": _winner(dece, higher_is_better=False),
            }
        )

    # Stratification on SmartBugs-Curated: <=10 train positives/fold vs >10
    sb_cls = [r for r in per_class_rows if r["task_id"] == "smartbugs_curated"]
    low_cls = [r for r in sb_cls if r["is_low_pos_count"]]
    high_cls = [r for r in sb_cls if not r["is_low_pos_count"]]

    def _agg_bucket(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        if not rows:
            return {"bucket": label, "num_classes": 0}
        return {
            "bucket": label,
            "num_classes": len(rows),
            "classes": [r["class_name"] for r in rows],
            "mean_train_pos_per_fold": float(np.mean([r["train_pos_per_fold_mean"] for r in rows])),
            "a1b_f1_mean": float(np.mean([r["a1b_f1_mean"] for r in rows])),
            "a4b_f1_mean": float(np.mean([r["a4b_f1_mean"] for r in rows])),
            "delta_f1_mean": float(np.mean([r["delta_f1"] for r in rows])),
            "a1b_pr_auc_mean": float(np.mean([r["a1b_pr_auc_mean"] for r in rows])),
            "a4b_pr_auc_mean": float(np.mean([r["a4b_pr_auc_mean"] for r in rows])),
            "delta_pr_auc_mean": float(np.mean([r["delta_pr_auc"] for r in rows])),
            "a1b_mcc_mean": float(np.mean([r["a1b_mcc_mean"] for r in rows])),
            "a4b_mcc_mean": float(np.mean([r["a4b_mcc_mean"] for r in rows])),
            "delta_mcc_mean": float(np.mean([r["delta_mcc"] for r in rows])),
            "a1b_ece_mean": float(np.mean([r["a1b_ece_mean"] for r in rows])),
            "a4b_ece_mean": float(np.mean([r["a4b_ece_mean"] for r in rows])),
            "delta_ece_mean": float(np.mean([r["delta_ece"] for r in rows])),
            "a1b_f1_wins": int(sum(1 for r in rows if r["f1_winner"] == "A1b")),
            "a4b_f1_wins": int(sum(1 for r in rows if r["f1_winner"] == "A4b")),
        }

    stratification = [
        _agg_bucket(low_cls, "SmartBugs Low-Count (<=10 mean train positives/fold)"),
        _agg_bucket(high_cls, "SmartBugs Higher-Count (>10 mean train positives/fold)"),
    ]

    return {
        "experiment": "Exp 3: Protocol B Unweighted (A1b) vs. Cost-Sensitive (A4b) Regime Parity",
        "seeds": SEEDS,
        "a1b_model": A1B_MODEL,
        "a4b_model": A4B_MODEL,
        "dataset_parity": dataset_rows,
        "per_class_parity": per_class_rows,
        "smartbugs_count_stratification": stratification,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    """Render concise Markdown summary of Experiment 3 findings."""
    lines = [
        "# Experiment 3 — Protocol B Unweighted (`A1b`) vs. Cost-Sensitive (`A4b`) Regime Parity",
        "",
        f"- **Evaluated Seeds:** `{report['seeds']}` (identical `StratifiedGroupKFold` / `GroupKFold` splits per task)",
        f"- **Canonical Unweighted (`A1b`):** `{report['a1b_model']}` (`scale_pos_weight=1.0`, unweighted BCE, Platt, validation `tau*`)",
        f"- **Legacy Cost-Sensitive (`A4b`):** `{report['a4b_model']}` (clipped inverse-prevalence `pw_c <= 40.0`, effective-sample `beta=0.999`, Platt, `tau*`)",
        "",
        "## 1. Per-Dataset Parity Summary (`A1b` vs. `A4b`, `Delta = A1b - A4b`)",
        "",
        "| Dataset | Family | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | Delta PR-AUC | A1b MCC | A4b MCC | A1b ECE(W) | A4b ECE(W) | Delta ECE | A1b Spec | A4b Spec | Winner |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in report["dataset_parity"]:
        ds_short = {
            "smartbugs_curated": "SmartBugs (143)",
            "solidifi_benchmark": "SolidiFI (400)",
            "verismart_arithmetic": "VeriSmart (300)",
        }[r["task_id"]]
        lines.append(
            f"| {ds_short} | {r['model_family']} | "
            f"{r['a1b_f1_mean']*100:.2f} +/- {r['a1b_f1_std']*100:.2f} | "
            f"{r['a4b_f1_mean']*100:.2f} +/- {r['a4b_f1_std']*100:.2f} | "
            f"{r['delta_f1']*100:+.2f} pts | "
            f"{r['a1b_pr_auc_mean']*100:.2f}% | {r['a4b_pr_auc_mean']*100:.2f}% | {r['delta_pr_auc']*100:+.2f} | "
            f"{r['a1b_mcc_mean']:.4f} | {r['a4b_mcc_mean']:.4f} | "
            f"{r['a1b_ece_mean']:.4f} | {r['a4b_ece_mean']:.4f} | {r['delta_ece']:+.4f} | "
            f"{r['a1b_spec_mean']*100:.2f}% | {r['a4b_spec_mean']*100:.2f}% | **{r['f1_winner']}** |"
        )

    lines.extend([
        "",
        "## 2. Per-Class Parity Breakdown (`CAL-CSNet A1b vs. A4b`, Stratified by Training Positives/Fold)",
        "",
        "| Dataset | Class | Pos / Neg | Mean Train Pos/Fold | Low? | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | A1b MCC | A4b MCC | A1b ECE | A4b ECE | A1b Spec | A4b Spec | F1 Winner |",
        "| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for r in report["per_class_parity"]:
        ds_short = {
            "smartbugs_curated": "SmartBugs",
            "solidifi_benchmark": "SolidiFI",
            "verismart_arithmetic": "VeriSmart",
        }[r["task_id"]]
        low_s = "Yes" if r["is_low_pos_count"] else "No"
        lines.append(
            f"| {ds_short} | {r['class_name']} | {r['n_pos']} / {r['n_neg']} | "
            f"{r['train_pos_per_fold_mean']:.2f} ({r['train_pos_per_fold_min']}–{r['train_pos_per_fold_max']}) | {low_s} | "
            f"{r['a1b_f1_mean']*100:.2f} | {r['a4b_f1_mean']*100:.2f} | {r['delta_f1']*100:+.2f} | "
            f"{r['a1b_pr_auc_mean']*100:.2f}% | {r['a4b_pr_auc_mean']*100:.2f}% | "
            f"{r['a1b_mcc_mean']:.4f} | {r['a4b_mcc_mean']:.4f} | "
            f"{r['a1b_ece_mean']:.4f} | {r['a4b_ece_mean']:.4f} | "
            f"{r['a1b_spec_mean']*100:.2f}% | {r['a4b_spec_mean']*100:.2f}% | **{r['f1_winner']}** |"
        )

    lines.extend([
        "",
        "## 3. Small-Sample Positive-Count Stratification on SmartBugs-Curated",
        "",
        "| Bucket | Classes | Mean Train Pos/Fold | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | A1b MCC | A4b MCC | A1b ECE(W) | A4b ECE(W) | F1 Wins (A1b/A4b) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for b in report["smartbugs_count_stratification"]:
        if b.get("num_classes", 0) == 0:
            continue
        lines.append(
            f"| {b['bucket']} | {b['num_classes']} | {b['mean_train_pos_per_fold']:.2f} | "
            f"{b['a1b_f1_mean']*100:.2f}% | {b['a4b_f1_mean']*100:.2f}% | {b['delta_f1_mean']*100:+.2f} pts | "
            f"{b['a1b_pr_auc_mean']*100:.2f}% | {b['a4b_pr_auc_mean']*100:.2f}% | "
            f"{b['a1b_mcc_mean']:.4f} | {b['a4b_mcc_mean']:.4f} | "
            f"{b['a1b_ece_mean']:.4f} | {b['a4b_ece_mean']:.4f} | {b['a1b_f1_wins']} / {b['a4b_f1_wins']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    out_dir = xeval.DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "extracted_cache"

    bundle = joblib.load(xeval.DEFAULT_BUNDLE_PATH)
    target_classes = list(bundle["target_vulnerabilities"])
    expected_dim = int(bundle["input_dim"])

    dataset_data = {}
    for ds_name in DATASETS_PROTOCOL_B:
        dataset_data[ds_name] = xeval.load_or_extract_dataset(
            ds_name,
            cache_dir=cache_dir,
            bundle_path=xeval.DEFAULT_BUNDLE_PATH,
            expected_dim=expected_dim,
            force_extract=False,
        )

    df_pb_seed, df_pb_sum, df_pb_cls, _ = xeval.run_protocol_b(
        dataset_data, target_classes, SEEDS, include_unweighted_a1b=True
    )
    df_pb_seed.to_csv(out_dir / "protocol_b_per_seed.csv", index=False)
    df_pb_sum.to_csv(out_dir / "protocol_b_summary.csv", index=False)
    df_pb_cls.to_csv(out_dir / "protocol_b_per_class.csv", index=False)

    fold_stats = _compute_fold_positive_stats(dataset_data, target_classes, SEEDS)
    report = build_parity_report(df_pb_seed, df_pb_sum, df_pb_cls, fold_stats)

    (out_dir / "exp3_regime_parity.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    flat_rows = report["dataset_parity"] + report["per_class_parity"]
    pd.DataFrame(flat_rows).to_csv(out_dir / "exp3_regime_parity.csv", index=False)
    (out_dir / "exp3_regime_parity.md").write_text(
        render_markdown(report), encoding="utf-8"
    )

    # Refresh CROSS_DATASET_BENCHMARK_REPORT.md, latex_tables.tex, benchmark_summary.json
    slither_path = out_dir / "slither_smartbugs_baseline.json"
    slither_summary = (
        json.loads(slither_path.read_text(encoding="utf-8"))
        if slither_path.exists()
        else None
    )
    df_compile = pd.read_csv(out_dir / "compile_audit.csv")
    df_pa_cls = pd.read_csv(out_dir / "protocol_a_per_class.csv")
    df_pa_ro = pd.read_csv(out_dir / "protocol_a_recall_only_sensitivity.csv")
    df_pa_sum = pd.read_csv(out_dir / "protocol_a_dataset_summary.csv")
    xeval.load_or_refresh_smartbugs_pareto(out_dir, target_classes, slither_summary)
    xeval.generate_reports(
        out_dir=out_dir,
        expected_dim=expected_dim,
        df_compile=df_compile,
        df_pa_cls=df_pa_cls,
        df_pa_ro=df_pa_ro,
        df_pa_sum=df_pa_sum,
        df_pb_sum=df_pb_sum,
        df_pb_cls=df_pb_cls,
        slither_summary=slither_summary,
        seeds=SEEDS,
    )
    try:
        rel_bundle = xeval.DEFAULT_BUNDLE_PATH.resolve().relative_to(xeval.REPO_ROOT_DIR).as_posix()
    except Exception:
        rel_bundle = "bc project/model_weights/cal_csnet_ondevice.pkl"
    summary_json = xeval._build_benchmark_summary_json(
        out_dir=out_dir,
        rel_bundle=rel_bundle,
        calibrator_type=str(bundle.get("calibrator_type", "platt")),
        expected_dim=expected_dim,
        seeds=SEEDS,
        compile_rows=df_compile.to_dict(orient="records"),
        df_pa_sum=df_pa_sum,
        df_pa_ro=df_pa_ro,
        df_pb_sum=df_pb_sum,
        slither_summary=slither_summary,
    )
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Exp 3 Regime Parity artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
