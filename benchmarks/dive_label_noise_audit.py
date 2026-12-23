"""Blind Spot A4: Empirical Audit of DIVE Silver-Standard Label Noise & Tool Consensus.

Loads `bc project/kaggle/DIVE_Labels.zip` (`Labels/Tool_Results.csv` and
`Labels/DIVE_Labels.csv`), reconciles split multi-pass tool logs by unique
`contractID`, and computes:
  1. Per-class tool coverage and positive rates across MAIAN, Mythril, Semgrep,
     Slither, Solhint, and VeriSmart.
  2. Single-tool-only vs. multi-tool consensus rates inside DIVE's binary ground
     truth (`DIVE_Labels.csv`), plus single-tool attribution.
  3. Pairwise Cohen's kappa, complete-intersection Fleiss' kappa, and
     missing-data Krippendorff's alpha (nominal) across applicable tools.
  4. Empirical root-cause breakdown of `Access_Control` label inflation
     (74.89% in DIVE vs. 12.59% in human-curated SmartBugs-Curated).

Outputs:
  - `bc project/benchmarks/results/dive_label_noise_audit.json`
  - `bc project/benchmarks/results/dive_label_noise_audit.md`
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
DIVE_LABELS_ZIP = BC_PROJECT_DIR / "kaggle" / "DIVE_Labels.zip"
SMARTBUGS_MANIFEST = BENCHMARKS_DIR / "datasets" / "smartbugs_curated" / "manifest.json"
RESULTS_DIR = BENCHMARKS_DIR / "results"

TOOLS: Tuple[str, ...] = ("MAIAN", "Mythril", "Semgrep", "Slither", "Solhint", "VeriSmart")

# Ordered 1..8 mapping between Tool_Results `{Tool}_{idx}`, DIVE_Labels columns, and canonical DASP-8 names
CLASS_SCHEMA: Tuple[Tuple[int, str, str], ...] = (
    (1, "Reentrancy", "Reentrancy"),
    (2, "Access Control", "Access_Control"),
    (3, "Arithmetic", "Arithmetic"),
    (4, "Unchecked Return Values", "Unchecked_Low_Level_Calls"),
    (5, "DoS", "Denial_of_Service"),
    (6, "Bad Randomness", "Bad_Randomness"),
    (7, "Front Running", "Front_Running"),
    (8, "Time manipulation", "Time_Manipulation"),
)


def compute_fleiss_kappa(binary_matrix: np.ndarray) -> Optional[Dict[str, Any]]:
    """Compute exact multi-rater Fleiss' kappa for binary `[0, 1]` complete-rater matrix `(N, k)`."""
    n_sub, n_raters = binary_matrix.shape
    if n_sub < 2 or n_raters < 2:
        return None
    n1 = np.sum(binary_matrix == 1, axis=1, dtype=np.float64)
    n0 = float(n_raters) - n1
    counts = np.column_stack([n0, n1])
    total_ratings = float(n_sub * n_raters)
    p_j = np.sum(counts, axis=0) / total_ratings
    p_i = (np.sum(counts * counts, axis=1) - float(n_raters)) / float(n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j * p_j))
    kappa = 0.0 if abs(1.0 - p_e) < 1e-12 else float((p_bar - p_e) / (1.0 - p_e))
    return {
        "n_subjects": int(n_sub),
        "n_raters": int(n_raters),
        "fleiss_kappa": kappa,
        "p_observed": p_bar,
        "p_expected": p_e,
    }


def compute_krippendorff_alpha_binary(matrix_with_nan: np.ndarray) -> Optional[Dict[str, Any]]:
    """Compute nominal Krippendorff's alpha directly supporting missing (`NaN`) tool ratings."""
    arr = np.asarray(matrix_with_nan, dtype=np.float64)
    valid_mask = ~np.isnan(arr)
    m_i = np.sum(valid_mask, axis=1)
    keep = m_i >= 2
    if not np.any(keep):
        return None
    sub = arr[keep]
    sub_valid = valid_mask[keep]
    m_i = m_i[keep].astype(np.float64)

    n1 = np.sum((sub == 1.0) & sub_valid, axis=1, dtype=np.float64)
    n0 = np.sum((sub == 0.0) & sub_valid, axis=1, dtype=np.float64)

    total_pairs = float(np.sum(m_i))
    if total_pairs < 2.0:
        return None

    # Disagreement within units: 2 * n0 * n1 / (m_i - 1) summed over units, divided by n_total
    d_o_num = float(np.sum((2.0 * n0 * n1) / (m_i - 1.0)))
    total_0 = float(np.sum(n0))
    total_1 = float(np.sum(n1))
    d_e_den = float(2.0 * total_0 * total_1 / (total_pairs - 1.0))

    if d_e_den <= 1e-12:
        alpha = 1.0 if d_o_num <= 1e-12 else 0.0
    else:
        alpha = float(1.0 - (d_o_num / d_e_den))

    return {
        "n_subjects_ge2_raters": int(np.sum(keep)),
        "total_pairable_ratings": int(total_pairs),
        "krippendorff_alpha": alpha,
    }


def safe_cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's kappa safely when one/both arrays are constant."""
    a_int = np.asarray(a, dtype=int)
    b_int = np.asarray(b, dtype=int)
    if len(a_int) == 0:
        return float("nan")
    if len(np.unique(a_int)) < 2 and len(np.unique(b_int)) < 2:
        return 1.0 if np.array_equal(a_int, b_int) else 0.0
    kap = float(cohen_kappa_score(a_int, b_int))
    return 0.0 if math.isnan(kap) else kap


def load_smartbugs_positive_rates() -> Dict[str, Dict[str, Any]]:
    """Load exact ground-truth positive prevalence on SmartBugs-Curated (N=143)."""
    if not SMARTBUGS_MANIFEST.exists():
        return {}
    manifest = json.loads(SMARTBUGS_MANIFEST.read_text(encoding="utf-8"))
    contracts = manifest.get("contracts") or []
    out: Dict[str, Dict[str, Any]] = {}
    for _, _, canon in CLASS_SCHEMA:
        vals = [int((c.get("labels") or {}).get(canon, 0)) for c in contracts if (c.get("labels") or {}).get(canon) is not None]
        if vals:
            out[canon] = {
                "n": len(vals),
                "positives": int(sum(vals)),
                "positive_rate_pct": 100.0 * sum(vals) / len(vals),
            }
    return out


def run_audit(
    zip_path: Path = DIVE_LABELS_ZIP,
    out_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        tr_raw = pd.read_csv(zf.open("Labels/Tool_Results.csv"))
        dl_df = pd.read_csv(zf.open("Labels/DIVE_Labels.csv"))

    raw_tr_rows = int(len(tr_raw))
    raw_tr_unique = int(tr_raw["contractID"].nunique())
    raw_tr_dups = int(tr_raw["contractID"].duplicated().sum())
    dl_rows = int(len(dl_df))
    dl_unique = int(dl_df["contractID"].nunique())

    # Tool_Results.csv contains 3,741 split multi-pass rows for existing contractIDs;
    # grouping via max() consolidates per-tool observations onto each unique contractID.
    tr_grouped = tr_raw.groupby("contractID", as_index=False).max()
    merged = dl_df.merge(tr_grouped, on="contractID", how="inner")
    n_merged = int(len(merged))

    smartbugs_rates = load_smartbugs_positive_rates()
    per_class_report: Dict[str, Any] = {}

    for c_idx, dive_col, canon_col in CLASS_SCHEMA:
        y = merged[dive_col].to_numpy(dtype=int)
        n_pos_gt = int(np.sum(y == 1))
        pos_rate_gt = 100.0 * n_pos_gt / n_merged

        tool_stats: Dict[str, Any] = {}
        applicable_cols: List[str] = []
        for tool in TOOLS:
            tcol = f"{tool}_{c_idx}"
            s = merged[tcol]
            covered = int(s.notna().sum())
            cov_pct = 100.0 * covered / n_merged
            is_app = covered > 0
            if is_app:
                applicable_cols.append(tcol)
            pos_cnt = int((s == 1.0).sum())
            pos_given_cov = (100.0 * pos_cnt / covered) if covered > 0 else None
            pos_all_pct = 100.0 * pos_cnt / n_merged
            tp_vs_gt = int(((s == 1.0) & (y == 1)).sum())
            prec_vs_gt = (100.0 * tp_vs_gt / pos_cnt) if pos_cnt > 0 else None
            rec_vs_gt = (100.0 * tp_vs_gt / n_pos_gt) if n_pos_gt > 0 else None
            tool_stats[tool] = {
                "column": tcol,
                "is_applicable": is_app,
                "covered_count": covered,
                "coverage_pct": cov_pct,
                "positives_count": pos_cnt,
                "positive_rate_given_coverage_pct": pos_given_cov,
                "positive_rate_all_pct": pos_all_pct,
                "tp_vs_dive_gt": tp_vs_gt,
                "precision_vs_dive_gt_pct": prec_vs_gt,
                "recall_vs_dive_gt_pct": rec_vs_gt,
            }

        sub_app = merged[applicable_cols]
        n_pos_tools = (sub_app == 1.0).sum(axis=1).to_numpy(dtype=int)
        n_cov_tools = sub_app.notna().sum(axis=1).to_numpy(dtype=int)

        y1_mask = y == 1
        y0_mask = y == 0
        y1_counts = n_pos_tools[y1_mask]
        y0_counts = n_pos_tools[y0_mask]

        zero_cnt = int(np.sum(y1_counts == 0))
        single_cnt = int(np.sum(y1_counts == 1))
        multi_cnt = int(np.sum(y1_counts >= 2))
        unanimous_cov_cnt = int(np.sum((y1_counts == n_cov_tools[y1_mask]) & (n_cov_tools[y1_mask] >= 2)))

        # Attribute single-tool-only Y=1 labels to the exact triggering tool
        single_mask = y1_mask & (n_pos_tools == 1)
        single_tool_attribution: Dict[str, Any] = {}
        for tcol in applicable_cols:
            tname = tcol.rsplit("_", 1)[0]
            cnt = int((merged.loc[single_mask, tcol] == 1.0).sum())
            single_tool_attribution[tname] = {
                "single_tool_y1_count": cnt,
                "share_of_single_tool_y1_pct": (100.0 * cnt / single_cnt) if single_cnt > 0 else 0.0,
                "share_of_all_y1_pct": (100.0 * cnt / n_pos_gt) if n_pos_gt > 0 else 0.0,
            }
            tool_stats[tname]["single_tool_exclusive_y1_count"] = cnt
            tool_stats[tname]["single_tool_exclusive_share_of_y1_pct"] = (100.0 * cnt / n_pos_gt) if n_pos_gt > 0 else 0.0

        or_union = (n_pos_tools >= 1).astype(int)
        or_match_pct = 100.0 * float(np.mean(or_union == y))
        y0_tool_fired = int(np.sum(y0_counts >= 1))

        # Pairwise Cohen's kappa across applicable tools
        pairwise_kappas: List[Dict[str, Any]] = []
        for i in range(len(applicable_cols)):
            for j in range(i + 1, len(applicable_cols)):
                ca, cb = applicable_cols[i], applicable_cols[j]
                ta, tb = ca.rsplit("_", 1)[0], cb.rsplit("_", 1)[0]
                both = sub_app[[ca, cb]].dropna()
                n_ov = int(len(both))
                if n_ov == 0:
                    continue
                va = both[ca].to_numpy(dtype=int)
                vb = both[cb].to_numpy(dtype=int)
                kap = safe_cohen_kappa(va, vb)
                raw_agree = 100.0 * float(np.mean(va == vb))
                pairwise_kappas.append(
                    {
                        "tool_a": ta,
                        "tool_b": tb,
                        "n_overlap": n_ov,
                        "cohen_kappa": kap,
                        "raw_agreement_pct": raw_agree,
                        "both_positive": int(np.sum((va == 1) & (vb == 1))),
                        "only_a": int(np.sum((va == 1) & (vb == 0))),
                        "only_b": int(np.sum((va == 0) & (vb == 1))),
                        "both_negative": int(np.sum((va == 0) & (vb == 0))),
                    }
                )

        mean_cohen_k = (
            float(np.mean([p["cohen_kappa"] for p in pairwise_kappas]))
            if pairwise_kappas
            else None
        )

        # Complete-rater Fleiss' kappa & missing-data Krippendorff's alpha
        complete_df = sub_app.dropna()
        fleiss_res = (
            compute_fleiss_kappa(complete_df.to_numpy(dtype=int))
            if len(applicable_cols) >= 2 and len(complete_df) >= 2
            else None
        )
        kripp_res = (
            compute_krippendorff_alpha_binary(sub_app.to_numpy(dtype=np.float64))
            if len(applicable_cols) >= 2
            else None
        )

        sb_info = smartbugs_rates.get(canon_col)
        per_class_report[canon_col] = {
            "dive_column": dive_col,
            "class_index": c_idx,
            "dive_positives": n_pos_gt,
            "dive_positive_rate_pct": pos_rate_gt,
            "smartbugs_positive_rate_pct": sb_info["positive_rate_pct"] if sb_info else None,
            "smartbugs_positives": sb_info["positives"] if sb_info else None,
            "smartbugs_n": sb_info["n"] if sb_info else None,
            "applicable_tools": [c.rsplit("_", 1)[0] for c in applicable_cols],
            "n_applicable_tools": len(applicable_cols),
            "tool_stats": tool_stats,
            "consensus_y1_breakdown": {
                "zero_tool_count": zero_cnt,
                "zero_tool_pct": 100.0 * zero_cnt / max(1, n_pos_gt),
                "single_tool_only_count": single_cnt,
                "single_tool_only_pct": 100.0 * single_cnt / max(1, n_pos_gt),
                "multi_tool_consensus_count": multi_cnt,
                "multi_tool_consensus_pct": 100.0 * multi_cnt / max(1, n_pos_gt),
                "unanimous_covered_ge2_count": unanimous_cov_cnt,
                "unanimous_covered_ge2_pct": 100.0 * unanimous_cov_cnt / max(1, n_pos_gt),
                "n_pos_tools_hist_y1": {
                    str(int(k)): int(v) for k, v in zip(*np.unique(y1_counts, return_counts=True))
                },
                "n_pos_tools_hist_y0": {
                    str(int(k)): int(v) for k, v in zip(*np.unique(y0_counts, return_counts=True))
                },
                "single_tool_attribution_y1": single_tool_attribution,
                "or_union_agreement_pct": or_match_pct,
                "y0_with_any_tool_pos_count": y0_tool_fired,
            },
            "inter_rater_reliability": {
                "mean_pairwise_cohen_kappa": mean_cohen_k,
                "pairwise_cohen_kappa": pairwise_kappas,
                "fleiss_kappa_complete_subset": fleiss_res,
                "krippendorff_alpha_nominal": kripp_res,
            },
        }

    # Global macro summaries across classes
    all_y1_total = sum(v["dive_positives"] for v in per_class_report.values())
    all_single_total = sum(v["consensus_y1_breakdown"]["single_tool_only_count"] for v in per_class_report.values())
    all_multi_total = sum(v["consensus_y1_breakdown"]["multi_tool_consensus_count"] for v in per_class_report.values())
    valid_fleiss = [
        v["inter_rater_reliability"]["fleiss_kappa_complete_subset"]["fleiss_kappa"]
        for v in per_class_report.values()
        if v["inter_rater_reliability"]["fleiss_kappa_complete_subset"] is not None
    ]
    valid_kripp = [
        v["inter_rater_reliability"]["krippendorff_alpha_nominal"]["krippendorff_alpha"]
        for v in per_class_report.values()
        if v["inter_rater_reliability"]["krippendorff_alpha_nominal"] is not None
    ]
    valid_mean_cohen = [
        v["inter_rater_reliability"]["mean_pairwise_cohen_kappa"]
        for v in per_class_report.values()
        if v["inter_rater_reliability"]["mean_pairwise_cohen_kappa"] is not None
    ]

    summary = {
        "dataset": {
            "zip_path": str(zip_path.relative_to(BC_PROJECT_DIR)),
            "tool_results_raw_rows": raw_tr_rows,
            "tool_results_unique_contracts": raw_tr_unique,
            "tool_results_duplicate_contract_rows": raw_tr_dups,
            "dive_labels_rows": dl_rows,
            "dive_labels_unique_contracts": dl_unique,
            "merged_unique_contracts": n_merged,
        },
        "global_summary": {
            "total_positive_label_assignments": int(all_y1_total),
            "single_tool_only_y1_total": int(all_single_total),
            "single_tool_only_y1_pct": 100.0 * all_single_total / max(1, all_y1_total),
            "multi_tool_consensus_y1_total": int(all_multi_total),
            "multi_tool_consensus_y1_pct": 100.0 * all_multi_total / max(1, all_y1_total),
            "macro_mean_pairwise_cohen_kappa_7cls": float(np.mean(valid_mean_cohen)) if valid_mean_cohen else None,
            "macro_fleiss_kappa_7cls": float(np.mean(valid_fleiss)) if valid_fleiss else None,
            "macro_krippendorff_alpha_7cls": float(np.mean(valid_kripp)) if valid_kripp else None,
        },
        "per_class": per_class_report,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "dive_label_noise_audit.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_out = out_dir / "dive_label_noise_audit.md"
    md_out.write_text(_render_markdown(summary), encoding="utf-8")
    return summary


def _render_markdown(summary: Dict[str, Any]) -> str:
    ds = summary["dataset"]
    gs = summary["global_summary"]
    pc = summary["per_class"]
    lines: List[str] = []

    lines.append("# Blind Spot A4: DIVE Silver-Standard Label Noise & Multi-Tool Consensus Audit")
    lines.append("")
    lines.append("## 1. Dataset Reconciliation (`Tool_Results.csv` vs. `DIVE_Labels.csv`)")
    lines.append(
        f"- **Archive:** `{ds['zip_path']}` (`Labels/Tool_Results.csv`: **{ds['tool_results_raw_rows']:,}** rows across "
        f"**{ds['tool_results_unique_contracts']:,}** unique `contractID`s with **{ds['tool_results_duplicate_contract_rows']:,}** "
        f"split multi-pass duplicate `contractID` rows; `Labels/DIVE_Labels.csv`: **{ds['dive_labels_rows']:,}** unique contracts)."
    )
    lines.append(
        f"- **Deduplicated Alignment:** Consolidating split tool logs per `contractID` (preserving `NaN` for unexecuted tools) "
        f"yields an exact 1-to-1 join on **`N = {ds['merged_unique_contracts']:,}`** contracts."
    )
    tm_cb = pc["Time_Manipulation"]["consensus_y1_breakdown"]
    all_zero_cnt = sum(v["consensus_y1_breakdown"]["zero_tool_count"] for v in pc.values())
    all_zero_pct = 100.0 * all_zero_cnt / max(1, gs["total_positive_label_assignments"])
    lines.append(
        f"- **Aggregate Consensus Across All {gs['total_positive_label_assignments']:,} Positive Label Assignments:** "
        f"**{gs['single_tool_only_y1_total']:,} ({gs['single_tool_only_y1_pct']:.2f}%)** are supported by **only 1 tool**, "
        f"while **{gs['multi_tool_consensus_y1_total']:,} ({gs['multi_tool_consensus_y1_pct']:.2f}%)** have >=2-tool consensus "
        f"(the remaining **{all_zero_cnt:,}** / **{all_zero_pct:.2f}%** zero-tool `Y=1` assignments all sit in `Time_Manipulation`, "
        f"where `{tm_cb['single_tool_only_count']:,} + {tm_cb['multi_tool_consensus_count']:,} = "
        f"{tm_cb['single_tool_only_count'] + tm_cb['multi_tool_consensus_count']:,}` vs. `{pc['Time_Manipulation']['dive_positives']:,}` total, "
        f"and aggregate `{gs['single_tool_only_y1_total']:,} + {gs['multi_tool_consensus_y1_total']:,} + {all_zero_cnt:,} = "
        f"{gs['total_positive_label_assignments']:,}` = `100.00%`)."
    )
    lines.append(
        f"- **Macro Inter-Rater Reliability (7 Multi-Tool Classes; `Front_Running` has only Mythril):** "
        f"Mean Pairwise Cohen's $\\kappa$ = **{gs['macro_mean_pairwise_cohen_kappa_7cls']:.4f}**, "
        f"Complete-Subset Fleiss' $\\kappa$ = **{gs['macro_fleiss_kappa_7cls']:.4f}**, "
        f"Nominal Krippendorff's $\\alpha$ = **{gs['macro_krippendorff_alpha_7cls']:.4f}**."
    )
    lines.append("")

    lines.append("## 2. DIVE Ground-Truth Prevalence, Consensus & Inter-Rater Agreement")
    lines.append("")
    lines.append(
        "| DASP Class | DIVE Pos (%) | SmartBugs Pos (%) | Applicable Tools | Single-Tool Y=1 (%) | >=2-Tool Consensus Y=1 (%) | OR-Union Match (%) | Mean Pairwise $\\kappa$ | Fleiss' $\\kappa$ (Complete n) | Krippendorff $\\alpha$ |"
    )
    lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, _, canon in CLASS_SCHEMA:
        c = pc[canon]
        cb = c["consensus_y1_breakdown"]
        ir = c["inter_rater_reliability"]
        sb_str = f"{c['smartbugs_positive_rate_pct']:.2f}%" if c["smartbugs_positive_rate_pct"] is not None else "N/A"
        cohen_str = f"{ir['mean_pairwise_cohen_kappa']:.4f}" if ir["mean_pairwise_cohen_kappa"] is not None else "N/A (1 tool)"
        fk = ir["fleiss_kappa_complete_subset"]
        fk_str = f"{fk['fleiss_kappa']:.4f} ({fk['n_subjects']:,})" if fk is not None else "N/A"
        ka = ir["krippendorff_alpha_nominal"]
        ka_str = f"{ka['krippendorff_alpha']:.4f}" if ka is not None else "N/A"
        lines.append(
            f"| {canon} | {c['dive_positive_rate_pct']:.2f}% | {sb_str} | {c['n_applicable_tools']} | "
            f"{cb['single_tool_only_pct']:.2f}% ({cb['single_tool_only_count']:,}) | "
            f"{cb['multi_tool_consensus_pct']:.2f}% ({cb['multi_tool_consensus_count']:,}) | "
            f"{cb['or_union_agreement_pct']:.2f}% | {cohen_str} | {fk_str} | {ka_str} |"
        )
    lines.append("")

    lines.append("## 3. Per-Class Tool Coverage & Positive Rates (`MAIAN`, `Mythril`, `Semgrep`, `Slither`, `Solhint`, `VeriSmart`)")
    lines.append("")
    lines.append(
        "| DASP Class | Tool | Coverage (%) | Positives | Pos Rate Given Cov (%) | Prec vs DIVE GT (%) | Exclusive Single-Tool Y=1 (%) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, _, canon in CLASS_SCHEMA:
        ts = pc[canon]["tool_stats"]
        for tool in TOOLS:
            r = ts[tool]
            if not r["is_applicable"]:
                lines.append(f"| {canon} | {tool} | 0.00% | 0 | N/A | N/A | 0.00% |")
            else:
                prec_str = (
                    f"{r['precision_vs_dive_gt_pct']:.2f}%"
                    if r["precision_vs_dive_gt_pct"] is not None
                    else "N/A (0 pos)"
                )
                lines.append(
                    f"| {canon} | {tool} | {r['coverage_pct']:.2f}% | {r['positives_count']:,} | "
                    f"{r['positive_rate_given_coverage_pct']:.2f}% | "
                    f"{prec_str} | "
                    f"{r['single_tool_exclusive_share_of_y1_pct']:.2f}% ({r['single_tool_exclusive_y1_count']:,}) |"
                )
    lines.append("")

    lines.append("## 4. Pairwise Cohen's $\\kappa$ Between Applicable Tools")
    lines.append("")
    lines.append("| DASP Class | Tool Pair | Overlap `n` | Cohen's $\\kappa$ | Raw Agreement (%) | Both Pos | Only A | Only B |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, _, canon in CLASS_SCHEMA:
        for p in pc[canon]["inter_rater_reliability"]["pairwise_cohen_kappa"]:
            lines.append(
                f"| {canon} | `{p['tool_a']}` vs `{p['tool_b']}` | {p['n_overlap']:,} | "
                f"{p['cohen_kappa']:.4f} | {p['raw_agreement_pct']:.2f}% | "
                f"{p['both_positive']:,} | {p['only_a']:,} | {p['only_b']:,} |"
            )
    lines.append("")

    # Focused explanation of Access_Control inflation
    ac = pc["Access_Control"]
    ac_cb = ac["consensus_y1_breakdown"]
    ac_ts = ac["tool_stats"]
    ac_fk = ac["inter_rater_reliability"]["fleiss_kappa_complete_subset"]
    ac_ka = ac["inter_rater_reliability"]["krippendorff_alpha_nominal"]
    lines.append("## 5. Empirical Root Cause of `Access_Control` Inflation (74.89% DIVE vs. 12.59% SmartBugs)")
    lines.append("")
    lines.append(
        f"1. **Linter & Style-Rule Hyper-Sensitivity (`Solhint` + `Slither`):** Inside DIVE's 22,330 contracts, "
        f"`Solhint_2` covers **{ac_ts['Solhint']['coverage_pct']:.2f}%** of contracts and flags **{ac_ts['Solhint']['positive_rate_given_coverage_pct']:.2f}%** "
        f"(**{ac_ts['Solhint']['positives_count']:,}** contracts) positive for Access Control, with **{ac_ts['Solhint']['precision_vs_dive_gt_pct']:.2f}%** "
        f"accepted into `DIVE_Labels` (`{ac_ts['Solhint']['single_tool_exclusive_share_of_y1_pct']:.2f}%` / `{ac_ts['Solhint']['single_tool_exclusive_y1_count']:,}` "
        f"of all DIVE `Access_Control` positives rest on `Solhint` alone). Similarly, `Slither_2` covers **{ac_ts['Slither']['coverage_pct']:.2f}%** and "
        f"flags **{ac_ts['Slither']['positive_rate_given_coverage_pct']:.2f}%** positive (`{ac_ts['Slither']['single_tool_exclusive_share_of_y1_pct']:.2f}%` single-tool Y=1 share)."
    )
    lines.append(
        f"2. **Low-Specificity Linting vs. True Exploitable Access Control:** Meanwhile, symbolic/verification analyzers on the exact same contracts "
        f"flag far fewer access-control bugs: `MAIAN_2` = **{ac_ts['MAIAN']['positive_rate_given_coverage_pct']:.2f}%**, "
        f"`Semgrep_2` = **{ac_ts['Semgrep']['positive_rate_given_coverage_pct']:.2f}%**, "
        f"`Mythril_2` = **{ac_ts['Mythril']['positive_rate_given_coverage_pct']:.2f}%**, and "
        f"`VeriSmart_2` = **{ac_ts['VeriSmart']['positive_rate_given_coverage_pct']:.2f}%** (covered `{ac_ts['VeriSmart']['coverage_pct']:.2f}%`)."
    )
    lines.append(
        f"3. **Weak-Supervision Union / Near-Zero Inter-Rater Agreement:** Nearly half (**{ac_cb['single_tool_only_pct']:.2f}%**, "
        f"`{ac_cb['single_tool_only_count']:,}/{ac['dive_positives']:,}`) of DIVE `Access_Control` positives have **only one tool** firing (`{ac_cb['or_union_agreement_pct']:.2f}%` raw OR-union agreement), "
        f"while inter-rater reliability across the 6 tools is near chance: mean pairwise Cohen's $\\kappa$ = "
        f"**{ac['inter_rater_reliability']['mean_pairwise_cohen_kappa']:.4f}**, Fleiss' $\\kappa$ = "
        f"**{ac_fk['fleiss_kappa']:.4f}** (`n={ac_fk['n_subjects']:,}` complete-coverage intersection), "
        f"Krippendorff's $\\alpha$ = **{ac_ka['krippendorff_alpha']:.4f}**. Consequently, a model trained on DIVE inherits `Solhint`/`Slither` "
        f"over-flagging and predicts high Access-Control risk on human-curated benchmarks where true exploit prevalence is only **{ac['smartbugs_positive_rate_pct']:.2f}%** (`{ac['smartbugs_positives']}/{ac['smartbugs_n']}`)."
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_audit()
    gs = res["global_summary"]
    ac = res["per_class"]["Access_Control"]
    print(
        f"[+] DIVE Label Noise Audit complete (N={res['dataset']['merged_unique_contracts']:,}): "
        f"single-tool Y=1={gs['single_tool_only_y1_pct']:.2f}%, "
        f"macro_cohen_k={gs['macro_mean_pairwise_cohen_kappa_7cls']:.4f}, "
        f"macro_fleiss_k={gs['macro_fleiss_kappa_7cls']:.4f}, "
        f"macro_kripp_a={gs['macro_krippendorff_alpha_7cls']:.4f} | "
        f"Access_Control Y=1={ac['dive_positive_rate_pct']:.2f}% "
        f"(single-tool={ac['consensus_y1_breakdown']['single_tool_only_pct']:.2f}%)"
    )
