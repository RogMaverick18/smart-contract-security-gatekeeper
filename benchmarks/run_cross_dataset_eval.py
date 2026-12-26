"""
Cross-Dataset & Fair In-Domain Benchmark Evaluator for CAL-CSNet (210-D Schema)
==============================================================================

Implements strictly honest, leakage-free evaluations across the external real
Solidity benchmarks under ``bc project/benchmarks/datasets/`` using the clean
210-D compiler-backed ``feature_extractor.py`` (``contractID`` and ``timeStamp``
removed) plus an isolated local Slither static-analysis baseline on
``smartbugs_curated``:

- **Protocol A (Zero-Shot Cross-Dataset Generalization):**
  Loads the clean 210-D DIVE model bundle (``cal_csnet_ondevice.pkl``) and
  evaluates it directly on each external dataset (strictly masking ``null`` /
  uncovered DASP classes). Isolates 0-negative all-positive subsets
  (``VeriSmart Access_Control``, ``ESC Time_Manipulation``, and 6/7 ``NSSC``
  classes) into a dedicated **Recall-Only Sensitivity** table so 0-negative
  classes never inflate Macro-Precision or Macro-F1. Reports threshold-free
  ``ROC-AUC``, ``PR-AUC``, and prior-adjusted ``PR-AUC Lift`` where negatives
  exist.

- **Protocol B (Fair Same-Partition In-Domain Benchmark):**
  Runs leakage-resistant, contract-grouped K-fold cross-validation across
  multiple random seeds (default: ``[42, 101, 2026]``) on ``smartbugs_curated``,
  ``solidifi_benchmark``, and ``verismart_benchmarks`` Arithmetic. Inside every
  fold:
    1. ``StandardScaler`` and all controlled baselines + CAL-CSNet base learners
       are fit strictly on ``train_sub``.
    2. Calibration regimes (**Raw**, **Isotonic**, **Platt / Logistic**,
       **Temperature Scaling**) and per-class F1 thresholds ``tau*`` are fit
       strictly on ``val_sub``.
    3. Reports ``Macro-F1``, ``Macro-PR-AUC``, ``Macro-Prec``, ``Macro-Recall``,
       ``Macro-Spec``, ``Macro-Balanced-Acc``, ``Macro-MCC``, ``ECE(W)``, and
       ``Brier``.

- **Isolated Slither Baseline (SmartBugs-Curated, 143 contracts):**
  Invokes ``slither.exe`` from an isolated Python venv with per-contract
  ``solc`` binaries from ``~/.solcx/``, recording compile/success/timeout counts,
  ``perf_counter`` latency stats, per-class/Macro Precision, Recall, F1, and MCC.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import solcx
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
REPO_ROOT_DIR = BC_PROJECT_DIR.parent
DATASETS_DIR = BENCHMARKS_DIR / "datasets"
DEFAULT_BUNDLE_PATH = BC_PROJECT_DIR / "model_weights" / "cal_csnet_ondevice.pkl"
DEFAULT_RESULTS_DIR = BENCHMARKS_DIR / "results"
DEFAULT_SLITHER_EXE = Path(os.environ.get("SLITHER_BIN") or shutil.which("slither") or "slither")

if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from feature_extractor import (  # noqa: E402
    _apply_scaler,
    _resolve_contract_path,
    _strip_comments_preserve_lines,
    extract_dataset_matrix,
    load_dive_schema,
    select_solc_candidates,
)
from slither_dasp_mapping import (  # noqa: E402
    DETECTOR_TO_CLASS,
    SLITHER_TO_DASP,
    detectors_to_binary_list,
    map_detectors_to_classes,
    slither_mapping_as_lists,
)

DATASET_ORDER = [
    "smartbugs_curated",
    "solidifi_benchmark",
    "verismart_benchmarks",
    "esc_gnnsc",
    "not_so_smart_contracts",
]

DATASET_DISPLAY_NAMES = {
    "smartbugs_curated": "SmartBugs-Curated",
    "solidifi_benchmark": "SolidiFI-Benchmark",
    "verismart_benchmarks": "VeriSmart-Benchmarks",
    "esc_gnnsc": "ESC (GNNSCVulDetector .sol)",
    "not_so_smart_contracts": "Not-So-Smart-Contracts",
}

# Verified bibliography from DATASET_PROVENANCE.md (all non-comparable splits!)
PRIOR_WORK_LITERATURE = [
    {
        "Model": "DA-GNN",
        "Authors_Citation": "Zhen et al., Computer Networks (2024; 2022 lineage)",
        "Year": 2024,
        "Venue": "Computer Networks",
        "Evaluation_Dataset": "ESC / VSC (isolated binary subsets)",
        "Reentrancy_F1_pct": 72.92,
        "Time_Manipulation_F1_pct": 55.13,
        "Additional_Reported_Metrics": "Opcode CFG + Dual-Attention GNN; isolated binary tasks",
        "Comparable_Same_Split": False,
    },
    {
        "Model": "WIDENNet",
        "Authors_Citation": "Osei et al., Sci. Comput. Program. (2024; 2023 lineage)",
        "Year": 2024,
        "Venue": "Science of Computer Programming",
        "Evaluation_Dataset": "ESC / EVM opcode datasets (isolated binary)",
        "Reentrancy_F1_pct": 67.44,
        "Time_Manipulation_F1_pct": 54.78,
        "Additional_Reported_Metrics": "~83.07% avg accuracy across binary tasks; no public code",
        "Comparable_Same_Split": False,
    },
    {
        "Model": "TMF-Net",
        "Authors_Citation": "Wang et al., Information Fusion (2025)",
        "Year": 2025,
        "Venue": "Information Fusion",
        "Evaluation_Dataset": "ESC / VSC / SmartBugs (binary/per-type)",
        "Reentrancy_F1_pct": 75.43,
        "Time_Manipulation_F1_pct": 72.88,
        "Additional_Reported_Metrics": "~85.22% avg F1; no public official checkpoint",
        "Comparable_Same_Split": False,
    },
    {
        "Model": "CPGNet",
        "Authors_Citation": "Liang et al., Blockchain: Research & Applications (2026)",
        "Year": 2026,
        "Venue": "Blockchain: Research and Applications",
        "Evaluation_Dataset": "ESC / VSC (isolated binary CPG tasks)",
        "Reentrancy_F1_pct": 78.10,
        "Time_Manipulation_F1_pct": 71.53,
        "Additional_Reported_Metrics": "89.15% Reentrancy acc; 89.02% Timestamp acc; no public code",
        "Comparable_Same_Split": False,
    },
]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DeepResidualMultiLabelNet(nn.Module):
    """Exact CAL-CSNet PyTorch backbone matching server.py and DIVE training suite."""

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


def compute_effective_sample_weights(Y: np.ndarray, mask: Optional[np.ndarray] = None, beta: float = 0.999) -> np.ndarray:
    """Cui et al. effective-number class weights normalized to unit mean."""
    C = Y.shape[1]
    weights = np.ones(C, dtype=np.float32)
    for c in range(C):
        if mask is not None:
            valid = mask[:, c]
            n_pos = int(Y[valid, c].sum()) if valid.any() else 0
        else:
            n_pos = int(Y[:, c].sum())
        n_pos = max(1, n_pos)
        effective_num = (1.0 - np.power(beta, n_pos)) / (1.0 - beta)
        weights[c] = 1.0 / effective_num
    return (weights / np.mean(weights)).astype(np.float32)


def compute_bce_pos_weights(Y: np.ndarray, mask: Optional[np.ndarray] = None, max_cap: float = 40.0) -> np.ndarray:
    """Clamped inverse-prevalence pos_weight per class on covered samples only (cap=40.0)."""
    C = Y.shape[1]
    pw = np.ones(C, dtype=np.float32)
    for c in range(C):
        if mask is not None:
            valid = mask[:, c]
            y_c = Y[valid, c]
        else:
            y_c = Y[:, c]
        n_total = len(y_c)
        if n_total == 0:
            pw[c] = 1.0
            continue
        pos = max(1, int(y_c.sum()))
        neg = max(0, n_total - pos)
        ratio = neg / float(pos)
        pw[c] = float(min(max_cap, max(1.0, ratio)))
    return pw


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class RegimeCalibrator:
    """Unified multi-label calibrator supporting raw, isotonic, platt, and temperature scaling."""

    def __init__(self, num_classes: int, mode: str = "isotonic"):
        assert mode in ("raw", "isotonic", "platt", "temperature")
        self.num_classes = num_classes
        self.mode = mode
        self.optimal_thresholds = np.full(num_classes, 0.5, dtype=np.float64)
        self.models: List[Any] = [None] * num_classes
        self.temperatures = np.ones(num_classes, dtype=np.float64)
        self.fitted_classes = [False] * num_classes

    def fit_calibration(
        self,
        val_probs: np.ndarray,
        y_val: np.ndarray,
        mask_val: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.mode == "raw":
            return val_probs.copy()

        calibrated = val_probs.copy()
        logits_va = _probs_to_logits(val_probs)

        for c in range(self.num_classes):
            valid = mask_val[:, c] if mask_val is not None else np.ones(len(y_val), dtype=bool)
            y_c = y_val[valid, c]
            p_c = val_probs[valid, c]
            if len(y_c) < 4 or len(np.unique(y_c)) <= 1:
                continue

            if self.mode == "isotonic":
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(p_c, y_c)
                self.models[c] = iso
                self.fitted_classes[c] = True
                calibrated[valid, c] = np.clip(iso.predict(p_c), 0.0, 1.0)
            elif self.mode == "platt":
                z_c = logits_va[valid, c].reshape(-1, 1)
                lr = LogisticRegression(solver="lbfgs", max_iter=1000)
                lr.fit(z_c, y_c)
                self.models[c] = lr
                self.fitted_classes[c] = True
                calibrated[valid, c] = np.clip(lr.predict_proba(z_c)[:, 1], 0.0, 1.0)
            elif self.mode == "temperature":
                z_c = logits_va[valid, c]

                def _nll(t: float) -> float:
                    p = 1.0 / (1.0 + np.exp(-np.clip(z_c / t, -35.0, 35.0)))
                    return float(log_loss(y_c, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

                opt = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
                t_opt = float(opt.x)
                self.temperatures[c] = t_opt
                self.fitted_classes[c] = True
                calibrated[valid, c] = 1.0 / (1.0 + np.exp(-np.clip(z_c / t_opt, -35.0, 35.0)))

        return calibrated

    def optimize_thresholds(
        self,
        val_probs: np.ndarray,
        y_val: np.ndarray,
        mask_val: Optional[np.ndarray] = None,
        steps: int = 100,
    ) -> np.ndarray:
        threshold_space = np.linspace(0.02, 0.98, steps)
        for c in range(self.num_classes):
            valid = mask_val[:, c] if mask_val is not None else np.ones(len(y_val), dtype=bool)
            y_c = y_val[valid, c]
            p_c = val_probs[valid, c]
            if len(y_c) == 0 or len(np.unique(y_c)) <= 1 or y_c.sum() == 0:
                self.optimal_thresholds[c] = 0.5
                continue

            best_f1 = -1.0
            tied_taus: List[float] = []
            for tau in threshold_space:
                preds = (p_c >= tau).astype(int)
                f1 = f1_score(y_c, preds, zero_division=0)
                if f1 > best_f1 + 1e-12:
                    best_f1 = f1
                    tied_taus = [float(tau)]
                elif abs(f1 - best_f1) <= 1e-12:
                    tied_taus.append(float(tau))
            self.optimal_thresholds[c] = min(tied_taus, key=lambda t: abs(t - 0.5)) if tied_taus else 0.5
        return self.optimal_thresholds

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if self.mode == "raw":
            return np.clip(raw_probs, 0.0, 1.0)

        calibrated = raw_probs.copy()
        logits = _probs_to_logits(raw_probs) if self.mode in ("platt", "temperature") else None
        for c in range(self.num_classes):
            if not self.fitted_classes[c]:
                continue
            if self.mode == "isotonic":
                calibrated[:, c] = np.clip(self.models[c].predict(raw_probs[:, c]), 0.0, 1.0)
            elif self.mode == "platt":
                calibrated[:, c] = np.clip(self.models[c].predict_proba(logits[:, [c]])[:, 1], 0.0, 1.0)
            elif self.mode == "temperature":
                t_opt = self.temperatures[c]
                calibrated[:, c] = 1.0 / (1.0 + np.exp(-np.clip(logits[:, c] / t_opt, -35.0, 35.0)))
        return np.clip(calibrated, 0.0, 1.0)

    def apply_thresholds(self, probs: np.ndarray) -> np.ndarray:
        preds = np.zeros_like(probs, dtype=int)
        for c in range(self.num_classes):
            preds[:, c] = (probs[:, c] >= self.optimal_thresholds[c]).astype(int)
        return preds


def compute_ece_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Return (weighted_ece, unweighted_ece) across 10 uniform bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(np.clip(y_prob, 0.0, 1.0), bin_edges[1:-1], right=True)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    w_ece = 0.0
    u_diffs = []
    for b in range(n_bins):
        in_bin = bin_ids == b
        cnt = int(in_bin.sum())
        if cnt == 0:
            continue
        diff = abs(float(y_true[in_bin].mean()) - float(y_prob[in_bin].mean()))
        w_ece += (cnt / float(n)) * diff
        u_diffs.append(diff)
    return float(w_ece), float(np.mean(u_diffs)) if u_diffs else 0.0


def parse_labels_and_mask(meta_df: pd.DataFrame, target_classes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Parse `(Y_true, covered_mask)` strictly preserving `null` as `False` in `covered_mask`."""
    n = len(meta_df)
    c_num = len(target_classes)
    Y = np.zeros((n, c_num), dtype=int)
    mask = np.zeros((n, c_num), dtype=bool)
    for i, row in meta_df.iterrows():
        lbl_obj = row.get("labels")
        for c_idx, cname in enumerate(target_classes):
            val = lbl_obj.get(cname) if isinstance(lbl_obj, dict) else None
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                Y[i, c_idx] = int(val)
                mask[i, c_idx] = True
    return Y, mask


def load_or_extract_dataset(
    dataset_name: str,
    cache_dir: Path,
    bundle_path: Path,
    expected_dim: int,
    force_extract: bool = False,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract features via `feature_extractor.extract_dataset_matrix` with dimension-checked disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{dataset_name}.npz"
    meta_path = cache_dir / f"{dataset_name}_meta.json"

    if not force_extract and npz_path.exists() and meta_path.exists():
        data = np.load(npz_path)
        if data["X_raw"].shape[1] == expected_dim and data["X_scaled"].shape[1] == expected_dim:
            metadata_df = pd.read_json(meta_path, orient="records")
            X_raw = data["X_raw"]
            _, active_scaler, _ = load_dive_schema(bundle_path)
            X_scaled = _apply_scaler(X_raw, active_scaler) if active_scaler is not None else data["X_scaled"]
            return X_raw, X_scaled, metadata_df
        print(f"[!] Cache dimension mismatch for {dataset_name} ({data['X_raw'].shape[1]} != {expected_dim}); re-extracting...")

    manifest_path = DATASETS_DIR / dataset_name / "manifest.json"
    t0 = time.time()
    X_raw, X_scaled, metadata_df = extract_dataset_matrix(
        manifest_path,
        bundle_path=bundle_path,
        auto_install_solc=True,
    )
    elapsed = time.time() - t0
    print(
        f"[+] Extracted {dataset_name}: {X_raw.shape} in {elapsed:.1f}s "
        f"(compiled={int(metadata_df['compile_success'].sum())}/{len(metadata_df)})"
    )

    np.savez_compressed(npz_path, X_raw=X_raw, X_scaled=X_scaled)
    if "abs_path" in metadata_df.columns:
        metadata_df = metadata_df.drop(columns=["abs_path"])
    if "contract_path" in metadata_df.columns:
        def _rel(p_str: Any) -> str:
            try:
                return Path(str(p_str)).resolve().relative_to(REPO_ROOT_DIR).as_posix()
            except Exception:
                return str(p_str)
        metadata_df["contract_path"] = metadata_df["contract_path"].apply(_rel)
    metadata_df.to_json(meta_path, orient="records", indent=2)
    return X_raw, X_scaled, metadata_df


def evaluate_masked_multilabel(
    Y_true: np.ndarray,
    mask: np.ndarray,
    Y_prob: np.ndarray,
    Y_pred: np.ndarray,
    target_classes: Sequence[str],
    thresholds_used: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate strictly over covered (`mask==True`) rows, isolating 0-negative classes.

    Returns:
        (two_class_rows, recall_only_rows, summary)
        - `summary` computes discriminative macro metrics (`macro_f1`, `macro_precision`,
          `macro_recall`, `macro_specificity`, `macro_balanced_accuracy`, `macro_mcc`,
          `macro_pr_auc`, `macro_pr_auc_lift`, `macro_roc_auc`) STRICTLY over two-class
          (`n_pos > 0 and n_neg > 0`) covered classes so 0-negative classes never inflate
          Macro-Precision or Macro-F1.
    """
    two_class_rows: List[Dict[str, Any]] = []
    recall_only_rows: List[Dict[str, Any]] = []

    f1s, precs, recs, specs, baccs, mccs = [], [], [], [], [], []
    praucs, prlifts, rocaucs, eces_w, eces_u, briers = [], [], [], [], [], []
    ro_sens, ro_eces_w, ro_briers = [], [], []

    for c_idx, cname in enumerate(target_classes):
        valid = mask[:, c_idx]
        n_cov = int(valid.sum())
        n_unk = int((~valid).sum())
        if n_cov == 0:
            continue

        yt = Y_true[valid, c_idx]
        yp = Y_prob[valid, c_idx]
        yhat = Y_pred[valid, c_idx]
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        tau = float(thresholds_used[c_idx]) if thresholds_used is not None else 0.5

        brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))
        ece_w, ece_u = compute_ece_metrics(yt, yp, n_bins=10)
        rec = float(recall_score(yt, yhat, zero_division=0))

        # Isolate 0-negative all-positive subsets into recall-only sensitivity
        if n_neg == 0 or n_pos == 0:
            tp = int(((yt == 1) & (yhat == 1)).sum())
            recall_only_rows.append(
                {
                    "class_name": cname,
                    "n_total": int(len(Y_true)),
                    "n_covered": n_cov,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "n_unk": n_unk,
                    "tp": tp,
                    "threshold_used": tau,
                    "recall_sensitivity": rec,
                    "ece_weighted": ece_w,
                    "ece_unweighted": ece_u,
                    "brier": brier,
                }
            )
            ro_sens.append(rec)
            ro_eces_w.append(ece_w)
            ro_briers.append(brier)
            continue

        tn = int(((yt == 0) & (yhat == 0)).sum())
        fp = int(((yt == 0) & (yhat == 1)).sum())
        prec = float(precision_score(yt, yhat, zero_division=0))
        f1 = float(f1_score(yt, yhat, zero_division=0))
        spec = float(tn / float(tn + fp)) if (tn + fp) > 0 else float("nan")
        bacc = float(0.5 * (rec + spec))
        mcc = float(matthews_corrcoef(yt, yhat)) if len(np.unique(yhat)) > 1 else 0.0

        prevalence = n_pos / float(n_cov)
        pr_auc = float(average_precision_score(yt, yp))
        pr_lift = float(pr_auc - prevalence)
        roc_auc = float(roc_auc_score(yt, yp))

        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)
        specs.append(spec)
        baccs.append(bacc)
        mccs.append(mcc)
        praucs.append(pr_auc)
        prlifts.append(pr_lift)
        rocaucs.append(roc_auc)
        eces_w.append(ece_w)
        eces_u.append(ece_u)
        briers.append(brier)

        two_class_rows.append(
            {
                "class_name": cname,
                "n_total": int(len(Y_true)),
                "n_covered": n_cov,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_unk": n_unk,
                "prevalence": prevalence,
                "threshold_used": tau,
                "precision": prec,
                "recall": rec,
                "specificity": spec,
                "balanced_accuracy": bacc,
                "f1": f1,
                "mcc": mcc,
                "pr_auc": pr_auc,
                "pr_auc_lift": pr_lift,
                "roc_auc": roc_auc,
                "ece_weighted": ece_w,
                "ece_unweighted": ece_u,
                "brier": brier,
            }
        )

    underpowered_list = [
        f"{r['class_name']} ({r['n_pos']}/{r['n_neg']})"
        for r in two_class_rows
        if r["n_neg"] <= 3
    ]
    min_n_neg_two = min((int(r["n_neg"]) for r in two_class_rows), default=None)

    summary = {
        "num_covered_classes": len(f1s) + len(recall_only_rows),
        "num_two_class": len(f1s),
        "num_recall_only": len(recall_only_rows),
        "min_n_neg_two_class": min_n_neg_two,
        "is_underpowered_two_class": bool(underpowered_list),
        "underpowered_classes": "; ".join(underpowered_list),
        "evaluation_note": "[underpowered: n_neg<=3]" if underpowered_list else "",
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "macro_precision": float(np.mean(precs)) if precs else float("nan"),
        "macro_recall": float(np.mean(recs)) if recs else float("nan"),
        "macro_specificity": float(np.mean(specs)) if specs else float("nan"),
        "macro_balanced_accuracy": float(np.mean(baccs)) if baccs else float("nan"),
        "macro_mcc": float(np.mean(mccs)) if mccs else float("nan"),
        "macro_pr_auc": float(np.mean(praucs)) if praucs else float("nan"),
        "macro_pr_auc_lift": float(np.mean(prlifts)) if prlifts else float("nan"),
        "macro_roc_auc": float(np.mean(rocaucs)) if rocaucs else float("nan"),
        "mean_ece_weighted": float(np.mean(eces_w)) if eces_w else float("nan"),
        "mean_ece_unweighted": float(np.mean(eces_u)) if eces_u else float("nan"),
        "mean_brier": float(np.mean(briers)) if briers else float("nan"),
        "recall_only_mean_sensitivity": float(np.mean(ro_sens)) if ro_sens else float("nan"),
        "recall_only_mean_ece_weighted": float(np.mean(ro_eces_w)) if ro_eces_w else float("nan"),
        "recall_only_mean_brier": float(np.mean(ro_briers)) if ro_briers else float("nan"),
    }
    return two_class_rows, recall_only_rows, summary


# ==============================================================================
# PROTOCOL A: ZERO-SHOT CROSS-DATASET EVALUATION
# ==============================================================================
def predict_dive_bundle_all(
    bundle: Dict[str, Any],
    X_scaled: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Run DIVE CAL-CSNet inference returning raw, Platt, and Isotonic probabilities."""
    xgb_models = bundle["xgb_models"]
    lgb_models = bundle["lgb_models"]
    target_classes = bundle["target_vulnerabilities"]

    for m in xgb_models:
        try:
            m.set_params(device="cpu")
        except Exception:
            pass

    p_xgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in xgb_models])
    p_lgb = np.column_stack([m.predict_proba(X_scaled)[:, 1] for m in lgb_models])

    deep_net = DeepResidualMultiLabelNet(bundle["input_dim"], len(target_classes)).to("cpu")
    deep_net.load_state_dict(bundle["deep_net_state_dict"])
    deep_net.eval()
    with torch.no_grad():
        logits = deep_net(torch.tensor(X_scaled, dtype=torch.float32)).cpu().numpy()
        p_deep = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    weights = bundle.get("ensemble_weights")
    if isinstance(weights, dict):
        w_x = float(weights.get("xgb", 0.40))
        w_l = float(weights.get("lgb", 0.35))
        w_d = float(weights.get("deep", 0.25))
    else:
        w_x, w_l, w_d = 0.40, 0.35, 0.25
    raw_ensemble = np.clip(w_x * p_xgb + w_l * p_lgb + w_d * p_deep, 0.0, 1.0)

    out: Dict[str, np.ndarray] = {"raw": raw_ensemble}
    platt_cals = bundle.get("platt_calibrators")
    if platt_cals is not None:
        z_raw = _probs_to_logits(raw_ensemble, eps=1e-6)
        cal_platt = np.zeros_like(raw_ensemble, dtype=np.float64)
        for c in range(len(target_classes)):
            cal_platt[:, c] = np.clip(platt_cals[c].predict_proba(z_raw[:, [c]])[:, 1], 0.0, 1.0)
        out["platt"] = cal_platt

    iso_cals = bundle.get("isotonic_calibrators")
    if iso_cals is not None:
        cal_iso = np.zeros_like(raw_ensemble, dtype=np.float64)
        for c in range(len(target_classes)):
            cal_iso[:, c] = np.clip(iso_cals[c].predict(raw_ensemble[:, c]), 0.0, 1.0)
        out["isotonic"] = cal_iso

    canonical = str(bundle.get("calibrator_type", "platt")).lower()
    if canonical in out:
        out["canonical"] = out[canonical]
    elif "platt" in out:
        out["canonical"] = out["platt"]
    elif "isotonic" in out:
        out["canonical"] = out["isotonic"]
    else:
        out["canonical"] = raw_ensemble
    return out


def predict_dive_bundle(
    bundle: Dict[str, Any],
    X_scaled: np.ndarray,
    calibrator_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact DIVE CAL-CSNet inference honoring canonical `calibrator_type` (`platt`)."""
    all_p = predict_dive_bundle_all(bundle, X_scaled)
    mode = (calibrator_mode or str(bundle.get("calibrator_type", "platt"))).lower()
    cal_p = all_p.get(mode, all_p["canonical"])
    return all_p["raw"], cal_p


def run_protocol_a(
    bundle: Dict[str, Any],
    dataset_data: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_classes = bundle["target_vulnerabilities"]
    tau_platt = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)
    tau_iso = np.asarray(bundle.get("optimal_thresholds_isotonic", tau_platt), dtype=np.float64)
    tau_half = np.full(len(target_classes), 0.5, dtype=np.float64)
    has_iso = bundle.get("isotonic_calibrators") is not None

    all_two_class: List[Dict[str, Any]] = []
    all_recall_only: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []

    def _eval_and_append(
        ds_key: str,
        ds_disp: str,
        scope_name: str,
        row_sel: np.ndarray,
        Y_mat: np.ndarray,
        M_mat: np.ndarray,
        pred_dict: Dict[str, np.ndarray],
        comp_mask: np.ndarray,
    ) -> None:
        Y_sub = Y_mat[row_sel]
        mask_sub = M_mat[row_sel]
        n_contracts = int(row_sel.sum())
        n_compiled = int(comp_mask[row_sel].sum())

        cal_p = pred_dict["canonical"]
        raw_p = pred_dict["raw"]
        modes: List[Tuple[str, np.ndarray, np.ndarray]] = [
            ("CAL-CSNet (Platt, tau*)", cal_p, tau_platt),
            ("CAL-CSNet (Platt, tau=0.5)", cal_p, tau_half),
            ("CAL-CSNet (Raw Ensemble, tau=0.5)", raw_p, tau_half),
        ]
        if has_iso and "isotonic" in pred_dict:
            modes.append(("CAL-CSNet (Isotonic, tau*)", pred_dict["isotonic"], tau_iso))

        for mode_name, prob_mat, thresh in modes:
            p_sub = prob_mat[row_sel]
            pred_sub = (p_sub >= thresh.reshape(1, -1)).astype(int)
            two_rows, ro_rows, summary = evaluate_masked_multilabel(
                Y_sub, mask_sub, p_sub, pred_sub, target_classes, thresholds_used=thresh
            )
            tag = {
                "dataset": ds_key,
                "dataset_display": ds_disp,
                "eval_scope": scope_name,
                "threshold_mode": mode_name,
            }
            for r in two_rows:
                r.update(tag)
                all_two_class.append(r)
            for r in ro_rows:
                r.update(tag)
                all_recall_only.append(r)

            summary.update(tag)
            summary.update(
                {
                    "n_contracts": n_contracts,
                    "n_compiled": n_compiled,
                    "compile_rate_pct": 100.0 * n_compiled / max(1, n_contracts),
                }
            )
            all_summaries.append(summary)

    for ds_name in DATASET_ORDER:
        _, X_scaled, meta_df = dataset_data[ds_name]
        Y_true, mask = parse_labels_and_mask(meta_df, target_classes)
        pred_dict = predict_dive_bundle_all(bundle, X_scaled)
        compiled_mask = meta_df["compile_success"].astype(bool).values

        scopes = [("all", np.ones(len(meta_df), dtype=bool))]
        if int(compiled_mask.sum()) < len(meta_df):
            scopes.append(("compiled_only", compiled_mask))

        for scope_name, row_sel in scopes:
            _eval_and_append(
                ds_name, DATASET_DISPLAY_NAMES[ds_name], scope_name, row_sel, Y_true, mask, pred_dict, compiled_mask
            )

    # Pooled external summary across all 997 contracts
    Y_pool = np.vstack([parse_labels_and_mask(dataset_data[d][2], target_classes)[0] for d in DATASET_ORDER])
    M_pool = np.vstack([parse_labels_and_mask(dataset_data[d][2], target_classes)[1] for d in DATASET_ORDER])
    X_pool = np.vstack([dataset_data[d][1] for d in DATASET_ORDER])
    comp_pool = np.concatenate([dataset_data[d][2]["compile_success"].astype(bool).values for d in DATASET_ORDER])
    pred_pool = predict_dive_bundle_all(bundle, X_pool)

    for scope_name, row_sel in [("all", np.ones(len(Y_pool), dtype=bool)), ("compiled_only", comp_pool)]:
        _eval_and_append(
            "pooled_external",
            "Pooled External (All 5 Benchmarks)",
            scope_name,
            row_sel,
            Y_pool,
            M_pool,
            pred_pool,
            comp_pool,
        )

    return pd.DataFrame(all_two_class), pd.DataFrame(all_recall_only), pd.DataFrame(all_summaries)


def load_dive_prevalence_vector(target_classes: Sequence[str]) -> np.ndarray:
    """Load exact DIVE dataset class prevalences from `DIVE_Labels.zip`."""
    fallback = {
        "Reentrancy": 0.510524,
        "Access_Control": 0.748903,
        "Arithmetic": 0.427318,
        "Unchecked_Low_Level_Calls": 0.264711,
        "Denial_of_Service": 0.169324,
        "Bad_Randomness": 0.028392,
        "Front_Running": 0.027138,
        "Time_Manipulation": 0.283117,
    }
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
    zip_path = BC_PROJECT_DIR / "kaggle" / "DIVE_Labels.zip"
    if zip_path.exists():
        try:
            with zipfile.ZipFile(zip_path) as zf:
                dl = pd.read_csv(zf.open("Labels/DIVE_Labels.csv"))
            col_means = {dive_to_canon.get(k, k): float(v) for k, v in dl.iloc[:, 1:].mean().items()}
            return np.asarray([col_means.get(c, fallback[c]) for c in target_classes], dtype=np.float64)
        except Exception:
            pass
    return np.asarray([fallback[c] for c in target_classes], dtype=np.float64)


def saerens_adjust(p_s: np.ndarray, pi_s_c: float, pi_t_c: float, eps: float = 1e-6) -> np.ndarray:
    """Closed-form Saerens et al. (2002) Bayes prior-odds adjustment."""
    p = np.clip(p_s, eps, 1.0 - eps)
    ps = float(np.clip(pi_s_c, eps, 1.0 - eps))
    pt = float(np.clip(pi_t_c, eps, 1.0 - eps))
    num = (pt / ps) * p
    den = num + ((1.0 - pt) / (1.0 - ps)) * (1.0 - p)
    return np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)


def saerens_em_unsupervised(p_s: np.ndarray, pi_s_c: float, n_iter: int = 100, eps: float = 1e-4) -> Tuple[np.ndarray, float]:
    """Unsupervised EM label-shift prior estimation over target posteriors `p_s`."""
    pi_t = float(np.clip(pi_s_c, eps, 1.0 - eps))
    for _ in range(n_iter):
        p_t = saerens_adjust(p_s, pi_s_c, pi_t, eps=1e-6)
        pi_new = float(np.clip(np.mean(p_t), eps, 1.0 - eps))
        if abs(pi_new - pi_t) < 1e-6:
            pi_t = pi_new
            break
        pi_t = pi_new
    return saerens_adjust(p_s, pi_s_c, pi_t, eps=1e-6), pi_t


def run_saerens_prior_shift_eval(
    bundle: Dict[str, Any],
    dataset_data: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Addition #3 Part 2: Quantify how much zero-shot FP flood & miscalibration stem from prior shift."""
    target_classes = bundle["target_vulnerabilities"]
    pi_s = load_dive_prevalence_vector(target_classes)
    tau_half = np.full(len(target_classes), 0.5, dtype=np.float64)
    tau_platt = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)

    summary_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []

    datasets_to_run: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for ds_name in DATASET_ORDER:
        _, Xs, mdf = dataset_data[ds_name]
        Yt, Mt = parse_labels_and_mask(mdf, target_classes)
        datasets_to_run.append((ds_name, DATASET_DISPLAY_NAMES[ds_name], Xs, Yt, Mt))
    # Pooled across all 997 contracts
    X_pool = np.vstack([dataset_data[d][1] for d in DATASET_ORDER])
    Y_pool = np.vstack([parse_labels_and_mask(dataset_data[d][2], target_classes)[0] for d in DATASET_ORDER])
    M_pool = np.vstack([parse_labels_and_mask(dataset_data[d][2], target_classes)[1] for d in DATASET_ORDER])
    datasets_to_run.append(("pooled_external", "Pooled External (All 5 Benchmarks)", X_pool, Y_pool, M_pool))

    for ds_key, ds_disp, Xs, Y, M in datasets_to_run:
        _, p_platt = predict_dive_bundle(bundle, Xs, calibrator_mode="platt")
        p_oracle = p_platt.copy()
        p_em = p_platt.copy()
        est_pi_em = np.copy(pi_s)
        true_pi_t = np.full(len(target_classes), np.nan, dtype=np.float64)

        for c in range(len(target_classes)):
            valid = M[:, c]
            if not valid.any():
                continue
            y_v = Y[valid, c]
            if (y_v == 1).any() and (y_v == 0).any():
                pi_t_c = float(y_v.mean())
                true_pi_t[c] = pi_t_c
                p_oracle[valid, c] = saerens_adjust(p_platt[valid, c], float(pi_s[c]), pi_t_c)
                p_adj_em, pi_hat = saerens_em_unsupervised(p_platt[valid, c], float(pi_s[c]))
                p_em[valid, c] = p_adj_em
                est_pi_em[c] = pi_hat

        for reg_name, probs, thresh in [
            ("Platt Zero-Shot (tau*)", p_platt, tau_platt),
            ("Platt Zero-Shot (tau=0.5)", p_platt, tau_half),
            ("Saerens Prior-Adjusted (Target pi_t, tau=0.5)", p_oracle, tau_half),
            ("Saerens EM Unsupervised (Est pi_t, tau=0.5)", p_em, tau_half),
        ]:
            preds = (probs >= thresh[None, :]).astype(int)
            two_rows, _, s = evaluate_masked_multilabel(Y, M, probs, preds, target_classes, thresholds_used=thresh)
            summary_rows.append(
                {
                    "dataset": ds_key,
                    "dataset_display": ds_disp,
                    "regime": reg_name,
                    "num_two_class": s["num_two_class"],
                    "evaluation_note": s["evaluation_note"],
                    "macro_f1": s["macro_f1"],
                    "macro_precision": s["macro_precision"],
                    "macro_recall": s["macro_recall"],
                    "macro_specificity": s["macro_specificity"],
                    "macro_balanced_accuracy": s["macro_balanced_accuracy"],
                    "macro_mcc": s["macro_mcc"],
                    "macro_pr_auc": s["macro_pr_auc"],
                    "mean_ece_weighted": s["mean_ece_weighted"],
                    "mean_brier": s["mean_brier"],
                }
            )
            if ds_key in ("smartbugs_curated", "solidifi_benchmark", "verismart_benchmarks", "pooled_external"):
                for r in two_rows:
                    c_i = target_classes.index(r["class_name"])
                    per_class_rows.append(
                        {
                            "dataset": ds_key,
                            "dataset_display": ds_disp,
                            "regime": reg_name,
                            "dive_source_pi_s": float(pi_s[c_i]),
                            "target_pi_t": float(true_pi_t[c_i]),
                            "em_est_pi_t": float(est_pi_em[c_i]),
                            **r,
                        }
                    )

    df_sum = pd.DataFrame(summary_rows)
    df_cls = pd.DataFrame(per_class_rows)
    df_sum.to_csv(out_dir / "protocol_a_saerens_prior_shift.csv", index=False)
    df_cls.to_csv(out_dir / "protocol_a_saerens_per_class.csv", index=False)
    return df_sum, df_cls


# ==============================================================================
# PROTOCOL B: FAIR IN-DOMAIN CONTROLLED K-FOLD BENCHMARK
# ==============================================================================
def _fit_and_predict_binary_safe(
    model_factory,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    unique_y = np.unique(y_tr)
    if len(unique_y) < 2:
        const_p = float(unique_y[0]) if len(unique_y) == 1 else 0.0
        return np.full(len(X_va), const_p), np.full(len(X_te), const_p)
    clf = model_factory()
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_te)[:, 1]


def _train_cal_csnet_branch(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    cost_sensitive: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Train XGBoost + LightGBM + DeepResidualMultiLabelNet with optional cost-sensitive weighting."""
    set_all_seeds(seed)
    num_classes = Y_tr.shape[1]
    n_tr = len(X_tr)
    if cost_sensitive:
        pos_weights = compute_bce_pos_weights(Y_tr, max_cap=40.0)
        eff_weights = compute_effective_sample_weights(Y_tr, beta=0.999)
    else:
        pos_weights = np.ones(num_classes, dtype=np.float32)
        eff_weights = np.ones(num_classes, dtype=np.float32)

    xgb_va_cols, xgb_te_cols = [], []
    for c in range(num_classes):
        p_va, p_te = _fit_and_predict_binary_safe(
            lambda pw=float(pos_weights[c]): xgb.XGBClassifier(
                n_estimators=140, max_depth=5, learning_rate=0.08,
                scale_pos_weight=pw, tree_method="hist", device="cpu",
                random_state=seed, eval_metric="logloss", n_jobs=2,
            ),
            X_tr, Y_tr[:, c], X_va, X_te,
        )
        xgb_va_cols.append(p_va)
        xgb_te_cols.append(p_te)

    min_child = max(2, min(20, n_tr // 20))
    lgb_va_cols, lgb_te_cols = [], []
    for c in range(num_classes):
        p_va, p_te = _fit_and_predict_binary_safe(
            lambda pw=float(pos_weights[c]): lgb.LGBMClassifier(
                n_estimators=140, max_depth=5, num_leaves=31, learning_rate=0.08,
                min_child_samples=min_child, scale_pos_weight=pw,
                random_state=seed, verbose=-1, n_jobs=2,
            ),
            X_tr, Y_tr[:, c], X_va, X_te,
        )
        lgb_va_cols.append(p_va)
        lgb_te_cols.append(p_te)

    deep_net = DeepResidualMultiLabelNet(X_tr.shape[1], num_classes).to("cpu")
    pw_tensor = torch.tensor(pos_weights, dtype=torch.float32)
    eff_tensor = torch.tensor(eff_weights, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor, reduction="none")
    optimizer = optim.AdamW(deep_net.parameters(), lr=1e-3, weight_decay=1e-4)

    batch_size = min(64, max(16, n_tr // 4))
    epochs = 50 if n_tr < 500 else 30
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    deep_net.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            out = deep_net(bx)
            loss = (criterion(out, by) * eff_tensor.unsqueeze(0)).mean()
            loss.backward()
            optimizer.step()

    deep_net.eval()
    with torch.no_grad():
        va_logits = deep_net(torch.tensor(X_va, dtype=torch.float32)).cpu().numpy()
        te_logits = deep_net(torch.tensor(X_te, dtype=torch.float32)).cpu().numpy()
        p_va_deep = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -40.0, 40.0)))
        p_te_deep = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -40.0, 40.0)))

    return {
        "XGBoost": (np.column_stack(xgb_va_cols), np.column_stack(xgb_te_cols)),
        "LightGBM": (np.column_stack(lgb_va_cols), np.column_stack(lgb_te_cols)),
        "DeepResidualMultiLabelNet": (p_va_deep, p_te_deep),
    }


def _train_fold_models(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    include_unweighted_a1b: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Train all controlled baselines + cost-sensitive (A4b) and optional unweighted (A1b) CAL-CSNet branches."""
    set_all_seeds(seed)
    num_classes = Y_tr.shape[1]

    preds_val: Dict[str, np.ndarray] = {}
    preds_te: Dict[str, np.ndarray] = {}

    # 1. Logistic Regression
    lr_va_cols, lr_te_cols = [], []
    for c in range(num_classes):
        p_va, p_te = _fit_and_predict_binary_safe(
            lambda: LogisticRegression(max_iter=2500, tol=1e-3, class_weight="balanced", solver="lbfgs", random_state=seed),
            X_tr, Y_tr[:, c], X_va, X_te,
        )
        lr_va_cols.append(p_va)
        lr_te_cols.append(p_te)
    preds_val["Logistic_Regression"] = np.column_stack(lr_va_cols)
    preds_te["Logistic_Regression"] = np.column_stack(lr_te_cols)

    # 2. Random Forest
    rf_va_cols, rf_te_cols = [], []
    for c in range(num_classes):
        p_va, p_te = _fit_and_predict_binary_safe(
            lambda: RandomForestClassifier(
                n_estimators=80, max_depth=10, min_samples_leaf=4, max_features="sqrt",
                class_weight="balanced", random_state=seed, n_jobs=2,
            ),
            X_tr, Y_tr[:, c], X_va, X_te,
        )
        rf_va_cols.append(p_va)
        rf_te_cols.append(p_te)
    preds_val["Random_Forest"] = np.column_stack(rf_va_cols)
    preds_te["Random_Forest"] = np.column_stack(rf_te_cols)

    # 3. Linear SVM
    svm_va_cols, svm_te_cols = [], []
    for c in range(num_classes):
        y_c = Y_tr[:, c]
        uniq = np.unique(y_c)
        if len(uniq) < 2:
            const_p = float(uniq[0]) if len(uniq) == 1 else 0.0
            svm_va_cols.append(np.full(len(X_va), const_p))
            svm_te_cols.append(np.full(len(X_te), const_p))
            continue
        svm_base = LinearSVC(class_weight="balanced", random_state=seed, max_iter=2500, tol=1e-3, dual="auto")
        min_count = int(np.min(np.bincount(y_c)))
        if min_count >= 2:
            svm_clf = CalibratedClassifierCV(svm_base, cv=min(3, min_count))
            svm_clf.fit(X_tr, y_c)
            svm_va_cols.append(svm_clf.predict_proba(X_va)[:, 1])
            svm_te_cols.append(svm_clf.predict_proba(X_te)[:, 1])
        else:
            svm_base.fit(X_tr, y_c)
            df_va = svm_base.decision_function(X_va)
            df_te = svm_base.decision_function(X_te)
            svm_va_cols.append(1.0 / (1.0 + np.exp(-np.clip(df_va, -30.0, 30.0))))
            svm_te_cols.append(1.0 / (1.0 + np.exp(-np.clip(df_te, -30.0, 30.0))))
    preds_val["Linear_SVM"] = np.column_stack(svm_va_cols)
    preds_te["Linear_SVM"] = np.column_stack(svm_te_cols)

    # 4-6. Cost-Sensitive branch (A4b)
    cs_res = _train_cal_csnet_branch(X_tr, Y_tr, X_va, X_te, seed=seed, cost_sensitive=True)
    for k_name, (p_va, p_te) in cs_res.items():
        preds_val[k_name] = p_va
        preds_te[k_name] = p_te

    # Optional Unweighted branch (A1b: scale_pos_weight=1.0 + unweighted BCE)
    if include_unweighted_a1b:
        unw_res = _train_cal_csnet_branch(X_tr, Y_tr, X_va, X_te, seed=seed, cost_sensitive=False)
        for k_name, (p_va, p_te) in unw_res.items():
            preds_val[f"{k_name} (Unweighted)"] = p_va
            preds_te[f"{k_name} (Unweighted)"] = p_te

    return {k: (preds_val[k], preds_te[k]) for k in preds_te}


def _make_protocol_b_splits(
    ds_name: str,
    meta_df: pd.DataFrame,
    Y_sub: np.ndarray,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return list of `(train_sub_idx, val_sub_idx, test_idx)` strictly grouped by `contract_group`."""
    n = len(meta_df)
    groups = meta_df["contract_group"].astype(str).values
    rng = np.random.RandomState(seed)

    if ds_name == "solidifi_benchmark":
        unique_groups = np.unique(groups)
        rng.shuffle(unique_groups)
        n_folds = 5
        fold_groups = np.array_split(unique_groups, n_folds)
        splits = []
        for k in range(n_folds):
            te_g = set(fold_groups[k])
            te_idx = np.where(np.isin(groups, list(te_g)))[0]
            tr_val_g = np.array([g for g in unique_groups if g not in te_g])
            rng_inner = np.random.RandomState(seed * 100 + k)
            perm = rng_inner.permutation(len(tr_val_g))
            val_g = set(tr_val_g[perm[:8]])
            val_idx = np.where(np.isin(groups, list(val_g)))[0]
            tr_idx = np.where(np.isin(groups, [g for g in tr_val_g if g not in val_g]))[0]
            splits.append((tr_idx, val_idx, te_idx))
        return splits

    strat_labels = [str(np.where(row == 1)[0][0]) if (row == 1).any() else "neg" for row in Y_sub]
    strat_arr = np.array(strat_labels)

    n_folds = 4 if ds_name == "smartbugs_curated" else 5
    outer_cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    idx_all = np.arange(n)

    for k, (tr_val_pos, te_pos) in enumerate(outer_cv.split(idx_all, strat_arr, groups)):
        te_idx = idx_all[te_pos]
        tr_val_idx = idx_all[tr_val_pos]

        inner_folds = 3 if ds_name == "smartbugs_curated" else 4
        inner_cv = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed * 100 + k)
        inner_tr_rel, inner_val_rel = next(
            inner_cv.split(tr_val_idx, strat_arr[tr_val_idx], groups[tr_val_idx])
        )
        tr_idx = tr_val_idx[inner_tr_rel]
        val_idx = tr_val_idx[inner_val_rel]
        splits.append((tr_idx, val_idx, te_idx))

    return splits


def run_protocol_b(
    dataset_data: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]],
    target_classes_all: Sequence[str],
    seeds: Sequence[int],
    include_unweighted_a1b: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[int, Dict[str, np.ndarray]]]:
    """Run controlled multi-seed K-fold in-domain evaluations across calibration & weighting regimes."""
    configs = [
        {
            "task_id": "smartbugs_curated",
            "dataset_name": "smartbugs_curated",
            "display_name": "SmartBugs-Curated (8-Class, 4-Fold StratifiedGroupCV)",
            "active_classes": list(target_classes_all),
            "row_filter": None,
        },
        {
            "task_id": "solidifi_benchmark",
            "dataset_name": "solidifi_benchmark",
            "display_name": "SolidiFI-Benchmark (6-Class, 5-Fold GroupCV on Base Contract)",
            "active_classes": [
                "Reentrancy",
                "Access_Control",
                "Arithmetic",
                "Unchecked_Low_Level_Calls",
                "Front_Running",
                "Time_Manipulation",
            ],
            "row_filter": None,
        },
        {
            "task_id": "verismart_arithmetic",
            "dataset_name": "verismart_benchmarks",
            "display_name": "VeriSmart CVE Arithmetic (Binary, 5-Fold StratifiedGroupCV)",
            "active_classes": ["Arithmetic"],
            "row_filter": "Arithmetic",
        },
    ]

    base_models = [
        "Logistic_Regression",
        "Random_Forest",
        "Linear_SVM",
        "XGBoost",
        "LightGBM",
        "DeepResidualMultiLabelNet",
    ]
    cal_regimes = [
        ("raw", "CAL-CSNet (Raw Ensemble, tau=0.5)", "CAL-CSNet (Raw Ensemble, tau*)"),
        ("isotonic", "CAL-CSNet (Isotonic, tau=0.5)", "CAL-CSNet (Proposed, Isotonic + tau*)"),
        ("platt", "CAL-CSNet (Platt, tau=0.5)", "CAL-CSNet (Platt, tau*)"),
        ("temperature", "CAL-CSNet (TempScale, tau=0.5)", "CAL-CSNet (TempScale, tau*)"),
    ]
    parity_platt_specs: List[Tuple[str, Optional[str], str]] = (
        [
            ("XGBoost", None, "XGBoost (Cost-Sens., Platt + tau*)"),
            ("LightGBM", None, "LightGBM (Cost-Sens., Platt + tau*)"),
            ("XGBoost (Unweighted)", "XGBoost (Unweighted, tau=0.5)", "XGBoost (Unweighted, Platt + tau*)"),
            ("LightGBM (Unweighted)", "LightGBM (Unweighted, tau=0.5)", "LightGBM (Unweighted, Platt + tau*)"),
            ("DeepResidualMultiLabelNet (Unweighted)", "DeepResidualMultiLabelNet (Unweighted)", "DeepResidualMultiLabelNet (Unweighted, Platt + tau*)"),
            ("__UNW_ENS__", "CAL-CSNet (Unweighted, Platt, tau=0.5)", "CAL-CSNet (Unweighted, Platt + tau*)"),
        ]
        if include_unweighted_a1b
        else []
    )
    model_order = list(base_models)
    if include_unweighted_a1b:
        model_order.extend([
            "XGBoost (Cost-Sens., Platt + tau*)",
            "LightGBM (Cost-Sens., Platt + tau*)",
            "XGBoost (Unweighted, Platt + tau*)",
            "LightGBM (Unweighted, Platt + tau*)",
            "DeepResidualMultiLabelNet (Unweighted)",
            "DeepResidualMultiLabelNet (Unweighted, Platt + tau*)",
            "CAL-CSNet (Unweighted, Platt, tau=0.5)",
            "CAL-CSNet (Unweighted, Platt + tau*)",
        ])
    for _, m05, mtau in cal_regimes:
        model_order.extend([m05, mtau])

    per_seed_rows: List[Dict[str, Any]] = []
    per_class_seed_rows: List[Dict[str, Any]] = []
    smartbugs_platt_oof: Dict[int, Dict[str, np.ndarray]] = {}

    for cfg in configs:
        ds_name = cfg["dataset_name"]
        X_raw_full, _, meta_df_full = dataset_data[ds_name]
        active_classes = cfg["active_classes"]
        Y_full, M_full = parse_labels_and_mask(meta_df_full, active_classes)

        if cfg["row_filter"] is not None:
            keep = M_full[:, 0]
            X_raw = X_raw_full[keep]
            meta_df = meta_df_full.loc[keep].reset_index(drop=True)
            Y = Y_full[keep]
            mask = M_full[keep]
        else:
            X_raw = X_raw_full
            meta_df = meta_df_full.reset_index(drop=True)
            Y = Y_full
            mask = M_full

        n_samples = len(X_raw)
        n_classes = len(active_classes)
        print(f"[*] Protocol B: {cfg['display_name']} | N={n_samples}, classes={n_classes}")

        for seed in seeds:
            splits = _make_protocol_b_splits(cfg["task_id"], meta_df, Y, seed)
            oof_probs: Dict[str, np.ndarray] = {m: np.zeros((n_samples, n_classes), dtype=np.float64) for m in model_order}
            oof_preds: Dict[str, np.ndarray] = {m: np.zeros((n_samples, n_classes), dtype=int) for m in model_order}
            tau_records: Dict[str, List[np.ndarray]] = {mtau: [] for _, _, mtau in cal_regimes}
            for _, _, m_p_tau in parity_platt_specs:
                if m_p_tau in model_order:
                    tau_records[m_p_tau] = []
            per_sample_platt_tau = np.zeros((n_samples, n_classes), dtype=np.float64)

            for f_idx, (tr_idx, val_idx, te_idx) in enumerate(splits):
                assert len(set(tr_idx) & set(val_idx)) == 0
                assert len(set(tr_idx) & set(te_idx)) == 0
                assert len(set(val_idx) & set(te_idx)) == 0
                g_arr = meta_df["contract_group"].astype(str).values
                assert len(set(g_arr[tr_idx]) & set(g_arr[val_idx])) == 0
                assert len(set(g_arr[tr_idx]) & set(g_arr[te_idx])) == 0
                assert len(set(g_arr[val_idx]) & set(g_arr[te_idx])) == 0

                scaler = StandardScaler()
                X_tr = np.clip(np.nan_to_num(scaler.fit_transform(X_raw[tr_idx]), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
                X_va = np.clip(np.nan_to_num(scaler.transform(X_raw[val_idx]), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
                X_te = np.clip(np.nan_to_num(scaler.transform(X_raw[te_idx]), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

                fold_res = _train_fold_models(
                    X_tr, Y[tr_idx], X_va, Y[val_idx], X_te,
                    seed=seed * 10 + f_idx,
                    include_unweighted_a1b=include_unweighted_a1b,
                )

                for base_name in base_models:
                    _, p_te = fold_res[base_name]
                    oof_probs[base_name][te_idx] = p_te
                    oof_preds[base_name][te_idx] = (p_te >= 0.5).astype(int)

                if include_unweighted_a1b:
                    unw_raw_va = (
                        0.40 * fold_res["XGBoost (Unweighted)"][0]
                        + 0.35 * fold_res["LightGBM (Unweighted)"][0]
                        + 0.25 * fold_res["DeepResidualMultiLabelNet (Unweighted)"][0]
                    )
                    unw_raw_te = (
                        0.40 * fold_res["XGBoost (Unweighted)"][1]
                        + 0.35 * fold_res["LightGBM (Unweighted)"][1]
                        + 0.25 * fold_res["DeepResidualMultiLabelNet (Unweighted)"][1]
                    )
                    for src_key, name_05, name_tau in parity_platt_specs:
                        p_va_src, p_te_src = (
                            (unw_raw_va, unw_raw_te) if src_key == "__UNW_ENS__" else fold_res[src_key]
                        )
                        cal_u = RegimeCalibrator(n_classes, mode="platt")
                        cal_u_va = cal_u.fit_calibration(p_va_src, Y[val_idx], mask[val_idx])
                        cal_u.optimize_thresholds(cal_u_va, Y[val_idx], mask[val_idx], steps=100)
                        cal_u_te = cal_u.predict_proba(p_te_src)
                        if name_05 is not None and name_05 in oof_probs:
                            if src_key == "DeepResidualMultiLabelNet (Unweighted)":
                                oof_probs[name_05][te_idx] = p_te_src
                                oof_preds[name_05][te_idx] = (p_te_src >= 0.5).astype(int)
                            else:
                                oof_probs[name_05][te_idx] = cal_u_te
                                oof_preds[name_05][te_idx] = (cal_u_te >= 0.5).astype(int)
                        if name_tau in oof_probs:
                            oof_probs[name_tau][te_idx] = cal_u_te
                            oof_preds[name_tau][te_idx] = cal_u.apply_thresholds(cal_u_te)
                            tau_records[name_tau].append(cal_u.optimal_thresholds.copy())

                raw_va = (
                    0.40 * fold_res["XGBoost"][0]
                    + 0.35 * fold_res["LightGBM"][0]
                    + 0.25 * fold_res["DeepResidualMultiLabelNet"][0]
                )
                raw_te = (
                    0.40 * fold_res["XGBoost"][1]
                    + 0.35 * fold_res["LightGBM"][1]
                    + 0.25 * fold_res["DeepResidualMultiLabelNet"][1]
                )

                for reg_mode, name_05, name_tau in cal_regimes:
                    cal = RegimeCalibrator(n_classes, mode=reg_mode)
                    cal_va = cal.fit_calibration(raw_va, Y[val_idx], mask[val_idx])
                    cal.optimize_thresholds(cal_va, Y[val_idx], mask[val_idx], steps=100)
                    cal_te = cal.predict_proba(raw_te)

                    oof_probs[name_05][te_idx] = cal_te
                    oof_preds[name_05][te_idx] = (cal_te >= 0.5).astype(int)

                    oof_probs[name_tau][te_idx] = cal_te
                    oof_preds[name_tau][te_idx] = cal.apply_thresholds(cal_te)
                    tau_records[name_tau].append(cal.optimal_thresholds.copy())
                    if name_tau == "CAL-CSNet (Platt, tau*)":
                        per_sample_platt_tau[te_idx] = cal.optimal_thresholds.reshape(1, -1)

            if cfg["task_id"] == "smartbugs_curated":
                smartbugs_platt_oof[seed] = {
                    "oof_probs": oof_probs["CAL-CSNet (Platt, tau*)"].copy(),
                    "oof_preds": oof_preds["CAL-CSNet (Platt, tau*)"].copy(),
                    "per_sample_taus": per_sample_platt_tau.copy(),
                }

            for m_name in model_order:
                thresh_vec = (
                    np.mean(np.vstack(tau_records[m_name]), axis=0)
                    if m_name in tau_records
                    else np.full(n_classes, 0.5)
                )
                two_rows, _, summary = evaluate_masked_multilabel(
                    Y, mask, oof_probs[m_name], oof_preds[m_name], active_classes, thresholds_used=thresh_vec
                )
                per_seed_rows.append(
                    {
                        "task_id": cfg["task_id"],
                        "dataset_display": cfg["display_name"],
                        "seed": seed,
                        "n_samples": n_samples,
                        "n_folds": len(splits),
                        "model": m_name,
                        "macro_f1": summary["macro_f1"],
                        "macro_precision": summary["macro_precision"],
                        "macro_recall": summary["macro_recall"],
                        "macro_specificity": summary["macro_specificity"],
                        "macro_balanced_accuracy": summary["macro_balanced_accuracy"],
                        "macro_mcc": summary["macro_mcc"],
                        "macro_pr_auc": summary["macro_pr_auc"],
                        "macro_roc_auc": summary["macro_roc_auc"],
                        "mean_ece_weighted": summary["mean_ece_weighted"],
                        "mean_ece_unweighted": summary["mean_ece_unweighted"],
                        "mean_brier": summary["mean_brier"],
                    }
                )
                for row in two_rows:
                    row.update(
                        {
                            "task_id": cfg["task_id"],
                            "dataset_display": cfg["display_name"],
                            "seed": seed,
                            "model": m_name,
                        }
                    )
                    per_class_seed_rows.append(row)

    df_seed = pd.DataFrame(per_seed_rows)
    df_cls_seed = pd.DataFrame(per_class_seed_rows)

    metric_cols = [
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_pr_auc",
        "macro_roc_auc",
        "mean_ece_weighted",
        "mean_ece_unweighted",
        "mean_brier",
    ]
    summary_rows = []
    for (task_id, ds_disp, m_name), grp in df_seed.groupby(["task_id", "dataset_display", "model"], sort=False):
        row: Dict[str, Any] = {
            "task_id": task_id,
            "dataset_display": ds_disp,
            "model": m_name,
            "n_samples": int(grp["n_samples"].iloc[0]),
            "n_folds": int(grp["n_folds"].iloc[0]),
            "num_seeds": len(grp),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=0))
        summary_rows.append(row)

    return df_seed, pd.DataFrame(summary_rows), df_cls_seed, smartbugs_platt_oof


# ==============================================================================
# FEW-SHOT TARGET-DOMAIN ADAPTATION CURVE (ADDITION #3 PART 3)
# ==============================================================================
def _stratified_few_shot_indices(
    tr_val_idx: np.ndarray,
    Y_tr_val: np.ndarray,
    k: int,
    seed: int,
) -> np.ndarray:
    """Select `k` contracts from `tr_val_idx`, prioritizing rare positive class coverage."""
    if k >= len(tr_val_idx):
        return tr_val_idx.copy()
    rng = np.random.RandomState(seed)
    remaining = list(range(len(tr_val_idx)))
    rng.shuffle(remaining)
    selected: List[int] = []
    for c in np.argsort(Y_tr_val.sum(axis=0)):
        pos_cands = [i for i in remaining if Y_tr_val[i, c] == 1]
        if pos_cands and len(selected) < k:
            pick = pos_cands[0]
            selected.append(pick)
            remaining.remove(pick)
    need = k - len(selected)
    if need > 0:
        selected.extend(remaining[:need])
    return tr_val_idx[np.asarray(selected, dtype=int)]


def _fit_few_shot_transfer_head(
    X_fs_raw: np.ndarray,
    Y_fs: np.ndarray,
    M_fs: np.ndarray,
    X_te_raw: np.ndarray,
    bundle: Dict[str, Any],
    active_classes: Sequence[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transfer frozen DIVE ensemble logits + regularized target XGB/LR + Platt meta-calibrator."""
    target_classes_all = bundle["target_vulnerabilities"]
    c_indices = [target_classes_all.index(c) for c in active_classes]

    Xs_fs_dive = _apply_scaler(X_fs_raw, bundle["scaler"])
    Xs_te_dive = _apply_scaler(X_te_raw, bundle["scaler"])
    raw_fs, _ = predict_dive_bundle(bundle, Xs_fs_dive, calibrator_mode="platt")
    raw_te, _ = predict_dive_bundle(bundle, Xs_te_dive, calibrator_mode="platt")
    z_dive_fs = _probs_to_logits(raw_fs)[:, c_indices]
    z_dive_te = _probs_to_logits(raw_te)[:, c_indices]

    scaler_t = StandardScaler()
    X_fs = np.clip(np.nan_to_num(scaler_t.fit_transform(X_fs_raw), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    X_te = np.clip(np.nan_to_num(scaler_t.transform(X_te_raw), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    n_cls = len(active_classes)
    p_te_out = np.zeros((len(X_te_raw), n_cls), dtype=np.float64)
    tau_out = np.full(n_cls, 0.5, dtype=np.float64)
    platt_cals = bundle["platt_calibrators"]
    tau_dive = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)

    for j, c_global in enumerate(c_indices):
        valid_fs = M_fs[:, j]
        yf = Y_fs[valid_fs, j]
        n_pos = int((yf == 1).sum())
        n_neg = int((yf == 0).sum())
        if n_pos < 2 or n_neg < 2:
            p_te_out[:, j] = np.clip(platt_cals[c_global].predict_proba(z_dive_te[:, [j]])[:, 1], 0.0, 1.0)
            tau_out[j] = float(tau_dive[c_global])
            continue

        n_folds_in = min(4, n_pos, n_neg)
        Xf_sub = X_fs[valid_fs]
        z_t_oof = np.zeros(len(yf), dtype=np.float64)
        if n_folds_in >= 2:
            skf = StratifiedKFold(n_splits=n_folds_in, shuffle=True, random_state=seed)
            for itr, iva in skf.split(Xf_sub, yf):
                pw = min(20.0, max(1.0, float((yf[itr] == 0).sum()) / max(1, int((yf[itr] == 1).sum()))))
                clf = xgb.XGBClassifier(
                    n_estimators=60,
                    max_depth=3,
                    learning_rate=0.08,
                    scale_pos_weight=pw,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    device="cpu",
                    random_state=seed,
                    eval_metric="logloss",
                    n_jobs=2,
                )
                clf.fit(Xf_sub[itr], yf[itr])
                lr = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=seed)
                lr.fit(Xf_sub[itr], yf[itr])
                p_blend = 0.65 * clf.predict_proba(Xf_sub[iva])[:, 1] + 0.35 * lr.predict_proba(Xf_sub[iva])[:, 1]
                z_t_oof[iva] = _probs_to_logits(p_blend)

        pw_full = min(20.0, max(1.0, float(n_neg) / max(1, n_pos)))
        clf_full = xgb.XGBClassifier(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08,
            scale_pos_weight=pw_full,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cpu",
            random_state=seed,
            eval_metric="logloss",
            n_jobs=2,
        )
        clf_full.fit(Xf_sub, yf)
        lr_full = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=seed)
        lr_full.fit(Xf_sub, yf)
        p_t_te = 0.65 * clf_full.predict_proba(X_te)[:, 1] + 0.35 * lr_full.predict_proba(X_te)[:, 1]
        z_t_te = _probs_to_logits(p_t_te)

        Z_meta_fs = np.column_stack([z_dive_fs[valid_fs, j], z_t_oof])
        Z_meta_te = np.column_stack([z_dive_te[:, j], z_t_te])
        meta_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        meta_lr.fit(Z_meta_fs, yf)
        p_te_out[:, j] = np.clip(meta_lr.predict_proba(Z_meta_te)[:, 1], 0.0, 1.0)

        cal_fs = meta_lr.predict_proba(Z_meta_fs)[:, 1]
        best_tau, best_f1 = 0.5, -1.0
        for tau_cand in np.linspace(0.15, 0.85, 29):
            f1_c = f1_score(yf, (cal_fs >= tau_cand).astype(int), zero_division=0)
            if f1_c > best_f1:
                best_f1, best_tau = float(f1_c), float(tau_cand)
        tau_out[j] = best_tau
    return p_te_out, tau_out


def run_few_shot_adaptation_curve(
    bundle: Dict[str, Any],
    dataset_data: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]],
    target_classes_all: Sequence[str],
    seeds: Sequence[int],
    k_values: Sequence[int] = (0, 20, 50, 100),
    out_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Addition #3 Part 3: Multi-seed grouped target few-shot adaptation (`k in {0, 20, 50, 100}`)."""
    tasks = [
        ("smartbugs_curated", "SmartBugs-Curated (8-Class)", list(target_classes_all)),
        (
            "solidifi_benchmark",
            "SolidiFI-Benchmark (6-Class)",
            ["Reentrancy", "Access_Control", "Arithmetic", "Unchecked_Low_Level_Calls", "Front_Running", "Time_Manipulation"],
        ),
    ]
    tau_dive_all = np.asarray(bundle["optimal_thresholds"], dtype=np.float64)
    per_seed_rows: List[Dict[str, Any]] = []

    for ds_name, ds_disp, active_classes in tasks:
        X_raw, _, meta_df = dataset_data[ds_name]
        Y, M = parse_labels_and_mask(meta_df, active_classes)
        c_indices = [target_classes_all.index(c) for c in active_classes]

        for k in k_values:
            for seed in seeds:
                splits = _make_protocol_b_splits(ds_name, meta_df, Y, seed)
                oof_p = np.zeros((len(X_raw), len(active_classes)), dtype=np.float64)
                oof_hat = np.zeros((len(X_raw), len(active_classes)), dtype=int)

                for f_i, (tr, va, te) in enumerate(splits):
                    tr_val = np.concatenate([tr, va])
                    if k == 0:
                        Xs_te = _apply_scaler(X_raw[te], bundle["scaler"])
                        _, p_platt_te = predict_dive_bundle(bundle, Xs_te, calibrator_mode="platt")
                        p_te = p_platt_te[:, c_indices]
                        tau_te = tau_dive_all[c_indices]
                    else:
                        fs_idx = _stratified_few_shot_indices(tr_val, Y[tr_val], k, seed * 100 + f_i)
                        p_te, tau_te = _fit_few_shot_transfer_head(
                            X_raw[fs_idx],
                            Y[fs_idx],
                            M[fs_idx],
                            X_raw[te],
                            bundle,
                            active_classes,
                            seed=seed * 100 + f_i,
                        )
                    oof_p[te] = p_te
                    oof_hat[te] = (p_te >= tau_te[None, :]).astype(int)

                _, _, s = evaluate_masked_multilabel(Y, M, oof_p, oof_hat, active_classes)
                per_seed_rows.append(
                    {
                        "dataset": ds_name,
                        "dataset_display": ds_disp,
                        "k_shots": int(k),
                        "seed": int(seed),
                        "macro_f1": s["macro_f1"],
                        "macro_pr_auc": s["macro_pr_auc"],
                        "macro_precision": s["macro_precision"],
                        "macro_recall": s["macro_recall"],
                        "macro_specificity": s["macro_specificity"],
                        "macro_mcc": s["macro_mcc"],
                        "mean_ece_weighted": s["mean_ece_weighted"],
                        "mean_brier": s["mean_brier"],
                    }
                )

    df_seed = pd.DataFrame(per_seed_rows)
    sum_rows: List[Dict[str, Any]] = []
    metric_cols = [
        "macro_f1",
        "macro_pr_auc",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_mcc",
        "mean_ece_weighted",
        "mean_brier",
    ]
    for (ds_name, ds_disp, k_val), grp in df_seed.groupby(["dataset", "dataset_display", "k_shots"], sort=False):
        row: Dict[str, Any] = {
            "dataset": ds_name,
            "dataset_display": ds_disp,
            "k_shots": int(k_val),
            "num_seeds": len(grp),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=0))
        sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    if out_dir is not None:
        df_seed.to_csv(out_dir / "few_shot_adaptation_per_seed.csv", index=False)
        df_sum.to_csv(out_dir / "few_shot_adaptation_curve.csv", index=False)
    return df_seed, df_sum


# ==============================================================================
# HYBRID ORACLE PARETO FRONTIER (ADDITION #2)
# ==============================================================================
SYNTACTIC_ESCALATION_CLASSES: Tuple[str, ...] = (
    "Reentrancy",
    "Unchecked_Low_Level_Calls",
    "Time_Manipulation",
)


def save_smartbugs_oof_cache(
    out_dir: Path,
    smartbugs_oof_by_seed: Dict[int, Dict[str, np.ndarray]],
    Y_sb: np.ndarray,
    M_sb: np.ndarray,
    file_names_sb: Sequence[str],
) -> Path:
    """Persist SmartBugs OOF Platt predictions & fold thresholds for fast Pareto refresh."""
    seeds_sorted = np.asarray(sorted(smartbugs_oof_by_seed.keys()), dtype=np.int64)
    probs_stack = np.stack([smartbugs_oof_by_seed[int(s)]["oof_probs"] for s in seeds_sorted], axis=0)
    preds_stack = np.stack([smartbugs_oof_by_seed[int(s)]["oof_preds"] for s in seeds_sorted], axis=0)
    taus_stack = np.stack([smartbugs_oof_by_seed[int(s)]["per_sample_taus"] for s in seeds_sorted], axis=0)
    cache_path = out_dir / "smartbugs_platt_oof_cache.npz"
    np.savez_compressed(
        cache_path,
        seeds=seeds_sorted,
        oof_probs=probs_stack,
        oof_preds=preds_stack,
        per_sample_taus=taus_stack,
        Y_sb=np.asarray(Y_sb, dtype=np.int64),
        M_sb=np.asarray(M_sb, dtype=bool),
        file_names=np.asarray([str(x) for x in file_names_sb]),
    )
    return cache_path


def load_or_refresh_smartbugs_pareto(
    out_dir: Path,
    target_classes: Sequence[str],
    slither_summary: Optional[Dict[str, Any]],
) -> Optional[pd.DataFrame]:
    """Recompute `hybrid_oracle_pareto.{csv,md}` dynamically in `--reports-only` if OOF cache exists."""
    cache_path = out_dir / "smartbugs_platt_oof_cache.npz"
    if slither_summary is None or not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=False)
    seeds_arr = [int(s) for s in data["seeds"].tolist()]
    oof_dict: Dict[int, Dict[str, np.ndarray]] = {}
    for i, s in enumerate(seeds_arr):
        oof_dict[s] = {
            "oof_probs": data["oof_probs"][i],
            "oof_preds": data["oof_preds"][i],
            "per_sample_taus": data["per_sample_taus"][i],
        }
    return run_hybrid_oracle_pareto(
        smartbugs_oof_by_seed=oof_dict,
        Y_sb=data["Y_sb"],
        M_sb=data["M_sb"],
        file_names_sb=[str(x) for x in data["file_names"].tolist()],
        target_classes=target_classes,
        slither_summary=slither_summary,
        out_dir=out_dir,
    )


def _fmt_delta_val(val: Any) -> str:
    if pd.isna(val):
        return "--"
    v = float(val)
    return f"{v:.3f}" if abs(v * 100.0 - round(v * 100.0)) > 1e-6 else f"{v:.2f}"


def run_hybrid_oracle_pareto(
    smartbugs_oof_by_seed: Dict[int, Dict[str, np.ndarray]],
    Y_sb: np.ndarray,
    M_sb: np.ndarray,
    file_names_sb: Sequence[str],
    target_classes: Sequence[str],
    slither_summary: Dict[str, Any],
    out_dir: Path,
    deltas: Sequence[float] = (0.00, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.00),
) -> pd.DataFrame:
    """Addition #2: Sweep escalation margin delta around tau* on SmartBugs OOF Platt + Slither."""
    preds_map, ok_map, lat_map = load_slither_per_contract_predictions(slither_summary, target_classes)
    sl_mat = np.vstack([preds_map[str(fn)] for fn in file_names_sb])
    sl_ok = np.array([ok_map[str(fn)] for fn in file_names_sb], dtype=bool)
    sl_lat_vec = np.array([lat_map[str(fn)] for fn in file_names_sb], dtype=np.float64)

    # Read live ML-only and Slither median latency when available
    ml_median_ms = 13.795
    lat_csv = out_dir / "latency_benchmark_results.csv"
    if lat_csv.exists():
        try:
            ldf = pd.read_csv(lat_csv)
            sub = ldf[ldf["stage"].str.contains("ML-Only", na=False)]
            if not sub.empty:
                ml_median_ms = float(sub["median_ms"].iloc[0])
        except Exception:
            pass
    sl_lat_info = slither_summary.get("latency_succeeded_single_run") or slither_summary.get("latency_stats") or {}
    slither_median_ms = float(sl_lat_info.get("median_ms", sl_lat_info.get("median_p50_ms_success", 1266.153)))

    # Mask 1: All 7 Slither-supported classes (excludes Front_Running);
    # Mask 2: Class-Targeted high-precision syntactic subset (exposes <50% escalation Pareto knee)
    supported_col_mask = np.array([len(SLITHER_TO_DASP.get(c, ())) > 0 for c in target_classes], dtype=bool)
    syntactic_col_mask = np.array([c in SYNTACTIC_ESCALATION_CLASSES for c in target_classes], dtype=bool)

    per_seed_rows: List[Dict[str, Any]] = []
    seeds_sorted = sorted(smartbugs_oof_by_seed.keys())

    # Baseline 1: Slither-Only (All 143 contracts, failed contracts = 0 prediction)
    _, _, s_sl = evaluate_masked_multilabel(Y_sb, M_sb, sl_mat.astype(np.float64), sl_mat, target_classes)
    per_seed_rows.append(
        {
            "policy": "slither_only",
            "delta": np.nan,
            "seed": -1,
            "escalation_rate_contract_pct": 100.0,
            "escalation_rate_cell_pct": 100.0,
            "mean_cloud_latency_ms": float(np.mean(sl_lat_vec)),
            "mean_formula_latency_ms": float(slither_median_ms),
            "macro_f1": s_sl["macro_f1"],
            "macro_precision": s_sl["macro_precision"],
            "macro_recall": s_sl["macro_recall"],
            "macro_specificity": s_sl["macro_specificity"],
            "macro_balanced_accuracy": s_sl["macro_balanced_accuracy"],
            "macro_mcc": s_sl["macro_mcc"],
        }
    )

    # Baseline 2 (Transparency Reference): Protocol B Unweighted A1b (no escalation)
    a1b_override_row: Optional[Dict[str, Any]] = None
    pb_sum_path = out_dir / "protocol_b_summary.csv"
    if pb_sum_path.exists():
        try:
            pb_df = pd.read_csv(pb_sum_path)
            a1b_row = pb_df[
                (pb_df["task_id"] == "smartbugs_curated")
                & (pb_df["model"] == "CAL-CSNet (Unweighted, Platt + tau*)")
            ]
            if not a1b_row.empty:
                r1 = a1b_row.iloc[0]
                a1b_override_row = {
                    "policy": "cal_csnet_a1b_only",
                    "delta": 0.0,
                    "num_seeds": int(r1["num_seeds"]),
                    "escalation_rate_contract_pct_mean": 0.0,
                    "escalation_rate_contract_pct_std": 0.0,
                    "escalation_rate_cell_pct_mean": 0.0,
                    "escalation_rate_cell_pct_std": 0.0,
                    "mean_cloud_latency_ms_mean": float(ml_median_ms),
                    "mean_cloud_latency_ms_std": 0.0,
                    "mean_formula_latency_ms_mean": float(ml_median_ms),
                    "mean_formula_latency_ms_std": 0.0,
                    "macro_f1_mean": float(r1["macro_f1_mean"]),
                    "macro_f1_std": float(r1["macro_f1_std"]),
                    "macro_precision_mean": float(r1["macro_precision_mean"]),
                    "macro_precision_std": float(r1["macro_precision_std"]),
                    "macro_recall_mean": float(r1["macro_recall_mean"]),
                    "macro_recall_std": float(r1["macro_recall_std"]),
                    "macro_specificity_mean": float(r1["macro_specificity_mean"]),
                    "macro_specificity_std": float(r1["macro_specificity_std"]),
                    "macro_balanced_accuracy_mean": float(r1["macro_balanced_accuracy_mean"]),
                    "macro_balanced_accuracy_std": float(r1["macro_balanced_accuracy_std"]),
                    "macro_mcc_mean": float(r1["macro_mcc_mean"]),
                    "macro_mcc_std": float(r1["macro_mcc_std"]),
                }
        except Exception:
            pass

    for seed in seeds_sorted:
        oof_p = smartbugs_oof_by_seed[seed]["oof_probs"]
        oof_pred = smartbugs_oof_by_seed[seed]["oof_preds"]
        per_tau = smartbugs_oof_by_seed[seed]["per_sample_taus"]

        for d in deltas:
            unc_all = (np.abs(oof_p - per_tau) <= d) & supported_col_mask[None, :]
            unc_syn = (np.abs(oof_p - per_tau) <= d) & syntactic_col_mask[None, :]

            policy_specs: List[Tuple[str, np.ndarray, np.ndarray, bool]] = [
                ("hybrid_or_merge", unc_all, supported_col_mask, True),
                ("hybrid_defer_slither", unc_all, supported_col_mask, False),
            ]
            if d > 0.0:
                policy_specs.extend(
                    [
                        ("hybrid_syntactic_or", unc_syn, syntactic_col_mask, True),
                        ("hybrid_syntactic_defer", unc_syn, syntactic_col_mask, False),
                    ]
                )

            for policy_name, unc_mask, col_mask, use_or in policy_specs:
                if d == 0.0 and policy_name == "hybrid_defer_slither":
                    continue
                esc_contract = unc_mask.any(axis=1)
                esc_rate_ctr = 100.0 * float(np.mean(esc_contract))
                esc_rate_cell = 100.0 * float(np.mean(unc_mask[:, col_mask]))
                mean_formula_ms = ml_median_ms + (esc_rate_ctr / 100.0) * slither_median_ms
                mean_measured_ms = ml_median_ms + float(np.mean(np.where(esc_contract, sl_lat_vec, 0.0)))

                if use_or:
                    hyb_pred = np.where(unc_mask & sl_ok[:, None], np.maximum(oof_pred, sl_mat), oof_pred)
                else:
                    hyb_pred = np.where(unc_mask & sl_ok[:, None], sl_mat, oof_pred)
                _, _, sm = evaluate_masked_multilabel(Y_sb, M_sb, oof_p, hyb_pred, target_classes)
                label = "cal_csnet_only" if d == 0.0 else policy_name
                per_seed_rows.append(
                    {
                        "policy": label,
                        "delta": float(d),
                        "seed": int(seed),
                        "escalation_rate_contract_pct": esc_rate_ctr,
                        "escalation_rate_cell_pct": esc_rate_cell,
                        "mean_cloud_latency_ms": mean_measured_ms,
                        "mean_formula_latency_ms": mean_formula_ms,
                        "macro_f1": sm["macro_f1"],
                        "macro_precision": sm["macro_precision"],
                        "macro_recall": sm["macro_recall"],
                        "macro_specificity": sm["macro_specificity"],
                        "macro_balanced_accuracy": sm["macro_balanced_accuracy"],
                        "macro_mcc": sm["macro_mcc"],
                    }
                )

    df_raw = pd.DataFrame(per_seed_rows)
    agg_cols = [
        "escalation_rate_contract_pct",
        "escalation_rate_cell_pct",
        "mean_cloud_latency_ms",
        "mean_formula_latency_ms",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_balanced_accuracy",
        "macro_mcc",
    ]
    summary_rows: List[Dict[str, Any]] = []
    # Aggregate across seeds keeping delta NaN (slither_only) distinct
    df_raw["_delta_key"] = df_raw["delta"].fillna(-1.0)
    for (pol, dk), grp in df_raw.groupby(["policy", "_delta_key"], sort=False):
        row: Dict[str, Any] = {
            "policy": pol,
            "delta": None if dk < 0 else float(dk),
            "num_seeds": len(grp) if pol != "slither_only" else 1,
        }
        for col in agg_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=0))
        summary_rows.append(row)

    if a1b_override_row is not None:
        summary_rows.insert(1, a1b_override_row)

    df_pareto = pd.DataFrame(summary_rows)
    df_pareto.to_csv(out_dir / "hybrid_oracle_pareto.csv", index=False)

    # Write focused Markdown summary for Addition #2
    md_lines = [
        "# Hybrid CAL-CSNet -> Slither Oracle Pareto Frontier (SmartBugs-Curated, N=143)",
        "",
        "- **Base Model Regime (Explicit per Exp 3 Regime Law):** SmartBugs routing rows (`cal_csnet_only` and `hybrid_*`) use Protocol B small-sample regime winner **`A4b` (`CAL-CSNet (Platt, tau*)`, cost-sensitive)** because 6/8 SmartBugs classes have `<=10` mean train positives/fold; unweighted canonical **`cal_csnet_a1b_only` (`A1b`)** is listed explicitly alongside it for zero hidden switching.",
        "- **All-7-Class Routing (`hybrid_*`):** `MANUAL_REVIEW -> Slither` when `|p - tau*| <= delta` on any Slither-supported class (excludes `Front_Running`).",
        "- **Class-Targeted Syntactic Routing (`hybrid_syntactic_*`):** `MANUAL_REVIEW -> Slither` ONLY on Slither's high-precision syntactic classes (`Reentrancy`, `Unchecked_Low_Level_Calls`, `Time_Manipulation`), exposing sub-50% escalation knees.",
        f"- **Latency Calibration:** ML-only median = `{ml_median_ms:.3f} ms`, Slither median (`n=140`) = `{slither_median_ms:.1f} ms`.",
        "",
        "| Policy | `delta` | Esc. Contracts (%) | Mean Latency (ms, Formula) | Mean Latency (ms, Measured) | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-MCC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df_pareto.iterrows():
        d_str = _fmt_delta_val(r["delta"])
        md_lines.append(
            f"| `{r['policy']}` | {d_str} | {r['escalation_rate_contract_pct_mean']:.1f}% | "
            f"{r['mean_formula_latency_ms_mean']:.1f} | {r['mean_cloud_latency_ms_mean']:.1f} | "
            f"{r['macro_f1_mean']*100:.2f} +/- {r['macro_f1_std']*100:.2f}% | "
            f"{r['macro_precision_mean']*100:.2f}% | {r['macro_recall_mean']*100:.2f}% | "
            f"{r['macro_mcc_mean']:.4f} |"
        )
    (out_dir / "hybrid_oracle_pareto.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df_pareto


# ==============================================================================
# ISOLATED SLITHER BENCHMARK ON SMARTBUGS-CURATED (143 CONTRACTS)
# ==============================================================================
def _resolve_solc_exe_for_contract(source: str, compiler_hint: Optional[str]) -> Optional[Path]:
    code_only, *_ = _strip_comments_preserve_lines(source)
    installed = [str(v) for v in solcx.get_installed_solc_versions()]
    candidates = select_solc_candidates(code_only, auto_install=False)
    if compiler_hint:
        h = str(compiler_hint).strip().lstrip("v")
        if h in installed:
            candidates = [h] + [c for c in candidates if c != h]
    for ver in candidates:
        try:
            exe = Path(solcx.install.get_executable(ver))
            if exe.exists():
                return exe
        except Exception:
            continue
    return None


def _eval_binary_predictions(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    target_classes: Sequence[str],
    row_sel: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if row_sel is not None:
        Yt = Y_true[row_sel]
        Yp = Y_pred[row_sel]
    else:
        Yt = Y_true
        Yp = Y_pred

    per_class = []
    f1s, precs, recs, specs, baccs, mccs = [], [], [], [], [], []
    for c_idx, cname in enumerate(target_classes):
        yt = Yt[:, c_idx]
        yhat = Yp[:, c_idx]
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        tp = int(((yt == 1) & (yhat == 1)).sum())
        fp = int(((yt == 0) & (yhat == 1)).sum())
        tn = int(((yt == 0) & (yhat == 0)).sum())
        fn = int(((yt == 1) & (yhat == 0)).sum())

        prec = float(precision_score(yt, yhat, zero_division=0))
        rec = float(recall_score(yt, yhat, zero_division=0))
        f1 = float(f1_score(yt, yhat, zero_division=0))
        spec = float(tn / float(tn + fp)) if (tn + fp) > 0 else float("nan")
        bacc = float(0.5 * (rec + spec)) if (not math.isnan(spec) and n_pos > 0) else float("nan")
        mcc = float(matthews_corrcoef(yt, yhat)) if (n_pos > 0 and n_neg > 0 and len(np.unique(yhat)) > 1) else 0.0

        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)
        specs.append(spec)
        baccs.append(bacc)
        mccs.append(mcc)
        per_class.append(
            {
                "class_name": cname,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "specificity": spec,
                "balanced_accuracy": bacc,
                "f1": f1,
                "mcc": mcc,
            }
        )

    return {
        "n_contracts": int(len(Yt)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_specificity": float(np.mean(specs)),
        "macro_balanced_accuracy": float(np.mean(baccs)),
        "macro_f1": float(np.mean(f1s)),
        "macro_mcc": float(np.mean(mccs)),
        "per_class": per_class,
    }


def run_slither_smartbugs_baseline(
    slither_exe: Path,
    out_path: Path,
    target_classes: Sequence[str],
    timeout_s: int = 30,
    force_slither: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run Slither in an isolated venv across all 143 SmartBugs-Curated contracts."""
    if not force_slither and out_path.exists():
        print(f"[*] Loading cached Slither SmartBugs baseline from {out_path}")
        return json.loads(out_path.read_text(encoding="utf-8"))

    if not slither_exe.exists():
        print(f"[!] Slither executable not found at {slither_exe}; skipping Slither run.")
        return None

    manifest_path = DATASETS_DIR / "smartbugs_curated" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contracts = manifest["contracts"]
    n = len(contracts)
    Y_true = np.zeros((n, len(target_classes)), dtype=int)
    Y_pred = np.zeros((n, len(target_classes)), dtype=int)
    analyzed_mask = np.zeros(n, dtype=bool)
    latencies_ms: List[float] = []
    per_contract_records: List[Dict[str, Any]] = []

    print(f"[*] Running isolated Slither across {n} SmartBugs-Curated contracts (timeout={timeout_s}s)...")
    t_all_start = time.perf_counter()

    for idx, rec in enumerate(contracts):
        sol_path = _resolve_contract_path(rec, manifest_path.parent)
        src = sol_path.read_text(encoding="utf-8", errors="ignore")
        for c_i, cname in enumerate(target_classes):
            val = (rec.get("labels") or {}).get(cname)
            Y_true[idx, c_i] = int(val) if val is not None else 0

        solc_exe = _resolve_solc_exe_for_contract(src, rec.get("compiler_hint"))
        t0 = time.perf_counter()
        status = "failed"
        err_msg = ""
        detectors_hit: List[str] = []

        if solc_exe is None:
            status = "no_solc"
            err_msg = f"No matching solc executable for pragma {rec.get('pragma')}"
        else:
            try:
                proc = subprocess.run(
                    [str(slither_exe), str(sol_path), "--solc", str(solc_exe), "--json", "-"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                stdout = proc.stdout.strip()
                if stdout:
                    payload = json.loads(stdout)
                    if payload.get("success"):
                        status = "success"
                        analyzed_mask[idx] = True
                        det_list = (payload.get("results") or {}).get("detectors") or []
                        detectors_hit = sorted({str(d.get("check", "")) for d in det_list if d.get("check")})
                    else:
                        status = "slither_error"
                        err_msg = str(payload.get("error") or proc.stderr)[:200]
                else:
                    status = "slither_error"
                    err_msg = (proc.stderr or "Empty stdout").splitlines()[-1][:200]
            except subprocess.TimeoutExpired:
                status = "timeout"
                err_msg = f"Timed out after {timeout_s}s"
            except Exception as exc:
                status = "exception"
                err_msg = str(exc)[:200]

        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        Y_pred[idx, :] = np.asarray(
            detectors_to_binary_list(detectors_hit, target_classes),
            dtype=int,
        )

        per_contract_records.append(
            {
                "file_name": rec["file_name"],
                "rel_path": rec["rel_path"],
                "solc_exe": str(solc_exe.parent.name) if solc_exe else "",
                "status": status,
                "latency_ms": round(dt_ms, 2),
                "detectors": detectors_hit,
                "error": err_msg,
            }
        )

    total_s = time.perf_counter() - t_all_start
    status_counts = pd.Series([r["status"] for r in per_contract_records]).value_counts().to_dict()
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    ok_lat = lat_arr[analyzed_mask] if analyzed_mask.any() else lat_arr

    summary = {
        "dataset": "smartbugs_curated",
        "tool": "slither-analyzer 0.11.6 (isolated venv + ~/.solcx/)",
        "detector_to_dasp_mapping": slither_mapping_as_lists(),
        "n_total": n,
        "n_analyzed_success": int(analyzed_mask.sum()),
        "analyze_success_rate_pct": 100.0 * int(analyzed_mask.sum()) / max(1, n),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "latency_stats": {
            "total_wall_s": round(float(total_s), 3),
            "mean_ms_all": round(float(lat_arr.mean()), 2),
            "median_p50_ms_all": round(float(np.median(lat_arr)), 2),
            "p95_ms_all": round(float(np.percentile(lat_arr, 95)), 2),
            "mean_ms_success": round(float(ok_lat.mean()), 2),
            "median_p50_ms_success": round(float(np.median(ok_lat)), 2),
            "p95_ms_success": round(float(np.percentile(ok_lat, 95)), 2),
        },
        "metrics_all_143": _eval_binary_predictions(Y_true, Y_pred, target_classes, row_sel=None),
        "metrics_analyzed_only": _eval_binary_predictions(Y_true, Y_pred, target_classes, row_sel=analyzed_mask),
        "per_contract": per_contract_records,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[+] Slither SmartBugs complete: {summary['n_analyzed_success']}/{n} analyzed "
        f"({summary['analyze_success_rate_pct']:.1f}%), Macro-F1 (all 143)={summary['metrics_all_143']['macro_f1']*100:.2f}%, "
        f"p50={summary['latency_stats']['median_p50_ms_all']:.1f}ms -> {out_path}"
    )
    return summary


def load_slither_per_contract_predictions(
    slither_summary: Dict[str, Any],
    target_classes: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, bool], Dict[str, float]]:
    """Parse cached `slither_smartbugs_baseline.json` into per-contract binary vectors.

    Maps each contract (`contract_id` and `file_name` keys) using the canonical
    `SLITHER_TO_DASP` mapping so Wave 2 hybrid ML+Slither escalation never drifts.
    """
    preds_by_key: Dict[str, np.ndarray] = {}
    ok_by_key: Dict[str, bool] = {}
    latency_by_key: Dict[str, float] = {}
    for rec in slither_summary.get("per_contract") or []:
        detectors = rec.get("detectors_triggered") or rec.get("detectors") or []
        vec = np.asarray(detectors_to_binary_list(detectors, target_classes), dtype=int)
        ok = bool(rec.get("success", rec.get("status") == "success"))
        lat = float(rec.get("latency_ms", 0.0) or 0.0)
        for key in (rec.get("contract_id"), rec.get("file_name"), rec.get("rel_path")):
            if key:
                preds_by_key[str(key)] = vec
                ok_by_key[str(key)] = ok
                latency_by_key[str(key)] = lat
    return preds_by_key, ok_by_key, latency_by_key


def apply_slither_escalation_hook(
    y_probs: np.ndarray,
    thresholds: Sequence[float],
    slither_preds: Optional[np.ndarray] = None,
    slither_succeeded: Optional[np.ndarray] = None,
    uncertain_low: float = 0.25,
    uncertain_high: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Wave 2 helper hook: escalate uncertain ML predictions to canonical Slither findings.

    For any `(contract, class)` pair whose calibrated probability falls inside
    `[uncertain_low, uncertain_high]` and for which Slither succeeded (`slither_succeeded[i]`),
    defers the binary decision to `slither_preds[i, c]`; confident ML predictions
    outside the band keep `(y_probs[:, c] >= thresholds[c])`.

    Returns `(y_pred_hybrid, escalated_mask)`.
    """
    probs = np.asarray(y_probs, dtype=np.float64)
    thresh = np.asarray(thresholds, dtype=np.float64)
    ml_pred = (probs >= thresh[None, :]).astype(int)
    uncertain_mask = (probs >= uncertain_low) & (probs <= uncertain_high)

    if slither_preds is None or slither_succeeded is None:
        return ml_pred, uncertain_mask

    sl_pred = np.asarray(slither_preds, dtype=int)
    sl_ok = np.asarray(slither_succeeded, dtype=bool)[:, None]
    active_escalation = uncertain_mask & sl_ok
    hybrid_pred = np.where(active_escalation, sl_pred, ml_pred)
    return hybrid_pred, active_escalation


# ==============================================================================
# REPORTING: CSV, MARKDOWN & LATEX TABLES
# ==============================================================================
def _fmt_pct(val: float) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val * 100:.2f}%"


def _fmt_pm_pct(mean_v: float, std_v: float) -> str:
    if mean_v is None or math.isnan(mean_v):
        return "N/A"
    return f"{mean_v * 100:.2f} $\\pm$ {std_v * 100:.2f}"


def _fmt_pm_dec(mean_v: float, std_v: float, digits: int = 4) -> str:
    if mean_v is None or math.isnan(mean_v):
        return "N/A"
    return f"{mean_v:.{digits}f} $\\pm$ {std_v:.{digits}f}"


def _fmt_dec(val: float, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:.{digits}f}"


def generate_reports(
    out_dir: Path,
    expected_dim: int,
    df_compile: pd.DataFrame,
    df_pa_cls: pd.DataFrame,
    df_pa_ro: pd.DataFrame,
    df_pa_sum: pd.DataFrame,
    df_pb_sum: pd.DataFrame,
    df_pb_cls: pd.DataFrame,
    slither_summary: Optional[Dict[str, Any]],
    seeds: Sequence[int],
) -> None:
    df_prior = pd.DataFrame(PRIOR_WORK_LITERATURE)
    df_prior.to_csv(out_dir / "prior_work_comparison.csv", index=False)

    def _opt_json(name: str) -> Optional[Dict[str, Any]]:
        p = out_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # Optional Wave 1 & Wave 2 artifact loads for unified reporting
    dive_data = _opt_json("dive_retrained_results.json")
    noise_data = _opt_json("dive_label_noise_audit.json")
    conc_csv_path = out_dir / "cloud_concurrency_results.csv"
    df_conc = pd.read_csv(conc_csv_path) if conc_csv_path.exists() else None
    evasion_data = _opt_json("adversarial_evasion_results.json")
    exp1_data = _opt_json("exp1_consensus_transfer.json")
    exp2_data = _opt_json("exp2_treeshap_attribution.json")
    exp3_data = _opt_json("exp3_regime_parity.json")
    exp4_data = _opt_json("exp4_calibration_ood.json")
    exp5_data = _opt_json("exp5_benign_admission.json")
    lat_csv = out_dir / "latency_benchmark_results.csv"
    ldf_existing = pd.read_csv(lat_csv) if lat_csv.exists() else None
    ml_med_latency_ms = 17.218
    if ldf_existing is not None:
        sub_ml = ldf_existing[ldf_existing["stage"].str.contains("ML-Only", na=False)]
        if not sub_ml.empty:
            ml_med_latency_ms = float(sub_ml["median_ms"].iloc[0])

    # 1. Markdown Report
    md: List[str] = []
    md.append(f"# Cross-Dataset & Controlled In-Domain Evaluation of CAL-CSNet ({expected_dim}-D Clean Schema)")
    md.append("")
    md.append("## 1. Experimental Scope & Leakage Controls")
    md.append(
        f"- **Feature Pipeline:** Compiler-backed `feature_extractor.py` (multi-version `py-solc-x` + AST + ABI + 150-opcode disassembly -> exact **{expected_dim}-D** strictly pre-deployment DIVE numeric schema; `contractID` and `timeStamp` dropped; zero `class_prototypes` shortcuts)."
    )
    md.append(
        f"- **Compilation Audit:** **{int(df_compile['n_compiled'].sum())} / {int(df_compile['n_contracts'].sum())} ({100.0 * df_compile['n_compiled'].sum() / df_compile['n_contracts'].sum():.1f}%)** contracts compiled via `solcx` across all 5 external benchmarks."
    )
    md.append("- **Missing-Label Policy:** Uncovered (`null`) DASP labels are strictly masked out prior to all metric calculations and loss/threshold optimization.")
    md.append(
        "- **0-Negative Isolation:** Single-class all-positive subsets (`VeriSmart Access_Control` `104/0`, `ESC Time_Manipulation` `11/0`, and `6/7` `NSSC` classes) are isolated into a dedicated **Recall-Only Sensitivity** table so 0-negative classes never artificially force 100% precision or inflate Macro-Precision/F1."
    )
    md.append(
        f"- **Protocol B Seeds & Calibration Guards:** Multi-seed `StratifiedGroupKFold` / `GroupKFold` over SHA-256-merged `contract_group` (`49` unique SolidiFI base groups across `400` files; `4` duplicate VeriSmart CVE pairs merged, all `Arithmetic: None`) across seeds `{list(seeds)}`. `StandardScaler` and base models are fit strictly on `train_sub`; `Isotonic`, `Platt / Logistic`, `Temperature Scaling`, and `tau*` are fit strictly on `val_sub`; test folds remain completely unseen."
    )
    md.append("")
    md.append("### Compilation Summary Across External Benchmarks")
    md.append("")
    md.append("| Dataset | Indexed `.sol` | Compiled (`solcx`) | Regex Fallback | Compile Rate |")
    md.append("| :--- | ---: | ---: | ---: | ---: |")
    for _, r in df_compile.iterrows():
        md.append(f"| `{r['dataset']}` | {int(r['n_contracts'])} | {int(r['n_compiled'])} | {int(r['n_fallback'])} | {r['compile_rate_pct']:.1f}% |")
    md.append("")

    if dive_data is not None or noise_data is not None:
        md.append("## 1.5 DIVE 210-D Canonical Training, Matched Controls, Bayes Cost & Label Noise Audit")
        md.append("")
    if dive_data is not None:
        mt = dive_data.get("main_test_baselines") or {}
        ab_list = dive_data.get("ablation_a0_a4") or []
        gp = dive_data.get("generalization_partitions") or {}
        fp_grp = gp.get("structural_fingerprint_grouped") or {}
        ms_rep = gp.get("multi_seed_reproducibility") or {}
        if mt:
            md.append("### DIVE 210-D Held-Out Test (`n = 4,466`, Canonical Platt vs. Matched Controls & Baselines)")
            md.append("")
            md.append("| Model / Regime | Macro-F1 | PR-AUC | Prec | Rec | MCC | ExactMatch | Hamming | ECE (W) | Brier |")
            md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for m_key, mv in mt.items():
                md.append(
                    f"| {m_key} | {mv['macro_f1']*100:.2f}% | {mv['macro_pr_auc']*100:.2f}% | "
                    f"{mv['macro_precision']*100:.2f}% | {mv['macro_recall']*100:.2f}% | "
                    f"{mv['macro_mcc']:.4f} | {mv['exact_match_ratio']*100:.2f}% | "
                    f"{mv['hamming_loss']:.4f} | {mv['ece_weighted']:.4f} | {mv['brier_score']:.4f} |"
                )
            md.append("")
        if ab_list:
            md.append("### Component Ablations (`A0-A4b`) & Partition Generalization")
            md.append("")
            md.append("| Variant | Macro-F1 | PR-AUC | Prec | Rec | MCC | ECE (W) | Brier |")
            md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for ab in ab_list:
                md.append(
                    f"| {ab['variant']} | {ab['macro_f1']*100:.2f}% | {ab['macro_pr_auc']*100:.2f}% | "
                    f"{ab['macro_precision']*100:.2f}% | {ab['macro_recall']*100:.2f}% | "
                    f"{ab['macro_mcc']:.4f} | {ab['ece_weighted']:.4f} | {ab['brier_score']:.4f} |"
                )
            md.append("")
        if fp_grp or ms_rep:
            fp_coll = fp_grp.get("cross_split_fingerprint_collisions", fp_grp.get("fingerprint_collisions", 0))
            ex_coll = fp_grp.get("cross_split_exact_vector_collisions", fp_grp.get("exact_vector_collisions", 0))
            md.append(
                f"- **Structural-Fingerprint Grouping (`L4`):** Macro-F1 = **{fp_grp.get('macro_f1', 0.0)*100:.2f}%** (`cross_split_fingerprint_collisions = {fp_coll}`, `cross_split_exact_vector_collisions = {ex_coll}`); "
                f"**3-Seed Reproducibility (`[42, 101, 2026]`):** Macro-F1 = **{ms_rep.get('macro_f1_mean', 0.0)*100:.2f} +/- {ms_rep.get('macro_f1_std', 0.0)*100:.2f}%**, PR-AUC = **{ms_rep.get('macro_pr_auc_mean', 0.0)*100:.2f} +/- {ms_rep.get('macro_pr_auc_std', 0.0)*100:.2f}%**."
            )
            md.append("")
        bayes_rows = dive_data.get("asymmetric_bayes_cost_curves") or []
        if bayes_rows:
            md.append("### Asymmetric Bayes Cost Curves (`tau*(lambda) = 1/(1+lambda)`, `maxRisk = floor(1000/(1+lambda))`)")
            md.append("")
            md.append("| `lambda` | `tau*(lambda)` | `maxRisk` | Regime | Expected Loss `L_lambda` | Macro-F1 | Macro-Rec | Macro-Prec | Flag Rate |")
            md.append("| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
            for br in bayes_rows:
                md.append(
                    f"| {int(br['lambda'])} | {br['tau_bayes']:.3f} | {int(br['guardian_max_risk'])} | {br['regime']} | "
                    f"{br['expected_bayes_loss']:.4f} | {br['macro_f1']*100:.2f}% | {br['macro_recall']*100:.2f}% | "
                    f"{br['macro_precision']*100:.2f}% | {br['flag_rate']*100:.2f}% |"
                )
            md.append("")
        prune_rows = dive_data.get("compiler_invariant_pruning") or []
        if prune_rows:
            md.append("### Compiler-Shift PSI/KS Pruning (`<=0.6.x -> >=0.7.x`)")
            md.append("")
            md.append("| `k` Dropped | Kept Features | Compiler-Shift F1 | Compiler-Shift PR-AUC | In-Domain F1 | In-Domain PR-AUC |")
            md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for pr in prune_rows:
                md.append(
                    f"| {int(pr['k_dropped'])} | {int(pr['num_features_kept'])} | "
                    f"{pr['compiler_shift_macro_f1']*100:.2f}% | {pr['compiler_shift_pr_auc']*100:.2f}% | "
                    f"{pr['in_domain_macro_f1']*100:.2f}% | {pr['in_domain_pr_auc']*100:.2f}% |"
                )
            md.append("")
    if noise_data is not None:
        nds = noise_data["dataset"]
        ngs = noise_data["global_summary"]
        npc = noise_data["per_class"]
        md.append("### Blind Spot A4: DIVE Silver-Standard Label Noise & Inter-Rater Reliability (`Tool_Results.csv`)")
        md.append("")
        md.append(
            f"- **Consensus Audit (`N = {nds['merged_unique_contracts']:,}` unique `contractID`s from `{nds['tool_results_raw_rows']:,}` tool rows):** "
            f"**{ngs['single_tool_only_y1_pct']:.2f}%** (`{ngs['single_tool_only_y1_total']:,}/{ngs['total_positive_label_assignments']:,}`) of DIVE `Y=1` labels rely on a **single tool**; "
            f"Macro Mean Pairwise Cohen's `kappa = {ngs['macro_mean_pairwise_cohen_kappa_7cls']:.4f}`, Fleiss' `kappa = {ngs['macro_fleiss_kappa_7cls']:.4f}`, Krippendorff's `alpha = {ngs['macro_krippendorff_alpha_7cls']:.4f}`."
        )
        md.append("")
        md.append("| DASP Class | DIVE Pos (%) | SmartBugs Pos (%) | Single-Tool Y=1 (%) | >=2-Tool Consensus (%) | Mean Cohen `kappa` | Fleiss `kappa` | Krippendorff `alpha` |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cname, cinfo in npc.items():
            cb = cinfo["consensus_y1_breakdown"]
            ir = cinfo["inter_rater_reliability"]
            sb_s = f"{cinfo['smartbugs_positive_rate_pct']:.2f}%" if cinfo["smartbugs_positive_rate_pct"] is not None else "N/A"
            ck_s = f"{ir['mean_pairwise_cohen_kappa']:.4f}" if ir["mean_pairwise_cohen_kappa"] is not None else "N/A (1 tool)"
            fk_s = f"{ir['fleiss_kappa_complete_subset']['fleiss_kappa']:.4f}" if ir["fleiss_kappa_complete_subset"] else "N/A"
            ka_s = f"{ir['krippendorff_alpha_nominal']['krippendorff_alpha']:.4f}" if ir["krippendorff_alpha_nominal"] else "N/A"
            md.append(
                f"| {cname} | {cinfo['dive_positive_rate_pct']:.2f}% | {sb_s} | {cb['single_tool_only_pct']:.2f}% | "
                f"{cb['multi_tool_consensus_pct']:.2f}% | {ck_s} | {fk_s} | {ka_s} |"
            )
        md.append("")

    # Protocol A Two-Class Summary
    md.append(f"## 2. Protocol A: Zero-Shot Cross-Dataset Generalization ({expected_dim}-D DIVE Weights -> External Datasets)")
    md.append("")
    md.append(
        "Discriminative metrics below are aggregated **strictly over two-class (`n_pos > 0` and `n_neg > 0`) covered classes** (`eval_scope='all'`), reporting threshold-free `ROC-AUC`, `PR-AUC`, and prior-adjusted `PR-AUC Lift` (`PR-AUC - Prevalence`)."
    )
    md.append("")
    md.append("| Dataset | Threshold Mode | 2-Cls / Cov | Macro-F1 | Macro-Prec | Macro-Recall | Macro-MCC | Bal-Acc | PR-AUC | PR-AUC Lift | ROC-AUC | ECE (W) | Brier | Note |")
    md.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    pa_all = df_pa_sum[df_pa_sum["eval_scope"] == "all"]
    for _, r in pa_all.iterrows():
        note_str = str(r.get("evaluation_note") or "")
        if note_str == "nan":
            note_str = ""
        md.append(
            f"| {r['dataset_display']} | {r['threshold_mode']} | {int(r['num_two_class'])}/{int(r['num_covered_classes'])} | "
            f"{_fmt_pct(r['macro_f1'])} | {_fmt_pct(r['macro_precision'])} | {_fmt_pct(r['macro_recall'])} | "
            f"{_fmt_dec(r['macro_mcc'])} | {_fmt_pct(r['macro_balanced_accuracy'])} | "
            f"{_fmt_pct(r['macro_pr_auc'])} | {_fmt_pct(r['macro_pr_auc_lift'])} | {_fmt_pct(r['macro_roc_auc'])} | "
            f"{_fmt_dec(r['mean_ece_weighted'])} | {_fmt_dec(r['mean_brier'])} | {note_str} |"
        )
    md.append("")

    md.append("### Protocol A Per-Class Two-Class Zero-Shot Breakdown (`CAL-CSNet (Platt, tau*)`, `eval_scope='all'`)")
    md.append("")
    md.append("| Dataset | DASP Class | Pos / Neg | Prev | `tau*` | F1 (`tau*`) | Prec | Rec | Spec | MCC | PR-AUC | Lift | ROC-AUC | ECE (W) | Brier |")
    md.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    pa_tau = df_pa_cls[
        (df_pa_cls["eval_scope"] == "all")
        & (df_pa_cls["threshold_mode"].isin(["CAL-CSNet (Platt, tau*)", "CAL-CSNet (Calibrated, tau*)"]))
        & (df_pa_cls["dataset"] != "pooled_external")
    ]
    for _, r in pa_tau.iterrows():
        md.append(
            f"| {r['dataset_display']} | {r['class_name']} | {int(r['n_pos'])} / {int(r['n_neg'])} | "
            f"{_fmt_pct(r['prevalence'])} | {r['threshold_used']:.3f} | {_fmt_pct(r['f1'])} | {_fmt_pct(r['precision'])} | "
            f"{_fmt_pct(r['recall'])} | {_fmt_pct(r['specificity'])} | {_fmt_dec(r['mcc'])} | "
            f"{_fmt_pct(r['pr_auc'])} | {_fmt_pct(r['pr_auc_lift'])} | {_fmt_pct(r['roc_auc'])} | "
            f"{_fmt_dec(r['ece_weighted'])} | {_fmt_dec(r['brier'])} |"
        )
    md.append("")

    # Recall-Only Sensitivity Table (0-Negative Subsets)
    md.append("### Protocol A Recall-Only Sensitivity Table (Isolated 0-Negative All-Positive Subsets)")
    md.append("")
    md.append(
        "Classes below contain **zero negative examples** (`n_neg = 0`), so Precision, F1, PR-AUC, and ROC-AUC are undefined or trivially 100% and are intentionally omitted."
    )
    md.append("")
    md.append("| Dataset | DASP Class | `n_pos` / `n_neg` | `tau*` | TP | Sensitivity (Recall) | ECE (W) | Brier |")
    md.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |")
    ro_tau = df_pa_ro[
        (df_pa_ro["eval_scope"] == "all")
        & (df_pa_ro["threshold_mode"].isin(["CAL-CSNet (Platt, tau*)", "CAL-CSNet (Calibrated, tau*)"]))
        & (df_pa_ro["dataset"] != "pooled_external")
    ]
    for _, r in ro_tau.iterrows():
        md.append(
            f"| {r['dataset_display']} | {r['class_name']} | {int(r['n_pos'])} / 0 | "
            f"{r['threshold_used']:.3f} | {int(r['tp'])} | {_fmt_pct(r['recall_sensitivity'])} | "
            f"{_fmt_dec(r['ece_weighted'])} | {_fmt_dec(r['brier'])} |"
        )
    md.append("")

    saerens_csv = out_dir / "protocol_a_saerens_prior_shift.csv"
    if saerens_csv.exists():
        df_sr = pd.read_csv(saerens_csv)
        md.append("### 2.1 Saerens Prior-Shift Recalibration on Zero-Shot External Datasets (`Addition #3 Part 2`)")
        md.append("")
        md.append("| Dataset | Regime | Macro-F1 | Macro-Prec | Macro-Rec | Macro-Spec | Macro-MCC | ECE (W) | Brier | Note |")
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for _, r in df_sr.iterrows():
            note_str = str(r.get("evaluation_note") or "")
            if note_str == "nan":
                note_str = ""
            md.append(
                f"| {r['dataset_display']} | {r['regime']} | {_fmt_pct(r['macro_f1'])} | {_fmt_pct(r['macro_precision'])} | "
                f"{_fmt_pct(r['macro_recall'])} | {_fmt_pct(r['macro_specificity'])} | {_fmt_dec(r['macro_mcc'])} | "
                f"{_fmt_dec(r['mean_ece_weighted'])} | {_fmt_dec(r['mean_brier'])} | {note_str} |"
            )
        md.append("")

    # Protocol B
    md.append("## 3. Protocol B: Fair Same-Partition In-Domain Benchmark & Regime-Aware Calibration")
    md.append("")
    md.append(
        f"Mean +/- std across {len(seeds)} random seeds (`{list(seeds)}`) using identical contract-grouped folds. Includes `MCC`, `Specificity`, `Balanced Accuracy`, and Regime-Aware Calibration comparison (`Raw`, `Isotonic`, `Platt / Logistic`, `Temperature Scaling`)."
    )
    md.append("")
    for task_id, grp in df_pb_sum.groupby("task_id", sort=False):
        md.append(f"### {grp['dataset_display'].iloc[0]} (`N={int(grp['n_samples'].iloc[0])}`, `{int(grp['n_folds'].iloc[0])}-Fold`)")
        md.append("")
        md.append("| Model / Calibration Regime | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | Spec (%) | Bal-Acc (%) | Macro-MCC | ECE (W) | Brier |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in grp.iterrows():
            md.append(
                f"| {r['model']} | {r['macro_f1_mean']*100:.2f} +/- {r['macro_f1_std']*100:.2f} | "
                f"{r['macro_pr_auc_mean']*100:.2f} +/- {r['macro_pr_auc_std']*100:.2f} | "
                f"{r['macro_precision_mean']*100:.2f} +/- {r['macro_precision_std']*100:.2f} | "
                f"{r['macro_recall_mean']*100:.2f} +/- {r['macro_recall_std']*100:.2f} | "
                f"{r['macro_specificity_mean']*100:.2f} +/- {r['macro_specificity_std']*100:.2f} | "
                f"{r['macro_balanced_accuracy_mean']*100:.2f} +/- {r['macro_balanced_accuracy_std']*100:.2f} | "
                f"{r['macro_mcc_mean']:.4f} +/- {r['macro_mcc_std']:.4f} | "
                f"{r['mean_ece_weighted_mean']:.4f} +/- {r['mean_ece_weighted_std']:.4f} | "
                f"{r['mean_brier_mean']:.4f} +/- {r['mean_brier_std']:.4f} |"
            )
        md.append("")

    fewshot_csv = out_dir / "few_shot_adaptation_curve.csv"
    if fewshot_csv.exists():
        df_fs = pd.read_csv(fewshot_csv)
        md.append("### 3.1 Target-Domain Few-Shot Adaptation Curve (`k in {0, 20, 50, 100}`, `Addition #3 Part 3`)")
        md.append("")
        md.append("| Dataset | Support `k` | Macro-F1 (%) | PR-AUC (%) | Macro-MCC | ECE (W) | Brier |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in df_fs.iterrows():
            md.append(
                f"| {r['dataset_display']} | {int(r['k_shots'])} | "
                f"{r['macro_f1_mean']*100:.2f} +/- {r['macro_f1_std']*100:.2f} | "
                f"{r['macro_pr_auc_mean']*100:.2f} +/- {r['macro_pr_auc_std']*100:.2f} | "
                f"{r['macro_mcc_mean']:.4f} +/- {r['macro_mcc_std']:.4f} | "
                f"{r['mean_ece_weighted_mean']:.4f} +/- {r['mean_ece_weighted_std']:.4f} | "
                f"{r['mean_brier_mean']:.4f} |"
            )
        md.append("")

    # Slither SmartBugs Section (supports @evaluator's slither_smartbugs_baseline.json schema)
    if slither_summary is not None:
        m_all = slither_summary["metrics_all_143"]
        macro_all = m_all.get("macro", m_all)
        m_ok = slither_summary.get("metrics_compiled_only") or slither_summary.get("metrics_analyzed_only") or {}
        macro_ok = m_ok.get("macro", m_ok)
        lat = slither_summary.get("latency_succeeded_single_run") or slither_summary.get("latency_stats") or {}
        n_ok = int(slither_summary.get("n_succeeded", slither_summary.get("n_analyzed_success", 0)))
        n_tot = int(slither_summary.get("n_total", 143))
        ok_pct = float(slither_summary.get("success_rate_pct", slither_summary.get("analyze_success_rate_pct", 0.0)))
        n_fail = int(slither_summary.get("n_failed", n_tot - n_ok))
        n_to = int(slither_summary.get("n_timeouts", 0))
        med_ms = float(lat.get("median_ms", lat.get("median_p50_ms_all", 0.0)))
        mean_ms = float(lat.get("mean_ms", lat.get("mean_ms_all", 0.0)))
        std_ms = float(lat.get("std_ms", 0.0))
        p95_ms = float(lat.get("p95_ms", lat.get("p95_ms_all", 0.0)))
        p99_ms = float(lat.get("p99_ms", lat.get("p99_ms_all", 0.0)))

        md.append("## 4. Isolated Local Slither Static-Analysis Baseline on SmartBugs-Curated (`N=143`)")
        md.append("")
        md.append(
            "- **Tool & Isolation:** Trail of Bits `slither` (`0.11.6`) executed in an isolated venv via subprocess with per-contract `~/.solcx/solc-v*/solc.exe` (30s timeout), keeping the runtime `web3==8.0.0` environment untouched."
        )
        md.append(
            f"- **Execution Audit:** **{n_ok} / {n_tot} ({ok_pct:.1f}%)** contracts succeeded (`n_failed={n_fail}`, `n_timeouts={n_to}`)."
        )
        md.append(
            f"- **Wall-Clock Latency (`n={n_ok}` succeeded):** Mean = `{mean_ms:.1f} +/- {std_ms:.1f} ms` | Median (`p50`) = **`{med_ms:.1f} ms`** | `p95 = {p95_ms:.1f} ms` | `p99 = {p99_ms:.1f} ms` (vs. CAL-CSNet ML-only median `{ml_med_latency_ms:.3f} ms`)."
        )
        md.append(
            f"- **Aggregate Scores (`All {n_tot}`):** `Macro-F1 = {macro_all['macro_f1']*100:.2f}%`, `Micro-F1 = {macro_all.get('micro_f1', 0.0)*100:.2f}%`, `Macro-Prec = {macro_all['macro_precision']*100:.2f}%`, `Macro-Rec = {macro_all['macro_recall']*100:.2f}%`, `Macro-MCC = {macro_all['macro_mcc']:.4f}`"
            + (
                f" (`Compiled-Only n={n_ok}`: `Macro-F1 = {macro_ok['macro_f1']*100:.2f}%`, `Macro-MCC = {macro_ok['macro_mcc']:.4f}`)."
                if macro_ok
                else "."
            )
        )
        md.append("")
        md.append("| DASP Class | Pos / Neg | TP / FP / FN | Prec (%) | Rec (%) | F1 (%) | MCC | Mapped Slither Detectors |")
        md.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |")
        pc_obj = m_all["per_class"]
        pc_items = (
            [(k, v) for k, v in pc_obj.items()]
            if isinstance(pc_obj, dict)
            else [(r["class_name"], r) for r in pc_obj]
        )
        det_map = slither_summary.get("detector_to_dasp_mapping", SLITHER_TO_DASP)
        for cname, pc in pc_items:
            n_cov_c = int(pc.get("n_covered", n_tot))
            n_pos_c = int(pc.get("positives", pc.get("n_pos", 0)))
            n_neg_c = int(pc.get("n_neg", n_cov_c - n_pos_c))
            dets = ", ".join(det_map.get(cname, ())) or "(None in Slither)"
            md.append(
                f"| {cname} | {n_pos_c} / {n_neg_c} | {int(pc['tp'])} / {int(pc['fp'])} / {int(pc.get('fn', 0))} | "
                f"{pc['precision']*100:.2f}% | {pc['recall']*100:.2f}% | "
                f"{pc['f1']*100:.2f}% | {pc['mcc']:.4f} | `{dets}` |"
            )
        md.append("")

    pareto_csv = out_dir / "hybrid_oracle_pareto.csv"
    if pareto_csv.exists():
        df_pr = pd.read_csv(pareto_csv)
        md.append("### 4.1 Hybrid `CAL-CSNet -> Slither` Oracle Pareto Frontier (`SmartBugs-Curated`, `Addition #2`)")
        md.append("")
        md.append("| Policy | `delta` | Esc. Contracts (%) | Mean Latency (ms, Formula) | Macro-F1 (%) | Macro-Prec (%) | Macro-Rec (%) | Macro-MCC |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in df_pr.iterrows():
            d_str = _fmt_delta_val(r["delta"])
            md.append(
                f"| `{r['policy']}` | {d_str} | {r['escalation_rate_contract_pct_mean']:.1f}% | "
                f"{r['mean_formula_latency_ms_mean']:.1f} | "
                f"{r['macro_f1_mean']*100:.2f} +/- {r['macro_f1_std']*100:.2f} | "
                f"{r['macro_precision_mean']*100:.2f}% | {r['macro_recall_mean']*100:.2f}% | "
                f"{r['macro_mcc_mean']:.4f} |"
            )
        md.append("")

    # Stage 5a Gas & Stage 5b Latency Integration
    gas_csv = out_dir / "gas_benchmark_results.csv"
    lat_csv = out_dir / "latency_benchmark_results.csv"
    if gas_csv.exists() or lat_csv.exists():
        md.append("## 5. On-Chain Py-EVM Gas Overhead & End-to-End Inference Latency (Stage 5)")
        md.append("")
    if gas_csv.exists():
        gdf = pd.read_csv(gas_csv)
        md.append("### 5.1 Py-EVM Deployment, Revert & DeFi Composability Gas (`solc 0.8.20`, `$2,500/ETH` Reference)")
        md.append("")
        md.append("| Section | Benchmark | Tier | Bytes | Gas Used | Delta Gas | Overhead (%) | USD @ 10/30/100 Gwei |")
        md.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |")
        for _, r in gdf.iterrows():
            cbytes = f"{int(r['creation_bytes'])}" if pd.notna(r["creation_bytes"]) and r["creation_bytes"] > 0 else "--"
            dgas = f"{int(r['delta_gas']):+,}" if pd.notna(r["delta_gas"]) else "--"
            ovh = f"{r['overhead_pct']:+.2f}%" if pd.notna(r["overhead_pct"]) else "--"
            usd_str = f"${r['usd_10gwei']:.2f} / ${r['usd_30gwei']:.2f} / ${r['usd_100gwei']:.2f}"
            md.append(
                f"| {r['section']} | {r['benchmark']} | {r['tier']} | {cbytes} | "
                f"{int(r['gas_used']):,} | {dgas} | {ovh} | {usd_str} |"
            )
        md.append("")
    if lat_csv.exists():
        ldf = pd.read_csv(lat_csv)
        md.append("### 5.2 Per-Stage Steady-State Latency Across External Corpus (`N=991` Warm Off-Chain, `N=50` Py-EVM)")
        md.append("")
        md.append("| Stage | N | Median (ms) | Mean +/- Std (ms) | p95 (ms) | p99 (ms) |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for _, r in ldf.iterrows():
            md.append(
                f"| {r['stage']} | {int(r['n'])} | {r['median_ms']:.3f} | "
                f"{r['mean_ms']:.3f} +/- {r['std_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} |"
            )
        md.append("")
    if df_conc is not None:
        md.append("### 5.3 Cloud Concurrency & Throughput Stress (`C in {1, 4, 8, 16}`, `0%` Error Rate)")
        md.append("")
        md.append("| Regime | Clients (`C`) | Requests (`N`) | Errors | Throughput (`contracts/s`) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Peak RSS (MB) |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in df_conc.iterrows():
            md.append(
                f"| {r['regime']} | {int(r['concurrency'])} | {int(r['requests'])} | {int(r['errors'])} ({r['error_rate_pct']:.1f}%) | "
                f"{r['throughput_contracts_per_sec']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['peak_rss_mb']:.2f} |"
            )
        md.append("")
    if evasion_data is not None:
        ev_sum = evasion_data.get("summary") or []
        has_sel = any("selective_block_rate_pct" in r for r in ev_sum)
        md.append(f"### 5.4 Blind Spot A1: Adversarial Semantics-Preserving Evasion Robustness (`N={int(evasion_data['corpus_size'])}` Contracts)")
        md.append("")
        if has_sel:
            md.append("| Transform | Compiled | CAL Block / Evasion | Selective Uncertainty-Band Esc. Block / Evasion | Full 2-Tier (`OR`) Block / Evasion |")
            md.append("| :--- | :---: | ---: | ---: | ---: |")
            for r in ev_sum:
                md.append(
                    f"| `{r['transform']}` | {int(r['compiled_ok'])}/{int(r['contracts_tested'])} | "
                    f"{r['cal_block_rate_pct']:.2f}% / {r['cal_evasion_rate_pct']:.2f}% ({int(r['cal_evaded_count'])}/{int(r['cal_initially_blocked'])}) | "
                    f"({r['selective_slither_rate_pct']:.1f}% Slither) {r['selective_block_rate_pct']:.2f}% / {r['selective_evasion_rate_pct']:.2f}% ({int(r['selective_evaded_count'])}/{int(r['selective_initially_blocked'])}) | "
                    f"{r['hybrid_block_rate_pct']:.2f}% / {r['hybrid_evasion_rate_pct']:.2f}% ({int(r['hybrid_evaded_count'])}/{int(r['hybrid_initially_blocked'])}) |"
                )
            md.append("")
            md.append(
                "- **Selective Uncertainty-Band Trigger Rule:** Calls isolated Slither when `tier == \"MANUAL_REVIEW\"` (`max_ratio >= 0.70`) or `tier == \"ALLOW\"` with `max_ratio >= 0.50` or `min_tau_dist <= 0.15`."
            )
        else:
            md.append("| Transform | Compiled | CAL-CSNet Block (%) | CAL-CSNet Evasion (%) | Hybrid Block (%) | Hybrid Evasion (%) |")
            md.append("| :--- | :---: | ---: | ---: | ---: | ---: |")
            for r in ev_sum:
                md.append(
                    f"| `{r['transform']}` | {int(r['compiled_ok'])}/{int(r['contracts_tested'])} | "
                    f"{r['cal_block_rate_pct']:.2f}% | {r['cal_evasion_rate_pct']:.2f}% ({int(r['cal_evaded_count'])}/{int(r['cal_initially_blocked'])}) | "
                    f"{r['hybrid_block_rate_pct']:.2f}% | {r['hybrid_evasion_rate_pct']:.2f}% ({int(r['hybrid_evaded_count'])}/{int(r['hybrid_initially_blocked'])}) |"
                )
        md.append("")

    # Prior Work Contextual Literature
    md.append("## 6. Contextual Literature Comparison (`Comparable_Same_Split = False`)")
    md.append("")
    md.append(
        "> **CRITICAL METHODOLOGICAL BOUNDARY:** **Comparable_Same_Split = False** for all four prior works below. CPGNet (Liang et al., 2026), TMF-Net (Wang et al., *Information Fusion* 2025), DA-GNN (Zhen et al., *Computer Networks* 2024; 2022 lineage), and WIDENNet (Osei et al., *Sci. Comput. Program.* 2024; 2023 lineage) do not release public pre-trained checkpoints or reproducible Python 3.12 training code, and their published numbers were measured on isolated binary ESC/VSC tasks rather than our multi-label 210-D SmartBugs/SolidiFI/DIVE partitions."
    )
    md.append("")
    md.append("| Method | Verified Citation | Evaluation Corpus & Scope | Reentrancy F1 (%) | Time Manipulation F1 (%) | Comparable Same Split? |")
    md.append("| :--- | :--- | :--- | ---: | ---: | :---: |")
    for p in PRIOR_WORK_LITERATURE:
        md.append(
            f"| {p['Model']} | {p['Authors_Citation']} | {p['Evaluation_Dataset']} | "
            f"{p['Reentrancy_F1_pct']:.2f}% | {p['Time_Manipulation_F1_pct']:.2f}% | **No (`Comparable_Same_Split = False`)** |"
        )
    for tid, tlabel in [("smartbugs_curated", "SmartBugs-Curated (8-class Protocol B)"), ("solidifi_benchmark", "SolidiFI-Benchmark (6-class GroupCV Protocol B)")]:
        sub_c = df_pb_cls[(df_pb_cls["task_id"] == tid) & (df_pb_cls["model"] == "CAL-CSNet (Platt, tau*)")]
        if sub_c.empty:
            sub_c = df_pb_cls[(df_pb_cls["task_id"] == tid) & (df_pb_cls["model"] == "CAL-CSNet (Proposed, Isotonic + tau*)")]
        reent_vals = sub_c[sub_c["class_name"] == "Reentrancy"]["f1"]
        time_vals = sub_c[sub_c["class_name"] == "Time_Manipulation"]["f1"]
        md.append(
            f"| **CAL-CSNet (Platt, tau*)** | Ours (210-D Controlled CV) | {tlabel} | "
            f"{reent_vals.mean()*100:.2f} +/- {reent_vals.std(ddof=0)*100:.2f}% | "
            f"{time_vals.mean()*100:.2f} +/- {time_vals.std(ddof=0)*100:.2f}% | **Yes (Controlled In-Domain)** |"
        )
    md.append("")

    # Section 7: Follow-Up Diagnostic & Hardening Experiments (Exp 1 - Exp 5)
    if any(x is not None for x in (exp1_data, exp2_data, exp3_data, exp4_data, exp5_data)):
        md.append("## 7. Diagnostic & Hardening Experiments (`Exp 1 - Exp 5`)")
        md.append("")

    if exp1_data is not None:
        md.append("### 7.1 Exp 1: >=2-Tool Consensus Training & Zero-Shot Transfer (`cal_csnet_consensus2_ondevice.pkl`)")
        md.append("")
        fstats = exp1_data.get("dive_label_filtering_stats") or []
        tot_orig_7 = sum(int(r["n_pos_original"]) for r in fstats if r.get("included_in_consensus_7"))
        tot_cons_7 = sum(int(r["n_pos_ge2_filtered"]) for r in fstats if r.get("included_in_consensus_7"))
        md.append(
            f"- **7-Class `Y^(>=2)` Reconstruction:** Retained **{tot_cons_7:,} / {tot_orig_7:,}** positives across the 7 multi-tool DASP classes (`Front_Running` `606 -> 0` excluded since only Mythril covers it)."
        )
        md.append("")
        md.append("| Benchmark | Model | Cls | Macro-F1 | Prec | Rec | Spec | MCC | PR-AUC | ECE(W) | Brier | `Access_Ctrl` Spec | `Reentrancy` Spec |")
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, binfo in (exp1_data.get("benchmarks") or {}).items():
            for mkey, mlabel in [("standard_a1b_7cls", "Standard_DIVE_A1b_7cls"), ("consensus2_a1b_7cls", "Consensus2_A1b_7cls")]:
                m = binfo.get(mkey)
                if not m:
                    continue
                pc = m.get("per_class") or {}
                ac_s = f"{pc['Access_Control']['specificity']*100:.2f}%" if pc.get("Access_Control", {}).get("two_class_valid") else "N/A"
                re_s = f"{pc['Reentrancy']['specificity']*100:.2f}%" if pc.get("Reentrancy", {}).get("two_class_valid") else "N/A"
                md.append(
                    f"| {binfo['display_name']} | {mlabel} | {int(m['n_evaluated_classes'])} | "
                    f"{m['macro_f1']*100:.2f}% | {m['macro_precision']*100:.2f}% | {m['macro_recall']*100:.2f}% | "
                    f"{m['macro_specificity']*100:.2f}% | {m['macro_mcc']:.4f} | {m['macro_pr_auc']*100:.2f}% | "
                    f"{m['ece_weighted']:.4f} | {m['brier_score']:.4f} | {ac_s} | {re_s} |"
                )
        md.append("")
        md.append(
            "- **Sparsity Trade-Off & Dawid-Skene Motivation:** On `SmartBugs-Curated` (7-cls), `>=2`-tool consensus lifts Specificity (`67.86% -> 88.97%`), Precision (`20.02% -> 23.87%`), MCC (`0.1230 -> 0.1636`), PR-AUC (`26.76% -> 29.06%`), and `ECE(W)` (`0.2736 -> 0.1470`) while trading Macro-Recall (`49.84% -> 30.13%`) and Macro-F1 (`26.82% -> 23.40%`). On `VeriSmart Arithmetic`, consensus Recall drops `37.60% -> 0.41%` because `VeriSmart_3` supplies **`40.61%`** (`3,875/9,542`) of DIVE `Arithmetic` positives at only **`26.90%`** tool coverage (`dive_label_noise_audit.md`), motivating coverage-weighted **Dawid-Skene / Snorkel** latent-label aggregation rather than naive unweighted intersection."
        )
        md.append("")

    if exp2_data is not None:
        meta2 = exp2_data.get("metadata") or {}
        macro_mod = exp2_data.get("macro_modality_attribution_shares_pct") or {}
        md.append("### 7.2 Exp 2: Exact Native TreeSHAP Attribution & `ProductionTreasury_Hardened.sol` Forensics")
        md.append("")
        md.append(
            f"- **Exact Additivity (Max Error):** `{meta2.get('treeshap_additivity_max_error_dive', 0.0):.2e}` (DIVE `n={int(meta2.get('n_dive_test', 4466)):,}`), "
            f"`{meta2.get('treeshap_additivity_max_error_treasury', 0.0):.2e}` (`ProductionTreasury_Hardened.sol`); "
            f"**Macro Modality Share:** Bytecode/Opcodes `{macro_mod.get('Bytecode/Opcodes (163)', 0.0):.2f}%`, Source/AST `{macro_mod.get('Source/AST (30)', 0.0):.2f}%`, "
            f"ABI `{macro_mod.get('ABI (15)', 0.0):.2f}%`, Compiler/Opt `{macro_mod.get('Compiler/Opt (2)', 0.0):.2f}%`."
        )
        md.append("")
        md.append("| DASP Class | Compiler/Opt (2) | Source/AST (30) | ABI (15) | Bytecode/Opcodes (163) | Top-1 SHAP Driver (`Mean |phi|`) |")
        md.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
        top10_map = exp2_data.get("per_class_top10_drivers") or {}
        for cname, sh in (exp2_data.get("modality_attribution_shares_pct") or {}).items():
            d0 = (top10_map.get(cname) or [{}])[0]
            top_s = f"`{d0.get('feature', '')}` ({d0.get('mean_abs_shap', 0.0):.4f}, {d0.get('share_of_total_abs_shap_pct', 0.0):.2f}%)" if d0 else "--"
            md.append(
                f"| {cname} | {sh.get('Compiler/Opt (2)', 0.0):.2f}% | {sh.get('Source/AST (30)', 0.0):.2f}% | "
                f"{sh.get('ABI (15)', 0.0):.2f}% | {sh.get('Bytecode/Opcodes (163)', 0.0):.2f}% | {top_s} |"
            )
        tf = exp2_data.get("production_treasury_hardened_forensics") or {}
        if tf:
            md.append("")
            md.append(
                f"- **`ProductionTreasury_Hardened.sol` (`solc {tf.get('solc_version', '0.8.20')}`, `nSLOC={tf.get('nSLOC')}`, `opcodes={tf.get('noOfOpcodes')}`, Flagged=`{tf.get('flagged_classes')}`):**"
            )
            for fc in ("Access_Control", "Unchecked_Low_Level_Calls"):
                finfo = (tf.get("per_class") or {}).get(fc)
                if finfo:
                    drv_s = ", ".join(
                        f"`{d['feature']}` ({d['shap_phi']:+.4f})"
                        for d in (finfo.get("top5_abs_drivers") or [])[:4]
                    )
                    md.append(
                        f"  - `{fc}`: `p_platt={finfo['p_platt']:.4f}` (`tau*={finfo['tau_star']:.3f}`) -> {drv_s}"
                    )
        md.append("")

    if exp3_data is not None:
        md.append("### 7.3 Exp 3: Protocol B Unweighted (`A1b`) vs. Cost-Sensitive (`A4b`) Regime Parity")
        md.append("")
        md.append("| Dataset | Family | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | A1b MCC | A4b MCC | A1b ECE(W) | A4b ECE(W) | Winner |")
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for r in exp3_data.get("dataset_parity") or []:
            ds_s = {"smartbugs_curated": "SmartBugs (143)", "solidifi_benchmark": "SolidiFI (400)", "verismart_arithmetic": "VeriSmart (300)"}.get(r["task_id"], r["task_id"])
            md.append(
                f"| {ds_s} | {r['model_family']} | {r['a1b_f1_mean']*100:.2f} +/- {r['a1b_f1_std']*100:.2f} | "
                f"{r['a4b_f1_mean']*100:.2f} +/- {r['a4b_f1_std']*100:.2f} | {r['delta_f1']*100:+.2f} pts | "
                f"{r['a1b_pr_auc_mean']*100:.2f}% | {r['a4b_pr_auc_mean']*100:.2f}% | "
                f"{r['a1b_mcc_mean']:.4f} | {r['a4b_mcc_mean']:.4f} | {r['a1b_ece_mean']:.4f} | {r['a4b_ece_mean']:.4f} | **{r['f1_winner']}** |"
            )
        sb_strat = exp3_data.get("smartbugs_count_stratification") or []
        if sb_strat:
            md.append("")
            md.append("| SmartBugs Stratification Bucket | Classes | Mean Train Pos/Fold | A1b F1 (%) | A4b F1 (%) | Delta F1 | A1b PR-AUC | A4b PR-AUC | F1 Wins (A1b/A4b) |")
            md.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
            for b in sb_strat:
                if b.get("num_classes", 0) > 0:
                    md.append(
                        f"| {b['bucket']} | {int(b['num_classes'])} | {b['mean_train_pos_per_fold']:.2f} | "
                        f"{b['a1b_f1_mean']*100:.2f}% | {b['a4b_f1_mean']*100:.2f}% | {b['delta_f1_mean']*100:+.2f} pts | "
                        f"{b['a1b_pr_auc_mean']*100:.2f}% | {b['a4b_pr_auc_mean']*100:.2f}% | {int(b['a1b_f1_wins'])} / {int(b['a4b_f1_wins'])} |"
                    )
        md.append("")

    if exp4_data is not None:
        md.append("### 7.4 Exp 4: 10-Bin Reliability, Selective Risk-Coverage & Epistemic OOD Detection")
        md.append("")
        rs4 = exp4_data.get("reliability_summary") or {}
        if rs4:
            md.append("| Calibration Regime (`n=4,466`) | Macro ECE(W) | Macro ECE(U) | Overall Pooled ECE(W) | Brier |")
            md.append("| :--- | ---: | ---: | ---: | ---: |")
            for rname, rv in rs4.items():
                md.append(
                    f"| {rname} | {rv['macro_ece_weighted']:.4f} | {rv['macro_ece_unweighted']:.4f} | "
                    f"{rv['overall_pooled_ece_weighted']:.4f} | {rv['brier']:.4f} |"
                )
            md.append("")
        rc_mm = (exp4_data.get("selective_prediction_risk_coverage") or {}).get("min_margin") or []
        if rc_mm:
            md.append("| Selective Coverage (Min-Margin) | Retained `N` | Routed `MANUAL_REVIEW` | Macro-F1 (%) | Hamming Error | Exact Match (%) | Brier |")
            md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for rr in rc_mm:
                md.append(
                    f"| {int(rr['target_coverage_pct'])}% | {int(rr['n_retained']):,} | {int(rr['n_routed_manual_review']):,} | "
                    f"{rr['macro_f1']*100:.2f}% | {rr['hamming_error']:.4f} | {rr['exact_match_ratio']*100:.2f}% | {rr['brier']:.4f} |"
                )
            md.append("")
        ood_rows = exp4_data.get("ensemble_disagreement_ood") or []
        if ood_rows:
            md.append("| ID vs. OOD Disagreement (`sigma(x)`) Comparison | ID Mean +/- Std (Med) `sigma` | OOD Mean +/- Std (Med) `sigma` | Ratio | OOD AUROC | OOD AUPRC |")
            md.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for oo in ood_rows:
                id_s = (
                    f"{oo['id_mean_sigma']:.4f} +/- {oo['id_std_sigma']:.4f} ({oo['id_median_sigma']:.4f})"
                    if "id_std_sigma" in oo
                    else f"{oo['id_mean_sigma']:.4f} ({oo['id_median_sigma']:.4f})"
                )
                ood_s = (
                    f"{oo['ood_mean_sigma']:.4f} +/- {oo['ood_std_sigma']:.4f} ({oo['ood_median_sigma']:.4f})"
                    if "ood_std_sigma" in oo
                    else f"{oo['ood_mean_sigma']:.4f} ({oo['ood_median_sigma']:.4f})"
                )
                md.append(
                    f"| {oo['comparison']} | {id_s} | {ood_s} | {oo['sigma_ratio_mean']:.2f}x | "
                    f"**{oo['ood_auroc']:.4f}** | **{oo['ood_auprc']:.4f}** |"
                )
            md.append("")

    if exp5_data is not None:
        r_list = exp5_data.get("summary") or []
        ml_only_r = [r for r in r_list if not str(r.get("regime", "")).startswith("Regime 4")]
        r4_list = [r for r in r_list if str(r.get("regime", "")).startswith("Regime 4")]
        md.append(
            f"### 7.5 Exp 5: Benign Hardened-Contract Admission Audit (`N = {int(exp5_data.get('n_contracts', 20))}` `0.8.20` Contracts, `0/{int(exp5_data.get('n_contracts', 20))}` Slither H/M)"
        )
        md.append("")
        md.append("#### ML-Only Zero-Circularity Admission Progression (Regimes 1-3)")
        md.append("")
        md.append("| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in ml_only_r:
            nt = int(r["n_contracts"])
            md.append(
                f"| **{r['regime']}** | {int(r['allow_count'])}/{nt} | **{r['allow_rate_pct']:.1f}%** | "
                f"{int(r['manual_review_count'])}/{nt} | {r['manual_review_rate_pct']:.1f}% | "
                f"{int(r['block_fp_count'])}/{nt} | **{r['block_fp_rate_pct']:.1f}%** | {r['notes']} |"
            )
        md.append("")
        if r4_list:
            md.append("#### Syntactic Second-Stage Confirmation Upper Bound (Regime 4)")
            md.append("")
            md.append("| Regime | ALLOW (`n`) | Admission Rate | MANUAL_REVIEW (`n`) | Escalation Rate | False-Positive BLOCK (`n`) | FP Block Rate | Notes |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---|")
            for r in r4_list:
                nt = int(r["n_contracts"])
                md.append(
                    f"| **{r['regime']}** | {int(r['allow_count'])}/{nt} | **{r['allow_rate_pct']:.1f}%** | "
                    f"{int(r['manual_review_count'])}/{nt} | {r['manual_review_rate_pct']:.1f}% | "
                    f"{int(r['block_fp_count'])}/{nt} | **{r['block_fp_rate_pct']:.1f}%** | {r['notes']} |"
                )
            md.append("")
            md.append(
                "- **Syntactic Scope Guard:** `0/20` FP block reflects the Slither-clean ground-truth audit of this suite and acts as an upper bound; in production, Slither confirmation must be restricted to Slither-supported syntactic classes (`Reentrancy`, `Unchecked_Low_Level_Calls`, `Access_Control`, `Time_Manipulation`) rather than overriding semantic ML verdicts on `Arithmetic` or `Front_Running`."
            )
            md.append("")

    (out_dir / "CROSS_DATASET_BENCHMARK_REPORT.md").write_text("\n".join(md), encoding="utf-8")

    # 2. LaTeX Tables
    tex: List[str] = []
    tex.append("% Auto-generated by bc project/benchmarks/run_cross_dataset_eval.py (210-D Clean Schema)")
    tex.append("% Compatible with IEEEtran / booktabs")
    tex.append("")

    # Table 0a & 0b: DIVE 210-D Main Test & Asymmetric Bayes Cost Curves
    if dive_data is not None and dive_data.get("main_test_baselines"):
        mt = dive_data["main_test_baselines"]
        tex.append("% --- Table 0a: DIVE 210-D Held-Out Test Main Comparison (n = 4,466) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{DIVE 210-D Leakage-Free Held-Out Test ($n=4,466$, Canonical Platt vs.\\ Matched Controls \\& Baselines)}")
        tex.append("\\label{tab:dive_210_main}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Model / Calibration} & \\textbf{Ma-F1 (\\%)} & \\textbf{PR-AUC (\\%)} & \\textbf{Prec (\\%)} & \\textbf{Rec (\\%)} & \\textbf{MCC} & \\textbf{EM (\\%)} & \\textbf{Ham.} & \\textbf{ECE (W)} & \\textbf{Brier} \\\\")
        tex.append("\\midrule")
        for m_key, mv in mt.items():
            m_tex = str(m_key).replace("_", " ").replace("tau*", "$\\tau^*$").replace("tau=0.5", "$\\tau=0.5$")
            is_canon = m_key == "CAL-CSNet (210-D, Platt)"
            f1_s = f"{mv['macro_f1']*100:.2f}\\%"
            if is_canon:
                m_tex = f"\\textbf{{{m_tex}}}"
                f1_s = f"\\textbf{{{f1_s}}}"
            tex.append(
                f"{m_tex} & {f1_s} & {mv['macro_pr_auc']*100:.2f}\\% & "
                f"{mv['macro_precision']*100:.2f}\\% & {mv['macro_recall']*100:.2f}\\% & "
                f"{mv['macro_mcc']:.4f} & {mv['exact_match_ratio']*100:.2f}\\% & "
                f"{mv['hamming_loss']:.4f} & {mv['ece_weighted']:.4f} & {mv['brier_score']:.4f} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

        bayes_rows = dive_data.get("asymmetric_bayes_cost_curves") or []
        if bayes_rows:
            tex.append("% --- Table 0b: Asymmetric Bayes Cost Curves ---")
            tex.append("\\begin{table}[t]")
            tex.append("\\centering")
            tex.append("\\caption{Asymmetric Bayes Cost Curves ($\\tau^*(\\lambda) = 1/(1+\\lambda)$, $\\text{maxRisk} = \\lfloor 1000/(1+\\lambda)\\rfloor$) on DIVE Test ($n=4,466$)}")
            tex.append("\\label{tab:bayes_cost_curves}")
            tex.append("\\resizebox{0.96\\textwidth}{!}{%")
            tex.append("\\begin{tabular}{ccclccccc}")
            tex.append("\\toprule")
            tex.append("$\\lambda$ & $\\tau^*(\\lambda)$ & \\textbf{maxRisk} & \\textbf{Regime} & $L_\\lambda$ & \\textbf{Ma-F1 (\\%)} & \\textbf{Ma-Rec (\\%)} & \\textbf{Ma-Prec (\\%)} & \\textbf{Flag (\\%)} \\\\")
            tex.append("\\midrule")
            for br in bayes_rows:
                r_tex = str(br["regime"]).replace("_", "\\_")
                tex.append(
                    f"{int(br['lambda'])} & {br['tau_bayes']:.3f} & {int(br['guardian_max_risk'])} & {r_tex} & "
                    f"{br['expected_bayes_loss']:.4f} & {br['macro_f1']*100:.2f}\\% & {br['macro_recall']*100:.2f}\\% & "
                    f"{br['macro_precision']*100:.2f}\\% & {br['flag_rate']*100:.2f}\\% \\\\"
                )
            tex.append("\\bottomrule")
            tex.append("\\end{tabular}%")
            tex.append("}")
            tex.append("\\end{table}")
            tex.append("")

    # Table 0c: Blind Spot A4 Label Noise Audit
    if noise_data is not None:
        npc = noise_data["per_class"]
        ngs = noise_data["global_summary"]
        tex.append("% --- Table 0c: Blind Spot A4 DIVE Silver-Standard Label Noise Audit ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{DIVE Silver-Standard Label Noise \\& Multi-Tool Consensus Audit ($N=22,330$ Unique Contracts, Single-Tool $Y=1$ Share $= 65.91\\%$)}")
        tex.append("\\label{tab:dive_label_noise}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{DASP Class} & \\textbf{DIVE Pos (\\%)} & \\textbf{SB Pos (\\%)} & \\textbf{1-Tool $Y=1$ (\\%)} & \\textbf{$\\ge 2$-Tool (\\%)} & \\textbf{Mean Cohen $\\kappa$} & \\textbf{Fleiss $\\kappa$} & \\textbf{Kripp. $\\alpha$} \\\\")
        tex.append("\\midrule")
        for cname, cinfo in npc.items():
            c_tex = cname.replace("_", "\\_")
            cb = cinfo["consensus_y1_breakdown"]
            ir = cinfo["inter_rater_reliability"]
            sb_s = f"{cinfo['smartbugs_positive_rate_pct']:.2f}\\%" if cinfo["smartbugs_positive_rate_pct"] is not None else "--"
            ck_s = f"{ir['mean_pairwise_cohen_kappa']:.4f}" if ir["mean_pairwise_cohen_kappa"] is not None else "--"
            fk_s = f"{ir['fleiss_kappa_complete_subset']['fleiss_kappa']:.4f}" if ir["fleiss_kappa_complete_subset"] else "--"
            ka_s = f"{ir['krippendorff_alpha_nominal']['krippendorff_alpha']:.4f}" if ir["krippendorff_alpha_nominal"] else "--"
            tex.append(
                f"{c_tex} & {cinfo['dive_positive_rate_pct']:.2f}\\% & {sb_s} & "
                f"{cb['single_tool_only_pct']:.2f}\\% & {cb['multi_tool_consensus_pct']:.2f}\\% & "
                f"{ck_s} & {fk_s} & {ka_s} \\\\"
            )
        tex.append("\\midrule")
        tex.append(
            f"\\textbf{{Macro / Aggregate}} & -- & -- & \\textbf{{{ngs['single_tool_only_y1_pct']:.2f}\\%}} & "
            f"{ngs['multi_tool_consensus_y1_pct']:.2f}\\% & {ngs['macro_mean_pairwise_cohen_kappa_7cls']:.4f} & "
            f"{ngs['macro_fleiss_kappa_7cls']:.4f} & {ngs['macro_krippendorff_alpha_7cls']:.4f} \\\\"
        )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table A1: Two-Class Zero-Shot
    tex.append("% --- Table A1: Protocol A Zero-Shot Cross-Dataset Generalization (Two-Class Covered Only) ---")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append(f"\\caption{{Zero-Shot Cross-Dataset Generalization of Clean {expected_dim}-D DIVE CAL-CSNet Over Two-Class Covered Subsets (0-Negative Classes Isolated in Table~\\ref{{tab:protocol_a_recall_only}})}}")
    tex.append("\\label{tab:protocol_a_zeroshot}")
    tex.append("\\resizebox{\\textwidth}{!}{%")
    tex.append("\\begin{tabular}{llcccccccccc}")
    tex.append("\\toprule")
    tex.append("\\textbf{Benchmark} & \\textbf{Mode} & \\textbf{2-Cls} & \\textbf{Ma-F1} & \\textbf{Ma-Rec} & \\textbf{MCC} & \\textbf{PR-AUC} & \\textbf{Lift} & \\textbf{ROC-AUC} & \\textbf{ECE} & \\textbf{Brier} & \\textbf{Flag} \\\\")
    tex.append("\\midrule")
    for _, r in pa_all.iterrows():
        ds_tex = r["dataset_display"].replace("_", "\\_")
        tm_tex = r["threshold_mode"].replace("tau*_iso", "$\\tau_{\\text{iso}}^*$").replace("tau*", "$\\tau^*$").replace("tau=0.5", "$\\tau=0.5$")
        note_raw = str(r.get("evaluation_note") or "")
        note_tex = "\\textbf{[underpowered: $n_{\\text{neg}}\\le 3$]}" if "underpowered" in note_raw else "--"
        tex.append(
            f"{ds_tex} & {tm_tex} & {int(r['num_two_class'])}/{int(r['num_covered_classes'])} & "
            f"{_fmt_pct(r['macro_f1']).replace('%', '\\%')} & "
            f"{_fmt_pct(r['macro_recall']).replace('%', '\\%')} & "
            f"{_fmt_dec(r['macro_mcc'])} & "
            f"{_fmt_pct(r['macro_pr_auc']).replace('%', '\\%')} & "
            f"{_fmt_pct(r['macro_pr_auc_lift']).replace('%', '\\%')} & "
            f"{_fmt_pct(r['macro_roc_auc']).replace('%', '\\%')} & "
            f"{_fmt_dec(r['mean_ece_weighted'])} & {_fmt_dec(r['mean_brier'])} & {note_tex} \\\\"
        )
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}%")
    tex.append("}")
    tex.append("\\end{table}")
    tex.append("")

    # Table A2: Recall-Only Sensitivity
    tex.append("% --- Table A2: Protocol A Recall-Only Sensitivity (0-Negative Subsets) ---")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append("\\caption{Protocol A Recall-Only Sensitivity on Single-Class ($n_{\\text{neg}}=0$) Subsets (Precision/F1/AUC Undefined)}")
    tex.append("\\label{tab:protocol_a_recall_only}")
    tex.append("\\resizebox{0.92\\textwidth}{!}{%")
    tex.append("\\begin{tabular}{llcccccc}")
    tex.append("\\toprule")
    tex.append("\\textbf{Benchmark} & \\textbf{DASP Class} & \\textbf{Pos / Neg} & $\\tau^*$ & \\textbf{TP} & \\textbf{Sensitivity} & \\textbf{ECE (W)} & \\textbf{Brier} \\\\")
    tex.append("\\midrule")
    for _, r in ro_tau.iterrows():
        ds_tex = r["dataset_display"].replace("_", "\\_")
        c_tex = r["class_name"].replace("_", "\\_")
        tex.append(
            f"{ds_tex} & {c_tex} & {int(r['n_pos'])} / 0 & {r['threshold_used']:.3f} & "
            f"{int(r['tp'])} & {_fmt_pct(r['recall_sensitivity']).replace('%', '\\%')} & "
            f"{_fmt_dec(r['ece_weighted'])} & {_fmt_dec(r['brier'])} \\\\"
        )
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}%")
    tex.append("}")
    tex.append("\\end{table}")
    tex.append("")

    # Table A3: Saerens Prior-Shift Recalibration
    if saerens_csv.exists():
        df_sr = pd.read_csv(saerens_csv)
        df_sr_sub = df_sr[df_sr["dataset"].isin(["smartbugs_curated", "solidifi_benchmark", "verismart_benchmarks", "pooled_external"])]
        tex.append("% --- Table A3: Saerens Prior-Shift Recalibration (Addition #3 Part 2) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Closed-Form Saerens Prior-Shift Recalibration on Zero-Shot External Benchmarks}")
        tex.append("\\label{tab:saerens_prior_shift}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{llccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Benchmark} & \\textbf{Regime} & \\textbf{Ma-F1 (\\%)} & \\textbf{Ma-Prec (\\%)} & \\textbf{Ma-Spec (\\%)} & \\textbf{MCC} & \\textbf{ECE (W)} & \\textbf{Brier} \\\\")
        tex.append("\\midrule")
        for _, r in df_sr_sub.iterrows():
            ds_tex = str(r["dataset_display"]).replace("_", "\\_")
            reg_tex = str(r["regime"]).replace("_", "\\_").replace("tau*", "$\\tau^*$").replace("tau=0.5", "$\\tau=0.5$").replace("pi_t", "$\\pi_t$")
            tex.append(
                f"{ds_tex} & {reg_tex} & {_fmt_pct(r['macro_f1']).replace('%', '\\%')} & "
                f"{_fmt_pct(r['macro_precision']).replace('%', '\\%')} & "
                f"{_fmt_pct(r['macro_specificity']).replace('%', '\\%')} & "
                f"{_fmt_dec(r['macro_mcc'])} & {_fmt_dec(r['mean_ece_weighted'])} & {_fmt_dec(r['mean_brier'])} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table B: Protocol B Controlled In-Domain & Regime-Aware Calibration
    tex.append("% --- Table B: Protocol B Controlled In-Domain Benchmarks & Regime-Aware Calibration ---")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append(f"\\caption{{Fair Same-Partition In-Domain Benchmark ({expected_dim}-D Features, Mean $\\pm$ Std Across 3 Seeds, Grouped CV)}}")
    tex.append("\\label{tab:protocol_b_indomain}")
    tex.append("\\resizebox{\\textwidth}{!}{%")
    tex.append("\\begin{tabular}{llcccccccc}")
    tex.append("\\toprule")
    tex.append("\\textbf{Dataset} & \\textbf{Model / Calibration} & \\textbf{Ma-F1 (\\%)} & \\textbf{PR-AUC (\\%)} & \\textbf{Spec (\\%)} & \\textbf{BalAcc (\\%)} & \\textbf{MCC} & \\textbf{ECE} & \\textbf{Brier} \\\\")
    tex.append("\\midrule")
    for task_id, grp in df_pb_sum.groupby("task_id", sort=False):
        short_ds = {
            "smartbugs_curated": "SmartBugs (143)",
            "solidifi_benchmark": "SolidiFI (400)",
            "verismart_arithmetic": "VeriSmart Arith. (300)",
        }[task_id]
        for idx_r, (_, r) in enumerate(grp.iterrows()):
            m_tex = r["model"].replace("_", " ").replace("tau*", "$\\tau^*$").replace("tau=0.5", "$\\tau=0.5$")
            ds_col = short_ds if idx_r == 0 else ""
            is_hi = r["model"] == "CAL-CSNet (Platt, tau*)"
            f1_str = _fmt_pm_pct(r["macro_f1_mean"], r["macro_f1_std"])
            if is_hi:
                m_tex = f"\\textbf{{{m_tex}}}"
                f1_str = f"\\textbf{{{f1_str}}}"
            tex.append(
                f"{ds_col} & {m_tex} & {f1_str} & "
                f"{_fmt_pm_pct(r['macro_pr_auc_mean'], r['macro_pr_auc_std'])} & "
                f"{_fmt_pm_pct(r['macro_specificity_mean'], r['macro_specificity_std'])} & "
                f"{_fmt_pm_pct(r['macro_balanced_accuracy_mean'], r['macro_balanced_accuracy_std'])} & "
                f"{r['macro_mcc_mean']:.4f} & {r['mean_ece_weighted_mean']:.4f} & {r['mean_brier_mean']:.4f} \\\\"
            )
        tex.append("\\midrule")
    if tex[-1] == "\\midrule":
        tex.pop()
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}%")
    tex.append("}")
    tex.append("\\end{table}")
    tex.append("")

    # Table B2: Few-Shot Adaptation Curve
    if fewshot_csv.exists():
        df_fs = pd.read_csv(fewshot_csv)
        tex.append("% --- Table B2: Few-Shot Target-Domain Adaptation Curve (Addition #3 Part 3) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Target-Domain Few-Shot Adaptation Curve Across Grouped Splits (3 Seeds, $k \\in \\{0, 20, 50, 100\\}$)}")
        tex.append("\\label{tab:few_shot_curve}")
        tex.append("\\resizebox{0.94\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lrccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Dataset} & $k$ & \\textbf{Ma-F1 (\\%)} & \\textbf{PR-AUC (\\%)} & \\textbf{MCC} & \\textbf{ECE (W)} & \\textbf{Brier} \\\\")
        tex.append("\\midrule")
        for _, r in df_fs.iterrows():
            ds_tex = str(r["dataset_display"]).replace("_", "\\_")
            tex.append(
                f"{ds_tex} & {int(r['k_shots'])} & {_fmt_pm_pct(r['macro_f1_mean'], r['macro_f1_std'])} & "
                f"{_fmt_pm_pct(r['macro_pr_auc_mean'], r['macro_pr_auc_std'])} & "
                f"{r['macro_mcc_mean']:.4f} & {r['mean_ece_weighted_mean']:.4f} & {r['mean_brier_mean']:.4f} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table C: Contextual Literature Comparison
    tex.append("% --- Table C: Contextual Prior-Work Literature (Comparable_Same_Split = False) ---")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append("\\caption{Contextual Literature Comparison (\\textbf{Comparable\\_Same\\_Split = False}: Published Graph/Multimodal Models Evaluated on Isolated Binary ESC/VSC Tasks)}")
    tex.append("\\label{tab:prior_work_reconciliation}")
    tex.append("\\resizebox{\\textwidth}{!}{%")
    tex.append("\\begin{tabular}{lllccc}")
    tex.append("\\toprule")
    tex.append("\\textbf{Method} & \\textbf{Verified Citation} & \\textbf{Corpus \\& Task Scope} & \\textbf{Reentrancy F1} & \\textbf{Time Manip. F1} & \\textbf{Same Split?} \\\\")
    tex.append("\\midrule")
    for p in PRIOR_WORK_LITERATURE:
        cite_tex = p["Authors_Citation"].replace("&", "\\&")
        tex.append(
            f"{p['Model']} & {cite_tex} & {p['Evaluation_Dataset']} & "
            f"{p['Reentrancy_F1_pct']:.2f}\\% & {p['Time_Manipulation_F1_pct']:.2f}\\% & \\textbf{{No (Lit. Only)}} \\\\"
        )
    for tid, tlabel in [("smartbugs_curated", "SmartBugs-Curated (8-class, Ours)"), ("solidifi_benchmark", "SolidiFI (6-class GroupCV, Ours)")]:
        sub_c = df_pb_cls[(df_pb_cls["task_id"] == tid) & (df_pb_cls["model"] == "CAL-CSNet (Platt, tau*)")]
        if sub_c.empty:
            sub_c = df_pb_cls[(df_pb_cls["task_id"] == tid) & (df_pb_cls["model"] == "CAL-CSNet (Proposed, Isotonic + tau*)")]
        reent_vals = sub_c[sub_c["class_name"] == "Reentrancy"]["f1"]
        time_vals = sub_c[sub_c["class_name"] == "Time_Manipulation"]["f1"]
        tex.append(
            f"\\textbf{{CAL-CSNet (Platt, $\\tau^*$)}} & Ours (210-D Controlled CV) & {tlabel} & "
            f"{reent_vals.mean()*100:.2f} $\\pm$ {reent_vals.std(ddof=0)*100:.2f}\\% & "
            f"{time_vals.mean()*100:.2f} $\\pm$ {time_vals.std(ddof=0)*100:.2f}\\% & \\textbf{{Yes (Controlled)}} \\\\"
        )
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}%")
    tex.append("}")
    tex.append("\\end{table}")
    tex.append("")

    # Table D: Slither SmartBugs Baseline
    if slither_summary is not None:
        m_all = slither_summary["metrics_all_143"]
        macro_all = m_all.get("macro", m_all)
        lat = slither_summary.get("latency_succeeded_single_run") or slither_summary.get("latency_stats") or {}
        n_ok = int(slither_summary.get("n_succeeded", slither_summary.get("n_analyzed_success", 0)))
        n_tot = int(slither_summary.get("n_total", 143))
        med_ms = float(lat.get("median_ms", lat.get("median_p50_ms_all", 0.0)))

        tex.append("% --- Table D: Isolated Slither Static-Analysis Baseline on SmartBugs-Curated ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append(f"\\caption{{Isolated Slither Static-Analysis Baseline Across SmartBugs-Curated ($N={n_tot}$, {n_ok}/{n_tot} Analyzed, Median Latency {med_ms:.1f}~ms)}}")
        tex.append("\\label{tab:slither_smartbugs}")
        tex.append("\\resizebox{0.88\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{DASP Class} & \\textbf{Pos / Neg} & \\textbf{TP / FP / FN} & \\textbf{Prec (\\%)} & \\textbf{Rec (\\%)} & \\textbf{F1 (\\%)} & \\textbf{MCC} \\\\")
        tex.append("\\midrule")
        pc_obj = m_all["per_class"]
        pc_items = (
            [(k, v) for k, v in pc_obj.items()]
            if isinstance(pc_obj, dict)
            else [(r["class_name"], r) for r in pc_obj]
        )
        for cname, pc in pc_items:
            c_tex = cname.replace("_", "\\_")
            n_cov_c = int(pc.get("n_covered", n_tot))
            n_pos_c = int(pc.get("positives", pc.get("n_pos", 0)))
            n_neg_c = int(pc.get("n_neg", n_cov_c - n_pos_c))
            tex.append(
                f"{c_tex} & {n_pos_c} / {n_neg_c} & {int(pc['tp'])} / {int(pc['fp'])} / {int(pc.get('fn', 0))} & "
                f"{pc['precision']*100:.2f}\\% & {pc['recall']*100:.2f}\\% & {pc['f1']*100:.2f}\\% & {pc['mcc']:.4f} \\\\"
            )
        tex.append("\\midrule")
        tex.append(
            f"\\textbf{{Macro Average (All {n_tot})}} & -- & -- & {macro_all['macro_precision']*100:.2f}\\% & "
            f"{macro_all['macro_recall']*100:.2f}\\% & "
            f"\\textbf{{{macro_all['macro_f1']*100:.2f}\\%}} & \\textbf{{{macro_all['macro_mcc']:.4f}}} \\\\"
        )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table D2: Hybrid Oracle Pareto Frontier
    if pareto_csv.exists():
        df_pr = pd.read_csv(pareto_csv)
        tex.append("% --- Table D2: Hybrid CAL-CSNet -> Slither Oracle Pareto Frontier (Addition #2) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Hybrid CAL-CSNet $\\rightarrow$ Slither Oracle Pareto Frontier on SmartBugs-Curated ($N=143$; Routing Rows Use Small-Sample Regime Winner \\texttt{A4b}, with Unweighted \\texttt{A1b} Shown Alongside)}")
        tex.append("\\label{tab:hybrid_pareto}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Policy} & $\\delta$ & \\textbf{Esc. (\\%)} & \\textbf{Lat. (ms)} & \\textbf{Ma-F1 (\\%)} & \\textbf{Ma-Prec (\\%)} & \\textbf{Ma-Rec (\\%)} & \\textbf{MCC} \\\\")
        tex.append("\\midrule")
        for _, r in df_pr.iterrows():
            pol_tex = str(r["policy"]).replace("_", "\\_")
            d_str = _fmt_delta_val(r["delta"])
            tex.append(
                f"{pol_tex} & {d_str} & {r['escalation_rate_contract_pct_mean']:.1f}\\% & "
                f"{r['mean_formula_latency_ms_mean']:.1f} & "
                f"{_fmt_pm_pct(r['macro_f1_mean'], r['macro_f1_std'])} & "
                f"{r['macro_precision_mean']*100:.2f}\\% & {r['macro_recall_mean']*100:.2f}\\% & "
                f"{r['macro_mcc_mean']:.4f} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table E: Py-EVM Gas Overhead (Stage 5a)
    if (out_dir / "gas_benchmark_results.csv").exists():
        gdf = pd.read_csv(out_dir / "gas_benchmark_results.csv")
        key_rows = gdf[
            gdf["section"].isin(["tier_deploy", "quorum_scaling", "payable_args", "registry_defi"])
            | gdf["benchmark"].str.contains("DeploymentBlocked|InvalidOracleSignature|ForbiddenSelfDestruct|Post-CREATE", na=False)
        ]
        tex.append("% --- Table E: Py-EVM 4-Way Gas, Quorum Scaling & L1/L2 Benchmark (Stage 5a) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Py-EVM 4-Way Gas Decomposition, $t$-of-$n$ Quorum Scaling, Slot-2 Revocation \\& L2/L1 Cost (solc 0.8.20, \\$2,500/ETH)}")
        tex.append("\\label{tab:pyevm_gas_overhead}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{llcccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Benchmark} & \\textbf{Tier} & \\textbf{Bytes} & \\textbf{Gas Used} & \\textbf{$\\Delta$ Gas} & \\textbf{Overhead} & \\textbf{L2 (0.1G)} & \\textbf{L1 (30G)} \\\\")
        tex.append("\\midrule")
        for _, r in key_rows.iterrows():
            b_tex = str(r["benchmark"]).replace("_", "\\_").replace("->", "$\\rightarrow$")
            cbytes = f"{int(r['creation_bytes'])}" if pd.notna(r["creation_bytes"]) and r["creation_bytes"] > 0 else "--"
            dgas = f"{int(r['delta_gas']):+,}" if pd.notna(r["delta_gas"]) else "--"
            ovh = f"{r['overhead_pct']:+.2f}\\%" if pd.notna(r["overhead_pct"]) else "--"
            l2_s = f"\\${r['usd_l2_0_1gwei']:.4f}" if "usd_l2_0_1gwei" in r and pd.notna(r["usd_l2_0_1gwei"]) else "--"
            tex.append(f"{b_tex} & {r['tier']} & {cbytes} & {int(r['gas_used']):,} & {dgas} & {ovh} & {l2_s} & \\${r['usd_30gwei']:.2f} \\\\")
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table F: Per-Stage Latency Breakdown (Stage 5b)
    if (out_dir / "latency_benchmark_results.csv").exists():
        ldf = pd.read_csv(out_dir / "latency_benchmark_results.csv")
        tex.append("% --- Table F: Per-Stage Steady-State Latency (Stage 5b) ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Warm Steady-State Latency Breakdown Across External Solidity Corpus ($N=991$ Off-Chain, $N=50$ Py-EVM)}")
        tex.append("\\label{tab:stage_latency}")
        tex.append("\\resizebox{0.92\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Pipeline Stage} & \\textbf{N} & \\textbf{Median (ms)} & \\textbf{Mean $\\pm$ Std (ms)} & \\textbf{p95 (ms)} & \\textbf{p99 (ms)} \\\\")
        tex.append("\\midrule")
        for _, r in ldf.iterrows():
            s_tex = str(r["stage"]).replace("_", "\\_").replace("tau*", "$\\tau^*$")
            tex.append(
                f"{s_tex} & {int(r['n'])} & {r['median_ms']:.3f} & "
                f"{r['mean_ms']:.3f} $\\pm$ {r['std_ms']:.3f} & {r['p95_ms']:.3f} & {r['p99_ms']:.3f} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table G: Cloud Concurrency Stress (Addition #5)
    if df_conc is not None:
        tex.append("% --- Table G: Cloud Concurrency & Throughput Stress ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{FastAPI Concurrency \\& Throughput Stress Across $C \\in \\{1, 4, 8, 16\\}$ ($0\\%$ Error Rate)}")
        tex.append("\\label{tab:cloud_concurrency}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Regime} & $C$ & $N$ & \\textbf{Throughput (req/s)} & \\textbf{p50 (ms)} & \\textbf{p95 (ms)} & \\textbf{p99 (ms)} & \\textbf{Peak RSS (MB)} \\\\")
        tex.append("\\midrule")
        for _, r in df_conc.iterrows():
            reg_tex = str(r["regime"]).replace("_", "\\_")
            tex.append(
                f"{reg_tex} & {int(r['concurrency'])} & {int(r['requests'])} & "
                f"\\textbf{{{r['throughput_contracts_per_sec']:.2f}}} & {r['p50_ms']:.2f} & "
                f"{r['p95_ms']:.2f} & {r['p99_ms']:.2f} & {r['peak_rss_mb']:.2f} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table H: Blind Spot A1 Adversarial Evasion Robustness
    if evasion_data is not None:
        ev_sum = evasion_data.get("summary") or []
        has_sel = any("selective_block_rate_pct" in r for r in ev_sum)
        tex.append("% --- Table H: Blind Spot A1 Adversarial Semantics-Preserving Evasion ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append(f"\\caption{{Blind Spot A1 Adversarial Semantics-Preserving Evasion Across $N={int(evasion_data['corpus_size'])}$ Vulnerable Contracts (Selective = Uncertainty-Band Escalation: \\texttt{{MANUAL\\_REVIEW}} or \\texttt{{ALLOW}} w/ \\texttt{{max\\_ratio}}$\\ge 0.50$ or \\texttt{{min\\_tau\\_dist}}$\\le 0.15$)}}")
        tex.append("\\label{tab:adversarial_evasion}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        if has_sel:
            tex.append("\\begin{tabular}{lccccccc}")
            tex.append("\\toprule")
            tex.append("\\textbf{Transform} & \\textbf{Comp.} & \\textbf{CAL Blk/Ev.} & \\textbf{Unc. Esc (\\%)} & \\textbf{Unc. Blk/Ev.} & \\textbf{Full 2-Tier Blk} & \\textbf{Full 2-Tier Ev.} \\\\")
            tex.append("\\midrule")
            for r in ev_sum:
                t_tex = str(r["transform"]).replace("_", "\\_")
                tex.append(
                    f"{t_tex} & {int(r['compiled_ok'])}/{int(r['contracts_tested'])} & "
                    f"{r['cal_block_rate_pct']:.2f}\\% / {r['cal_evasion_rate_pct']:.2f}\\% & "
                    f"{r['selective_slither_rate_pct']:.1f}\\% & "
                    f"{r['selective_block_rate_pct']:.2f}\\% / {r['selective_evasion_rate_pct']:.2f}\\% & "
                    f"{r['hybrid_block_rate_pct']:.2f}\\% & \\textbf{{{r['hybrid_evasion_rate_pct']:.2f}\\%}} \\\\"
                )
        else:
            tex.append("\\begin{tabular}{lccccc}")
            tex.append("\\toprule")
            tex.append("\\textbf{Transform} & \\textbf{Compiled} & \\textbf{CAL Block (\\%)} & \\textbf{CAL Evasion (\\%)} & \\textbf{Hybrid Block (\\%)} & \\textbf{Hybrid Evasion (\\%)} \\\\")
            tex.append("\\midrule")
            for r in ev_sum:
                t_tex = str(r["transform"]).replace("_", "\\_")
                tex.append(
                    f"{t_tex} & {int(r['compiled_ok'])}/{int(r['contracts_tested'])} & "
                    f"{r['cal_block_rate_pct']:.2f}\\% & {r['cal_evasion_rate_pct']:.2f}\\% & "
                    f"{r['hybrid_block_rate_pct']:.2f}\\% & \\textbf{{{r['hybrid_evasion_rate_pct']:.2f}\\%}} \\\\"
                )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table I: Exp 1 Consensus Filtering & Zero-Shot Transfer
    if exp1_data is not None:
        tex.append("% --- Table I: Exp 1 >=2-Tool Consensus Training & Zero-Shot Transfer ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Exp 1: Standard 7-Class \\texttt{A1b} vs.\\ $\\ge 2$-Tool Consensus \\texttt{A1b} Across DIVE \\& External Corpora}")
        tex.append("\\label{tab:exp1_consensus_transfer}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{llcccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Benchmark} & \\textbf{Model} & \\textbf{Ma-F1 (\\%)} & \\textbf{Prec (\\%)} & \\textbf{Rec (\\%)} & \\textbf{Spec (\\%)} & \\textbf{MCC} & \\textbf{PR-AUC} & \\textbf{ECE(W)} & \\textbf{AC Spec} \\\\")
        tex.append("\\midrule")
        for _, binfo in (exp1_data.get("benchmarks") or {}).items():
            b_tex = str(binfo["display_name"]).replace("_", "\\_").replace(">=", "$\\ge$")
            for mkey, mlabel in [("standard_a1b_7cls", "Standard A1b (7-cls)"), ("consensus2_a1b_7cls", "Consensus2 A1b (7-cls)")]:
                m = binfo.get(mkey)
                if not m:
                    continue
                pc = m.get("per_class") or {}
                ac_s = f"{pc['Access_Control']['specificity']*100:.2f}\\%" if pc.get("Access_Control", {}).get("two_class_valid") else "N/A"
                tex.append(
                    f"{b_tex} & {mlabel} & {m['macro_f1']*100:.2f}\\% & {m['macro_precision']*100:.2f}\\% & "
                    f"{m['macro_recall']*100:.2f}\\% & {m['macro_specificity']*100:.2f}\\% & "
                    f"{m['macro_mcc']:.4f} & {m['macro_pr_auc']*100:.2f}\\% & {m['ece_weighted']:.4f} & {ac_s} \\\\"
                )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table J: Exp 2 Native TreeSHAP Modality Attribution
    if exp2_data is not None:
        tex.append("% --- Table J: Exp 2 Native TreeSHAP Modality Attribution Share ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Exp 2: Per-Class Native TreeSHAP Modality Attribution Share (\\%) on DIVE Test ($n=4,466$, \\texttt{A1b})}")
        tex.append("\\label{tab:exp2_treeshap_modality}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccl}")
        tex.append("\\toprule")
        tex.append("\\textbf{DASP Class} & \\textbf{Comp/Opt (2)} & \\textbf{Source/AST (30)} & \\textbf{ABI (15)} & \\textbf{Bytecode (163)} & \\textbf{Top-1 SHAP Driver} \\\\")
        tex.append("\\midrule")
        top10_map = exp2_data.get("per_class_top10_drivers") or {}
        for cname, sh in (exp2_data.get("modality_attribution_shares_pct") or {}).items():
            c_tex = str(cname).replace("_", "\\_")
            d0 = (top10_map.get(cname) or [{}])[0]
            d_tex = str(d0.get("feature", "--")).replace("_", "\\_")
            top_s = f"\\texttt{{{d_tex}}} ({d0.get('share_of_total_abs_shap_pct', 0.0):.2f}\\%)" if d0 else "--"
            tex.append(
                f"{c_tex} & {sh.get('Compiler/Opt (2)', 0.0):.2f}\\% & {sh.get('Source/AST (30)', 0.0):.2f}\\% & "
                f"{sh.get('ABI (15)', 0.0):.2f}\\% & {sh.get('Bytecode/Opcodes (163)', 0.0):.2f}\\% & {top_s} \\\\"
            )
        macro_mod = exp2_data.get("macro_modality_attribution_shares_pct") or {}
        tex.append("\\midrule")
        tex.append(
            f"\\textbf{{Macro Average}} & \\textbf{{{macro_mod.get('Compiler/Opt (2)', 0.0):.2f}\\%}} & "
            f"\\textbf{{{macro_mod.get('Source/AST (30)', 0.0):.2f}\\%}} & \\textbf{{{macro_mod.get('ABI (15)', 0.0):.2f}\\%}} & "
            f"\\textbf{{{macro_mod.get('Bytecode/Opcodes (163)', 0.0):.2f}\\%}} & -- \\\\"
        )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table K: Exp 3 Protocol B A1b vs A4b Parity
    if exp3_data is not None:
        tex.append("% --- Table K: Exp 3 Protocol B Unweighted (A1b) vs Cost-Sensitive (A4b) Parity ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Exp 3: Protocol B Unweighted (\\texttt{A1b}) vs.\\ Cost-Sensitive (\\texttt{A4b}) Regime Parity (3 Seeds)}")
        tex.append("\\label{tab:exp3_regime_parity}")
        tex.append("\\resizebox{\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{llcccccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Dataset} & \\textbf{Family} & \\textbf{A1b F1} & \\textbf{A4b F1} & \\textbf{$\\Delta$ F1} & \\textbf{A1b PR} & \\textbf{A4b PR} & \\textbf{A1b ECE} & \\textbf{A4b ECE} & \\textbf{Winner} \\\\")
        tex.append("\\midrule")
        for r in exp3_data.get("dataset_parity") or []:
            ds_s = {"smartbugs_curated": "SmartBugs (143)", "solidifi_benchmark": "SolidiFI (400)", "verismart_arithmetic": "VeriSmart (300)"}.get(r["task_id"], r["task_id"])
            fam_tex = str(r["model_family"]).replace("_", "\\_").replace("tau=0.5", "$\\tau=0.5$")
            tex.append(
                f"{ds_s} & {fam_tex} & {r['a1b_f1_mean']*100:.2f}\\% & {r['a4b_f1_mean']*100:.2f}\\% & "
                f"{r['delta_f1']*100:+.2f} & {r['a1b_pr_auc_mean']*100:.2f}\\% & {r['a4b_pr_auc_mean']*100:.2f}\\% & "
                f"{r['a1b_ece_mean']:.4f} & {r['a4b_ece_mean']:.4f} & \\textbf{{{r['f1_winner']}}} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table L: Exp 4 Epistemic OOD Disagreement & Selective Risk-Coverage
    if exp4_data is not None:
        tex.append("% --- Table L: Exp 4 Calibration Reliability, Risk-Coverage & Epistemic OOD Detection ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append("\\caption{Exp 4: Epistemic Ensemble Disagreement OOD Detection ($\\sigma(x)$) \\& Calibration Reliability}")
        tex.append("\\label{tab:exp4_calibration_ood}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{ID vs.\\ OOD Comparison} & \\textbf{ID Mean/Med $\\sigma$} & \\textbf{OOD Mean/Med $\\sigma$} & \\textbf{Ratio} & \\textbf{OOD AUROC} & \\textbf{OOD AUPRC} \\\\")
        tex.append("\\midrule")
        for oo in exp4_data.get("ensemble_disagreement_ood") or []:
            cmp_tex = str(oo["comparison"]).replace(">=", "$\\ge$").replace("<=", "$\\le$").replace("_", "\\_")
            tex.append(
                f"{cmp_tex} & {oo['id_mean_sigma']:.4f} / {oo['id_median_sigma']:.4f} & "
                f"{oo['ood_mean_sigma']:.4f} / {oo['ood_median_sigma']:.4f} & {oo['sigma_ratio_mean']:.2f}$\\times$ & "
                f"\\textbf{{{oo['ood_auroc']:.4f}}} & \\textbf{{{oo['ood_auprc']:.4f}}} \\\\"
            )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    # Table M: Exp 5 Benign Hardened-Contract Admission
    if exp5_data is not None:
        r_list_t = exp5_data.get("summary") or []
        ml_only_t = [r for r in r_list_t if not str(r.get("regime", "")).startswith("Regime 4")]
        r4_t = [r for r in r_list_t if str(r.get("regime", "")).startswith("Regime 4")]
        tex.append("% --- Table M: Exp 5 Benign Hardened-Contract Admission Audit ---")
        tex.append("\\begin{table}[t]")
        tex.append("\\centering")
        tex.append(f"\\caption{{Exp 5: Benign Hardened-Contract Admission Across $N={int(exp5_data.get('n_contracts', 20))}$ Verified Safe Contracts (0 Slither H/M)}}")
        tex.append("\\label{tab:exp5_benign_admission}")
        tex.append("\\resizebox{0.96\\textwidth}{!}{%")
        tex.append("\\begin{tabular}{lcccccc}")
        tex.append("\\toprule")
        tex.append("\\textbf{Regime} & \\textbf{ALLOW} & \\textbf{Admission (\\%)} & \\textbf{REVIEW} & \\textbf{Esc. (\\%)} & \\textbf{FP BLOCK} & \\textbf{FP Rate (\\%)} \\\\")
        tex.append("\\midrule")
        tex.append("\\multicolumn{7}{l}{\\textit{ML-Only Zero-Circularity Admission Progression (Regimes 1--3)}} \\\\")
        for r in ml_only_t:
            nt = int(r["n_contracts"])
            reg_tex = str(r["regime"]).replace(">=", "$\\ge$").replace("->", "$\\rightarrow$").replace("tau=0.5", "$\\tau=0.5$").replace("_", "\\_")
            tex.append(
                f"{reg_tex} & {int(r['allow_count'])}/{nt} & \\textbf{{{r['allow_rate_pct']:.1f}\\%}} & "
                f"{int(r['manual_review_count'])}/{nt} & {r['manual_review_rate_pct']:.1f}\\% & "
                f"{int(r['block_fp_count'])}/{nt} & \\textbf{{{r['block_fp_rate_pct']:.1f}\\%}} \\\\"
            )
        if r4_t:
            tex.append("\\midrule")
            tex.append("\\multicolumn{7}{l}{\\textit{Syntactic Second-Stage Confirmation Upper Bound (Slither-Supported Classes Only)}} \\\\")
            for r in r4_t:
                nt = int(r["n_contracts"])
                reg_tex = str(r["regime"]).replace(">=", "$\\ge$").replace("->", "$\\rightarrow$").replace("tau=0.5", "$\\tau=0.5$").replace("_", "\\_")
                tex.append(
                    f"{reg_tex} & {int(r['allow_count'])}/{nt} & \\textbf{{{r['allow_rate_pct']:.1f}\\%}} & "
                    f"{int(r['manual_review_count'])}/{nt} & {r['manual_review_rate_pct']:.1f}\\% & "
                    f"{int(r['block_fp_count'])}/{nt} & \\textbf{{{r['block_fp_rate_pct']:.1f}\\%}} \\\\"
                )
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}%")
        tex.append("}")
        tex.append("\\end{table}")
        tex.append("")

    (out_dir / "latex_tables.tex").write_text("\n".join(tex), encoding="utf-8")


def _build_benchmark_summary_json(
    out_dir: Path,
    rel_bundle: str,
    calibrator_type: str,
    expected_dim: int,
    seeds: Sequence[int],
    compile_rows: List[Dict[str, Any]],
    df_pa_sum: pd.DataFrame,
    df_pa_ro: pd.DataFrame,
    df_pb_sum: pd.DataFrame,
    slither_summary: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble unified `benchmark_summary.json` including all optional Wave 1/2 artifacts."""
    def _opt_csv(name: str) -> Optional[List[Dict[str, Any]]]:
        p = out_dir / name
        return json.loads(pd.read_csv(p).to_json(orient="records")) if p.exists() else None

    def _opt_json(name: str) -> Optional[Dict[str, Any]]:
        p = out_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    dive_j = _opt_json("dive_retrained_results.json")
    noise_j = _opt_json("dive_label_noise_audit.json")
    evasion_j = _opt_json("adversarial_evasion_results.json")
    exp1_j = _opt_json("exp1_consensus_transfer.json")
    exp2_j = _opt_json("exp2_treeshap_attribution.json")
    exp3_j = _opt_json("exp3_regime_parity.json")
    exp4_j = _opt_json("exp4_calibration_ood.json")
    exp5_j = _opt_json("exp5_benign_admission.json")
    return {
        "bundle_path": rel_bundle,
        "calibrator_type": calibrator_type,
        "input_dim": expected_dim,
        "seeds": list(seeds),
        "compile_audit": compile_rows,
        "dive_retrained_summary": (
            {
                "metadata": dive_j.get("metadata"),
                "main_test_baselines": {
                    k: {mk: mv for mk, mv in v.items() if mk != "per_class"}
                    for k, v in (dive_j.get("main_test_baselines") or {}).items()
                },
                "ablation_a0_a4": dive_j.get("ablation_a0_a4"),
                "asymmetric_bayes_cost_curves": dive_j.get("asymmetric_bayes_cost_curves"),
                "compiler_invariant_pruning": dive_j.get("compiler_invariant_pruning"),
            }
            if dive_j is not None
            else None
        ),
        "dive_label_noise_audit": (
            {"dataset": noise_j.get("dataset"), "global_summary": noise_j.get("global_summary")}
            if noise_j is not None
            else None
        ),
        "protocol_a_summary": json.loads(df_pa_sum.to_json(orient="records")),
        "protocol_a_recall_only_sensitivity": json.loads(df_pa_ro.to_json(orient="records")),
        "protocol_a_saerens_prior_shift": _opt_csv("protocol_a_saerens_prior_shift.csv"),
        "protocol_b_summary": json.loads(df_pb_sum.to_json(orient="records")),
        "few_shot_adaptation_curve": _opt_csv("few_shot_adaptation_curve.csv"),
        "hybrid_oracle_pareto": _opt_csv("hybrid_oracle_pareto.csv"),
        "slither_smartbugs_summary": (
            {k: v for k, v in slither_summary.items() if k != "per_contract"}
            if slither_summary is not None
            else None
        ),
        "gas_benchmark_summary": _opt_csv("gas_benchmark_results.csv"),
        "latency_benchmark_summary": _opt_csv("latency_benchmark_results.csv"),
        "cloud_concurrency_summary": _opt_csv("cloud_concurrency_results.csv"),
        "adversarial_evasion_summary": evasion_j.get("summary") if evasion_j is not None else None,
        "experiments": {
            "exp1_consensus_transfer": (
                {
                    "metadata": exp1_j.get("metadata"),
                    "dive_label_filtering_stats": exp1_j.get("dive_label_filtering_stats"),
                    "benchmarks": {
                        bk: {
                            "display_name": bv.get("display_name"),
                            "n_contracts": bv.get("n_contracts"),
                            "standard_a1b_7cls": {
                                sk: sv for sk, sv in (bv.get("standard_a1b_7cls") or {}).items() if sk != "per_class"
                            },
                            "consensus2_a1b_7cls": {
                                sk: sv for sk, sv in (bv.get("consensus2_a1b_7cls") or {}).items() if sk != "per_class"
                            },
                        }
                        for bk, bv in (exp1_j.get("benchmarks") or {}).items()
                    },
                }
                if exp1_j is not None
                else None
            ),
            "exp2_treeshap_attribution": (
                {
                    "metadata": exp2_j.get("metadata"),
                    "macro_modality_attribution_shares_pct": exp2_j.get("macro_modality_attribution_shares_pct"),
                    "modality_attribution_shares_pct": exp2_j.get("modality_attribution_shares_pct"),
                    "production_treasury_hardened_forensics": exp2_j.get("production_treasury_hardened_forensics"),
                }
                if exp2_j is not None
                else None
            ),
            "exp3_regime_parity": exp3_j,
            "exp4_calibration_ood": (
                {
                    "metadata": exp4_j.get("metadata"),
                    "reliability_summary": exp4_j.get("reliability_summary"),
                    "selective_prediction_risk_coverage": exp4_j.get("selective_prediction_risk_coverage"),
                    "in_distribution_sanity_ge07": exp4_j.get("in_distribution_sanity_ge07"),
                    "true_compiler_shift_le06_to_ge07": exp4_j.get("true_compiler_shift_le06_to_ge07"),
                    "ensemble_disagreement_ood": exp4_j.get("ensemble_disagreement_ood"),
                }
                if exp4_j is not None
                else None
            ),
            "exp5_benign_admission": (
                {
                    "n_contracts": exp5_j.get("n_contracts"),
                    "solc_compiled_count": exp5_j.get("solc_compiled_count"),
                    "slither_high_medium_total": exp5_j.get("slither_high_medium_total"),
                    "slither_dasp_total": exp5_j.get("slither_dasp_total"),
                    "summary": exp5_j.get("summary"),
                }
                if exp5_j is not None
                else None
            ),
        },
        "prior_work_literature": PRIOR_WORK_LITERATURE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 210-D CAL-CSNet cross-dataset, in-domain, and Slither benchmarks.")
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026])
    parser.add_argument("--force-extract", action="store_true", help="Re-run solcx feature extraction ignoring cache.")
    parser.add_argument("--slither-exe", type=Path, default=DEFAULT_SLITHER_EXE)
    parser.add_argument("--force-slither", action="store_true", help="Re-run isolated Slither even if cached JSON exists.")
    parser.add_argument("--skip-slither", action="store_true", help="Skip Slither execution (still loads cached JSON if present).")
    parser.add_argument("--reports-only", action="store_true", help="Regenerate Markdown/LaTeX/summary JSON from existing CSV/JSON outputs.")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "extracted_cache"

    print(f"[*] Loading clean DIVE model bundle from {args.bundle_path}")
    bundle = joblib.load(args.bundle_path)
    target_classes = bundle["target_vulnerabilities"]
    expected_dim = int(bundle["input_dim"])
    assert len(bundle["numeric_features"]) == expected_dim
    assert "contractID" not in bundle["numeric_features"] and "timeStamp" not in bundle["numeric_features"]
    print(f"[*] Verified clean bundle schema: input_dim={expected_dim}, classes={len(target_classes)}")

    slither_path = out_dir / "slither_smartbugs_baseline.json"
    slither_summary = None
    if slither_path.exists():
        try:
            slither_summary = json.loads(slither_path.read_text(encoding="utf-8"))
        except Exception:
            slither_summary = None

    if args.reports_only:
        df_compile = pd.read_csv(out_dir / "compile_audit.csv")
        df_pa_cls = pd.read_csv(out_dir / "protocol_a_per_class.csv")
        df_pa_ro = pd.read_csv(out_dir / "protocol_a_recall_only_sensitivity.csv")
        df_pa_sum = pd.read_csv(out_dir / "protocol_a_dataset_summary.csv")
        df_pb_sum = pd.read_csv(out_dir / "protocol_b_summary.csv")
        df_pb_cls = pd.read_csv(out_dir / "protocol_b_per_class.csv")
        load_or_refresh_smartbugs_pareto(out_dir, target_classes, slither_summary)
        generate_reports(
            out_dir=out_dir,
            expected_dim=expected_dim,
            df_compile=df_compile,
            df_pa_cls=df_pa_cls,
            df_pa_ro=df_pa_ro,
            df_pa_sum=df_pa_sum,
            df_pb_sum=df_pb_sum,
            df_pb_cls=df_pb_cls,
            slither_summary=slither_summary,
            seeds=args.seeds,
        )
        try:
            rel_bundle = args.bundle_path.resolve().relative_to(REPO_ROOT_DIR).as_posix()
        except Exception:
            rel_bundle = str(args.bundle_path)
        summary_json = _build_benchmark_summary_json(
            out_dir=out_dir,
            rel_bundle=rel_bundle,
            calibrator_type=str(bundle.get("calibrator_type", "platt")),
            expected_dim=expected_dim,
            seeds=args.seeds,
            compile_rows=df_compile.to_dict(orient="records"),
            df_pa_sum=df_pa_sum,
            df_pa_ro=df_pa_ro,
            df_pb_sum=df_pb_sum,
            slither_summary=slither_summary,
        )
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
        print(f"[DONE] Regenerated reports & summary JSON in {out_dir}")
        return

    dataset_data: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    compile_rows: List[Dict[str, Any]] = []
    for ds_name in DATASET_ORDER:
        Xr, Xs, mdf = load_or_extract_dataset(
            ds_name,
            cache_dir=cache_dir,
            bundle_path=args.bundle_path,
            expected_dim=expected_dim,
            force_extract=args.force_extract,
        )
        dataset_data[ds_name] = (Xr, Xs, mdf)
        n_total = len(mdf)
        n_comp = int(mdf["compile_success"].sum())
        compile_rows.append(
            {
                "dataset": ds_name,
                "n_contracts": n_total,
                "n_compiled": n_comp,
                "n_fallback": n_total - n_comp,
                "compile_rate_pct": 100.0 * n_comp / max(1, n_total),
            }
        )

    df_compile = pd.DataFrame(compile_rows)
    df_compile.to_csv(out_dir / "compile_audit.csv", index=False)

    print("\n=== PROTOCOL A: ZERO-SHOT CROSS-DATASET EVALUATION (210-D PLATT CANONICAL, 0-NEG ISOLATED) ===")
    df_pa_cls, df_pa_ro, df_pa_sum = run_protocol_a(bundle, dataset_data)
    df_pa_cls.to_csv(out_dir / "protocol_a_per_class.csv", index=False)
    df_pa_ro.to_csv(out_dir / "protocol_a_recall_only_sensitivity.csv", index=False)
    df_pa_sum.to_csv(out_dir / "protocol_a_dataset_summary.csv", index=False)
    print(
        df_pa_sum[df_pa_sum["eval_scope"] == "all"][
            ["dataset", "threshold_mode", "num_two_class", "macro_f1", "macro_mcc", "macro_pr_auc", "macro_roc_auc", "mean_ece_weighted", "evaluation_note"]
        ].to_string(index=False)
    )

    print("\n=== ADDITION #3 PART 2: SAERENS PRIOR-SHIFT RECALIBRATION ===")
    df_saerens_sum, _ = run_saerens_prior_shift_eval(bundle, dataset_data, out_dir=out_dir)
    print(
        df_saerens_sum[df_saerens_sum["dataset"].isin(["smartbugs_curated", "solidifi_benchmark", "pooled_external"])][
            ["dataset", "regime", "macro_f1", "macro_precision", "macro_specificity", "macro_mcc", "mean_ece_weighted", "mean_brier"]
        ].to_string(index=False)
    )

    print("\n=== PROTOCOL B: CONTROLLED IN-DOMAIN GROUPED CV + REGIME CALIBRATION ===")
    df_pb_seed, df_pb_sum, df_pb_cls, smartbugs_platt_oof = run_protocol_b(dataset_data, target_classes, args.seeds)
    df_pb_seed.to_csv(out_dir / "protocol_b_per_seed.csv", index=False)
    df_pb_sum.to_csv(out_dir / "protocol_b_summary.csv", index=False)
    df_pb_cls.to_csv(out_dir / "protocol_b_per_class.csv", index=False)
    print(
        df_pb_sum[
            ["task_id", "model", "macro_f1_mean", "macro_pr_auc_mean", "macro_mcc_mean", "macro_balanced_accuracy_mean", "mean_ece_weighted_mean", "mean_brier_mean"]
        ].to_string(index=False)
    )

    print("\n=== ADDITION #3 PART 3: FEW-SHOT TARGET-DOMAIN ADAPTATION CURVE ===")
    _, df_fewshot_sum = run_few_shot_adaptation_curve(
        bundle, dataset_data, target_classes, args.seeds, k_values=(0, 20, 50, 100), out_dir=out_dir
    )
    print(
        df_fewshot_sum[
            ["dataset", "k_shots", "macro_f1_mean", "macro_pr_auc_mean", "macro_mcc_mean", "mean_ece_weighted_mean"]
        ].to_string(index=False)
    )

    slither_path = out_dir / "slither_smartbugs_baseline.json"
    slither_summary = None
    if slither_path.exists():
        # Read-only inclusion if Stage 2b (`run_slither_smartbugs.py`) already produced it
        try:
            slither_summary = json.loads(slither_path.read_text(encoding="utf-8"))
        except Exception:
            slither_summary = None

    df_pareto = None
    if slither_summary is not None and smartbugs_platt_oof:
        print("\n=== ADDITION #2: HYBRID CAL-CSNET -> SLITHER ORACLE PARETO FRONTIER ===")
        _, _, mdf_sb = dataset_data["smartbugs_curated"]
        Y_sb, M_sb = parse_labels_and_mask(mdf_sb, target_classes)
        sb_files = mdf_sb["file_name"].astype(str).tolist()
        save_smartbugs_oof_cache(out_dir, smartbugs_platt_oof, Y_sb, M_sb, sb_files)
        df_pareto = run_hybrid_oracle_pareto(
            smartbugs_oof_by_seed=smartbugs_platt_oof,
            Y_sb=Y_sb,
            M_sb=M_sb,
            file_names_sb=sb_files,
            target_classes=target_classes,
            slither_summary=slither_summary,
            out_dir=out_dir,
        )
        print(
            df_pareto[
                ["policy", "delta", "escalation_rate_contract_pct_mean", "mean_formula_latency_ms_mean", "macro_f1_mean", "macro_recall_mean", "macro_mcc_mean"]
            ].to_string(index=False)
        )

    generate_reports(
        out_dir=out_dir,
        expected_dim=expected_dim,
        df_compile=df_compile,
        df_pa_cls=df_pa_cls,
        df_pa_ro=df_pa_ro,
        df_pa_sum=df_pa_sum,
        df_pb_sum=df_pb_sum,
        df_pb_cls=df_pb_cls,
        slither_summary=slither_summary,
        seeds=args.seeds,
    )

    try:
        rel_bundle = args.bundle_path.resolve().relative_to(REPO_ROOT_DIR).as_posix()
    except Exception:
        rel_bundle = str(args.bundle_path)

    summary_json = _build_benchmark_summary_json(
        out_dir=out_dir,
        rel_bundle=rel_bundle,
        calibrator_type=str(bundle.get("calibrator_type", "platt")),
        expected_dim=expected_dim,
        seeds=args.seeds,
        compile_rows=compile_rows,
        df_pa_sum=df_pa_sum,
        df_pa_ro=df_pa_ro,
        df_pb_sum=df_pb_sum,
        slither_summary=slither_summary,
    )
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\n[DONE] All 210-D benchmark CSVs, JSON, Markdown, and LaTeX outputs written to {out_dir}")


if __name__ == "__main__":
    main()
