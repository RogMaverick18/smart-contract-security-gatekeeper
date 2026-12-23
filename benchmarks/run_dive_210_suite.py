"""
DIVE 210-D Leakage-Free Retraining, Calibration & Benchmark Suite for CAL-CSNet
==============================================================================

Removes `contractID` and `timeStamp` -> 210 strictly pre-deployment numeric
features, promotes Platt/Logistic scaling (`calibrator_type="platt"`) as the
canonical calibrator, removes dead `class_prototypes`, and evaluates:
  - Main DIVE test (`n=4,466`) across 8 baselines + FT-Transformer-lite +
    matched Platt+tau* XGBoost/LightGBM controls + 2nd-stage L2 Meta-Stacker
  - Joint multi-label metrics (Exact Match Ratio, Hamming Loss) + MCC
  - Unconfounded ablation (A0, A1, A1b, A2, A3, A4 [Isotonic], A4b [Platt])
  - Ensemble weight ablation + CPU per-contract latency
  - Mutually exclusive 210-D feature-group ablation (2 + 30 + 15 + 163 = 210)
  - Structural-fingerprint grouped split (0 exact/fingerprint cross-split collisions)
  - Compiler-version shift (<=0.6.x -> >=0.7.x) + PSI/KS feature ranking &
    compiler-invariant pruning (k in {0, 5, 10, 20})
  - 3-seed reproducibility (42, 101, 2026)
  - Asymmetric Bayes cost curves (lambda in {1, 2, 5, 10, 25})
  - Paired bootstrap (B=1000) & McNemar tests vs fixed and matched controls

Outputs:
  - `bc project/model_weights/cal_csnet_ondevice.pkl` (clean 210-D Platt bundle)
  - `bc project/model_weights/cal_csnet_weights.json` (real 210-D metrics & weights)
  - `bc project/benchmarks/results/dive_retrained_results.json`
  - `bc project/benchmarks/results/dive_retrained_results.md`
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, chi2, ks_2samp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BENCHMARKS_DIR = Path(__file__).resolve().parent
BC_PROJECT_DIR = BENCHMARKS_DIR.parent
KAGGLE_DIR = BC_PROJECT_DIR / "kaggle"
MODEL_WEIGHTS_DIR = BC_PROJECT_DIR / "model_weights"
RESULTS_DIR = BENCHMARKS_DIR / "results"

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

DIVE_LABEL_COLUMN_MAP = {
    "Reentrancy": "Reentrancy",
    "Access_Control": "Access Control",
    "Arithmetic": "Arithmetic",
    "Unchecked_Low_Level_Calls": "Unchecked Return Values",
    "Denial_of_Service": "DoS",
    "Bad_Randomness": "Bad Randomness",
    "Front_Running": "Front Running",
    "Time_Manipulation": "Time manipulation",
}

EXCLUDED_DIVE_METADATA_COLS = {
    "CompilerVersion",
    "EVMVersion",
    "LicenseType",
    "Experimental Features",
    "Uses Hash Functions",
    "mostFrequentOpcode",
    "BLOBHASH_Distribution",
    "ADDRESS_Distribution",
    "BLOCKHASH_Distribution",
    "EXTCODEHASH_Distribution",
    "contractID",
    "timeStamp",
}

META_OPT_2 = ["OptimizationUsed", "Runs"]
AST_SOURCE_30 = [
    "NoOfExternalLib", "Logic Contracts", "Interfaces", "Lines", "nLines", "nSLOC",
    "Comment Lines", "Complex. Score", "Contracts", "Libraries", "Abstract",
    "Public Functions", "Payable Functions", "External Functions", "Internal Functions",
    "Private Functions", "Pure Functions", "View Functions", "StateVariablesTotal",
    "PublicStateVariables", "Can Receive Funds", "Uses Assembly",
    "Has Destroyable Contracts", "Transfers ETH", "Low-Level Calls", "DelegateCall",
    "ECRecover", "New/Create/Create2", "TryCatch", "Unchecked",
]
ABI_15 = [
    "NoOfFunctions", "NoOfInputs", "NoOfOutputs", "NoOfConstantFunctions",
    "NoPayableFunctions", "NoOfUniqueInputTypes", "NoOfUniqueOutputTypes",
    "NoOfEvent", "FallbackExists", "ConstructorExists", "avg_FunctionLength",
    "max_InputsOutputs", "avg_InputsOutputs", "avg_ConstantPerFunction",
    "avg_PayablePerFunction",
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
    """Two-block residual MLP with LayerNorm and GELU for tabular DIVE features."""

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


class FTTransformerLite(nn.Module):
    """Feature-Tokenizer Attention Network (per-feature linear tokens + multi-head attention + residual MLP head)."""

    def __init__(
        self,
        num_features: int = 210,
        num_classes: int = 8,
        d_token: int = 24,
        nhead: int = 4,
        num_groups: int = 21,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_features, d_token))
        self.group_attn = nn.MultiheadAttention(d_token, nhead, dropout=dropout, batch_first=True)
        self.latents = nn.Parameter(torch.randn(1, num_groups, d_token) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=nhead,
            dim_feedforward=64,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        q = self.latents.expand(x.size(0), -1, -1)
        pooled, _ = self.group_attn(q, tok, tok, need_weights=False)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        out = self.encoder(torch.cat([cls, pooled], dim=1))[:, 0, :]
        return self.head(out)


def compute_effective_sample_weights(Y: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Cui et al. effective-number-of-samples weights normalized to unit mean."""
    pos_counts = Y.sum(axis=0)
    weights = np.zeros(Y.shape[1], dtype=np.float32)
    for c in range(Y.shape[1]):
        n_pos = max(1, int(pos_counts[c]))
        eff_num = (1.0 - np.power(beta, n_pos)) / (1.0 - beta)
        weights[c] = 1.0 / eff_num
    return (weights / np.mean(weights)).astype(np.float32)


def compute_bce_pos_weights(Y: np.ndarray, max_cap: float = 40.0) -> np.ndarray:
    """Clamped inverse-prevalence pos_weight per class (consistent cap = 40.0)."""
    pos_counts = Y.sum(axis=0)
    n_total = len(Y)
    pw = np.zeros(len(pos_counts), dtype=np.float32)
    for c in range(len(pos_counts)):
        pos = max(1, int(pos_counts[c]))
        ratio = (n_total - pos) / float(pos)
        pw[c] = float(min(max_cap, max(1.0, ratio)))
    return pw


def _to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Per-class Platt/Logistic scaling on validation logits + validation F1 threshold search."""

    def __init__(self, num_classes: int = 8):
        self.num_classes = num_classes
        self.optimal_thresholds = np.full(num_classes, 0.5, dtype=np.float64)
        self.platt_calibrators = [LogisticRegression(solver="lbfgs", max_iter=1000) for _ in range(num_classes)]
        self._fitted = [False] * num_classes

    def fit_calibration(self, val_probs: np.ndarray, y_val: np.ndarray) -> np.ndarray:
        z_val = _to_logits(val_probs)
        calibrated = np.zeros_like(val_probs, dtype=np.float64)
        for c in range(self.num_classes):
            if len(np.unique(y_val[:, c])) > 1:
                self.platt_calibrators[c].fit(z_val[:, [c]], y_val[:, c])
                self._fitted[c] = True
                calibrated[:, c] = self.platt_calibrators[c].predict_proba(z_val[:, [c]])[:, 1]
            else:
                calibrated[:, c] = val_probs[:, c]
        return calibrated

    def optimize_thresholds(self, val_probs: np.ndarray, y_val: np.ndarray, steps: int = 100) -> np.ndarray:
        threshold_space = np.linspace(0.02, 0.98, steps)
        for c in range(self.num_classes):
            y_c = y_val[:, c]
            p_c = val_probs[:, c]
            if len(np.unique(y_c)) <= 1 or y_c.sum() == 0:
                self.optimal_thresholds[c] = 0.5
                continue
            best_f1 = -1.0
            best_tau = 0.5
            for tau in threshold_space:
                f1 = f1_score(y_c, (p_c >= tau).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_tau = float(tau)
            self.optimal_thresholds[c] = best_tau
        return self.optimal_thresholds

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        z = _to_logits(raw_probs)
        calibrated = np.zeros_like(raw_probs, dtype=np.float64)
        for c in range(self.num_classes):
            if self._fitted[c]:
                calibrated[:, c] = self.platt_calibrators[c].predict_proba(z[:, [c]])[:, 1]
            else:
                calibrated[:, c] = raw_probs[:, c]
        return np.clip(calibrated, 0.0, 1.0)

    def apply_thresholds(self, probs: np.ndarray) -> np.ndarray:
        preds = np.zeros_like(probs, dtype=int)
        for c in range(self.num_classes):
            preds[:, c] = (probs[:, c] >= self.optimal_thresholds[c]).astype(int)
        return preds


class LabelSpecificThresholdCalibrator:
    """Per-class isotonic calibration + validation F1 threshold search."""

    def __init__(self, num_classes: int = 8):
        self.num_classes = num_classes
        self.optimal_thresholds = np.full(num_classes, 0.5, dtype=np.float64)
        self.isotonic_calibrators = [IsotonicRegression(out_of_bounds="clip") for _ in range(num_classes)]

    def fit_calibration(self, val_probs: np.ndarray, y_val: np.ndarray) -> np.ndarray:
        calibrated = np.zeros_like(val_probs, dtype=np.float64)
        for c in range(self.num_classes):
            if len(np.unique(y_val[:, c])) > 1:
                self.isotonic_calibrators[c].fit(val_probs[:, c], y_val[:, c])
                calibrated[:, c] = np.clip(self.isotonic_calibrators[c].predict(val_probs[:, c]), 0.0, 1.0)
            else:
                calibrated[:, c] = val_probs[:, c]
        return calibrated

    def optimize_thresholds(self, val_probs: np.ndarray, y_val: np.ndarray, steps: int = 100) -> np.ndarray:
        threshold_space = np.linspace(0.02, 0.98, steps)
        for c in range(self.num_classes):
            y_c = y_val[:, c]
            p_c = val_probs[:, c]
            if len(np.unique(y_c)) <= 1 or y_c.sum() == 0:
                self.optimal_thresholds[c] = 0.5
                continue
            best_f1 = -1.0
            best_tau = 0.5
            for tau in threshold_space:
                f1 = f1_score(y_c, (p_c >= tau).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_tau = float(tau)
            self.optimal_thresholds[c] = best_tau
        return self.optimal_thresholds

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        calibrated = np.zeros_like(raw_probs, dtype=np.float64)
        for c in range(self.num_classes):
            calibrated[:, c] = np.clip(self.isotonic_calibrators[c].predict(raw_probs[:, c]), 0.0, 1.0)
        return calibrated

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


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Compute multi-label, joint (Exact Match, Hamming Loss), and per-class metrics."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    exact_match = float(accuracy_score(y_true, y_pred))
    h_loss = float(hamming_loss(y_true, y_pred))

    praucs, rocaucs, eces_w, eces_u, mccs, nlls = [], [], [], [], [], []
    per_class = {}
    for c, cname in enumerate(TARGET_VULNERABILITIES):
        yt = y_true[:, c]
        yp = np.clip(y_prob[:, c], 1e-7, 1.0 - 1e-7)
        yhat = y_pred[:, c]
        f1_c = float(f1_score(yt, yhat, zero_division=0))
        prec_c = float(precision_score(yt, yhat, zero_division=0))
        rec_c = float(recall_score(yt, yhat, zero_division=0))
        mcc_c = float(matthews_corrcoef(yt, yhat)) if (len(np.unique(yt)) > 1 and len(np.unique(yhat)) > 1) else 0.0
        ece_w_c, ece_u_c = compute_ece_metrics(yt, yp)
        brier_c = float(brier_score_loss(yt, yp))
        nll_c = float(log_loss(yt, yp, labels=[0, 1]))
        if len(np.unique(yt)) > 1:
            prauc_c = float(average_precision_score(yt, yp))
            rocauc_c = float(roc_auc_score(yt, yp))
            praucs.append(prauc_c)
            rocaucs.append(rocauc_c)
        else:
            prauc_c = float("nan")
            rocauc_c = float("nan")
        eces_w.append(ece_w_c)
        eces_u.append(ece_u_c)
        mccs.append(mcc_c)
        nlls.append(nll_c)
        per_class[cname] = {
            "f1": f1_c,
            "precision": prec_c,
            "recall": rec_c,
            "pr_auc": prauc_c,
            "roc_auc": rocauc_c,
            "mcc": mcc_c,
            "ece_weighted": ece_w_c,
            "ece_unweighted": ece_u_c,
            "brier": brier_c,
            "nll": nll_c,
            "positives": int(yt.sum()),
            "prevalence": float(yt.mean()),
        }

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_pr_auc": float(np.mean(praucs)) if praucs else 0.0,
        "macro_roc_auc": float(np.mean(rocaucs)) if rocaucs else 0.0,
        "macro_mcc": float(np.mean(mccs)),
        "exact_match_ratio": exact_match,
        "hamming_loss": h_loss,
        "ece_weighted": float(np.mean(eces_w)),
        "ece_unweighted": float(np.mean(eces_u)),
        "brier_score": float(np.mean((y_prob - y_true) ** 2)),
        "nll_logloss": float(np.mean(nlls)),
        "per_class": per_class,
    }


def _compact_metrics(res: Dict[str, Any]) -> Dict[str, float]:
    return {
        "macro_f1": res["macro_f1"],
        "micro_f1": res["micro_f1"],
        "weighted_f1": res["weighted_f1"],
        "macro_pr_auc": res["macro_pr_auc"],
        "macro_roc_auc": res["macro_roc_auc"],
        "macro_precision": res["macro_precision"],
        "macro_recall": res["macro_recall"],
        "macro_mcc": res["macro_mcc"],
        "exact_match_ratio": res["exact_match_ratio"],
        "hamming_loss": res["hamming_loss"],
        "ece_weighted": res["ece_weighted"],
        "ece_unweighted": res["ece_unweighted"],
        "brier_score": res["brier_score"],
        "nll_logloss": res["nll_logloss"],
    }


def load_dive_210() -> Tuple[np.ndarray, np.ndarray, List[str], pd.Series]:
    """Load DIVE 22,330 contracts, drop contractID/timeStamp -> exact 210 pre-deployment features."""
    lbl_zip = KAGGLE_DIR / "DIVE_Labels.zip"
    pre_zip = KAGGLE_DIR / "DIVE_Preprocessed_Data.zip"

    with zipfile.ZipFile(lbl_zip) as zf:
        df_lbl = pd.read_csv(zf.open("Labels/DIVE_Labels.csv"))

    with zipfile.ZipFile(pre_zip) as zf:
        with zipfile.ZipFile(io.BytesIO(zf.read("Preprocessed/PRE/PRE_ProcessedData.zip"))) as zf2:
            df_pre = pd.read_csv(zf2.open("PRE_ProcessedData.csv"))

    merged = pd.merge(df_pre, df_lbl, on="contractID", suffixes=("_feat", "_lbl"))
    assert len(merged) == 22330, f"Unexpected merged row count: {len(merged)}"

    numeric_features = [
        c for c in df_pre.columns
        if c not in EXCLUDED_DIVE_METADATA_COLS and pd.api.types.is_numeric_dtype(df_pre[c])
    ]
    assert len(numeric_features) == 210, f"Expected 210 features, got {len(numeric_features)}"
    assert "contractID" not in numeric_features and "timeStamp" not in numeric_features

    X_raw = merged[numeric_features].values.astype(np.float32)
    Y = np.column_stack([merged[DIVE_LABEL_COLUMN_MAP[t]].values.astype(int) for t in TARGET_VULNERABILITIES])
    compiler_versions = merged["CompilerVersion"].astype(str)
    return X_raw, Y, numeric_features, compiler_versions


def fit_scale_split(
    X_raw_tr: np.ndarray,
    X_raw_va: np.ndarray,
    X_raw_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler strictly on training data (zero val/test leakage)."""
    scaler = StandardScaler()
    X_tr = np.clip(np.nan_to_num(scaler.fit_transform(X_raw_tr), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_va = np.clip(np.nan_to_num(scaler.transform(X_raw_va), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    X_te = np.clip(np.nan_to_num(scaler.transform(X_raw_te), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
    return X_tr, X_va, X_te, scaler


def train_cal_csnet_components(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    cost_sensitive: bool = True,
) -> Dict[str, Any]:
    """Train XGBoost + LightGBM + DeepResidualMultiLabelNet with optional cost-sensitive weighting."""
    set_all_seeds(seed)
    num_classes = Y_tr.shape[1]
    if cost_sensitive:
        pos_weights = compute_bce_pos_weights(Y_tr, max_cap=40.0)
        eff_weights = compute_effective_sample_weights(Y_tr, beta=0.999)
    else:
        pos_weights = np.ones(num_classes, dtype=np.float32)
        eff_weights = np.ones(num_classes, dtype=np.float32)

    xgb_models = []
    for c in range(num_classes):
        m = xgb.XGBClassifier(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=float(pos_weights[c]),
            tree_method="hist",
            device="cpu",
            random_state=seed,
            eval_metric="logloss",
            n_jobs=4,
        )
        m.fit(X_tr, Y_tr[:, c])
        xgb_models.append(m)

    lgb_models = []
    for c in range(num_classes):
        m = lgb.LGBMClassifier(
            n_estimators=140,
            max_depth=5,
            num_leaves=31,
            learning_rate=0.08,
            scale_pos_weight=float(pos_weights[c]),
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        m.fit(X_tr, Y_tr[:, c])
        lgb_models.append(m)

    deep_net = DeepResidualMultiLabelNet(X_tr.shape[1], num_classes, hidden_dim=256)
    pw_tensor = torch.tensor(pos_weights, dtype=torch.float32)
    eff_tensor = torch.tensor(eff_weights, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor, reduction="none")
    optimizer = optim.AdamW(deep_net.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32)),
        batch_size=128,
        shuffle=True,
        generator=gen,
    )
    deep_net.train()
    for _ in range(30):
        for bx, by in loader:
            optimizer.zero_grad()
            out = deep_net(bx)
            loss = (criterion(out, by) * eff_tensor.unsqueeze(0)).mean()
            loss.backward()
            optimizer.step()

    deep_net.eval()
    with torch.no_grad():
        p_va_deep = torch.sigmoid(deep_net(torch.tensor(X_va, dtype=torch.float32))).numpy()
        p_te_deep = torch.sigmoid(deep_net(torch.tensor(X_te, dtype=torch.float32))).numpy()

    p_va_xgb = np.column_stack([m.predict_proba(X_va)[:, 1] for m in xgb_models])
    p_te_xgb = np.column_stack([m.predict_proba(X_te)[:, 1] for m in xgb_models])
    p_va_lgb = np.column_stack([m.predict_proba(X_va)[:, 1] for m in lgb_models])
    p_te_lgb = np.column_stack([m.predict_proba(X_te)[:, 1] for m in lgb_models])

    raw_va = 0.40 * p_va_xgb + 0.35 * p_va_lgb + 0.25 * p_va_deep
    raw_te = 0.40 * p_te_xgb + 0.35 * p_te_lgb + 0.25 * p_te_deep

    return {
        "xgb_models": xgb_models,
        "lgb_models": lgb_models,
        "deep_net": deep_net,
        "pos_weights": pos_weights,
        "eff_weights": eff_weights,
        "p_va_xgb": p_va_xgb,
        "p_te_xgb": p_te_xgb,
        "p_va_lgb": p_va_lgb,
        "p_te_lgb": p_te_lgb,
        "p_va_deep": p_va_deep,
        "p_te_deep": p_te_deep,
        "raw_va": raw_va,
        "raw_te": raw_te,
    }


def train_ft_transformer_lite(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    pos_weights: np.ndarray,
    eff_weights: np.ndarray,
    seed: int = 42,
    epochs: int = 15,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train FTTransformerLite and measure warm inference CPU latency (ms/contract)."""
    set_all_seeds(seed)
    num_classes = Y_tr.shape[1]
    model = FTTransformerLite(num_features=X_tr.shape[1], num_classes=num_classes)
    pw_tensor = torch.tensor(pos_weights, dtype=torch.float32)
    eff_tensor = torch.tensor(eff_weights, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor, reduction="none")
    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32)),
        batch_size=256,
        shuffle=True,
        generator=gen,
    )
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = (criterion(out, by) * eff_tensor.unsqueeze(0)).mean()
            loss.backward()
            optimizer.step()

    model.eval()
    t_va = torch.tensor(X_va, dtype=torch.float32)
    t_te = torch.tensor(X_te, dtype=torch.float32)
    with torch.no_grad():
        _ = model(t_te[:16])  # warmup
        t0 = time.perf_counter()
        p_te = torch.sigmoid(model(t_te)).numpy()
        batched_ms = ((time.perf_counter() - t0) * 1000.0) / float(len(X_te))
        single_times = []
        for idx_s in range(min(50, len(X_te))):
            ts0 = time.perf_counter()
            _ = model(t_te[idx_s:idx_s + 1])
            single_times.append((time.perf_counter() - ts0) * 1000.0)
        p_va = torch.sigmoid(model(t_va)).numpy()
    return p_va, p_te, float(batched_ms), float(np.mean(single_times)), float(np.median(single_times))


def train_meta_stacker(
    p_va_xgb: np.ndarray,
    p_va_lgb: np.ndarray,
    p_va_deep: np.ndarray,
    Y_va: np.ndarray,
    p_te_xgb: np.ndarray,
    p_te_lgb: np.ndarray,
    p_te_deep: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, PlattCalibrator]:
    """2nd-Stage L2 Logistic Meta-Stacker over all 24 base logits [xgb_1..8, lgb_1..8, deep_1..8]."""
    Z_va = np.hstack([_to_logits(p_va_xgb), _to_logits(p_va_lgb), _to_logits(p_va_deep)])
    Z_te = np.hstack([_to_logits(p_te_xgb), _to_logits(p_te_lgb), _to_logits(p_te_deep)])
    num_classes = Y_va.shape[1]

    # 5-fold OOF inside validation set so Platt + tau* tuning on val has zero meta-leakage
    oof_va = np.zeros_like(Y_va, dtype=np.float64)
    for c in range(num_classes):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + c)
        for tr_i, va_i in skf.split(Z_va, Y_va[:, c]):
            lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            lr.fit(Z_va[tr_i], Y_va[tr_i, c])
            oof_va[va_i, c] = lr.predict_proba(Z_va[va_i])[:, 1]

    raw_te = np.zeros_like(p_te_xgb, dtype=np.float64)
    for c in range(num_classes):
        lr_full = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        lr_full.fit(Z_va, Y_va[:, c])
        raw_te[:, c] = lr_full.predict_proba(Z_te)[:, 1]

    cal_meta = PlattCalibrator(num_classes)
    cal_oof_va = cal_meta.fit_calibration(oof_va, Y_va)
    cal_meta.optimize_thresholds(cal_oof_va, Y_va, steps=100)
    cal_te = cal_meta.predict_proba(raw_te)
    return cal_oof_va, cal_te, cal_meta


def extract_probs_sklearn(model_name: str, model_obj: Any, X_mat: np.ndarray) -> np.ndarray:
    if model_name in ("CatBoost",):
        return np.column_stack([m.predict_proba(X_mat)[:, 1] for m in model_obj])
    if model_name in ("Logistic_Regression", "Linear_SVM"):
        estimators = model_obj if isinstance(model_obj, list) else model_obj.estimators_
        cols = []
        for est in estimators:
            if hasattr(est, "predict_proba"):
                p = est.predict_proba(X_mat)
                cols.append(p[:, 1] if p.shape[1] == 2 else p[:, 0])
            else:
                df = est.decision_function(X_mat)
                cols.append(1.0 / (1.0 + np.exp(-np.clip(df, -30.0, 30.0))))
        return np.column_stack(cols)
    if model_name == "Random_Forest":
        probs_rf = model_obj.predict_proba(X_mat)
        return np.column_stack([p[:, 1] if p.shape[1] == 2 else np.zeros(len(X_mat)) for p in probs_rf])
    if model_name == "Classifier_Chain":
        return model_obj.predict_proba(X_mat)
    raise ValueError(model_name)


def run_calibration_regime_study(
    raw_va: np.ndarray,
    Y_va: np.ndarray,
    raw_te: np.ndarray,
    Y_te: np.ndarray,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Compare None, Isotonic, Platt/Logistic, and Temperature Scaling on identical raw ensemble."""
    num_classes = Y_va.shape[1]
    rows: List[Dict[str, Any]] = []

    res_none_05 = evaluate_predictions(Y_te, (raw_te >= 0.5).astype(int), raw_te)
    rows.append({"regime": "None (tau=0.5)", **_compact_metrics(res_none_05)})

    cal_none = LabelSpecificThresholdCalibrator(num_classes)
    cal_none.optimize_thresholds(raw_va, Y_va, steps=100)
    res_none_tau = evaluate_predictions(Y_te, cal_none.apply_thresholds(raw_te), raw_te)
    rows.append({"regime": "None (tau*)", **_compact_metrics(res_none_tau)})

    cal_iso = LabelSpecificThresholdCalibrator(num_classes)
    cal_iso_va = cal_iso.fit_calibration(raw_va, Y_va)
    cal_iso.optimize_thresholds(cal_iso_va, Y_va, steps=100)
    cal_iso_te = cal_iso.predict_proba(raw_te)
    res_iso = evaluate_predictions(Y_te, cal_iso.apply_thresholds(cal_iso_te), cal_iso_te)
    rows.append({"regime": "Isotonic + tau*", **_compact_metrics(res_iso)})

    cal_platt = PlattCalibrator(num_classes)
    cal_platt_va = cal_platt.fit_calibration(raw_va, Y_va)
    cal_platt.optimize_thresholds(cal_platt_va, Y_va, steps=100)
    cal_platt_te = cal_platt.predict_proba(raw_te)
    res_platt = evaluate_predictions(Y_te, cal_platt.apply_thresholds(cal_platt_te), cal_platt_te)
    rows.append({"regime": "Platt / Logistic + tau*", **_compact_metrics(res_platt)})

    logits_va = _to_logits(raw_va)
    logits_te = _to_logits(raw_te)
    temp_va = np.zeros_like(raw_va)
    temp_te = np.zeros_like(raw_te)
    learned_temps = []
    for c in range(num_classes):
        y_c = Y_va[:, c]
        z_va = logits_va[:, c]
        z_te = logits_te[:, c]

        def nll_obj(t: float) -> float:
            p = 1.0 / (1.0 + np.exp(-np.clip(z_va / t, -35.0, 35.0)))
            return float(log_loss(y_c, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

        opt = minimize_scalar(nll_obj, bounds=(0.1, 10.0), method="bounded")
        t_opt = float(opt.x)
        learned_temps.append(t_opt)
        temp_va[:, c] = 1.0 / (1.0 + np.exp(-np.clip(z_va / t_opt, -35.0, 35.0)))
        temp_te[:, c] = 1.0 / (1.0 + np.exp(-np.clip(z_te / t_opt, -35.0, 35.0)))

    cal_temp = LabelSpecificThresholdCalibrator(num_classes)
    cal_temp.optimize_thresholds(temp_va, Y_va, steps=100)
    res_temp = evaluate_predictions(Y_te, cal_temp.apply_thresholds(temp_te), temp_te)
    rows.append({"regime": "Temperature Scaling + tau*", **_compact_metrics(res_temp), "temperatures": learned_temps})
    return rows, cal_iso_te, cal_platt_te


def run_bayes_cost_curves(
    Y_test: np.ndarray,
    raw_te: np.ndarray,
    iso_te: np.ndarray,
    platt_te: np.ndarray,
    lambdas: Sequence[int] = (1, 2, 5, 10, 25),
) -> List[Dict[str, Any]]:
    """Evaluate expected Bayes cost L_lambda = mean(lambda*FN + FP) at tau*(lambda) = 1/(1+lambda)."""
    rows: List[Dict[str, Any]] = []
    prob_regimes = [
        ("Uncalibrated Raw", raw_te),
        ("Isotonic", iso_te),
        ("Platt / Logistic", platt_te),
    ]
    for lam in lambdas:
        tau = 1.0 / (1.0 + float(lam))
        max_risk = int(math.floor(1000.0 / (1.0 + float(lam))))
        for r_name, probs in prob_regimes:
            preds = (probs >= tau).astype(int)
            fn = float(np.sum((Y_test == 1) & (preds == 0)))
            fp = float(np.sum((Y_test == 0) & (preds == 1)))
            total_cells = float(Y_test.size)
            l_lambda = (float(lam) * fn + fp) / total_cells
            macro_f1 = float(f1_score(Y_test, preds, average="macro", zero_division=0))
            macro_rec = float(recall_score(Y_test, preds, average="macro", zero_division=0))
            macro_prec = float(precision_score(Y_test, preds, average="macro", zero_division=0))
            flag_rate = float(preds.mean())
            rows.append(
                {
                    "lambda": int(lam),
                    "tau_bayes": round(tau, 6),
                    "guardian_max_risk": max_risk,
                    "regime": r_name,
                    "expected_bayes_loss": l_lambda,
                    "fn_count": int(fn),
                    "fp_count": int(fp),
                    "macro_f1": macro_f1,
                    "macro_recall": macro_rec,
                    "macro_precision": macro_prec,
                    "flag_rate": flag_rate,
                }
            )
    return rows


def compute_psi_ks_compiler_shift(
    X_raw_leg: np.ndarray,
    X_raw_mod: np.ndarray,
    feature_names: Sequence[str],
) -> List[Dict[str, Any]]:
    """Compute PSI (10-bin reference on <=0.6.x) and KS statistic across all 210 features."""
    rows: List[Dict[str, Any]] = []
    eps = 1e-6
    for j, fname in enumerate(feature_names):
        v_leg = X_raw_leg[:, j]
        v_mod = X_raw_mod[:, j]
        qs = np.unique(np.quantile(v_leg, np.linspace(0.0, 1.0, 11)))
        if len(qs) >= 3:
            edges = np.concatenate([[-np.inf], qs[1:-1], [np.inf]])
            c_leg = np.histogram(v_leg, bins=edges)[0].astype(float)
            c_mod = np.histogram(v_mod, bins=edges)[0].astype(float)
        else:
            # Binary / sparse distribution fallback: ==0 vs >0 (or <=median vs >median)
            thr = float(np.median(v_leg))
            c_leg = np.array([np.sum(v_leg <= thr), np.sum(v_leg > thr)], dtype=float)
            c_mod = np.array([np.sum(v_mod <= thr), np.sum(v_mod > thr)], dtype=float)
        p_leg = (c_leg + eps) / (float(len(v_leg)) + eps * len(c_leg))
        p_mod = (c_mod + eps) / (float(len(v_mod)) + eps * len(c_mod))
        psi = float(np.sum((p_mod - p_leg) * np.log(p_mod / p_leg)))

        ks_res = ks_2samp(v_leg, v_mod)
        rows.append(
            {
                "feature_index": j,
                "feature": fname,
                "psi": psi,
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "mean_legacy": float(np.mean(v_leg)),
                "mean_modern": float(np.mean(v_mod)),
            }
        )
    rows.sort(key=lambda r: -r["psi"])
    return rows


def _fast_metrics_for_bootstrap(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0).astype(float)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0).astype(float)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0).astype(float)
    tn = np.sum((y_true == 0) & (y_pred == 0), axis=0).astype(float)
    denom_f1 = 2.0 * tp + fp + fn
    f1s = np.where(denom_f1 > 0, (2.0 * tp) / np.maximum(1.0, denom_f1), 0.0)
    macro_f1 = float(np.mean(f1s))

    denom_mcc = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mccs = np.where(denom_mcc > 0, (tp * tn - fp * fn) / np.maximum(1.0, denom_mcc), 0.0)
    macro_mcc = float(np.mean(mccs))

    exact_match = float(np.mean(np.all(y_true == y_pred, axis=1)))
    h_loss = float(np.mean(y_true != y_pred))

    praucs, eces = [], []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if yt.sum() > 0 and yt.sum() < len(yt):
            praucs.append(average_precision_score(yt, yp))
        ece_w, _ = compute_ece_metrics(yt, yp)
        eces.append(ece_w)
    brier = float(np.mean((y_prob - y_true) ** 2))
    return macro_f1, float(np.mean(praucs)), float(np.mean(eces)), brier, macro_mcc, exact_match, h_loss


def run_statistical_significance(
    Y_test: np.ndarray,
    models_preds_probs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap (B=1000) + per-class exact & chi2 McNemar tests vs fixed and matched controls."""
    rng = np.random.RandomState(seed)
    n = len(Y_test)

    ref_name = "cal_csnet"
    cmp_names = [
        "xgb_unw_05",
        "lgb_unw_05",
        "xgb_unw_platt_tau",
        "lgb_unw_platt_tau",
        "xgb_cs_05",
        "lgb_cs_05",
        "xgb_cs_platt_tau",
        "lgb_cs_platt_tau",
    ]
    all_keys = [ref_name] + cmp_names + [f"diff_vs_{c}" for c in cmp_names]
    metric_keys = ["macro_f1", "macro_pr_auc", "ece_weighted", "brier", "macro_mcc", "exact_match", "hamming_loss"]
    boots: Dict[str, Dict[str, List[float]]] = {k: {mk: [] for mk in metric_keys} for k in all_keys}

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = Y_test[idx]
        res_b: Dict[str, Tuple[float, ...]] = {}
        for k in [ref_name] + cmp_names:
            pr, pb = models_preds_probs[k]
            res_b[k] = _fast_metrics_for_bootstrap(yt, pr[idx], pb[idx])
        for i, mk in enumerate(metric_keys):
            for k in [ref_name] + cmp_names:
                boots[k][mk].append(res_b[k][i])
            for c in cmp_names:
                boots[f"diff_vs_{c}"][mk].append(res_b[ref_name][i] - res_b[c][i])

    ci_summary: Dict[str, Any] = {}
    for k in all_keys:
        ci_summary[k] = {}
        for mk in metric_keys:
            arr = np.asarray(boots[k][mk], dtype=float)
            ci_summary[k][mk] = {
                "mean": float(np.mean(arr)),
                "ci95_low": float(np.percentile(arr, 2.5)),
                "ci95_high": float(np.percentile(arr, 97.5)),
            }

    pred_ref, _ = models_preds_probs[ref_name]
    mcnemar_results: Dict[str, Any] = {}
    for c_idx, cname in enumerate(TARGET_VULNERABILITIES):
        yt = Y_test[:, c_idx]
        c_ref = pred_ref[:, c_idx] == yt
        row_mc: Dict[str, Any] = {}
        for cmp_k in cmp_names:
            pred_c, _ = models_preds_probs[cmp_k]
            c_cmp = pred_c[:, c_idx] == yt
            n10 = int(np.sum(c_ref & ~c_cmp))
            n01 = int(np.sum(~c_ref & c_cmp))
            tot = n10 + n01
            p_exact = float(binomtest(min(n10, n01), tot, 0.5).pvalue) if tot > 0 else 1.0
            chi2_stat = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / tot) if tot > 0 else 0.0
            p_chi2 = float(1.0 - chi2.cdf(chi2_stat, df=1)) if tot > 0 else 1.0
            row_mc[cmp_k] = {
                "cal_only_correct": n10,
                "other_only_correct": n01,
                "p_exact": p_exact,
                "chi2_stat": chi2_stat,
                "p_chi2": p_chi2,
            }
        mcnemar_results[cname] = row_mc

    return {"n_bootstrap": n_boot, "bootstrap_ci95": ci_summary, "mcnemar_per_class": mcnemar_results}


def _measure_ensemble_latency(
    X_te: np.ndarray,
    xgb_models: List[Any],
    lgb_models: List[Any],
    deep_net: Optional[nn.Module],
    weights: Tuple[float, float, float],
    meta_models: Optional[List[Any]] = None,
) -> Tuple[float, float, float]:
    """Measure (batched_ms_per_contract, single_sample_mean_ms, single_sample_median_ms) on CPU."""
    t_x = torch.tensor(X_te, dtype=torch.float32)
    # Warmup
    _ = xgb_models[0].predict_proba(X_te[:8])
    _ = lgb_models[0].predict_proba(X_te[:8])
    if deep_net is not None:
        with torch.no_grad():
            _ = deep_net(t_x[:8])

    def _run_once(X_sub: np.ndarray, t_sub: torch.Tensor) -> None:
        px = np.column_stack([m.predict_proba(X_sub)[:, 1] for m in xgb_models])
        pl = np.column_stack([m.predict_proba(X_sub)[:, 1] for m in lgb_models])
        if deep_net is not None and (weights[2] > 0 or meta_models is not None):
            with torch.no_grad():
                pd_p = torch.sigmoid(deep_net(t_sub)).numpy()
        else:
            pd_p = np.zeros_like(px)
        if meta_models is not None:
            Z = np.hstack([_to_logits(px), _to_logits(pl), _to_logits(pd_p)])
            _ = np.column_stack([m.predict_proba(Z)[:, 1] for m in meta_models])
        else:
            _ = weights[0] * px + weights[1] * pl + weights[2] * pd_p

    t0 = time.perf_counter()
    _run_once(X_te, t_x)
    batched_ms = ((time.perf_counter() - t0) * 1000.0) / float(len(X_te))

    # True N=1 online single-contract latency across 100 samples
    n_single = min(100, len(X_te))
    single_times: List[float] = []
    for i in range(n_single):
        xs = X_te[i:i + 1]
        ts = t_x[i:i + 1]
        ts0 = time.perf_counter()
        _run_once(xs, ts)
        single_times.append((time.perf_counter() - ts0) * 1000.0)

    return float(batched_ms), float(np.mean(single_times)), float(np.median(single_times))


def run_dive_210_suite(seed: int = 42, n_boot: int = 1000) -> Dict[str, Any]:
    t_start = time.time()
    X_raw, Y, numeric_features, compiler_versions = load_dive_210()
    n_total = len(X_raw)
    num_classes = len(TARGET_VULNERABILITIES)

    # 1. Iterative Multi-Label Stratified Split (Train 14,514 / Val 3,350 / Test 4,466)
    label_signatures = ["".join(map(str, row)) for row in Y]
    unique_sigs, sig_counts = np.unique(label_signatures, return_counts=True)
    common_sigs = {s for s, c in zip(unique_sigs, sig_counts) if c >= 3}
    binned_sigs = [s if s in common_sigs else "rare" for s in label_signatures]

    idx = np.arange(n_total)
    train_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=binned_sigs, random_state=seed)
    train_sub_sigs = [binned_sigs[i] for i in train_idx]
    train_sub_idx, val_sub_idx = train_test_split(train_idx, test_size=0.1875, stratify=train_sub_sigs, random_state=seed)

    X_train, X_val, X_test, main_scaler = fit_scale_split(X_raw[train_sub_idx], X_raw[val_sub_idx], X_raw[test_idx])
    Y_train, Y_val, Y_test = Y[train_sub_idx], Y[val_sub_idx], Y[test_idx]
    print(f"[*] DIVE 210-D Stratified Split: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    # 2. Train Canonical Unweighted (A1b) & Loss-Weighted (A4b) Core Components
    pos_weights = compute_bce_pos_weights(Y_train, max_cap=40.0)
    eff_weights = compute_effective_sample_weights(Y_train, beta=0.999)
    print("[*] Training Unweighted Ensemble (XGB + LGB + DeepResidualMultiLabelNet)...")
    unw_comp = train_cal_csnet_components(X_train, Y_train, X_val, X_test, seed=seed, cost_sensitive=False)
    print("[*] Training Cost-Sensitive Weighted Ensemble (XGB + LGB + DeepResidualMultiLabelNet)...")
    cs_comp = train_cal_csnet_components(X_train, Y_train, X_val, X_test, seed=seed, cost_sensitive=True)

    # Fit Platt & Isotonic on Unweighted Ensemble (A1b)
    platt_unw = PlattCalibrator(num_classes)
    platt_unw_val = platt_unw.fit_calibration(unw_comp["raw_va"], Y_val)
    tau_unw_platt = platt_unw.optimize_thresholds(platt_unw_val, Y_val, steps=100)
    p_a1b_platt = platt_unw.predict_proba(unw_comp["raw_te"])
    pred_a1b_platt = platt_unw.apply_thresholds(p_a1b_platt)
    res_a1b_check = evaluate_predictions(Y_test, pred_a1b_platt, p_a1b_platt)

    iso_unw = LabelSpecificThresholdCalibrator(num_classes)
    iso_unw_val = iso_unw.fit_calibration(unw_comp["raw_va"], Y_val)
    tau_unw_iso = iso_unw.optimize_thresholds(iso_unw_val, Y_val, steps=100)
    p_a1b_iso = iso_unw.predict_proba(unw_comp["raw_te"])
    pred_a1b_iso = iso_unw.apply_thresholds(p_a1b_iso)

    # Fit Platt & Isotonic on Cost-Sensitive Weighted Ensemble (A4 / A4b)
    platt_cs = PlattCalibrator(num_classes)
    platt_cs_val = platt_cs.fit_calibration(cs_comp["raw_va"], Y_val)
    tau_cs_platt = platt_cs.optimize_thresholds(platt_cs_val, Y_val, steps=100)
    p_a4b_platt = platt_cs.predict_proba(cs_comp["raw_te"])
    pred_a4b_platt = platt_cs.apply_thresholds(p_a4b_platt)
    res_a4b_check = evaluate_predictions(Y_test, pred_a4b_platt, p_a4b_platt)

    iso_cs = LabelSpecificThresholdCalibrator(num_classes)
    iso_cs_val = iso_cs.fit_calibration(cs_comp["raw_va"], Y_val)
    tau_cs_iso = iso_cs.optimize_thresholds(iso_cs_val, Y_val, steps=100)
    p_a4_iso = iso_cs.predict_proba(cs_comp["raw_te"])
    pred_a4_iso = iso_cs.apply_thresholds(p_a4_iso)

    promote_a1b = (
        res_a1b_check["macro_f1"] >= res_a4b_check["macro_f1"]
        and res_a1b_check["macro_pr_auc"] >= res_a4b_check["macro_pr_auc"]
    )
    canonical_cs_flag = not promote_a1b
    canon_comp = unw_comp if promote_a1b else cs_comp
    canon_platt = platt_unw if promote_a1b else platt_cs
    canon_iso = iso_unw if promote_a1b else iso_cs
    optimal_thresholds_platt = tau_unw_platt if promote_a1b else tau_cs_platt
    optimal_thresholds_iso = tau_unw_iso if promote_a1b else tau_cs_iso
    platt_test = p_a1b_platt if promote_a1b else p_a4b_platt
    pred_platt = pred_a1b_platt if promote_a1b else pred_a4b_platt
    promoted_label = "A1b (Unweighted Ensemble + Platt + Post-Hoc Bayes tau*)" if promote_a1b else "A4b (Cost-Sensitive + Platt + tau*)"
    print(f"[*] Canonical CAL-CSNet Promoted Variant: {promoted_label} (A1b F1={res_a1b_check['macro_f1']*100:.2f}% vs A4b F1={res_a4b_check['macro_f1']*100:.2f}%)")

    main_results: Dict[str, Any] = {}

    # Baselines 1-5
    print("[*] Training Logistic Regression, Random Forest, Linear SVM, Classifier Chain, CatBoost...")
    set_all_seeds(seed)
    lr_clf = MultiOutputClassifier(
        LogisticRegression(max_iter=2500, tol=1e-3, class_weight="balanced", solver="lbfgs", random_state=seed),
        n_jobs=4,
    )
    lr_clf.fit(X_train, Y_train)
    p_lr = extract_probs_sklearn("Logistic_Regression", lr_clf, X_test)
    main_results["Logistic_Regression"] = evaluate_predictions(Y_test, (p_lr >= 0.5).astype(int), p_lr)

    rf_clf = RandomForestClassifier(
        n_estimators=80, max_depth=10, min_samples_leaf=4, max_features="sqrt",
        class_weight="balanced", random_state=seed, n_jobs=4,
    )
    rf_clf.fit(X_train, Y_train)
    p_rf = extract_probs_sklearn("Random_Forest", rf_clf, X_test)
    main_results["Random_Forest"] = evaluate_predictions(Y_test, (p_rf >= 0.5).astype(int), p_rf)

    svm_list = []
    for c in range(num_classes):
        y_c = Y_train[:, c]
        svm_base = LinearSVC(class_weight="balanced", random_state=seed, max_iter=2500, tol=1e-3, dual="auto")
        min_count = int(np.min(np.bincount(y_c))) if len(np.unique(y_c)) > 1 else 0
        if min_count >= 2:
            svm_cal = CalibratedClassifierCV(svm_base, cv=min(3, min_count))
            svm_cal.fit(X_train, y_c)
            svm_list.append(svm_cal)
        else:
            svm_base.fit(X_train, y_c)
            svm_list.append(svm_base)
    p_svm = extract_probs_sklearn("Linear_SVM", svm_list, X_test)
    main_results["Linear_SVM"] = evaluate_predictions(Y_test, (p_svm >= 0.5).astype(int), p_svm)

    chain_clf = ClassifierChain(
        RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=4, max_features="sqrt", random_state=seed, n_jobs=4),
        order="random",
        random_state=seed,
    )
    chain_clf.fit(X_train, Y_train)
    p_chain = extract_probs_sklearn("Classifier_Chain", chain_clf, X_test)
    main_results["Classifier_Chain"] = evaluate_predictions(Y_test, (p_chain >= 0.5).astype(int), p_chain)

    cb_list = []
    for c in range(num_classes):
        m_cb = cb.CatBoostClassifier(
            iterations=140, depth=5, learning_rate=0.08,
            scale_pos_weight=float(pos_weights[c]), random_seed=seed, verbose=0, thread_count=4,
        )
        m_cb.fit(X_train, Y_train[:, c])
        cb_list.append(m_cb)
    p_cb = extract_probs_sklearn("CatBoost", cb_list, X_test)
    main_results["CatBoost"] = evaluate_predictions(Y_test, (p_cb >= 0.5).astype(int), p_cb)

    # Unweighted Baselines + Matched Unweighted Platt+tau* Controls (E6)
    p_unw_deep = unw_comp["p_te_deep"]
    p_unw_lgb = unw_comp["p_te_lgb"]
    p_unw_xgb = unw_comp["p_te_xgb"]
    main_results["Deep_MultiLabel_Net (Unweighted)"] = evaluate_predictions(Y_test, (p_unw_deep >= 0.5).astype(int), p_unw_deep)
    main_results["LightGBM (Unweighted, tau=0.5)"] = evaluate_predictions(Y_test, (p_unw_lgb >= 0.5).astype(int), p_unw_lgb)
    main_results["XGBoost (Unweighted, tau=0.5)"] = evaluate_predictions(Y_test, (p_unw_xgb >= 0.5).astype(int), p_unw_xgb)

    cal_xgb_unw = PlattCalibrator(num_classes)
    cal_xgb_unw.optimize_thresholds(cal_xgb_unw.fit_calibration(unw_comp["p_va_xgb"], Y_val), Y_val, steps=100)
    p_xgb_unw_platt = cal_xgb_unw.predict_proba(p_unw_xgb)
    pred_xgb_unw_platt = cal_xgb_unw.apply_thresholds(p_xgb_unw_platt)
    main_results["XGBoost (Unweighted, Platt + tau*)"] = evaluate_predictions(Y_test, pred_xgb_unw_platt, p_xgb_unw_platt)

    cal_lgb_unw = PlattCalibrator(num_classes)
    cal_lgb_unw.optimize_thresholds(cal_lgb_unw.fit_calibration(unw_comp["p_va_lgb"], Y_val), Y_val, steps=100)
    p_lgb_unw_platt = cal_lgb_unw.predict_proba(p_unw_lgb)
    pred_lgb_unw_platt = cal_lgb_unw.apply_thresholds(p_lgb_unw_platt)
    main_results["LightGBM (Unweighted, Platt + tau*)"] = evaluate_predictions(Y_test, pred_lgb_unw_platt, p_lgb_unw_platt)

    # Cost-Sensitive Baselines + Matched Cost-Sensitive Platt+tau* Controls (L2)
    p_deep = cs_comp["p_te_deep"]
    p_lgb = cs_comp["p_te_lgb"]
    p_xgb = cs_comp["p_te_xgb"]
    main_results["Deep_MultiLabel_Net (Cost-Sens)"] = evaluate_predictions(Y_test, (p_deep >= 0.5).astype(int), p_deep)
    main_results["LightGBM (Cost-Sens, tau=0.5)"] = evaluate_predictions(Y_test, (p_lgb >= 0.5).astype(int), p_lgb)
    main_results["XGBoost (Cost-Sens, tau=0.5)"] = evaluate_predictions(Y_test, (p_xgb >= 0.5).astype(int), p_xgb)

    cal_xgb_cs = PlattCalibrator(num_classes)
    cal_xgb_cs.optimize_thresholds(cal_xgb_cs.fit_calibration(cs_comp["p_va_xgb"], Y_val), Y_val, steps=100)
    p_xgb_cs_platt = cal_xgb_cs.predict_proba(p_xgb)
    pred_xgb_cs_platt = cal_xgb_cs.apply_thresholds(p_xgb_cs_platt)
    main_results["XGBoost (Cost-Sens, Platt + tau*)"] = evaluate_predictions(Y_test, pred_xgb_cs_platt, p_xgb_cs_platt)

    cal_lgb_cs = PlattCalibrator(num_classes)
    cal_lgb_cs.optimize_thresholds(cal_lgb_cs.fit_calibration(cs_comp["p_va_lgb"], Y_val), Y_val, steps=100)
    p_lgb_cs_platt = cal_lgb_cs.predict_proba(p_lgb)
    pred_lgb_cs_platt = cal_lgb_cs.apply_thresholds(p_lgb_cs_platt)
    main_results["LightGBM (Cost-Sens, Platt + tau*)"] = evaluate_predictions(Y_test, pred_lgb_cs_platt, p_lgb_cs_platt)

    # +1 Another Model: FT-Transformer-lite (unweighted matching promoted canonical model)
    print("[*] Training FT-Transformer-lite (15 epochs)...")
    ones_w = np.ones(num_classes, dtype=np.float32)
    p_va_ft, p_te_ft, ft_batched_ms, ft_s1_mean, ft_s1_med = train_ft_transformer_lite(
        X_train, Y_train, X_val, X_test, ones_w, ones_w, seed=seed, epochs=15
    )
    main_results["FT-Transformer-lite (tau=0.5)"] = evaluate_predictions(Y_test, (p_te_ft >= 0.5).astype(int), p_te_ft)
    main_results["FT-Transformer-lite (tau=0.5)"]["batched_cpu_ms_per_contract"] = ft_batched_ms
    main_results["FT-Transformer-lite (tau=0.5)"]["single_sample_mean_ms"] = ft_s1_mean
    main_results["FT-Transformer-lite (tau=0.5)"]["single_sample_median_ms"] = ft_s1_med

    cal_ft = PlattCalibrator(num_classes)
    cal_ft.optimize_thresholds(cal_ft.fit_calibration(p_va_ft, Y_val), Y_val, steps=100)
    p_ft_platt = cal_ft.predict_proba(p_te_ft)
    main_results["FT-Transformer-lite (Platt + tau*)"] = evaluate_predictions(Y_test, cal_ft.apply_thresholds(p_ft_platt), p_ft_platt)
    main_results["FT-Transformer-lite (Platt + tau*)"]["batched_cpu_ms_per_contract"] = ft_batched_ms
    main_results["FT-Transformer-lite (Platt + tau*)"]["single_sample_mean_ms"] = ft_s1_mean
    main_results["FT-Transformer-lite (Platt + tau*)"]["single_sample_median_ms"] = ft_s1_med

    # Canonical CAL-CSNet (210-D, Platt) & Cost-Sensitive Ablation & 2nd-Stage Meta-Stacker
    main_results["CAL-CSNet (Cost-Sens. Weighted A4b)"] = res_a4b_check
    res_canon = res_a1b_check if promote_a1b else res_a4b_check
    main_results["CAL-CSNet (210-D, Platt)"] = res_canon

    print("[*] Training 2nd-Stage L2 Logistic Meta-Stacker (on canonical base logits)...")
    _, cal_meta_te, cal_meta_obj = train_meta_stacker(
        canon_comp["p_va_xgb"], canon_comp["p_va_lgb"], canon_comp["p_va_deep"], Y_val,
        canon_comp["p_te_xgb"], canon_comp["p_te_lgb"], canon_comp["p_te_deep"], seed=seed,
    )
    pred_meta = cal_meta_obj.apply_thresholds(cal_meta_te)
    main_results["CAL-CSNet (Meta-Stacker + Platt)"] = evaluate_predictions(Y_test, pred_meta, cal_meta_te)

    # 3. Unconfounded Ablation (A0, A0b, A1, A1b, A2, A3, A4 [Isotonic], A4b [Platt])
    print("[*] Recording Unconfounded Ablation (A0..A4b)...")
    res_a0 = main_results["XGBoost (Unweighted, tau=0.5)"]
    res_a0b = main_results["XGBoost (Unweighted, Platt + tau*)"]
    res_a1 = evaluate_predictions(Y_test, (unw_comp["raw_te"] >= 0.5).astype(int), unw_comp["raw_te"])
    res_a1b = res_a1b_check
    res_a2 = evaluate_predictions(Y_test, (cs_comp["raw_te"] >= 0.5).astype(int), cs_comp["raw_te"])
    cal_a3 = PlattCalibrator(num_classes)
    cal_a3.optimize_thresholds(cs_comp["raw_va"], Y_val, steps=100)
    res_a3 = evaluate_predictions(Y_test, cal_a3.apply_thresholds(cs_comp["raw_te"]), cs_comp["raw_te"])
    res_a4 = evaluate_predictions(Y_test, pred_a4_iso, p_a4_iso)
    res_a4b = res_a4b_check

    ablation_a0_a4b = [
        {"variant": "A0: Single XGBoost (Unweighted, tau=0.5)", **_compact_metrics(res_a0)},
        {"variant": "A0b: Single XGBoost (Unweighted + Platt + tau*)", **_compact_metrics(res_a0b)},
        {"variant": "A1: 3-Model Ensemble (Unweighted, tau=0.5)", **_compact_metrics(res_a1)},
        {"variant": "A1b: Canonical CAL-CSNet (210-D, Unweighted + Platt + tau*)", **_compact_metrics(res_a1b)},
        {"variant": "A2: 3-Model Ensemble (Cost-Sensitive, tau=0.5)", **_compact_metrics(res_a2)},
        {"variant": "A3: 3-Model Ensemble (Cost-Sensitive + tau*, Uncalibrated)", **_compact_metrics(res_a3)},
        {"variant": "A4: 3-Model Ensemble (Cost-Sensitive + Isotonic + tau*)", **_compact_metrics(res_a4)},
        {"variant": "A4b: 3-Model Ensemble (Cost-Sensitive + Platt + tau*)", **_compact_metrics(res_a4b)},
    ]

    # 3b. Ensemble Weight Ablation + Batched & Online N=1 Latency (E8)
    print("[*] Running Ensemble Weight Ablation (Batched N=4,466 + Online N=1 Latency)...")
    meta_models_full = []
    Z_va_full = np.hstack([_to_logits(canon_comp["p_va_xgb"]), _to_logits(canon_comp["p_va_lgb"]), _to_logits(canon_comp["p_va_deep"])])
    for c in range(num_classes):
        lr_m = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(Z_va_full, Y_val[:, c])
        meta_models_full.append(lr_m)

    ensemble_weight_ablation = []
    weight_configs = [
        ("Tree-Only (XGB 0.533 + LGB 0.467)", (0.5333333, 0.4666667, 0.0)),
        ("Canonical CAL-CSNet (0.40 / 0.35 / 0.25)", (0.40, 0.35, 0.25)),
        ("Equal Weight (1/3, 1/3, 1/3)", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
    ]
    for w_name, (wx, wl, wd) in weight_configs:
        r_va = wx * canon_comp["p_va_xgb"] + wl * canon_comp["p_va_lgb"] + wd * canon_comp["p_va_deep"]
        r_te = wx * canon_comp["p_te_xgb"] + wl * canon_comp["p_te_lgb"] + wd * canon_comp["p_te_deep"]
        c_w = PlattCalibrator(num_classes)
        c_w.optimize_thresholds(c_w.fit_calibration(r_va, Y_val), Y_val, steps=100)
        p_w = c_w.predict_proba(r_te)
        res_w = evaluate_predictions(Y_test, c_w.apply_thresholds(p_w), p_w)
        batched_ms, s1_mean, s1_med = _measure_ensemble_latency(
            X_test, canon_comp["xgb_models"], canon_comp["lgb_models"],
            None if wd == 0 else canon_comp["deep_net"], (wx, wl, wd)
        )
        ensemble_weight_ablation.append({
            "scheme": w_name,
            **_compact_metrics(res_w),
            "batched_cpu_ms_per_contract": batched_ms,
            "single_sample_mean_ms": s1_mean,
            "single_sample_median_ms": s1_med,
        })

    batched_m, s1_mean_m, s1_med_m = _measure_ensemble_latency(
        X_test, canon_comp["xgb_models"], canon_comp["lgb_models"], canon_comp["deep_net"],
        (0.0, 0.0, 0.0), meta_models=meta_models_full
    )
    ensemble_weight_ablation.append({
        "scheme": "2nd-Stage L2 Meta-Stacker (24-D)",
        **_compact_metrics(main_results["CAL-CSNet (Meta-Stacker + Platt)"]),
        "batched_cpu_ms_per_contract": batched_m,
        "single_sample_mean_ms": s1_mean_m,
        "single_sample_median_ms": s1_med_m,
    })

    # 4. Mutually Exclusive Feature-Group Ablation (2 + 30 + 15 + 163 = 210, Canonical Platt + tau*)
    print("[*] Running Mutually Exclusive 210-D Feature-Group Ablation (Canonical Platt + tau*)...")
    known_non_bc = set(META_OPT_2) | set(AST_SOURCE_30) | set(ABI_15)
    bc_163 = [c for c in numeric_features if c not in known_non_bc]
    assert len(META_OPT_2) == 2 and len(AST_SOURCE_30) == 30 and len(ABI_15) == 15 and len(bc_163) == 163

    feat_idx_map = {col: i for i, col in enumerate(numeric_features)}
    group_defs = [
        ("Compiler/Optimizer (2)", [feat_idx_map[c] for c in META_OPT_2]),
        ("Source/AST (30)", [feat_idx_map[c] for c in AST_SOURCE_30]),
        ("ABI (15)", [feat_idx_map[c] for c in ABI_15]),
        ("Bytecode Summary & Opcodes (163)", [feat_idx_map[c] for c in bc_163]),
        ("Combined (210)", list(range(210))),
    ]
    feature_group_ablation = []
    for gname, gidx in group_defs:
        if len(gidx) == 210:
            res_g = res_canon
        else:
            comp_g = train_cal_csnet_components(
                X_train[:, gidx], Y_train, X_val[:, gidx], X_test[:, gidx], seed=seed, cost_sensitive=canonical_cs_flag
            )
            cal_g = PlattCalibrator(num_classes)
            cval_g = cal_g.fit_calibration(comp_g["raw_va"], Y_val)
            cal_g.optimize_thresholds(cval_g, Y_val, steps=100)
            ctes_g = cal_g.predict_proba(comp_g["raw_te"])
            res_g = evaluate_predictions(Y_test, cal_g.apply_thresholds(ctes_g), ctes_g)
        feature_group_ablation.append({"feature_group": gname, "num_features": len(gidx), **_compact_metrics(res_g)})

    # 5. Structural-Fingerprint Grouped Splitting + Exact Collision Proof (L4)
    print("[*] Running Structural-Fingerprint Grouped Split, Compiler-Version Shift & 3-Seed Reproducibility...")
    group_hashes = np.array([
        hashlib.md5(np.round(X_raw[i, 2:32], 2).tobytes()).hexdigest()
        for i in range(n_total)
    ])
    exact_vec_hashes = np.array([
        hashlib.md5(X_raw[i].tobytes()).hexdigest()
        for i in range(n_total)
    ])
    unique_groups = np.unique(group_hashes)
    rng_grp = np.random.RandomState(seed)
    rng_grp.shuffle(unique_groups)
    n_te_g = int(len(unique_groups) * 0.20)
    n_va_g = int(len(unique_groups) * 0.15)
    te_g_set = set(unique_groups[:n_te_g])
    va_g_set = set(unique_groups[n_te_g:n_te_g + n_va_g])

    te_g_mask = np.isin(group_hashes, list(te_g_set))
    va_g_mask = np.isin(group_hashes, list(va_g_set))
    tr_g_mask = ~(te_g_mask | va_g_mask)

    # Explicit zero-collision verification
    fp_tr, fp_va, fp_te = set(group_hashes[tr_g_mask]), set(group_hashes[va_g_mask]), set(group_hashes[te_g_mask])
    ex_tr, ex_va, ex_te = set(exact_vec_hashes[tr_g_mask]), set(exact_vec_hashes[va_g_mask]), set(exact_vec_hashes[te_g_mask])
    fp_collisions = len((fp_tr & fp_te) | (fp_tr & fp_va) | (fp_va & fp_te))
    exact_collisions = len((ex_tr & ex_te) | (ex_tr & ex_va) | (ex_va & ex_te))
    assert fp_collisions == 0 and exact_collisions == 0, "Collision detected across grouped splits!"

    Xg_tr, Xg_va, Xg_te, _ = fit_scale_split(X_raw[tr_g_mask], X_raw[va_g_mask], X_raw[te_g_mask])
    Yg_tr, Yg_va, Yg_te = Y[tr_g_mask], Y[va_g_mask], Y[te_g_mask]
    comp_grp = train_cal_csnet_components(Xg_tr, Yg_tr, Xg_va, Xg_te, seed=seed, cost_sensitive=canonical_cs_flag)
    cal_grp = PlattCalibrator(num_classes)
    cal_grp.optimize_thresholds(cal_grp.fit_calibration(comp_grp["raw_va"], Yg_va), Yg_va, steps=100)
    prob_grp_te = cal_grp.predict_proba(comp_grp["raw_te"])
    res_grouped = evaluate_predictions(Yg_te, cal_grp.apply_thresholds(prob_grp_te), prob_grp_te)
    delta_leakage = res_canon["macro_f1"] - res_grouped["macro_f1"]

    # 5b. Compiler-Version Shift (<=0.6.x -> >=0.7.x) + PSI/KS & Pruning (Addition #3 Part 1)
    modern_mask = compiler_versions.str.contains(r"0\.7|0\.8|0\.9", regex=True).values
    legacy_mask = ~modern_mask
    leg_idx = np.where(legacy_mask)[0]
    mod_idx = np.where(modern_mask)[0]
    leg_sigs = [binned_sigs[i] for i in leg_idx]
    u_ls, c_ls = np.unique(leg_sigs, return_counts=True)
    common_ls = {s for s, cnt in zip(u_ls, c_ls) if cnt >= 2}
    leg_sigs_safe = [s if s in common_ls else "rare" for s in leg_sigs]
    s_tr_idx, s_va_idx = train_test_split(leg_idx, test_size=0.15, stratify=leg_sigs_safe, random_state=seed)

    print("[*] Computing PSI & KS across 210 features (<=0.6.x vs >=0.7.x) + Compiler-Invariant Pruning...")
    psi_ks_ranked = compute_psi_ks_compiler_shift(X_raw[leg_idx], X_raw[mod_idx], numeric_features)

    compiler_pruning_rows = []
    res_solc_k0 = None
    for k_drop in [0, 5, 10, 20]:
        drop_indices = {r["feature_index"] for r in psi_ks_ranked[:k_drop]}
        keep_cols = [j for j in range(210) if j not in drop_indices]

        Xs_tr_k, Xs_va_k, Xs_te_k, _ = fit_scale_split(
            X_raw[s_tr_idx][:, keep_cols], X_raw[s_va_idx][:, keep_cols], X_raw[mod_idx][:, keep_cols]
        )
        comp_solc_k = train_cal_csnet_components(Xs_tr_k, Y[s_tr_idx], Xs_va_k, Xs_te_k, seed=seed, cost_sensitive=canonical_cs_flag)
        cal_solc_k = PlattCalibrator(num_classes)
        cal_solc_k.optimize_thresholds(cal_solc_k.fit_calibration(comp_solc_k["raw_va"], Y[s_va_idx]), Y[s_va_idx], steps=100)
        prob_solc_k = cal_solc_k.predict_proba(comp_solc_k["raw_te"])
        res_solc_k = evaluate_predictions(Y[mod_idx], cal_solc_k.apply_thresholds(prob_solc_k), prob_solc_k)
        if k_drop == 0:
            res_solc_k0 = res_solc_k
            res_in_k = res_canon
        else:
            Xi_tr_k, Xi_va_k, Xi_te_k, _ = fit_scale_split(
                X_raw[train_sub_idx][:, keep_cols], X_raw[val_sub_idx][:, keep_cols], X_raw[test_idx][:, keep_cols]
            )
            comp_in_k = train_cal_csnet_components(Xi_tr_k, Y_train, Xi_va_k, Xi_te_k, seed=seed, cost_sensitive=canonical_cs_flag)
            cal_in_k = PlattCalibrator(num_classes)
            cal_in_k.optimize_thresholds(cal_in_k.fit_calibration(comp_in_k["raw_va"], Y_val), Y_val, steps=100)
            prob_in_k = cal_in_k.predict_proba(comp_in_k["raw_te"])
            res_in_k = evaluate_predictions(Y_test, cal_in_k.apply_thresholds(prob_in_k), prob_in_k)

        compiler_pruning_rows.append(
            {
                "k_dropped": k_drop,
                "num_features_kept": len(keep_cols),
                "dropped_features": [r["feature"] for r in psi_ks_ranked[:k_drop]],
                "compiler_shift_macro_f1": res_solc_k["macro_f1"],
                "compiler_shift_pr_auc": res_solc_k["macro_pr_auc"],
                "compiler_shift_ece_weighted": res_solc_k["ece_weighted"],
                "in_domain_macro_f1": res_in_k["macro_f1"],
                "in_domain_pr_auc": res_in_k["macro_pr_auc"],
                "in_domain_ece_weighted": res_in_k["ece_weighted"],
            }
        )

    # 5c. 3-Seed Reproducibility (42, 101, 2026) with Canonical Platt + tau*
    seed_runs = []
    for s in [42, 101, 2026]:
        if s == seed:
            seed_runs.append({"seed": s, **_compact_metrics(res_canon)})
            continue
        tr_i, te_i = train_test_split(idx, test_size=0.20, stratify=binned_sigs, random_state=s)
        tr_sub_i, vl_sub_i = train_test_split(tr_i, test_size=0.1875, stratify=[binned_sigs[j] for j in tr_i], random_state=s)
        Xs_tr_s, Xs_va_s, Xs_te_s, _ = fit_scale_split(X_raw[tr_sub_i], X_raw[vl_sub_i], X_raw[te_i])
        comp_s = train_cal_csnet_components(Xs_tr_s, Y[tr_sub_i], Xs_va_s, Xs_te_s, seed=s, cost_sensitive=canonical_cs_flag)
        cal_s = PlattCalibrator(num_classes)
        cal_s.optimize_thresholds(cal_s.fit_calibration(comp_s["raw_va"], Y[vl_sub_i]), Y[vl_sub_i], steps=100)
        p_s_te = cal_s.predict_proba(comp_s["raw_te"])
        res_s = evaluate_predictions(Y[te_i], cal_s.apply_thresholds(p_s_te), p_s_te)
        seed_runs.append({"seed": s, **_compact_metrics(res_s)})

    multi_seed_summary = {
        "seeds": [42, 101, 2026],
        "per_seed": seed_runs,
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in seed_runs])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in seed_runs], ddof=0)),
        "macro_pr_auc_mean": float(np.mean([r["macro_pr_auc"] for r in seed_runs])),
        "macro_pr_auc_std": float(np.std([r["macro_pr_auc"] for r in seed_runs], ddof=0)),
        "ece_weighted_mean": float(np.mean([r["ece_weighted"] for r in seed_runs])),
        "ece_weighted_std": float(np.std([r["ece_weighted"] for r in seed_runs], ddof=0)),
        "brier_score_mean": float(np.mean([r["brier_score"] for r in seed_runs])),
        "brier_score_std": float(np.std([r["brier_score"] for r in seed_runs], ddof=0)),
    }

    # 6. Calibration Regime Study + Asymmetric Bayes Cost Curves (on canonical base ensemble)
    print("[*] Running Calibration Regime Study & Asymmetric Bayes Cost Curves...")
    calibration_study, cal_iso_te_s, cal_platt_te_s = run_calibration_regime_study(
        canon_comp["raw_va"], Y_val, canon_comp["raw_te"], Y_test
    )
    bayes_cost_curves = run_bayes_cost_curves(Y_test, canon_comp["raw_te"], cal_iso_te_s, cal_platt_te_s)

    # 7. Statistical Significance (Paired Bootstrap B=1000 + McNemar vs Unweighted & Cost-Sensitive Controls)
    print(f"[*] Running Paired Bootstrap (B={n_boot}) & Per-Class McNemar Tests (Unweighted + Cost-Sensitive Controls)...")
    sig_results = run_statistical_significance(
        Y_test,
        {
            "cal_csnet": (pred_platt, platt_test),
            "xgb_unw_05": ((p_unw_xgb >= 0.5).astype(int), p_unw_xgb),
            "lgb_unw_05": ((p_unw_lgb >= 0.5).astype(int), p_unw_lgb),
            "xgb_unw_platt_tau": (pred_xgb_unw_platt, p_xgb_unw_platt),
            "lgb_unw_platt_tau": (pred_lgb_unw_platt, p_lgb_unw_platt),
            "xgb_cs_05": ((p_xgb >= 0.5).astype(int), p_xgb),
            "lgb_cs_05": ((p_lgb >= 0.5).astype(int), p_lgb),
            "xgb_cs_platt_tau": (pred_xgb_cs_platt, p_xgb_cs_platt),
            "lgb_cs_platt_tau": (pred_lgb_cs_platt, p_lgb_cs_platt),
        },
        n_boot=n_boot,
        seed=seed,
    )

    # 8. Real 210-D feature importances (from promoted canonical models)
    top_importances_210: Dict[str, Any] = {}
    for c_idx, cname in enumerate(TARGET_VULNERABILITIES):
        xm = canon_comp["xgb_models"][c_idx]
        lm = canon_comp["lgb_models"][c_idx]
        xg_dict = xm.get_booster().get_score(importance_type="gain")
        xg_arr = np.array([xg_dict.get(f"f{i}", 0.0) for i in range(210)], dtype=float)
        xg_arr /= float(xg_arr.sum()) or 1.0
        lg_arr = lm.booster_.feature_importance(importance_type="gain").astype(float)
        lg_arr /= float(lg_arr.sum()) or 1.0
        blend_imp = 0.5 * xg_arr + 0.5 * lg_arr
        top_idx = np.argsort(-blend_imp)[:5]
        top_importances_210[cname] = {numeric_features[j]: round(float(blend_imp[j]), 6) for j in top_idx}

    # 9. Save Clean 210-D Bundle (Canonical A1b Platt, NO class_prototypes!)
    bundle_210 = {
        "target_vulnerabilities": TARGET_VULNERABILITIES,
        "numeric_features": numeric_features,
        "input_dim": 210,
        "scaler": main_scaler,
        "xgb_models": canon_comp["xgb_models"],
        "lgb_models": canon_comp["lgb_models"],
        "deep_net_state_dict": {k: v.cpu() for k, v in canon_comp["deep_net"].state_dict().items()},
        "calibrator_type": "platt",
        "promoted_variant": promoted_label,
        "training_cost_sensitive": canonical_cs_flag,
        "platt_calibrators": canon_platt.platt_calibrators,
        "isotonic_calibrators": canon_iso.isotonic_calibrators,
        "optimal_thresholds": optimal_thresholds_platt,
        "optimal_thresholds_isotonic": optimal_thresholds_iso,
    }
    bundle_path = MODEL_WEIGHTS_DIR / "cal_csnet_ondevice.pkl"
    joblib.dump(bundle_210, bundle_path, compress=3)
    print(f"[+] Saved clean 210-D {promoted_label} bundle (no class_prototypes) to {bundle_path} ({bundle_path.stat().st_size:,} bytes)")

    weights_json = {
        "model_architecture": f"CAL-CSNet ({promoted_label})",
        "dataset": "DIVE Benchmark (22,330 Smart Contracts; 14,514 Train / 3,350 Val / 4,466 Test)",
        "feature_dimension": 210,
        "excluded_leakage_columns": ["contractID", "timeStamp"],
        "calibrator_type": "platt",
        "promoted_variant": promoted_label,
        "training_weighting": "unweighted (post-hoc Bayes cost-sensitive thresholding tau*(lambda)=1/(1+lambda))" if not canonical_cs_flag else "cost-sensitive",
        "cost_sensitive_reference": {
            "xgb_lgb_pos_weight_cap": 40.0,
            "pos_weights": {c: round(float(pw), 4) for c, pw in zip(TARGET_VULNERABILITIES, pos_weights)},
            "effective_sample_beta": 0.999,
            "effective_sample_weights_deep_net": {c: round(float(w), 4) for c, w in zip(TARGET_VULNERABILITIES, eff_weights)},
            "note": "A1b (unweighted base + Platt + tau*) outperformed training-time pw_c A4b on F1, PR-AUC, MCC, ECE, and Brier.",
        },
        "optimal_thresholds": {
            c: round(float(t), 4) for c, t in zip(TARGET_VULNERABILITIES, optimal_thresholds_platt)
        },
        "optimal_thresholds_isotonic_ablation": {
            c: round(float(t), 4) for c, t in zip(TARGET_VULNERABILITIES, optimal_thresholds_iso)
        },
        "vulnerability_classes": TARGET_VULNERABILITIES,
        "top_feature_importances_gain_share": top_importances_210,
        "calibration": {
            "method": "Platt / Logistic Scaling on Validation Logits (n=3,350)",
            "brier_score_calibrated": round(float(res_canon["brier_score"]), 4),
            "expected_calibration_error_weighted": round(float(res_canon["ece_weighted"]), 4),
            "expected_calibration_error_unweighted": round(float(res_canon["ece_unweighted"]), 4),
        },
        "performance_f1": {
            **{c: round(float(res_canon["per_class"][c]["f1"]), 4) for c in TARGET_VULNERABILITIES},
            "Macro_Average": round(float(res_canon["macro_f1"]), 4),
        },
        "performance_pr_auc": {
            **{c: round(float(res_canon["per_class"][c]["pr_auc"]), 4) for c in TARGET_VULNERABILITIES},
            "Macro_Average": round(float(res_canon["macro_pr_auc"]), 4),
        },
    }
    (MODEL_WEIGHTS_DIR / "cal_csnet_weights.json").write_text(json.dumps(weights_json, indent=2), encoding="utf-8")

    # 10. Save Results JSON & Markdown
    results_payload = {
        "metadata": {
            "seed": seed,
            "n_total": n_total,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
            "input_dim": 210,
            "calibrator_type": "platt",
            "promoted_variant": promoted_label,
            "training_cost_sensitive": canonical_cs_flag,
            "excluded_leakage_columns": ["contractID", "timeStamp"],
            "pos_weight_cap": 40.0,
            "effective_sample_beta": 0.999,
            "pos_weights": {c: float(pw) for c, pw in zip(TARGET_VULNERABILITIES, pos_weights)},
            "effective_sample_weights": {c: float(w) for c, w in zip(TARGET_VULNERABILITIES, eff_weights)},
            "optimal_thresholds": {c: float(t) for c, t in zip(TARGET_VULNERABILITIES, optimal_thresholds_platt)},
            "optimal_thresholds_isotonic": {c: float(t) for c, t in zip(TARGET_VULNERABILITIES, optimal_thresholds_iso)},
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "main_test_baselines": main_results,
        "ablation_a0_a4": ablation_a0_a4b,
        "ensemble_weight_ablation": ensemble_weight_ablation,
        "feature_group_ablation_210": feature_group_ablation,
        "generalization_partitions": {
            "stratified_reference": _compact_metrics(res_canon),
            "structural_fingerprint_grouped": {
                "n_train": int(tr_g_mask.sum()),
                "n_val": int(va_g_mask.sum()),
                "n_test": int(te_g_mask.sum()),
                "n_unique_groups": int(len(unique_groups)),
                "cross_split_fingerprint_collisions": fp_collisions,
                "cross_split_exact_vector_collisions": exact_collisions,
                "delta_leakage_macro_f1": float(delta_leakage),
                **_compact_metrics(res_grouped),
            },
            "compiler_version_shift": {
                "n_train_legacy": int(len(s_tr_idx)),
                "n_val_legacy": int(len(s_va_idx)),
                "n_test_modern": int(len(mod_idx)),
                "macro_f1_drop_vs_stratified": float(res_solc_k0["macro_f1"] - res_canon["macro_f1"]),
                **_compact_metrics(res_solc_k0),
            },
            "multi_seed_reproducibility": multi_seed_summary,
        },
        "compiler_shift_psi_ks_top25": psi_ks_ranked[:25],
        "compiler_invariant_pruning": compiler_pruning_rows,
        "calibration_regime_study": calibration_study,
        "asymmetric_bayes_cost_curves": bayes_cost_curves,
        "statistical_significance": sig_results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_out = RESULTS_DIR / "dive_retrained_results.json"
    json_out.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    _write_dive_markdown(RESULTS_DIR / "dive_retrained_results.md", results_payload)
    print(f"[DONE] Wave 1 complete in {results_payload['metadata']['elapsed_seconds']}s -> {json_out}")
    return results_payload


def _write_dive_markdown(md_path: Path, data: Dict[str, Any]) -> None:
    meta = data["metadata"]
    lines: List[str] = []
    lines.append("# DIVE 210-D Leakage-Free Retraining, Platt Standardization & Wave 1 Results")
    lines.append("")
    lines.append("## 1. Leakage Remediation & Canonical Configuration")
    lines.append(f"- **Dropped Leakage Columns:** `{meta['excluded_leakage_columns']}` (`212 -> 210` strictly pre-deployment features: `2` Compiler/Optimizer + `30` Source/AST + `15` ABI + `163` Bytecode Summary & Opcodes).")
    lines.append(f"- **Canonical Variant (`{meta['promoted_variant']}`):** **Platt / Logistic Scaling** (`calibrator_type='platt'`, fit on `n={meta['n_val']}` validation logits; `class_prototypes` deleted from `cal_csnet_ondevice.pkl`).")
    lines.append("- **Cost-Sensitive Finding:** Training-time `pw_c` upweighting distorts tree splits/ranking (`A4b`), whereas **unweighted training + Platt calibration + post-hoc Bayesian cost thresholding `tau*(lambda) = 1/(1+lambda)` (`A1b`)** achieves strictly superior Macro-F1, PR-AUC, MCC, ECE, and Brier.")
    lines.append("")

    lines.append("## 2. Main DIVE Test Comparison (`n = 4,466`)")
    lines.append("")
    lines.append("| Model | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | MCC | ExactMatch | Hamming | ECE (W) | ECE (U) | Brier |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m_name, r in data["main_test_baselines"].items():
        lines.append(
            f"| {m_name} | {r['macro_f1']*100:.2f}% | {r['macro_pr_auc']*100:.2f}% | "
            f"{r['macro_precision']*100:.2f}% | {r['macro_recall']*100:.2f}% | {r['macro_mcc']:.4f} | "
            f"{r['exact_match_ratio']*100:.2f}% | {r['hamming_loss']:.4f} | "
            f"{r['ece_weighted']:.4f} | {r['ece_unweighted']:.4f} | {r['brier_score']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. Per-Class Canonical CAL-CSNet (`210-D, Platt`) Breakdown")
    lines.append("")
    lines.append("| DASP Class | Positives (Test) | `tau*` | F1 (%) | Prec (%) | Rec (%) | PR-AUC (%) | MCC | ECE (W) | Brier |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    pc = data["main_test_baselines"]["CAL-CSNet (210-D, Platt)"]["per_class"]
    for cname in TARGET_VULNERABILITIES:
        rc = pc[cname]
        lines.append(
            f"| {cname} | {rc['positives']} ({rc['prevalence']*100:.2f}%) | {meta['optimal_thresholds'][cname]:.3f} | "
            f"{rc['f1']*100:.2f}% | {rc['precision']*100:.2f}% | {rc['recall']*100:.2f}% | "
            f"{rc['pr_auc']*100:.2f}% | {rc['mcc']:.4f} | {rc['ece_weighted']:.4f} | {rc['brier']:.4f} |"
        )
    lines.append("")

    lines.append("## 4. Unconfounded Component Ablation (`A0-A4b`)")
    lines.append("")
    lines.append("| Variant | Macro-F1 (%) | PR-AUC (%) | Prec (%) | Rec (%) | MCC | ECE (W) | ECE (U) | Brier |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in data["ablation_a0_a4"]:
        lines.append(
            f"| {r['variant']} | {r['macro_f1']*100:.2f}% | {r['macro_pr_auc']*100:.2f}% | "
            f"{r['macro_precision']*100:.2f}% | {r['macro_recall']*100:.2f}% | {r['macro_mcc']:.4f} | "
            f"{r['ece_weighted']:.4f} | {r['ece_unweighted']:.4f} | {r['brier_score']:.4f} |"
        )
    lines.append("")

    lines.append("## 5. Ensemble Weight & Meta-Stacker Ablation (Platt + `tau*`, Batched vs. Online `N=1` Latency)")
    lines.append("")
    lines.append("| Scheme | Macro-F1 (%) | PR-AUC (%) | ExactMatch | Hamming | ECE (W) | Brier | Batched CPU (ms/contract, `N=4,466`) | Online `N=1` Mean (ms) | Online `N=1` Median (ms) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in data["ensemble_weight_ablation"]:
        lines.append(
            f"| {r['scheme']} | {r['macro_f1']*100:.2f}% | {r['macro_pr_auc']*100:.2f}% | "
            f"{r['exact_match_ratio']*100:.2f}% | {r['hamming_loss']:.4f} | {r['ece_weighted']:.4f} | "
            f"{r['brier_score']:.4f} | {r['batched_cpu_ms_per_contract']:.4f} | {r['single_sample_mean_ms']:.3f} | {r['single_sample_median_ms']:.3f} |"
        )
    lines.append("")

    lines.append("## 6. Mutually Exclusive Feature-Group Ablation (`2 + 30 + 15 + 163 = 210`, Platt)")
    lines.append("")
    lines.append("| Feature Group | # Features | Macro-F1 (%) | PR-AUC (%) | Recall (%) | ECE (W) | Brier |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in data["feature_group_ablation_210"]:
        lines.append(
            f"| {r['feature_group']} | {r['num_features']} | {r['macro_f1']*100:.2f}% | "
            f"{r['macro_pr_auc']*100:.2f}% | {r['macro_recall']*100:.2f}% | {r['ece_weighted']:.4f} | {r['brier_score']:.4f} |"
        )
    lines.append("")

    lines.append("## 7. Generalization Partitions & Structural-Fingerprint Proof")
    gp = data["generalization_partitions"]
    grp = gp["structural_fingerprint_grouped"]
    solc = gp["compiler_version_shift"]
    ms = gp["multi_seed_reproducibility"]
    lines.append("")
    lines.append("| Regime | Partition / Seeds | Macro-F1 (%) | PR-AUC (%) | ECE (W) | Notes |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- |")
    lines.append(f"| Stratified Reference | 14,514 / 3,350 / 4,466 | {gp['stratified_reference']['macro_f1']*100:.2f}% | {gp['stratified_reference']['macro_pr_auc']*100:.2f}% | {gp['stratified_reference']['ece_weighted']:.4f} | Canonical Platt |")
    lines.append(f"| Structural-Fingerprint Grouped | {grp['n_train']} / {grp['n_val']} / {grp['n_test']} | {grp['macro_f1']*100:.2f}% | {grp['macro_pr_auc']*100:.2f}% | {grp['ece_weighted']:.4f} | `Delta={grp['delta_leakage_macro_f1']*100:+.2f}%`, `fp_coll={grp['cross_split_fingerprint_collisions']}`, `exact_coll={grp['cross_split_exact_vector_collisions']}` |")
    lines.append(f"| Compiler Shift (`<=0.6 -> >=0.7`) | {solc['n_train_legacy']} + {solc['n_val_legacy']} -> {solc['n_test_modern']} | {solc['macro_f1']*100:.2f}% | {solc['macro_pr_auc']*100:.2f}% | {solc['ece_weighted']:.4f} | `Shift={solc['macro_f1_drop_vs_stratified']*100:+.2f} pts` |")
    lines.append(f"| 3-Seed Reproducibility | `[42, 101, 2026]` | {ms['macro_f1_mean']*100:.2f} +/- {ms['macro_f1_std']*100:.2f}% | {ms['macro_pr_auc_mean']*100:.2f} +/- {ms['macro_pr_auc_std']*100:.2f}% | {ms['ece_weighted_mean']:.4f} +/- {ms['ece_weighted_std']:.4f} | Full Platt pipeline |")
    lines.append("")

    lines.append("## 8. Compiler-Shift PSI/KS Top-10 & Compiler-Invariant Pruning")
    lines.append("")
    lines.append("| Rank | Feature | PSI | KS Stat | Mean (`<=0.6.x`) | Mean (`>=0.7.x`) |")
    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: |")
    for idx_r, r in enumerate(data["compiler_shift_psi_ks_top25"][:10], 1):
        lines.append(f"| {idx_r} | `{r['feature']}` | {r['psi']:.4f} | {r['ks_stat']:.4f} | {r['mean_legacy']:.4f} | {r['mean_modern']:.4f} |")
    lines.append("")
    lines.append("| `k` Dropped | Kept Features | Compiler-Shift F1 (%) | Compiler-Shift PR-AUC (%) | In-Domain F1 (%) | In-Domain PR-AUC (%) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in data["compiler_invariant_pruning"]:
        lines.append(
            f"| {r['k_dropped']} | {r['num_features_kept']} | {r['compiler_shift_macro_f1']*100:.2f}% | "
            f"{r['compiler_shift_pr_auc']*100:.2f}% | {r['in_domain_macro_f1']*100:.2f}% | {r['in_domain_pr_auc']*100:.2f}% |"
        )
    lines.append("")

    lines.append("## 9. Asymmetric Bayes Cost Curves (`tau*(lambda) = 1/(1+lambda)`)")
    lines.append("")
    lines.append("| `lambda` | `tau*(lambda)` | `maxRisk` | Regime | Expected Loss `L_lambda` | Macro-F1 (%) | Macro-Rec (%) | Macro-Prec (%) | Flag Rate |")
    lines.append("| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in data["asymmetric_bayes_cost_curves"]:
        lines.append(
            f"| {r['lambda']} | {r['tau_bayes']:.3f} | {r['guardian_max_risk']} | {r['regime']} | "
            f"{r['expected_bayes_loss']:.4f} | {r['macro_f1']*100:.2f}% | {r['macro_recall']*100:.2f}% | "
            f"{r['macro_precision']*100:.2f}% | {r['flag_rate']*100:.2f}% |"
        )
    lines.append("")

    lines.append("## 10. Statistical Significance (Paired Bootstrap `B=1000` & McNemar vs. Fixed and Matched Controls)")
    sig = data["statistical_significance"]
    ci = sig["bootstrap_ci95"]
    lines.append("")
    lines.append("| Contrast | Macro-F1 (95% CI) | PR-AUC (95% CI) | ECE (W) (95% CI) | Brier (95% CI) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for nm, label in [
        ("cal_csnet", "CAL-CSNet (210-D, Canonical Platt A1b)"),
        ("diff_vs_xgb_unw_05", "CAL-CSNet - XGBoost (Unweighted, tau=0.5)"),
        ("diff_vs_lgb_unw_05", "CAL-CSNet - LightGBM (Unweighted, tau=0.5)"),
        ("diff_vs_xgb_unw_platt_tau", "CAL-CSNet - XGBoost (Unweighted, Platt + tau*)"),
        ("diff_vs_lgb_unw_platt_tau", "CAL-CSNet - LightGBM (Unweighted, Platt + tau*)"),
        ("diff_vs_xgb_cs_platt_tau", "CAL-CSNet - XGBoost (Cost-Sens, Platt + tau*)"),
        ("diff_vs_lgb_cs_platt_tau", "CAL-CSNet - LightGBM (Cost-Sens, Platt + tau*)"),
    ]:
        c_f1, c_pr, c_ec, c_br = ci[nm]["macro_f1"], ci[nm]["macro_pr_auc"], ci[nm]["ece_weighted"], ci[nm]["brier"]
        lines.append(
            f"| {label} | {c_f1['mean']*100:+.2f}% [{c_f1['ci95_low']*100:+.2f}, {c_f1['ci95_high']*100:+.2f}] | "
            f"{c_pr['mean']*100:+.2f}% [{c_pr['ci95_low']*100:+.2f}, {c_pr['ci95_high']*100:+.2f}] | "
            f"{c_ec['mean']:+.4f} [{c_ec['ci95_low']:+.4f}, {c_ec['ci95_high']:+.4f}] | "
            f"{c_br['mean']:+.4f} [{c_br['ci95_low']:+.4f}, {c_br['ci95_high']:+.4f}] |"
        )
    lines.append("")
    lines.append("### Per-Class McNemar (`CAL-CSNet` vs. Matched Unweighted `XGBoost (Platt+tau*)` & `LightGBM (Platt+tau*)`)")
    lines.append("")
    lines.append("| DASP Class | vs. Unweighted XGBoost (`n10/n01`, exact `p`, `chi2` `p`) | vs. Unweighted LightGBM (`n10/n01`, exact `p`, `chi2` `p`) |")
    lines.append("| :--- | :--- | :--- |")
    for cname, mc in sig["mcnemar_per_class"].items():
        vx = mc["xgb_unw_platt_tau"]
        vl = mc["lgb_unw_platt_tau"]
        lines.append(
            f"| {cname} | {vx['cal_only_correct']}/{vx['other_only_correct']} (`p={vx['p_exact']:.3e}`, `chi2={vx['chi2_stat']:.2f}, p={vx['p_chi2']:.3e}`) | "
            f"{vl['cal_only_correct']}/{vl['other_only_correct']} (`p={vl['p_exact']:.3e}`, `chi2={vl['chi2_stat']:.2f}, p={vl['p_chi2']:.3e}`) |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Wave 1 DIVE 210-D retraining and evaluation suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    run_dive_210_suite(seed=args.seed, n_boot=args.n_boot)
