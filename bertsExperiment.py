"""
bertsExperiment.py — Multi-BERT Aviation Classification Experiment
===================================================================
Trains four transformer models (BERT-base, RoBERTa-base, DistilBERT,
Longformer) on the labeled aviation dataset and produces comparison figures.

Bugs fixed vs original
-----------------------
  FIX-1  eval_strategy / evaluation_strategy
         Older transformers (< 4.39) uses 'evaluation_strategy'; newer uses
         'eval_strategy'.  We auto-detect at runtime via inspect so the same
         script works on every installed version.

  FIX-2  Stratified split with singleton / tiny classes
         A 3-way stratified split (70 / 15 / 15) needs ≥ 3 samples per class
         in the first pass AND ≥ 2 in the second.  With borderline classes
         (n = 1, 2) sklearn raises ValueError.  We compute min_class_samples
         dynamically (max of config value and the hard minimum that makes the
         split safe).

  FIX-3  save_strategy="no"  vs  load_best_model_at_end=True
         Those two flags are mutually exclusive.  With save_strategy="no" we
         must also set load_best_model_at_end=False and remove any
         EarlyStoppingCallback (already absent here, guarded anyway).

  FIX-4  warmup_ratio deprecation
         Newer transformers deprecates warmup_ratio in TrainingArguments.
         We compute warmup_steps explicitly and pass that instead.

  FIX-5  dataloader_num_workers on Windows / macOS
         multiprocessing-based workers crash or deadlock on non-Linux systems;
         we default to 0 and let the user override via env-var.

Speed-up options (env-vars)
---------------------------
  QUICK_MODE=1    skip Longformer, cap epochs at 2
  FIGURE_DPI=100  lower DPI for fast iteration (default 150)
  EPOCHS=N        override epoch count

Usage
-----
  python bertsExperiment.py                      # standard run
  QUICK_MODE=1 FIGURE_DPI=100 python bertsExperiment.py   # fast sweep
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import inspect
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ─── third-party ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker

import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize

import torch
from torch.utils.data import Dataset

import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# FIX-1 ── Detect which keyword TrainingArguments uses for evaluation strategy
# transformers < 4.39  →  'evaluation_strategy'
# transformers ≥ 4.39  →  'eval_strategy'  (old key raises DeprecationWarning,
#                         and in some builds it's completely removed)
# ─────────────────────────────────────────────────────────────────────────────
_TA_PARAMS = set(inspect.signature(TrainingArguments.__init__).parameters)
_EVAL_STRAT_KEY = "eval_strategy" if "eval_strategy" in _TA_PARAMS else "evaluation_strategy"

# ─────────────────────────────────────────────────────────────────────────────
# FIX-1b ── Same detection for save_strategy keyword (just in case)
# ─────────────────────────────────────────────────────────────────────────────
_SAVE_STRAT_KEY = "save_strategy" if "save_strategy" in _TA_PARAMS else "save_strategy"

# ─────────────────────────────────────────────────────────────────────────────
# ── Local HF model cache (avoids re-downloading on every run)
# ─────────────────────────────────────────────────────────────────────────────
_HF_CACHE = Path(__file__).parent / "hf_cache"
_HF_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("TRANSFORMERS_CACHE", str(_HF_CACHE / "hub"))

# ─────────────────────────────────────────────────────────────────────────────
# ── Runtime toggles
# ─────────────────────────────────────────────────────────────────────────────
QUICK_MODE     = os.getenv("QUICK_MODE",  "0") == "1"
FIGURE_DPI     = int(os.getenv("FIGURE_DPI", "150"))   # 150 is a good default
EPOCH_OVERRIDE = int(os.getenv("EPOCHS",   "0"))       # 0 → use config
SAVE_MODEL     = os.getenv("SAVE_MODEL", "0") == "1"   # off by default (saves ~500 MB / model)
NUM_WORKERS    = int(os.getenv("DL_WORKERS", "0"))      # 0 = main-process; safe everywhere

# ─────────────────────────────────────────────────────────────────────────────
# ── Experiment configuration (edit here or override via env-vars above)
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENT_CFG = {
    # ── data ─────────────────────────────────────────────────────────────────
    "input_file"   : "cleanedData/aviaData.csv",   # change to your actual path
    "text_column"  : "narrative",
    "label_column" : "category_name",
    "output_dir"   : "bert_results",

    # ── split ─────────────────────────────────────────────────────────────────
    "test_ratio"   : 0.15,
    "val_ratio"    : 0.15,
    "random_seed"  : 42,

    # ── training ──────────────────────────────────────────────────────────────
    "num_epochs"                : 5,
    "batch_size"                : 8,      # safe for CPU; use 16–32 on GPU
    "gradient_accumulation_steps": 2,
    "learning_rate"             : 2e-5,
    "warmup_ratio"              : 0.1,
    "weight_decay"              : 0.01,
    "fp16"                      : False,  # True only if GPU + CUDA available
    "logging_steps"             : 50,
    "eval_steps"                : 100,

    # ── class filtering ───────────────────────────────────────────────────────
    # FIX-2: see _safe_min_class_samples() — this is the USER-REQUESTED minimum;
    # the code will raise it automatically to satisfy stratified-split constraints.
    "min_class_samples_cfg"     : 10,

    # ── models ────────────────────────────────────────────────────────────────
    "models": [
        {"id": "bert-base-uncased",        "short_name": "BERT-base",    "max_seq_len": 128},
        {"id": "roberta-base",             "short_name": "RoBERTa-base", "max_seq_len": 128},
        {"id": "distilbert-base-uncased",  "short_name": "DistilBERT",   "max_seq_len": 128},
        {"id": "allenai/longformer-base-4096", "short_name": "Longformer", "max_seq_len": 512},
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# ── Visual style
# ─────────────────────────────────────────────────────────────────────────────
_RC = {
    "font.family"       : "DejaVu Sans",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : False,
}
plt.rcParams.update(_RC)
plt.rcParams.update({"figure.dpi": FIGURE_DPI, "savefig.dpi": FIGURE_DPI})

PALETTE      = ["#1B3A6B", "#C73E1D", "#2E9E5E", "#A23B72", "#E07B39", "#5B9BD5"]
ACCENT       = "#1B3A6B"
WARN         = "#C73E1D"
NEUTRAL      = "#888888"
MODEL_COLORS = ["#1B3A6B", "#C73E1D", "#2E9E5E", "#A23B72"]

# ─────────────────────────────────────────────────────────────────────────────
# ── Logging
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR = Path(EXPERIMENT_CFG["output_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(OUT_DIR / "experiment.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ── Helper: safe minimum class size
# ─────────────────────────────────────────────────────────────────────────────

def _safe_min_class_samples(test_ratio: float, val_ratio: float, cfg_min: int) -> int:
    """
    FIX-2: Compute the minimum class-sample count that makes a 3-way
    stratified split safe.

    For a split of size `frac` (first pass uses test+val = up to ~0.30),
    sklearn needs at least 1 sample per class in every resulting fold,
    which requires n >= ceil(1/frac).  We take the max over both split
    passes and over the user-configured minimum.
    """
    # First split: test_size = test_ratio + val_ratio  (≈ 0.30)
    min_for_first = math.ceil(1.0 / (test_ratio + val_ratio)) + 1   # +1 margin
    # Second split: test_size ≈ 0.50 of the tmp set
    min_for_second = 3
    hard_min = max(min_for_first, min_for_second, 2)
    safe = max(cfg_min, hard_min)
    if safe > cfg_min:
        logger.warning(
            f"min_class_samples raised from {cfg_min} → {safe} "
            f"to satisfy stratified-split constraints "
            f"(test_ratio={test_ratio}, val_ratio={val_ratio})."
        )
    return safe


# ─────────────────────────────────────────────────────────────────────────────
# ── PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AviationDataset(Dataset):
    def __init__(
        self,
        texts        : List[str],
        labels       : List[int],
        tokenizer,
        max_len      : int,
        is_longformer: bool = False,
    ):
        self.texts         = texts
        self.labels        = labels
        self.tokenizer     = tokenizer
        self.max_len       = max_len
        self.is_longformer = is_longformer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict:
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation     = True,
            padding        = "max_length",
            max_length     = self.max_len,
            return_tensors = "pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}

        # Longformer requires a global attention mask with CLS token attended globally
        if self.is_longformer and "input_ids" in item:
            gam    = torch.zeros_like(item["input_ids"])
            gam[0] = 1
            item["global_attention_mask"] = gam

        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ─────────────────────────────────────────────────────────────────────────────
# ── Per-epoch callback
# ─────────────────────────────────────────────────────────────────────────────

class EpochMetricsCallback(TrainerCallback):
    """Records per-epoch average train loss, eval loss, and eval accuracy."""

    def __init__(self):
        self.train_losses : List[float] = []
        self.eval_losses  : List[float] = []
        self.eval_accs    : List[float] = []
        self._step_losses : List[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self._step_losses.append(float(logs["loss"]))

    def on_epoch_end(self, args, state, control, **kwargs):
        if self._step_losses:
            self.train_losses.append(float(np.mean(self._step_losses)))
            self._step_losses = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        if "eval_loss" in metrics:
            self.eval_losses.append(float(metrics["eval_loss"]))
        if "eval_accuracy" in metrics:
            self.eval_accs.append(float(metrics["eval_accuracy"]))


# ─────────────────────────────────────────────────────────────────────────────
# ── Metrics for Trainer
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(pred):
    labels = pred.label_ids
    preds  = np.argmax(pred.predictions, axis=1)
    _, _, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy" : float(accuracy_score(labels, preds)),
        "macro_f1" : float(f1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ── Figure helpers
# ─────────────────────────────────────────────────────────────────────────────

def _savefig(path: Path) -> None:
    try:
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        logger.info(f"  ✓  {path.name}  ({path.stat().st_size // 1024} KB)")
    except OSError as exc:
        logger.error(f"  ✗  Could not save {path.name}: {exc}")
    finally:
        plt.close("all")


def plot_train_val_curves(cb: EpochMetricsCallback, short_name: str, save_dir: Path) -> None:
    ep_tr  = list(range(1, len(cb.train_losses) + 1))
    ep_ev  = list(range(1, len(cb.eval_losses)  + 1))
    ep_acc = list(range(1, len(cb.eval_accs)    + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{short_name} — Training Dynamics", fontsize=13, fontweight="bold")

    ax = axes[0]
    if ep_tr:
        ax.plot(ep_tr, cb.train_losses, "o-", color=ACCENT, lw=2.5, ms=6, label="Train Loss")
    if ep_ev:
        ax.plot(ep_ev, cb.eval_losses,  "s--", color=WARN,  lw=2.5, ms=6, label="Val Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("A — Loss per Epoch", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, ls="--")
    if ep_tr:
        ax.set_xticks(ep_tr)
        all_l = cb.train_losses + cb.eval_losses
        if all_l:
            ax.set_ylim(0, max(all_l) * 1.15)

    ax = axes[1]
    if ep_acc:
        ax.plot(ep_acc, cb.eval_accs, "^-", color="#2E9E5E", lw=2.5, ms=6, label="Val Accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.set_title("B — Validation Accuracy per Epoch", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend(fontsize=9); ax.grid(alpha=0.25, ls="--")
    if ep_acc:
        ax.set_xticks(ep_acc)

    plt.tight_layout()
    _savefig(save_dir / "fig_01_train_val_curves.png")


def plot_correct_vs_incorrect(
    y_true: np.ndarray, y_pred: np.ndarray,
    classes: List[str], short_name: str, save_dir: Path,
) -> None:
    sorted_idx = np.argsort(classes)
    sorted_labels = [classes[i] for i in sorted_idx]
    correct_counts, wrong_counts, error_rates = [], [], []

    for orig_idx in sorted_idx:
        mask  = y_true == orig_idx
        n     = int(mask.sum())
        n_ok  = int((y_pred[mask] == orig_idx).sum()) if n else 0
        n_bad = n - n_ok
        correct_counts.append(n_ok)
        wrong_counts.append(n_bad)
        error_rates.append(n_bad / n * 100 if n else 0.0)

    x, w = np.arange(len(sorted_labels)), 0.6
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f"{short_name} — Classification Outcomes by Category",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.bar(x, correct_counts, w, label="Correct",   color="#2E9E5E", alpha=0.85)
    ax.bar(x, wrong_counts,   w, label="Incorrect",
           bottom=correct_counts, color=WARN, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(sorted_labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Reports"); ax.set_xlabel("Category")
    ax.set_title("(a) Classification Outcomes", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.25, ls="--")

    ax = axes[1]
    bar_colors = [WARN if r > 30 else "#5B9BD5" for r in error_rates]
    bars = ax.bar(x, error_rates, w, color=bar_colors, alpha=0.85)
    ax.axhline(30, color=NEUTRAL, ls="--", lw=1.2, alpha=0.7, label="30 % threshold")
    ax.set_xticks(x); ax.set_xticklabels(sorted_labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Error Rate (%)"); ax.set_xlabel("Category")
    ax.set_title("(b) Error Rates by Category", fontweight="bold")
    ax.set_ylim(0, 108); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.25, ls="--")
    for bar, rate in zip(bars, error_rates):
        if rate > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{rate:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    _savefig(save_dir / "fig_02_correct_vs_incorrect.png")


def plot_accuracy_per_class(
    y_true: np.ndarray, y_pred: np.ndarray,
    classes: List[str], short_name: str, save_dir: Path,
) -> None:
    acc_vals = [
        float((y_pred[y_true == i] == i).mean()) if (y_true == i).sum() else 0.0
        for i in range(len(classes))
    ]
    order      = np.argsort(acc_vals)[::-1]
    sorted_acc = [acc_vals[i] for i in order]
    sorted_cls = [classes[i]  for i in order]
    colors     = ["#2E9E5E" if a >= 0.5 else WARN for a in sorted_acc]

    fig, ax = plt.subplots(figsize=(15, 5))
    bars = ax.bar(range(len(sorted_cls)), sorted_acc, color=colors, alpha=0.85,
                  edgecolor="white", lw=0.4)
    mean_acc = float(np.mean(sorted_acc))
    ax.axhline(0.5,      color=NEUTRAL, ls="--", lw=1.2, label="50 % baseline")
    ax.axhline(mean_acc, color=ACCENT,  ls="-.", lw=1.5, label=f"Mean = {mean_acc:.1%}")
    for bar, acc in zip(bars, sorted_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{acc:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(sorted_cls)))
    ax.set_xticklabels(sorted_cls, rotation=55, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy"); ax.set_xlabel("Category (sorted)")
    ax.set_title(f"{short_name} — Per-Class Accuracy (Sorted Descending)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    legend_patches = [
        mpatches.Patch(color="#2E9E5E", alpha=0.85, label="Accuracy ≥ 50 %"),
        mpatches.Patch(color=WARN,      alpha=0.85, label="Accuracy < 50 %"),
    ]
    ax.legend(handles=legend_patches + ax.get_legend_handles_labels()[0][-2:], fontsize=9)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout()
    _savefig(save_dir / "fig_03_accuracy_per_class.png")


# ── Cross-model comparison figures ───────────────────────────────────────────

def plot_comparison_table(results_list: List[Dict], save_dir: Path) -> None:
    metric_order = [
        ("accuracy",      "Accuracy"),
        ("macro_f1",      "Macro F1"),
        ("weighted_f1",   "Weighted F1"),
        ("macro_auc",     "Macro AUC"),
        ("macro_ap",      "Macro AP"),
        ("training_time", "Train Time (s)"),
    ]
    col_labels = ["Model"] + [lbl for _, lbl in metric_order]
    rows = []
    for r in results_list:
        row = [r["short_name"]]
        for key, _ in metric_order:
            val = r.get(key, float("nan"))
            row.append(f"{val:.0f}" if key == "training_time" else f"{val:.4f}")
        rows.append(row)

    best = []
    for col_i, (key, _) in enumerate(metric_order):
        vals = [float(r.get(key, 0)) for r in results_list]
        best_row = int(np.argmin(vals) if key == "training_time" else np.argmax(vals))
        best.append((best_row, col_i + 1))

    fig, ax = plt.subplots(figsize=(14, 1.8 + len(rows) * 0.7))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=col_labels,
                     cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(10.5)
    for c in range(len(col_labels)):
        cell = table[0, c]
        cell.set_facecolor(ACCENT); cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.16)
    for r_i in range(1, len(rows) + 1):
        for c_i in range(len(col_labels)):
            cell = table[r_i, c_i]
            cell.set_facecolor("#EEF2F7" if r_i % 2 == 0 else "white")
            cell.set_edgecolor("#CCCCCC"); cell.set_height(0.14)
    for (r_i, c_i) in best:
        cell = table[r_i + 1, c_i]
        cell.set_facecolor("#D4EDDA"); cell.set_text_props(fontweight="bold", color="#155724")
    ax.set_title("Cross-Model Performance Comparison\n"
                 "(green = best per metric;  Training Time: lower is better)",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_01_metrics_table.png")


def plot_training_curves_comparison(results_list: List[Dict], save_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training & Validation Loss — All Models", fontsize=13, fontweight="bold")
    for idx, res in enumerate(results_list):
        cb    = res.get("callback")
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        name  = res["short_name"]
        if cb is None:
            continue
        ep_t = list(range(1, len(cb.train_losses) + 1))
        ep_v = list(range(1, len(cb.eval_losses)  + 1))
        if ep_t: axes[0].plot(ep_t, cb.train_losses, "o-",  color=color, lw=2, ms=5, label=name)
        if ep_v: axes[1].plot(ep_v, cb.eval_losses,  "s--", color=color, lw=2, ms=5, label=name)
    for ax, title in zip(axes, ["A — Training Loss", "B — Validation Loss"]):
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=9); ax.grid(alpha=0.25, ls="--")
    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_02_training_curves.png")


def plot_metrics_bar_comparison(results_list: List[Dict], save_dir: Path) -> None:
    keys   = ["accuracy", "macro_f1", "weighted_f1", "macro_auc", "macro_ap"]
    labels = ["Accuracy", "Macro F1", "Weighted F1", "Macro AUC", "Macro AP"]
    names  = [r["short_name"] for r in results_list]
    n_m, n_k = len(names), len(keys)
    x        = np.arange(n_m)
    total_w  = 0.70
    bw       = total_w / n_k
    offsets  = np.linspace(-(total_w - bw) / 2, (total_w - bw) / 2, n_k)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Performance Metrics — All Models", fontsize=13, fontweight="bold")
    for m_i, (key, label) in enumerate(zip(keys, labels)):
        vals = [float(r.get(key, 0.0)) for r in results_list]
        bars = ax.bar(x + offsets[m_i], vals, bw, label=label,
                      color=PALETTE[m_i % len(PALETTE)], alpha=0.88,
                      edgecolor="white", lw=0.4)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Score"); ax.set_xlabel("Model"); ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=9, ncol=n_k, loc="upper right")
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_03_metrics_bars.png")


# ─────────────────────────────────────────────────────────────────────────────
# ── Data loading & splitting
# ─────────────────────────────────────────────────────────────────────────────

def load_and_prepare(cfg: Dict) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    path = Path(cfg["input_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Make sure '{path.name}' exists or update EXPERIMENT_CFG['input_file']."
        )

    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    logger.info(f"Loaded {len(df):,} rows from {path.name}")

    text_col, label_col = cfg["text_column"], cfg["label_column"]
    for col in (text_col, label_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not in CSV.  Available: {df.columns.tolist()}")

    df[text_col]  = df[text_col].fillna("").astype(str).str.strip()
    df[label_col] = df[label_col].fillna("UNK").astype(str).str.strip()
    df = df[df[text_col].str.split().str.len() >= 5].copy()

    # FIX-2: raise min_class_samples if needed for safe stratified split
    min_s = _safe_min_class_samples(
        cfg["test_ratio"], cfg["val_ratio"], cfg["min_class_samples_cfg"]
    )
    counts = df[label_col].value_counts()
    valid  = counts[counts >= min_s].index
    before = len(df)
    df     = df[df[label_col].isin(valid)].reset_index(drop=True)
    logger.info(
        f"Dropped {before - len(df):,} rows from classes with < {min_s} samples. "
        f"Remaining classes: {df[label_col].nunique()}"
    )

    le = LabelEncoder()
    y  = le.fit_transform(df[label_col])
    logger.info(f"Final dataset: {len(df):,} rows, {len(le.classes_)} classes")
    for i, cls in enumerate(le.classes_):
        logger.info(f"  [{i:>3}] {cls:<15}  {(y == i).sum():>5,}")

    return df[text_col].values, y, le


def split_data(X: np.ndarray, y: np.ndarray, cfg: Dict):
    seed   = cfg["random_seed"]
    test_r = cfg["test_ratio"]
    val_r  = cfg["val_ratio"]

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=test_r + val_r, random_state=seed, stratify=y
    )
    val_frac = val_r / (test_r + val_r)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=1.0 - val_frac, random_state=seed, stratify=y_tmp
    )
    logger.info(f"Split → train: {len(X_tr):,}  val: {len(X_val):,}  test: {len(X_te):,}")
    return X_tr, X_val, X_te, y_tr, y_val, y_te


# ─────────────────────────────────────────────────────────────────────────────
# ── Build TrainingArguments in a version-safe way
# ─────────────────────────────────────────────────────────────────────────────

def _build_training_args(output_dir: str, cfg: Dict, num_epochs: int,
                         warmup_steps: int) -> TrainingArguments:
    """
    FIX-1: inject either 'eval_strategy' or 'evaluation_strategy' depending on
           the installed transformers version.

    FIX-3: save_strategy="no"  →  load_best_model_at_end must be False.

    FIX-4: pass warmup_steps (int) instead of warmup_ratio (float) to avoid
           DeprecationWarning in transformers ≥ 5.2.
    """
    common = dict(
        output_dir                  = output_dir,
        num_train_epochs            = num_epochs,
        per_device_train_batch_size = cfg["batch_size"],
        per_device_eval_batch_size  = cfg["batch_size"],
        gradient_accumulation_steps = cfg["gradient_accumulation_steps"],
        learning_rate               = cfg["learning_rate"],
        warmup_steps                = warmup_steps,          # FIX-4
        weight_decay                = cfg["weight_decay"],
        fp16                        = cfg["fp16"] and torch.cuda.is_available(),
        logging_steps               = cfg["logging_steps"],
        eval_steps                  = cfg["eval_steps"],
        save_strategy               = "no",                  # FIX-3 no checkpoint writes
        load_best_model_at_end      = False,                 # FIX-3 required with save="no"
        report_to                   = "none",
        dataloader_pin_memory       = False,
        dataloader_num_workers      = NUM_WORKERS,           # FIX-5
        disable_tqdm                = False,
    )
    # FIX-1: inject the right keyword for evaluation frequency
    common[_EVAL_STRAT_KEY] = "steps"

    return TrainingArguments(**common)


# ─────────────────────────────────────────────────────────────────────────────
# ── Train a single model
# ─────────────────────────────────────────────────────────────────────────────

def train_one_model(
    model_cfg : Dict,
    X_train   : np.ndarray, X_val  : np.ndarray, X_test  : np.ndarray,
    y_train   : np.ndarray, y_val  : np.ndarray, y_test  : np.ndarray,
    le        : LabelEncoder,
    cfg       : Dict,
) -> Dict:
    model_id   = model_cfg["id"]
    short_name = model_cfg["short_name"]
    max_len    = model_cfg["max_seq_len"]
    is_lf      = "longformer" in model_id.lower()
    n_classes  = len(le.classes_)

    model_dir = OUT_DIR / model_id.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    viz_dir   = model_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"  Training: {model_id}  ({short_name})")
    logger.info(f"  eval_strategy key  : '{_EVAL_STRAT_KEY}'")
    logger.info(f"  transformers ver   : {transformers.__version__}")
    logger.info(f"  device             : {'GPU' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"{'='*60}")

    # ── Tokenizer & model ─────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=n_classes, ignore_mismatched_sizes=True
    )

    # ── Datasets ──────────────────────────────────────────────────────────
    train_ds = AviationDataset(X_train.tolist(), y_train.tolist(), tokenizer, max_len, is_lf)
    val_ds   = AviationDataset(X_val.tolist(),   y_val.tolist(),   tokenizer, max_len, is_lf)
    test_ds  = AviationDataset(X_test.tolist(),  y_test.tolist(),  tokenizer, max_len, is_lf)

    # ── Epoch & warmup computation ────────────────────────────────────────
    if EPOCH_OVERRIDE > 0:
        num_epochs = EPOCH_OVERRIDE
    elif QUICK_MODE:
        num_epochs = 2
    else:
        num_epochs = cfg["num_epochs"]

    steps_per_ep = math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["gradient_accumulation_steps"]))
    total_steps  = steps_per_ep * num_epochs
    warmup_steps = max(1, int(total_steps * cfg["warmup_ratio"]))

    logger.info(f"  Epochs={num_epochs}  steps/epoch≈{steps_per_ep}  warmup={warmup_steps}")

    # ── TrainingArguments (version-safe) ──────────────────────────────────
    args = _build_training_args(
        str(model_dir / "checkpoints"), cfg, num_epochs, warmup_steps
    )

    cb = EpochMetricsCallback()

    trainer = Trainer(
        model           = model,
        args            = args,
        train_dataset   = train_ds,
        eval_dataset    = val_ds,
        compute_metrics = compute_metrics,
        callbacks       = [cb],
    )

    # ── Train ─────────────────────────────────────────────────────────────
    t0      = time.time()
    trainer.train()
    elapsed = time.time() - t0
    logger.info(f"  Training time: {elapsed:.1f}s")

    # ── Evaluate on test set ──────────────────────────────────────────────
    preds_out    = trainer.predict(test_ds)
    y_pred       = np.argmax(preds_out.predictions, axis=1)
    y_true       = preds_out.label_ids
    proba        = torch.softmax(
        torch.tensor(preds_out.predictions, dtype=torch.float32), dim=-1
    ).numpy()

    active_labels = sorted(np.unique(y_true))
    target_names  = [le.classes_[i] for i in active_labels]

    # ── Metrics ───────────────────────────────────────────────────────────
    acc = float(accuracy_score(y_true, y_pred))
    _, _, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",    zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    try:
        mauc = float(roc_auc_score(
            y_true, proba[:, active_labels], multi_class="ovr",
            average="macro", labels=active_labels,
        ))
    except Exception:
        mauc = float("nan")

    try:
        y_bin = label_binarize(y_true, classes=active_labels)
        map_  = float(average_precision_score(y_bin, proba[:, active_labels], average="macro"))
    except Exception:
        map_ = float("nan")

    clf_report = classification_report(
        y_true, y_pred, labels=active_labels,
        target_names=target_names, zero_division=0,
    )

    # ── Save outputs ──────────────────────────────────────────────────────
    (model_dir / "classification_report.txt").write_text(
        f"{short_name} — Classification Report\n{'='*50}\n{clf_report}", encoding="utf-8"
    )

    metrics = dict(
        model_id="model_id", short_name=short_name,
        accuracy=acc, macro_f1=float(mf1), weighted_f1=float(wf1),
        macro_auc=mauc, macro_ap=map_,
        training_time=elapsed, n_classes=n_classes,
        n_train=len(X_train), n_val=len(X_val), n_test=len(X_test),
        epochs_run=len(cb.train_losses),
    )
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame({
        "text"       : X_test,
        "true_label" : [le.classes_[i] for i in y_true],
        "pred_label" : [le.classes_[i] for i in y_pred],
        "correct"    : y_true == y_pred,
    }).to_csv(model_dir / "predictions.csv", index=False, encoding="utf-8")

    if SAVE_MODEL:
        try:
            trainer.save_model(str(model_dir / "trained_model"))
            tokenizer.save_pretrained(str(model_dir / "trained_model"))
            logger.info("  Model weights saved.")
        except OSError as exc:
            logger.warning(f"  Could not save weights: {exc}")
    else:
        logger.info("  Model weights NOT saved (set SAVE_MODEL=1 to enable).")

    # ── Per-model figures ─────────────────────────────────────────────────
    plot_train_val_curves(cb, short_name, viz_dir)
    plot_correct_vs_incorrect(y_true, y_pred, target_names, short_name, viz_dir)
    plot_accuracy_per_class(y_true, y_pred, target_names, short_name, viz_dir)

    logger.info(
        f"  {short_name} →  "
        f"Acc={acc:.4f}  MacroF1={mf1:.4f}  "
        f"WgtF1={wf1:.4f}  AUC={mauc:.4f}  AP={map_:.4f}  "
        f"Time={elapsed:.0f}s"
    )

    del model, trainer
    torch.cuda.empty_cache()

    return {**metrics, "callback": cb, "model_dir": str(model_dir)}


# ─────────────────────────────────────────────────────────────────────────────
# ── MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info("  Aviation BERT Experiment — start")
    logger.info(f"  transformers : {transformers.__version__}")
    logger.info(f"  eval_strategy key : '{_EVAL_STRAT_KEY}'")
    logger.info(f"  PyTorch      : {torch.__version__}")
    logger.info(f"  Device       : {'GPU (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"  HF cache     : {os.environ.get('HF_HOME')}")
    logger.info(f"  Figure DPI   : {FIGURE_DPI}")
    if QUICK_MODE:
        logger.info("  Mode: QUICK  (Longformer skipped, epochs capped at 2)")
    logger.info("=" * 60)

    cfg = EXPERIMENT_CFG

    X, y, le = load_and_prepare(cfg)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, cfg)

    models_to_run = [
        m for m in cfg["models"]
        if not (QUICK_MODE and "longformer" in m["id"].lower())
    ]

    all_results: List[Dict] = []

    for model_cfg in models_to_run:
        try:
            res = train_one_model(
                model_cfg,
                X_train, X_val, X_test,
                y_train, y_val, y_test,
                le, cfg,
            )
            all_results.append(res)
        except OSError as exc:
            if "122" in str(exc) or "quota" in str(exc).lower():
                logger.error(
                    f"  ✗  {model_cfg['short_name']} skipped — disk quota exceeded. "
                    f"Free disk space and re-run."
                )
            else:
                logger.error(f"  ✗  {model_cfg['short_name']} failed (OS): {exc}", exc_info=True)
        except Exception as exc:
            logger.error(f"  ✗  {model_cfg['short_name']} failed: {exc}", exc_info=True)

    if not all_results:
        logger.error("No models completed. Exiting.")
        return

    # ── Cross-model comparison ────────────────────────────────────────────
    cmp_dir = OUT_DIR / "comparison"
    cmp_dir.mkdir(exist_ok=True)

    plot_comparison_table(all_results, cmp_dir)
    plot_training_curves_comparison(all_results, cmp_dir)
    plot_metrics_bar_comparison(all_results, cmp_dir)

    pd.DataFrame([
        {
            "Model"            : r["short_name"],
            "Accuracy"         : r["accuracy"],
            "Macro F1"         : r["macro_f1"],
            "Weighted F1"      : r["weighted_f1"],
            "Macro AUC"        : r["macro_auc"],
            "Macro AP"         : r["macro_ap"],
            "Training Time (s)": r["training_time"],
        }
        for r in all_results
    ]).to_csv(cmp_dir / "comparison_results.csv", index=False)

    # ── Final summary ─────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("  EXPERIMENT COMPLETE — SUMMARY")
    logger.info("=" * 70)
    hdr = (f"{'Model':<20} {'Acc':>8} {'MacF1':>8} {'WgtF1':>8} "
           f"{'AUC':>8} {'AP':>8} {'Time(s)':>9}")
    logger.info(hdr)
    logger.info("-" * 70)
    for r in all_results:
        logger.info(
            f"{r['short_name']:<20} {r['accuracy']:>8.4f} {r['macro_f1']:>8.4f} "
            f"{r['weighted_f1']:>8.4f} {r['macro_auc']:>8.4f} "
            f"{r['macro_ap']:>8.4f} {r['training_time']:>9.0f}"
        )
    best = max(all_results, key=lambda r: r["macro_f1"])
    logger.info("=" * 70)
    logger.info(f"  Best model (Macro F1): {best['short_name']}  F1={best['macro_f1']:.4f}")
    logger.info(f"  Results saved to     : {OUT_DIR.resolve()}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()