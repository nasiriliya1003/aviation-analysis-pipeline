"""
bertsExperiment.py — Multi-BERT Aviation Classification Experiment
===================================================================
Trains four transformer models on the labeled aviation dataset and
produces publication-quality results for each model individually,
plus a unified cross-model comparison.

Models
------
    1. bert-base-uncased
    2. roberta-base
    3. distilbert-base-uncased
    4. allenai/longformer-base-4096

Per-model outputs  (modelResults/{safe_name}/)
----------------------------------------------
    fig_01_train_val_curves.png    — accuracy & loss per epoch (2-panel)
    fig_02_correct_vs_incorrect.png — correct/incorrect per class (sorted by code)
    fig_03_accuracy_per_class.png  — accuracy per class (sorted descending)
    classification_report.txt
    metrics.json
    predictions.csv

Comparison outputs  (modelResults/comparison/)
----------------------------------------------
    fig_cmp_01_metrics_table.png   — publication-style summary table
    fig_cmp_02_training_curves.png — training & validation loss all models
    fig_cmp_03_metrics_bars.png    — grouped bar chart of all 6 metrics
    comparison_results.csv
"""

import json
import logging
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    EarlyStoppingCallback,
)

import warnings
warnings.filterwarnings("ignore")

from config import BERT_CONFIG, VIZ_STYLE

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR = Path(BERT_CONFIG["output_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(OUT_DIR / "experiment.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Global style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update(VIZ_STYLE["rc_params"])
plt.rcParams.update({
    "figure.dpi"  : BERT_CONFIG["figure_dpi"],
    "savefig.dpi" : BERT_CONFIG["figure_dpi"],
})

PALETTE  = VIZ_STYLE["palette"]
ACCENT   = VIZ_STYLE["accent"]
WARN     = VIZ_STYLE["warn"]
NEUTRAL  = VIZ_STYLE["neutral"]
LIGHT_BG = VIZ_STYLE["light_bg"]

# Four distinct model colors for comparison plots
MODEL_COLORS = ["#1B3A6B", "#C73E1D", "#2E9E5E", "#A23B72"]

DPI = BERT_CONFIG["figure_dpi"]


def _savefig(path: Path) -> None:
    plt.savefig(path, dpi=DPI, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close("all")
    logger.info(f"  ✓ {path.name}  ({path.stat().st_size // 1024} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class AviationDataset(Dataset):
    def __init__(
        self,
        texts  : List[str],
        labels : List[int],
        tokenizer,
        max_len: int,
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
            truncation  = True,
            padding     = "max_length",
            max_length  = self.max_len,
            return_tensors = "pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}

        # Longformer requires global_attention_mask
        if self.is_longformer and "input_ids" in item:
            gam = torch.zeros_like(item["input_ids"])
            gam[0] = 1          # CLS token gets global attention
            item["global_attention_mask"] = gam

        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ─────────────────────────────────────────────────────────────────────────────
# Per-epoch metrics callback
# ─────────────────────────────────────────────────────────────────────────────
class EpochMetricsCallback(TrainerCallback):
    """Captures per-epoch train loss, eval loss, and eval accuracy."""

    def __init__(self):
        self.train_losses_per_epoch : List[float] = []
        self.eval_losses_per_epoch  : List[float] = []
        self.eval_acc_per_epoch     : List[float] = []
        self._epoch_train_losses    : List[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs:
            self._epoch_train_losses.append(logs["loss"])

    def on_epoch_end(self, args, state, control, **kwargs):
        if self._epoch_train_losses:
            self.train_losses_per_epoch.append(
                float(np.mean(self._epoch_train_losses))
            )
            self._epoch_train_losses = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return
        if "eval_loss" in metrics:
            self.eval_losses_per_epoch.append(float(metrics["eval_loss"]))
        if "eval_accuracy" in metrics:
            self.eval_acc_per_epoch.append(float(metrics["eval_accuracy"]))

    @property
    def epochs(self) -> List[int]:
        n = max(
            len(self.train_losses_per_epoch),
            len(self.eval_losses_per_epoch),
        )
        return list(range(1, n + 1))


# ─────────────────────────────────────────────────────────────────────────────
# Compute metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(pred):
    labels = pred.label_ids
    preds  = np.argmax(pred.predictions, axis=1)
    _, _, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# ─── PER-MODEL VISUALIZATIONS ───────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def plot_train_val_curves(
    cb        : EpochMetricsCallback,
    short_name: str,
    save_dir  : Path,
) -> None:
    """Figure 1 — Training & validation accuracy/loss per epoch (2-panel)."""
    epochs_loss = list(range(1, len(cb.train_losses_per_epoch) + 1))
    epochs_acc  = list(range(1, len(cb.eval_acc_per_epoch) + 1))
    epochs_eval = list(range(1, len(cb.eval_losses_per_epoch) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"{short_name} — Training Dynamics per Epoch",
        fontsize=13, fontweight="bold", y=1.01,
    )

    # ── Panel A: Loss ────────────────────────────────────────────────────
    ax = axes[0]
    if epochs_loss:
        ax.plot(epochs_loss, cb.train_losses_per_epoch,
                "o-", color=ACCENT, lw=2, ms=6, label="Training Loss")
    if epochs_eval:
        ax.plot(epochs_eval, cb.eval_losses_per_epoch,
                "s--", color=WARN, lw=2, ms=6, label="Validation Loss")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Average Loss", fontsize=11)
    ax.set_title("A — Loss per Epoch", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=VIZ_STYLE["grid_alpha"], linestyle="--")
    if epochs_loss:
        ax.set_xticks(epochs_loss)

    # ── Panel B: Accuracy ────────────────────────────────────────────────
    ax = axes[1]
    if epochs_acc:
        ax.plot(epochs_acc, cb.eval_acc_per_epoch,
                "^-", color="#2E9E5E", lw=2, ms=6, label="Validation Accuracy")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("B — Validation Accuracy per Epoch", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0%}")
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=VIZ_STYLE["grid_alpha"], linestyle="--")
    if epochs_acc:
        ax.set_xticks(epochs_acc)

    plt.tight_layout()
    _savefig(save_dir / "fig_01_train_val_curves.png")


def plot_correct_vs_incorrect(
    y_true    : np.ndarray,
    y_pred    : np.ndarray,
    classes   : List[str],
    short_name: str,
    save_dir  : Path,
) -> None:
    """Figure 2 — Correct vs Incorrect predictions per class (sorted by code)."""
    # Sort alphabetically by category code (as requested)
    sorted_idx   = np.argsort(classes)
    sorted_labels = [classes[i] for i in sorted_idx]

    correct_counts   = []
    incorrect_counts = []
    error_rates      = []

    for orig_idx in sorted_idx:
        mask      = y_true == orig_idx
        n_total   = mask.sum()
        n_correct = (y_pred[mask] == orig_idx).sum() if n_total > 0 else 0
        n_wrong   = n_total - n_correct
        correct_counts.append(int(n_correct))
        incorrect_counts.append(int(n_wrong))
        error_rates.append(n_wrong / n_total * 100 if n_total > 0 else 0)

    x     = np.arange(len(sorted_labels))
    width = 0.6

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(
        f"{short_name} — Classification Outcomes by Accident Category",
        fontsize=13, fontweight="bold",
    )

    # ── Panel A: Stacked correct / incorrect ─────────────────────────────
    ax = axes[0]
    ax.bar(x, correct_counts,   width, label="Correct",   color="#2E9E5E", alpha=0.85)
    ax.bar(x, incorrect_counts, width, label="Incorrect",
           bottom=correct_counts, color=WARN, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Number of Reports", fontsize=10)
    ax.set_xlabel("Accident Category", fontsize=10)
    ax.set_title("(a) Classification Outcomes by Accident Category",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    # ── Panel B: Error rate ───────────────────────────────────────────────
    ax = axes[1]
    bar_colors = [WARN if r > 30 else "#5B9BD5" for r in error_rates]
    bars = ax.bar(x, error_rates, width, color=bar_colors, alpha=0.85)
    ax.axhline(30, color=NEUTRAL, ls="--", lw=1.2, alpha=0.6, label="30% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Error Rate (%)", fontsize=10)
    ax.set_xlabel("Accident Category", fontsize=10)
    ax.set_title("(b) Classification Error Rates by Accident Category",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    # Annotate error-rate bars
    for bar, rate in zip(bars, error_rates):
        if rate > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{rate:.1f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )

    plt.tight_layout()
    _savefig(save_dir / "fig_02_correct_vs_incorrect.png")


def plot_accuracy_per_class(
    y_true    : np.ndarray,
    y_pred    : np.ndarray,
    classes   : List[str],
    short_name: str,
    save_dir  : Path,
) -> None:
    """Figure 3 — Per-class accuracy sorted descending."""
    acc_per_class = []
    for i in range(len(classes)):
        mask = y_true == i
        acc  = float((y_pred[mask] == i).mean()) if mask.sum() > 0 else 0.0
        acc_per_class.append(acc)

    order     = np.argsort(acc_per_class)[::-1]
    sorted_acc = [acc_per_class[i] for i in order]
    sorted_cls = [classes[i]       for i in order]

    colors = ["#2E9E5E" if a >= 0.5 else WARN for a in sorted_acc]
    x      = np.arange(len(sorted_cls))

    fig, ax = plt.subplots(figsize=(15, 5))
    bars = ax.bar(x, sorted_acc, color=colors, alpha=0.85, edgecolor="white", lw=0.4)
    ax.axhline(0.5, color=NEUTRAL, ls="--", lw=1.2, alpha=0.7, label="50% baseline")
    mean_acc = np.mean(sorted_acc)
    ax.axhline(mean_acc, color=ACCENT, ls="-.", lw=1.5,
               label=f"Mean = {mean_acc:.1%}")

    for bar, acc in zip(bars, sorted_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{acc:.2f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(sorted_cls, rotation=55, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_xlabel("Accident Category (sorted)", fontsize=11)
    ax.set_title(
        f"{short_name} — Per-Class Accuracy (Sorted Descending)",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    legend_patches = [
        mpatches.Patch(color="#2E9E5E", alpha=0.85, label="Accuracy ≥ 50%"),
        mpatches.Patch(color=WARN,      alpha=0.85, label="Accuracy < 50%"),
    ]
    ax.legend(handles=legend_patches + ax.get_legend_handles_labels()[0][-2:], fontsize=9)
    plt.tight_layout()
    _savefig(save_dir / "fig_03_accuracy_per_class.png")


# ─────────────────────────────────────────────────────────────────────────────
# ─── CROSS-MODEL COMPARISON ──────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison_table(
    results_list: List[Dict],
    save_dir    : Path,
) -> None:
    """Figure CMP-01 — Publication-quality summary metrics table."""
    metrics_order = [
        ("accuracy",     "Accuracy"),
        ("macro_f1",     "Macro F1"),
        ("weighted_f1",  "Weighted F1"),
        ("macro_auc",    "Macro AUC"),
        ("macro_ap",     "Macro AP"),
        ("training_time","Training Time (s)"),
    ]

    col_labels = ["Model"] + [label for _, label in metrics_order]
    rows = []
    for r in results_list:
        row = [r["short_name"]]
        for key, _ in metrics_order:
            val = r.get(key, float("nan"))
            if key == "training_time":
                row.append(f"{val:.0f}")
            else:
                row.append(f"{val:.4f}")
        rows.append(row)

    # Determine best value per metric column (highlight)
    best_indices = []
    for col_idx, (key, _) in enumerate(metrics_order):
        vals = []
        for r in results_list:
            try:
                vals.append(float(r.get(key, 0)))
            except (TypeError, ValueError):
                vals.append(0.0)
        best_row = int(np.argmax(vals)) if key != "training_time" else int(np.argmin(vals))
        best_indices.append((best_row, col_idx + 1))   # +1 because col 0 = model name

    fig, ax = plt.subplots(figsize=(14, 2 + len(rows) * 0.65))
    ax.axis("off")

    table = ax.table(
        cellText  = rows,
        colLabels = col_labels,
        cellLoc   = "center",
        loc       = "center",
        bbox      = [0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)

    # Style header
    for c in range(len(col_labels)):
        cell = table[0, c]
        cell.set_facecolor(ACCENT)
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.14)

    # Style data rows
    for r_idx in range(1, len(rows) + 1):
        for c_idx in range(len(col_labels)):
            cell = table[r_idx, c_idx]
            cell.set_facecolor("#EEF2F7" if r_idx % 2 == 0 else "white")
            cell.set_edgecolor("#CCCCCC")
            cell.set_height(0.12)

    # Highlight best values
    for (r_idx, c_idx) in best_indices:
        cell = table[r_idx + 1, c_idx]   # +1 for header offset
        cell.set_facecolor("#D4EDDA")
        cell.set_text_props(fontweight="bold", color="#155724")

    ax.set_title(
        "Cross-Model Performance Comparison\n"
        "(green = best per metric; Time lower is better)",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_01_metrics_table.png")


def plot_training_curves_comparison(
    results_list: List[Dict],
    save_dir    : Path,
) -> None:
    """Figure CMP-02 — Training & validation loss curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Training & Validation Loss — All Models",
        fontsize=13, fontweight="bold",
    )

    for idx, res in enumerate(results_list):
        cb    = res.get("callback")
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        name  = res["short_name"]
        if cb is None:
            continue
        ep_t = list(range(1, len(cb.train_losses_per_epoch) + 1))
        ep_v = list(range(1, len(cb.eval_losses_per_epoch) + 1))

        if ep_t:
            axes[0].plot(ep_t, cb.train_losses_per_epoch,
                         "o-", color=color, lw=2, ms=5, label=name)
        if ep_v:
            axes[1].plot(ep_v, cb.eval_losses_per_epoch,
                         "s--", color=color, lw=2, ms=5, label=name)

    for ax, title in zip(axes, ["A — Training Loss per Epoch",
                                  "B — Validation Loss per Epoch"]):
        ax.set_xlabel("Epoch",        fontsize=11)
        ax.set_ylabel("Average Loss", fontsize=11)
        ax.set_title(title,           fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_02_training_curves.png")


def plot_metrics_bar_comparison(
    results_list: List[Dict],
    save_dir    : Path,
) -> None:
    """Figure CMP-03 — Grouped bar chart for 5 performance metrics."""
    metric_keys   = ["accuracy", "macro_f1", "weighted_f1", "macro_auc", "macro_ap"]
    metric_labels = ["Accuracy", "Macro F1", "Weighted F1", "Macro AUC", "Macro AP"]

    short_names = [r["short_name"] for r in results_list]
    n_models    = len(short_names)
    n_metrics   = len(metric_keys)
    x           = np.arange(n_models)
    total_width = 0.70
    bar_width   = total_width / n_metrics
    offsets     = np.linspace(-(total_width - bar_width) / 2,
                               (total_width - bar_width) / 2, n_metrics)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        "Performance Metrics Comparison Across Models",
        fontsize=13, fontweight="bold",
    )

    for m_idx, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        values = [float(r.get(key, 0.0)) for r in results_list]
        bars   = ax.bar(
            x + offsets[m_idx], values, bar_width,
            label      = label,
            color      = PALETTE[m_idx % len(PALETTE)],
            alpha      = 0.88,
            edgecolor  = "white",
            linewidth  = 0.4,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
    )
    ax.legend(fontsize=9, ncol=n_metrics, loc="upper right")
    ax.grid(axis="y", alpha=VIZ_STYLE["grid_alpha"], linestyle="--")
    plt.tight_layout()
    _savefig(save_dir / "fig_cmp_03_metrics_bars.png")


# ─────────────────────────────────────────────────────────────────────────────
# ─── DATA LOADING & PRE-PROCESSING ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def load_and_prepare() -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    path = Path(BERT_CONFIG["input_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"Labeled data not found: {path}\n"
            "Run llmLabeler.py first."
        )

    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    logger.info(f"Loaded {len(df):,} rows from {path.name}")

    text_col  = BERT_CONFIG["text_column"]
    label_col = BERT_CONFIG["label_column"]

    # Validate columns
    for col in (text_col, label_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found. Available: {df.columns.tolist()}")

    df[text_col]  = df[text_col].fillna("").astype(str).str.strip()
    df[label_col] = df[label_col].fillna("UNK").astype(str).str.strip()

    # Drop empty texts
    df = df[df[text_col].str.split().str.len() >= 5].copy()

    # Drop rare classes
    min_s = BERT_CONFIG["min_class_samples"]
    counts = df[label_col].value_counts()
    valid  = counts[counts >= min_s].index
    before = len(df)
    df = df[df[label_col].isin(valid)].reset_index(drop=True)
    logger.info(
        f"Dropped {before - len(df):,} rows from classes with < {min_s} samples. "
        f"Remaining classes: {df[label_col].nunique()}"
    )

    le = LabelEncoder()
    y  = le.fit_transform(df[label_col])

    logger.info(f"Final dataset: {len(df):,} rows, {len(le.classes_)} classes")
    for i, cls in enumerate(le.classes_):
        logger.info(f"  [{i:>3}] {cls:<15}  {(y == i).sum():>4,}")

    return df[text_col].values, y, le


def split_data(X: np.ndarray, y: np.ndarray):
    seed = BERT_CONFIG["random_seed"]
    test_ratio  = BERT_CONFIG["test_ratio"]
    val_ratio   = BERT_CONFIG["val_ratio"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=test_ratio + val_ratio, random_state=seed, stratify=y
    )
    val_frac = val_ratio / (test_ratio + val_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=1.0 - val_frac, random_state=seed, stratify=y_tmp
    )
    logger.info(
        f"Split → train: {len(X_train):,}  val: {len(X_val):,}  test: {len(X_test):,}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# ─── SINGLE MODEL TRAINING ───────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def train_one_model(
    model_cfg : Dict,
    X_train   : np.ndarray,
    X_val     : np.ndarray,
    X_test    : np.ndarray,
    y_train   : np.ndarray,
    y_val     : np.ndarray,
    y_test    : np.ndarray,
    le        : LabelEncoder,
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

    # ── Training arguments ────────────────────────────────────────────────
    cfg  = BERT_CONFIG
    args = TrainingArguments(
        output_dir                  = str(model_dir / "checkpoints"),
        num_train_epochs            = cfg["num_epochs"],
        per_device_train_batch_size = cfg["batch_size"],
        per_device_eval_batch_size  = cfg["batch_size"],
        gradient_accumulation_steps = cfg["gradient_accumulation_steps"],
        learning_rate               = cfg["learning_rate"],
        warmup_ratio                = cfg["warmup_ratio"],
        weight_decay                = cfg["weight_decay"],
        fp16                        = cfg["fp16"] and torch.cuda.is_available(),
        logging_steps               = cfg["logging_steps"],
        eval_steps                  = cfg["eval_steps"],
        save_steps                  = cfg["eval_steps"],
        eval_strategy               = "steps",
        save_strategy               = "steps",
        load_best_model_at_end      = True,
        metric_for_best_model       = "accuracy",
        greater_is_better           = True,
        save_total_limit            = cfg["save_total_limit"],
        report_to                   = "none",
        dataloader_pin_memory       = False,
    )

    cb = EpochMetricsCallback()

    trainer = Trainer(
        model           = model,
        args            = args,
        train_dataset   = train_ds,
        eval_dataset    = val_ds,
        compute_metrics = compute_metrics,
        callbacks       = [cb, EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # ── Train ─────────────────────────────────────────────────────────────
    t0     = time.time()
    train_out = trainer.train()
    elapsed   = time.time() - t0
    logger.info(f"  Training time: {elapsed:.1f}s")

    # ── Evaluate on test set ──────────────────────────────────────────────
    preds_out = trainer.predict(test_ds)
    y_pred    = np.argmax(preds_out.predictions, axis=1)
    y_true    = preds_out.label_ids
    proba     = torch.softmax(torch.tensor(preds_out.predictions), dim=-1).numpy()

    # ── Metrics ───────────────────────────────────────────────────────────
    acc        = float(accuracy_score(y_true, y_pred))
    _, _, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # AUC and AP (one-vs-rest)
    active_labels = sorted(np.unique(y_true))
    try:
        mauc = float(
            roc_auc_score(
                y_true,
                proba[:, active_labels],
                multi_class="ovr",
                average="macro",
                labels=active_labels,
            )
        )
    except Exception:
        mauc = float("nan")

    try:
        # One-hot encode for AP
        from sklearn.preprocessing import label_binarize
        y_bin = label_binarize(y_true, classes=active_labels)
        map_  = float(
            average_precision_score(
                y_bin, proba[:, active_labels], average="macro"
            )
        )
    except Exception:
        map_ = float("nan")

    target_names = [le.classes_[i] for i in active_labels]
    clf_report   = classification_report(
        y_true, y_pred,
        labels       = active_labels,
        target_names = target_names,
        zero_division = 0,
    )

    # ── Save text outputs ─────────────────────────────────────────────────
    (model_dir / "classification_report.txt").write_text(
        f"{short_name} — Classification Report\n"
        f"{'='*50}\n{clf_report}",
        encoding="utf-8",
    )

    metrics = {
        "model_id"      : model_id,
        "short_name"    : short_name,
        "accuracy"      : acc,
        "macro_f1"      : float(mf1),
        "weighted_f1"   : float(wf1),
        "macro_auc"     : mauc,
        "macro_ap"      : map_,
        "training_time" : elapsed,
        "n_classes"     : n_classes,
        "n_train"       : len(X_train),
        "n_val"         : len(X_val),
        "n_test"        : len(X_test),
        "epochs_run"    : len(cb.train_losses_per_epoch),
    }
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    pd.DataFrame({
        "text"            : X_test,
        "true_label_idx"  : y_true,
        "pred_label_idx"  : y_pred,
        "true_label"      : [le.classes_[i] for i in y_true],
        "pred_label"      : [le.classes_[i] for i in y_pred],
        "correct"         : y_true == y_pred,
    }).to_csv(model_dir / "predictions.csv", index=False, encoding="utf-8")

    # ── Per-model figures ─────────────────────────────────────────────────
    plot_train_val_curves(cb, short_name, viz_dir)
    plot_correct_vs_incorrect(y_true, y_pred, target_names, short_name, viz_dir)
    plot_accuracy_per_class(y_true, y_pred, target_names, short_name, viz_dir)

    logger.info(
        f"  {short_name} → "
        f"Acc={acc:.4f}  MacroF1={mf1:.4f}  "
        f"WeightedF1={wf1:.4f}  AUC={mauc:.4f}  "
        f"AP={map_:.4f}  Time={elapsed:.0f}s"
    )

    return {**metrics, "callback": cb, "model_dir": str(model_dir)}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    logger.info("=" * 60)
    logger.info("  Aviation BERT Experiment — start")
    logger.info("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────────
    X, y, le = load_and_prepare()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # ── Train each model ──────────────────────────────────────────────────
    all_results: List[Dict] = []

    for model_cfg in BERT_CONFIG["models"]:
        try:
            res = train_one_model(
                model_cfg,
                X_train, X_val, X_test,
                y_train, y_val, y_test,
                le,
            )
            all_results.append(res)
        except Exception as exc:
            logger.error(
                f"  ✗ {model_cfg['short_name']} failed: {exc}", exc_info=True
            )

    if not all_results:
        logger.error("No models completed training. Exiting.")
        return

    # ── Cross-model comparison ────────────────────────────────────────────
    cmp_dir = OUT_DIR / "comparison"
    cmp_dir.mkdir(exist_ok=True)

    plot_comparison_table(all_results, cmp_dir)
    plot_training_curves_comparison(all_results, cmp_dir)
    plot_metrics_bar_comparison(all_results, cmp_dir)

    # ── Comparison CSV ────────────────────────────────────────────────────
    cmp_rows = [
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
    ]
    pd.DataFrame(cmp_rows).to_csv(
        cmp_dir / "comparison_results.csv", index=False
    )

    # ── Final summary ─────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("  EXPERIMENT COMPLETE — SUMMARY")
    logger.info("=" * 70)
    header = f"{'Model':<20} {'Acc':>8} {'MacF1':>8} {'WgtF1':>8} {'AUC':>8} {'AP':>8} {'Time(s)':>9}"
    logger.info(header)
    logger.info("-" * 70)
    for r in all_results:
        logger.info(
            f"{r['short_name']:<20} "
            f"{r['accuracy']:>8.4f} "
            f"{r['macro_f1']:>8.4f} "
            f"{r['weighted_f1']:>8.4f} "
            f"{r['macro_auc']:>8.4f} "
            f"{r['macro_ap']:>8.4f} "
            f"{r['training_time']:>9.0f}"
        )
    best = max(all_results, key=lambda r: r["macro_f1"])
    logger.info("=" * 70)
    logger.info(f"  Best model (Macro F1): {best['short_name']}  F1={best['macro_f1']:.4f}")
    logger.info(f"  Results saved to: {OUT_DIR}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
