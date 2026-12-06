"""Charts for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from rtfraud.decision import PolicyOutcome


def plot_pr_curve(y: np.ndarray, scores: np.ndarray, rules: PolicyOutcome, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, color="#1f6feb", lw=2, label="LightGBM (streaming + graph features)")
    ax.scatter(
        [rules.recall], [rules.precision], color="#d1242f", s=60, zorder=3, label="Rules baseline"
    )
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of declines that are fraud)")
    ax.set_title("Test window, synthetic data")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cost_curve(grid: np.ndarray, totals: np.ndarray, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(grid, totals / 1000, color="#1f6feb", lw=2)
    ax.axvline(threshold, color="#d1242f", ls="--", label=f"chosen threshold {threshold:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("Decline threshold (model score, log scale)")
    ax.set_ylabel("Missed fraud + friction cost ($k)")
    ax.set_title("Validation window: threshold priced in dollars")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
