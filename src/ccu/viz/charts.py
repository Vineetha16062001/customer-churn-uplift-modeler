"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ccu.bench.metrics import _cumulative_uplift_curve
from ccu.types import LearnerResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def qini_curves(
    uplifts: dict[str, np.ndarray], treated: np.ndarray, churn: np.ndarray, out: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = plt.get_cmap("Dark2")
    for i, (name, up) in enumerate(uplifts.items()):
        pf, cu = _cumulative_uplift_curve(up, treated, churn)
        ax.plot(pf, cu, label=name, linewidth=2, color=palette(i))
    ax.set_xlabel("fraction of population targeted")
    ax.set_ylabel("cumulative incremental churn-reduction (count)")
    ax.set_title("Qini curves by learner")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, out)


def qini_bars(rows: list[LearnerResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(
        [r.learner.value for r in rows],
        [r.qini_auc for r in rows],
        color=["#264653", "#2A9D8F", "#E9C46A", "#E76F51"],
    )
    ax.set_ylabel("Qini AUC")
    ax.set_title("Qini AUC by learner")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def auuc_bars(rows: list[LearnerResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([r.learner.value for r in rows], [r.auuc for r in rows], color="#8E7CC3")
    ax.set_ylabel("AUUC")
    ax.set_title("Area under uplift curve by learner")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def top_decile_bars(rows: list[LearnerResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pct = [r.top_decile_uplift * 100 for r in rows]
    ax.bar([r.learner.value for r in rows], pct, color="#F4A261")
    ax.set_ylabel("Top-decile uplift (pp absolute churn reduction)")
    ax.set_title("Top-decile treatment effect by learner")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def policy_value_bars(rows: list[LearnerResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pct = [r.policy_value_at_30pct * 100 for r in rows]
    ax.bar([r.learner.value for r in rows], pct, color="#57CC99")
    ax.set_ylabel("Policy value at 30% treated (pp)")
    ax.set_title("Empirical policy value (treat top 30% by predicted uplift)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def uplift_distribution(uplifts: dict[str, np.ndarray], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("tab10")
    for i, (name, up) in enumerate(uplifts.items()):
        ax.hist(up, bins=60, alpha=0.45, label=name, color=palette(i))
    ax.set_xlabel("predicted per-customer uplift (signed)")
    ax.set_ylabel("count of customers")
    ax.set_title("Predicted-uplift distributions by learner")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, out)
