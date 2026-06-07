"""Uplift metrics: Qini, AUUC, top-decile uplift, policy value."""

from __future__ import annotations

import numpy as np


def _cumulative_uplift_curve(
    uplift_pred: np.ndarray, treated: np.ndarray, churn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (population_fraction, cumulative_uplift) for a ranking by predicted uplift."""
    n = len(uplift_pred)
    order = np.argsort(-uplift_pred)
    treated_sorted = treated[order]
    churn_sorted = churn[order]
    cum_treated_n = np.cumsum(treated_sorted)
    cum_control_n = np.cumsum(1 - treated_sorted)
    cum_treated_outcome = np.cumsum(treated_sorted * churn_sorted)
    cum_control_outcome = np.cumsum((1 - treated_sorted) * churn_sorted)
    # We measure -churn uplift since we want to minimize churn
    safe_t = np.maximum(cum_treated_n, 1)
    safe_c = np.maximum(cum_control_n, 1)
    rate_t = cum_treated_outcome / safe_t
    rate_c = cum_control_outcome / safe_c
    cum_uplift = -(rate_t - rate_c) * np.arange(1, n + 1)
    return np.arange(1, n + 1) / n, cum_uplift


def qini_auc(uplift_pred: np.ndarray, treated: np.ndarray, churn: np.ndarray) -> float:
    pf, cu = _cumulative_uplift_curve(uplift_pred, treated, churn)
    return float(np.trapezoid(cu, pf) / max(1.0, cu.max()))


def auuc(uplift_pred: np.ndarray, treated: np.ndarray, churn: np.ndarray) -> float:
    """Area under the uplift curve, normalized by total length."""
    pf, cu = _cumulative_uplift_curve(uplift_pred, treated, churn)
    return float(np.trapezoid(cu, pf))


def top_decile_uplift(uplift_pred: np.ndarray, treated: np.ndarray, churn: np.ndarray) -> float:
    n = len(uplift_pred)
    cutoff = max(1, n // 10)
    order = np.argsort(-uplift_pred)[:cutoff]
    treated_top = treated[order]
    churn_top = churn[order]
    t_rate = churn_top[treated_top == 1].mean() if (treated_top == 1).any() else 0.0
    c_rate = churn_top[treated_top == 0].mean() if (treated_top == 0).any() else 0.0
    return float(-(t_rate - c_rate))


def policy_value_at_frac(
    uplift_pred: np.ndarray, treated: np.ndarray, churn: np.ndarray, frac: float
) -> float:
    """Treat only the top `frac` of customers by uplift. Returns empirical churn reduction."""
    n = len(uplift_pred)
    cutoff = max(1, int(n * frac))
    order = np.argsort(-uplift_pred)
    treat_mask = np.zeros(n, dtype=bool)
    treat_mask[order[:cutoff]] = True
    consistent = treat_mask == (treated == 1)
    if consistent.sum() == 0:
        return 0.0
    return float(-(churn[consistent].mean() - churn[~consistent].mean()))
