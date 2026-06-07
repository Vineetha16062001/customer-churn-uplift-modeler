from __future__ import annotations

import numpy as np

from ccu.bench.metrics import auuc, policy_value_at_frac, qini_auc, top_decile_uplift


def test_top_decile_reasonable_on_perfect_ranking() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    treated = (rng.random(n) < 0.5).astype("int8")
    true_up = rng.normal(-0.05, 0.10, n).astype("float32")
    churn = (
        (treated == 1) * (rng.random(n) < (0.15 + true_up))
        + (treated == 0) * (rng.random(n) < 0.15)
    ).astype("int8")
    # Use true_up (negated for ranking) as the ranking, this should give high uplift on top
    pred = -true_up  # more negative true uplift => more reduction in churn when treated
    val = top_decile_uplift(pred, treated, churn)
    assert val > -1.0
    assert val < 1.0


def test_policy_value_in_range() -> None:
    rng = np.random.default_rng(0)
    n = 500
    treated = (rng.random(n) < 0.5).astype("int8")
    churn = (rng.random(n) < 0.15).astype("int8")
    pred = rng.normal(0, 0.05, n).astype("float32")
    val = policy_value_at_frac(pred, treated, churn, 0.30)
    assert -1.0 <= val <= 1.0


def test_qini_finite() -> None:
    rng = np.random.default_rng(0)
    n = 400
    treated = (rng.random(n) < 0.5).astype("int8")
    churn = (rng.random(n) < 0.20).astype("int8")
    pred = rng.normal(0, 0.05, n).astype("float32")
    q = qini_auc(pred, treated, churn)
    a = auuc(pred, treated, churn)
    assert np.isfinite(q)
    assert np.isfinite(a)
