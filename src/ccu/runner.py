"""End-to-end runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ccu.bench.metrics import auuc, policy_value_at_frac, qini_auc, top_decile_uplift
from ccu.data.generate import generate, train_test_split
from ccu.models.learners import (
    fit_difference,
    fit_s_learner,
    fit_t_learner,
    fit_x_learner,
    predict_difference,
    predict_s_learner,
    predict_t_learner,
    predict_x_learner,
)
from ccu.types import DataSpec, LearnerName, LearnerResult
from ccu.viz.charts import (
    auuc_bars,
    policy_value_bars,
    qini_bars,
    qini_curves,
    top_decile_bars,
    uplift_distribution,
)


def run(
    out_dir: Path,
    n_customers: int = 600_000,
    n_features: int = 14,
    skip_xlearner: bool = False,
    seed: int = 41,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    spec = DataSpec(n_customers=n_customers, n_features=n_features, seed=seed)
    panel = generate(spec)
    train, test = train_test_split(panel, test_frac=0.20, seed=seed + 13)
    import time

    rows: list[LearnerResult] = []
    uplifts: dict[str, np.ndarray] = {}

    # difference
    diff_model, fit_s = fit_difference(train)
    t0 = time.perf_counter()
    up_diff = predict_difference(diff_model, test.X)
    pred_s = time.perf_counter() - t0
    uplifts["difference"] = up_diff
    rows.append(
        LearnerResult(
            learner=LearnerName.DIFFERENCE,
            qini_auc=qini_auc(up_diff, test.treated, test.churn),
            auuc=auuc(up_diff, test.treated, test.churn),
            top_decile_uplift=top_decile_uplift(up_diff, test.treated, test.churn),
            policy_value_at_30pct=policy_value_at_frac(up_diff, test.treated, test.churn, 0.30),
            fit_seconds=fit_s,
            predict_seconds=pred_s,
        )
    )

    # S-learner
    s_model, fit_s = fit_s_learner(train, n_estimators=60)
    t0 = time.perf_counter()
    up_s = predict_s_learner(s_model, test.X)
    pred_s = time.perf_counter() - t0
    uplifts["s_learner"] = up_s
    rows.append(
        LearnerResult(
            learner=LearnerName.S_LEARNER,
            qini_auc=qini_auc(up_s, test.treated, test.churn),
            auuc=auuc(up_s, test.treated, test.churn),
            top_decile_uplift=top_decile_uplift(up_s, test.treated, test.churn),
            policy_value_at_30pct=policy_value_at_frac(up_s, test.treated, test.churn, 0.30),
            fit_seconds=fit_s,
            predict_seconds=pred_s,
        )
    )

    # T-learner
    t_model, fit_s = fit_t_learner(train, n_estimators=60)
    t0 = time.perf_counter()
    up_t = predict_t_learner(t_model, test.X)
    pred_s = time.perf_counter() - t0
    uplifts["t_learner"] = up_t
    rows.append(
        LearnerResult(
            learner=LearnerName.T_LEARNER,
            qini_auc=qini_auc(up_t, test.treated, test.churn),
            auuc=auuc(up_t, test.treated, test.churn),
            top_decile_uplift=top_decile_uplift(up_t, test.treated, test.churn),
            policy_value_at_30pct=policy_value_at_frac(up_t, test.treated, test.churn, 0.30),
            fit_seconds=fit_s,
            predict_seconds=pred_s,
        )
    )

    # X-learner
    if not skip_xlearner:
        x_model, fit_s = fit_x_learner(train, n_estimators=60)
        t0 = time.perf_counter()
        up_x = predict_x_learner(x_model, test.X)
        pred_s = time.perf_counter() - t0
        uplifts["x_learner"] = up_x
        rows.append(
            LearnerResult(
                learner=LearnerName.X_LEARNER,
                qini_auc=qini_auc(up_x, test.treated, test.churn),
                auuc=auuc(up_x, test.treated, test.churn),
                top_decile_uplift=top_decile_uplift(up_x, test.treated, test.churn),
                policy_value_at_30pct=policy_value_at_frac(up_x, test.treated, test.churn, 0.30),
                fit_seconds=fit_s,
                predict_seconds=pred_s,
            )
        )

    # Charts
    qini_curves(uplifts, test.treated, test.churn, figs / "qini_curves.png")
    qini_bars(rows, figs / "qini_bars.png")
    auuc_bars(rows, figs / "auuc_bars.png")
    top_decile_bars(rows, figs / "top_decile.png")
    policy_value_bars(rows, figs / "policy_value.png")
    uplift_distribution(uplifts, figs / "uplift_dist.png")

    summary: dict[str, object] = {
        "n_customers": panel.X.shape[0],
        "n_features": panel.X.shape[1],
        "n_test": int(test.X.shape[0]),
        "treatment_rate": float(panel.treated.mean()),
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
