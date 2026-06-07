"""Uplift learners."""

from __future__ import annotations

import time

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from ccu.data.generate import CustomerPanel


def _fit_xgb_clf(X: np.ndarray, y: np.ndarray, **kw: int | float) -> XGBClassifier:
    m = XGBClassifier(
        n_estimators=int(kw.get("n_estimators", 60)),
        max_depth=int(kw.get("max_depth", 4)),
        learning_rate=float(kw.get("lr", 0.12)),
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        random_state=int(kw.get("seed", 7)),
        n_jobs=-1,
        eval_metric="logloss",
        verbosity=0,
    )
    m.fit(X, y)
    return m


def _fit_xgb_reg(X: np.ndarray, y: np.ndarray, **kw: int | float) -> XGBRegressor:
    m = XGBRegressor(
        n_estimators=int(kw.get("n_estimators", 60)),
        max_depth=int(kw.get("max_depth", 4)),
        learning_rate=float(kw.get("lr", 0.12)),
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        random_state=int(kw.get("seed", 7)),
        n_jobs=-1,
        verbosity=0,
    )
    m.fit(X, y)
    return m


def fit_difference(train: CustomerPanel) -> tuple[dict[str, object], float]:
    """Bucket customers by f0; uplift = treated mean churn minus control mean churn per bucket."""
    t = time.perf_counter()
    n_buckets = 64
    # Hash from first feature
    bins = np.linspace(train.X[:, 0].min() - 1e-6, train.X[:, 0].max() + 1e-6, n_buckets + 1)
    bucket = np.digitize(train.X[:, 0], bins) - 1
    bucket = np.clip(bucket, 0, n_buckets - 1)
    uplifts = np.zeros(n_buckets, dtype="float32")
    for b in range(n_buckets):
        in_b = bucket == b
        treated_b = train.treated[in_b] == 1
        control_b = train.treated[in_b] == 0
        if treated_b.sum() < 5 or control_b.sum() < 5:
            uplifts[b] = 0.0
            continue
        uplifts[b] = float(
            train.churn[in_b][treated_b].mean() - train.churn[in_b][control_b].mean()
        )
    return {"bins": bins, "uplifts": uplifts}, time.perf_counter() - t


def predict_difference(model: dict[str, object], X: np.ndarray) -> np.ndarray:
    bins = model["bins"]
    uplifts = model["uplifts"]
    assert isinstance(bins, np.ndarray)
    assert isinstance(uplifts, np.ndarray)
    bucket = np.clip(np.digitize(X[:, 0], bins) - 1, 0, len(uplifts) - 1)
    out: np.ndarray = uplifts[bucket]
    return out


def fit_s_learner(train: CustomerPanel, **kw: int | float) -> tuple[XGBClassifier, float]:
    """S-learner: train one model on concatenated (X, treated) -> churn."""
    t = time.perf_counter()
    Xt = np.concatenate([train.X, train.treated[:, None].astype("float32")], axis=1)
    m = _fit_xgb_clf(Xt, train.churn, **kw)
    return m, time.perf_counter() - t


def predict_s_learner(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    X1 = np.concatenate([X, np.ones((len(X), 1), dtype="float32")], axis=1)
    X0 = np.concatenate([X, np.zeros((len(X), 1), dtype="float32")], axis=1)
    p1: np.ndarray = model.predict_proba(X1)[:, 1]
    p0: np.ndarray = model.predict_proba(X0)[:, 1]
    out: np.ndarray = p1 - p0
    return out


def fit_t_learner(
    train: CustomerPanel, **kw: int | float
) -> tuple[tuple[XGBClassifier, XGBClassifier], float]:
    """T-learner: separate model per treatment arm."""
    t = time.perf_counter()
    mask_t = train.treated == 1
    m1 = _fit_xgb_clf(train.X[mask_t], train.churn[mask_t], **kw)
    m0 = _fit_xgb_clf(train.X[~mask_t], train.churn[~mask_t], **kw)
    return (m1, m0), time.perf_counter() - t


def predict_t_learner(model: tuple[XGBClassifier, XGBClassifier], X: np.ndarray) -> np.ndarray:
    m1, m0 = model
    p1: np.ndarray = m1.predict_proba(X)[:, 1]
    p0: np.ndarray = m0.predict_proba(X)[:, 1]
    out: np.ndarray = p1 - p0
    return out


def fit_x_learner(
    train: CustomerPanel, **kw: int | float
) -> tuple[tuple[XGBClassifier, XGBClassifier, XGBRegressor, XGBRegressor], float]:
    """X-learner: T-learner cross-fit + two regressors fit on imputed treatment effects."""
    t = time.perf_counter()
    mask_t = train.treated == 1
    m1 = _fit_xgb_clf(train.X[mask_t], train.churn[mask_t], **kw)
    m0 = _fit_xgb_clf(train.X[~mask_t], train.churn[~mask_t], **kw)
    # Impute counterfactuals
    p0_for_treated: np.ndarray = m0.predict_proba(train.X[mask_t])[:, 1]
    d1 = train.churn[mask_t] - p0_for_treated
    p1_for_control: np.ndarray = m1.predict_proba(train.X[~mask_t])[:, 1]
    d0 = p1_for_control - train.churn[~mask_t]
    # Fit two regressors on the imputed differences
    r1 = _fit_xgb_reg(train.X[mask_t], d1, **kw)
    r0 = _fit_xgb_reg(train.X[~mask_t], d0, **kw)
    return (m1, m0, r1, r0), time.perf_counter() - t


def predict_x_learner(
    model: tuple[XGBClassifier, XGBClassifier, XGBRegressor, XGBRegressor],
    X: np.ndarray,
    propensity: float = 0.5,
) -> np.ndarray:
    _m1, _m0, r1, r0 = model
    pred1: np.ndarray = r1.predict(X)
    pred0: np.ndarray = r0.predict(X)
    return propensity * pred0 + (1 - propensity) * pred1
