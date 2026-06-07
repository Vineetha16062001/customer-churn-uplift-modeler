from __future__ import annotations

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
from ccu.types import DataSpec


def _data():
    p = generate(DataSpec(n_customers=2000, seed=5))
    return train_test_split(p, test_frac=0.20)


def test_difference_predicts_per_customer_uplift() -> None:
    tr, te = _data()
    m, _ = fit_difference(tr)
    up = predict_difference(m, te.X)
    assert up.shape == (te.X.shape[0],)


def test_s_learner_shape() -> None:
    tr, te = _data()
    m, _ = fit_s_learner(tr, n_estimators=10)
    up = predict_s_learner(m, te.X)
    assert up.shape == (te.X.shape[0],)


def test_t_learner_shape() -> None:
    tr, te = _data()
    m, _ = fit_t_learner(tr, n_estimators=10)
    up = predict_t_learner(m, te.X)
    assert up.shape == (te.X.shape[0],)


def test_x_learner_shape() -> None:
    tr, te = _data()
    m, _ = fit_x_learner(tr, n_estimators=10)
    up = predict_x_learner(m, te.X)
    assert up.shape == (te.X.shape[0],)
