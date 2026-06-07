from __future__ import annotations

import pytest

from ccu.data.generate import generate, to_dataframe, train_test_split
from ccu.types import DataSpec


@pytest.mark.parametrize("seed", [11, 17])
def test_deterministic(seed: int) -> None:
    a = generate(DataSpec(n_customers=300, seed=seed))
    b = generate(DataSpec(n_customers=300, seed=seed))
    assert (a.X == b.X).all()


def test_treatment_balanced() -> None:
    p = generate(DataSpec(n_customers=5000, seed=3))
    rate = p.treated.mean()
    assert 0.45 < rate < 0.55


def test_uplift_is_negative_on_average() -> None:
    p = generate(DataSpec(n_customers=5000, seed=3))
    assert p.true_uplift.mean() < 0


def test_to_dataframe_has_expected_columns() -> None:
    p = generate(DataSpec(n_customers=200, seed=3))
    df = to_dataframe(p)
    for col in ["treated", "churn", "true_uplift"]:
        assert col in df.columns


def test_split_disjoint() -> None:
    p = generate(DataSpec(n_customers=400, seed=3))
    tr, te = train_test_split(p)
    assert tr.X.shape[0] + te.X.shape[0] == p.X.shape[0]
    assert te.X.shape[0] > 0
