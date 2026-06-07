"""Generate 600k synthetic customer-churn panel with heterogeneous treatment effects.

True structure:
- Pre-treatment features x_1..x_k from a mixture of normal + binary.
- Treatment (retention offer) is RCT-randomized with probability 0.5.
- Heterogeneous treatment effect: tau(x) = sigmoid(x_2) * (-0.18) + (x_3 > 0.5) * 0.05.
  The retention offer reduces churn most for customers with high x_2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ccu.types import DataSpec


@dataclass(frozen=True)
class CustomerPanel:
    X: np.ndarray  # (n, k)
    treated: np.ndarray  # (n,) 0/1
    churn: np.ndarray  # (n,) 0/1 observed outcome
    true_uplift: np.ndarray  # (n,) latent per-customer uplift (truth)
    feature_names: list[str]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-z))
    return out


def generate(spec: DataSpec) -> CustomerPanel:
    rng = np.random.default_rng(spec.seed)
    n, k = spec.n_customers, spec.n_features
    # Features: 70% continuous (standard normal), 30% binary
    n_cont = int(0.7 * k)
    n_bin = k - n_cont
    cont = rng.normal(0, 1, size=(n, n_cont)).astype("float32")
    binr = (rng.random((n, n_bin)) < 0.4).astype("float32")
    X = np.concatenate([cont, binr], axis=1)
    feat_names = [f"f{i}_cont" for i in range(n_cont)] + [f"f{i}_bin" for i in range(n_bin)]
    # Treatment assignment (RCT)
    treated = (rng.random(n) < spec.treatment_prob).astype("int8")
    # Baseline churn risk (logit)
    base_logit = (
        -1.6
        + 0.55 * X[:, 0]
        + 0.35 * X[:, 1]
        - 0.30 * X[:, n_cont]  # first binary feature lowers churn
        + 0.20 * X[:, 4]
    )
    p0 = _sigmoid(base_logit)  # control churn probability
    # Heterogeneous treatment effect: negative (the offer reduces churn)
    tau = (
        -0.18 * _sigmoid(1.5 * X[:, 2]) - 0.05 * (X[:, 3] > 0.5).astype("float32") + 0.02 * X[:, 5]
    )
    p1 = np.clip(p0 + tau, 1e-3, 1 - 1e-3)
    churn_prob = np.where(treated == 1, p1, p0)
    churn = (rng.random(n) < churn_prob).astype("int8")
    true_uplift = (p1 - p0).astype("float32")
    return CustomerPanel(
        X=X, treated=treated, churn=churn, true_uplift=true_uplift, feature_names=feat_names
    )


def to_dataframe(panel: CustomerPanel) -> pd.DataFrame:
    df = pd.DataFrame(panel.X, columns=panel.feature_names)
    df["treated"] = panel.treated
    df["churn"] = panel.churn
    df["true_uplift"] = panel.true_uplift
    return df


def train_test_split(
    panel: CustomerPanel, test_frac: float = 0.20, seed: int = 53
) -> tuple[CustomerPanel, CustomerPanel]:
    rng = np.random.default_rng(seed)
    n = len(panel.churn)
    is_test = rng.random(n) < test_frac

    def slice_panel(mask: np.ndarray) -> CustomerPanel:
        return CustomerPanel(
            X=panel.X[mask],
            treated=panel.treated[mask],
            churn=panel.churn[mask],
            true_uplift=panel.true_uplift[mask],
            feature_names=panel.feature_names,
        )

    return slice_panel(~is_test), slice_panel(is_test)
