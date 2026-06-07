"""Types."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class LearnerName(StrEnum):
    DIFFERENCE = "difference"
    S_LEARNER = "s_learner"
    T_LEARNER = "t_learner"
    X_LEARNER = "x_learner"


class DataSpec(BaseModel):
    n_customers: int = Field(default=600_000, ge=100)
    n_features: int = Field(default=14, ge=2)
    treatment_prob: float = Field(default=0.5, ge=0.05, le=0.95)
    base_churn_rate: float = Field(default=0.12, ge=0.0, le=1.0)
    seed: int = 41


class LearnerResult(BaseModel):
    learner: LearnerName
    qini_auc: float
    auuc: float
    top_decile_uplift: float
    policy_value_at_30pct: float
    fit_seconds: float = Field(..., ge=0)
    predict_seconds: float = Field(..., ge=0)
