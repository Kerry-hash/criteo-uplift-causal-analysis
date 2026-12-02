"""Uplift model implementations built on XGBoost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.config import FEATURES, SEED, XGBOOST_PARAMS


def _classifier(seed: int) -> XGBClassifier:
    params = XGBOOST_PARAMS.copy()
    params.update(
        objective="binary:logistic", eval_metric="logloss", random_state=seed
    )
    return XGBClassifier(**params)


def _regressor(seed: int) -> XGBRegressor:
    params = XGBOOST_PARAMS.copy()
    params.update(
        objective="reg:squarederror", eval_metric="rmse", random_state=seed
    )
    return XGBRegressor(**params)


@dataclass
class ResponseBaseline:
    seed: int = SEED
    name: str = "response_baseline"

    def fit(self, train: pd.DataFrame, outcome: str) -> "ResponseBaseline":
        treated = train.loc[train["treatment"] == 1]
        self.model_ = _classifier(self.seed)
        self.model_.fit(treated[FEATURES], treated[outcome])
        self.outcome_ = outcome
        return self

    def predict_uplift(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(frame[FEATURES])[:, 1]

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model_.feature_importances_, index=FEATURES)


@dataclass
class TwoModelUplift:
    seed: int = SEED
    name: str = "two_model"

    def fit(self, train: pd.DataFrame, outcome: str) -> "TwoModelUplift":
        treated = train.loc[train["treatment"] == 1]
        control = train.loc[train["treatment"] == 0]
        if treated[outcome].nunique() < 2 or control[outcome].nunique() < 2:
            raise ValueError(f"Outcome {outcome} has one class in an arm.")
        self.treatment_model_ = _classifier(self.seed)
        self.control_model_ = _classifier(self.seed + 1)
        self.treatment_model_.fit(treated[FEATURES], treated[outcome])
        self.control_model_.fit(control[FEATURES], control[outcome])
        self.outcome_ = outcome
        return self

    def predict_uplift(self, frame: pd.DataFrame) -> np.ndarray:
        p_treat = self.treatment_model_.predict_proba(frame[FEATURES])[:, 1]
        p_control = self.control_model_.predict_proba(frame[FEATURES])[:, 1]
        return p_treat - p_control

    def feature_importance(self) -> pd.Series:
        combined = (
            self.treatment_model_.feature_importances_
            + self.control_model_.feature_importances_
        ) / 2.0
        return pd.Series(combined, index=FEATURES)


@dataclass
class XLearnerUplift:
    seed: int = SEED
    name: str = "x_learner"

    def fit(self, train: pd.DataFrame, outcome: str) -> "XLearnerUplift":
        treated = train.loc[train["treatment"] == 1]
        control = train.loc[train["treatment"] == 0]
        if treated[outcome].nunique() < 2 or control[outcome].nunique() < 2:
            raise ValueError(f"Outcome {outcome} has one class in an arm.")
        self.mu1_ = _classifier(self.seed)
        self.mu0_ = _classifier(self.seed + 1)
        self.mu1_.fit(treated[FEATURES], treated[outcome])
        self.mu0_.fit(control[FEATURES], control[outcome])
        mu0_on_treated = self.mu0_.predict_proba(treated[FEATURES])[:, 1]
        mu1_on_control = self.mu1_.predict_proba(control[FEATURES])[:, 1]
        d1 = treated[outcome].to_numpy() - mu0_on_treated
        d0 = mu1_on_control - control[outcome].to_numpy()
        self.tau1_model_ = _regressor(self.seed + 2)
        self.tau0_model_ = _regressor(self.seed + 3)
        self.tau1_model_.fit(treated[FEATURES], d1)
        self.tau0_model_.fit(control[FEATURES], d0)
        self.propensity_model_ = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1, max_iter=500, random_state=self.seed, solver="lbfgs"
            ),
        )
        self.propensity_model_.fit(train[FEATURES], train["treatment"])
        self.outcome_ = outcome
        return self

    def predict_uplift(self, frame: pd.DataFrame) -> np.ndarray:
        tau1 = self.tau1_model_.predict(frame[FEATURES])
        tau0 = self.tau0_model_.predict(frame[FEATURES])
        propensity = self.propensity_model_.predict_proba(frame[FEATURES])[:, 1]
        return propensity * tau0 + (1.0 - propensity) * tau1

    def feature_importance(self) -> pd.Series:
        combined = (
            self.tau1_model_.feature_importances_
            + self.tau0_model_.feature_importances_
        ) / 2.0
        return pd.Series(combined, index=FEATURES)


def build_models(seed: int = SEED) -> list[object]:
    return [
        ResponseBaseline(seed=seed),
        TwoModelUplift(seed=seed + 10),
        XLearnerUplift(seed=seed + 20),
    ]
