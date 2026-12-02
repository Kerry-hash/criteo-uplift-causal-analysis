"""Uplift ranking metrics, RCT balance checks, and uncertainty intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES


def _weighted_mean_variance(
    values: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if weights is None:
        return float(values.mean()), float(values.var(ddof=1))
    weights = np.asarray(weights, dtype=float)
    weight_sum = weights.sum()
    if weight_sum <= 0:
        return float("nan"), float("nan")
    mean = float(np.sum(weights * values) / weight_sum)
    variance = float(np.sum(weights * np.square(values - mean)) / weight_sum)
    return mean, variance


def smd_balance_table(
    frame: pd.DataFrame,
    weights: np.ndarray | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or FEATURES
    weights = (
        np.ones(len(frame), dtype=float) if weights is None else np.asarray(weights)
    )
    treated_mask = frame["treatment"].to_numpy() == 1
    rows = []
    for feature in features:
        values = frame[feature].to_numpy(dtype=float)
        mean_t, var_t = _weighted_mean_variance(
            values[treated_mask], weights[treated_mask]
        )
        mean_c, var_c = _weighted_mean_variance(
            values[~treated_mask], weights[~treated_mask]
        )
        pooled = np.sqrt((var_t + var_c) / 2.0)
        smd = (mean_t - mean_c) / pooled if pooled > 0 else 0.0
        rows.append(
            {
                "feature": feature,
                "mean_treatment": mean_t,
                "mean_control": mean_c,
                "smd": float(smd),
                "abs_smd": float(abs(smd)),
            }
        )
    return pd.DataFrame(rows)


def compute_ate(outcome: np.ndarray, treatment: np.ndarray) -> float:
    outcome = np.asarray(outcome, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    if not np.any(treatment == 1) or not np.any(treatment == 0):
        raise ValueError("ATE requires both treatment and control observations.")
    return float(outcome[treatment == 1].mean() - outcome[treatment == 0].mean())


def bootstrap_ate(
    outcome: np.ndarray,
    treatment: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict:
    outcome = np.asarray(outcome, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    n_rows = len(outcome)
    for index in range(n_bootstrap):
        sample = rng.integers(0, n_rows, size=n_rows)
        y_boot = outcome[sample]
        t_boot = treatment[sample]
        if not np.any(t_boot == 1) or not np.any(t_boot == 0):
            estimates[index] = np.nan
            continue
        estimates[index] = y_boot[t_boot == 1].mean() - y_boot[t_boot == 0].mean()
    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.nanquantile(estimates, [alpha, 1.0 - alpha])
    return {
        "estimate": compute_ate(outcome, treatment),
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence_level": confidence_level,
        "n_bootstrap": int(n_bootstrap),
    }


def qini_curve(
    outcome: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    fractions: np.ndarray | None = None,
) -> pd.DataFrame:
    outcome = np.asarray(outcome, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    score = np.asarray(score, dtype=float)
    if not (len(outcome) == len(treatment) == len(score)):
        raise ValueError("Outcome, treatment, and score must have equal length.")
    fractions = (
        np.linspace(0.01, 1.0, 100) if fractions is None else np.asarray(fractions)
    )
    fractions = fractions[(fractions > 0) & (fractions <= 1)]
    fractions = np.unique(np.concatenate(([0.0], fractions, [1.0])))
    order = np.argsort(-score, kind="stable")
    y_sorted = outcome[order]
    t_sorted = treatment[order]
    cum_y_t = np.cumsum(y_sorted * t_sorted)
    cum_y_c = np.cumsum(y_sorted * (1 - t_sorted))
    cum_n_t = np.cumsum(t_sorted)
    cum_n_c = np.cumsum(1 - t_sorted)
    n_total = len(outcome)
    rows = []
    for fraction in fractions:
        if fraction == 0:
            rows.append(
                {
                    "fraction_selected": 0.0,
                    "selected_count": 0,
                    "treatment_count": 0,
                    "control_count": 0,
                    "treatment_rate": np.nan,
                    "control_rate": np.nan,
                    "uplift": 0.0,
                    "qini_per_user": 0.0,
                }
            )
            continue
        position = min(n_total - 1, max(0, int(np.ceil(fraction * n_total)) - 1))
        n_t = cum_n_t[position]
        n_c = cum_n_c[position]
        y_t = cum_y_t[position]
        y_c = cum_y_c[position]
        treatment_rate = y_t / n_t if n_t > 0 else np.nan
        control_rate = y_c / n_c if n_c > 0 else np.nan
        uplift = (
            treatment_rate - control_rate
            if n_t > 0 and n_c > 0
            else np.nan
        )
        qini = y_t - y_c * (n_t / n_c) if n_c > 0 else np.nan
        rows.append(
            {
                "fraction_selected": float(fraction),
                "selected_count": int(position + 1),
                "treatment_count": int(n_t),
                "control_count": int(n_c),
                "treatment_rate": float(treatment_rate),
                "control_rate": float(control_rate),
                "uplift": float(uplift),
                "qini_per_user": float(qini / n_total),
            }
        )
    return pd.DataFrame(rows)


def curve_metrics(curve: pd.DataFrame, ate: float) -> dict:
    x = curve["fraction_selected"].to_numpy()
    uplift_curve = curve["uplift"].fillna(curve["uplift"].interpolate()).to_numpy()
    qini_curve = curve["qini_per_user"].fillna(
        curve["qini_per_user"].interpolate()
    ).to_numpy()
    auuc = float(np.trapezoid(uplift_curve, x))
    qini_auc = float(np.trapezoid(qini_curve, x))
    return {
        "ate": float(ate),
        "auuc": auuc,
        "auuc_gain_over_random": float(auuc - ate),
        "qini_auc": qini_auc,
        "qini_coefficient": float(qini_auc - ate / 2.0),
    }


def uplift_decile_table(
    outcome: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    order = np.argsort(-np.asarray(score), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    deciles = np.ceil(ranks / len(order) * n_bins).astype(int)
    evaluation = pd.DataFrame(
        {
            "outcome": np.asarray(outcome, dtype=float),
            "treatment": np.asarray(treatment, dtype=int),
            "decile": deciles,
        }
    )
    rows = []
    for decile, group in evaluation.groupby("decile"):
        treated = group.loc[group["treatment"] == 1, "outcome"]
        control = group.loc[group["treatment"] == 0, "outcome"]
        uplift = treated.mean() - control.mean()
        rows.append(
            {
                "decile": int(decile),
                "n_users": int(len(group)),
                "treatment_count": int(len(treated)),
                "control_count": int(len(control)),
                "treatment_rate": float(treated.mean()),
                "control_rate": float(control.mean()),
                "uplift": float(uplift),
                "incremental_outcomes_per_1000": float(uplift * 1000),
            }
        )
    table = pd.DataFrame(rows).sort_values("decile").reset_index(drop=True)
    estimated_increments = table["n_users"] * table["uplift"]
    total_positive = estimated_increments.clip(lower=0).sum()
    table["share_of_positive_increment"] = (
        estimated_increments.clip(lower=0) / total_positive
        if total_positive > 0
        else np.nan
    )
    return table


def top_fraction_table(
    curve: pd.DataFrame, fractions: tuple[float, ...] = (0.1, 0.2, 0.3)
) -> pd.DataFrame:
    rows = []
    for fraction in fractions:
        position = (curve["fraction_selected"] - fraction).abs().idxmin()
        row = curve.loc[position]
        rows.append(
            {
                "fraction_selected": float(fraction),
                "selected_count": int(row["selected_count"]),
                "treatment_rate": float(row["treatment_rate"]),
                "control_rate": float(row["control_rate"]),
                "uplift": float(row["uplift"]),
                "incremental_outcomes_per_1000": float(row["uplift"] * 1000),
            }
        )
    return pd.DataFrame(rows)


def evaluate_scores(
    frame: pd.DataFrame, outcome: str, score: np.ndarray
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = frame[outcome].to_numpy()
    treatment = frame["treatment"].to_numpy()
    ate = compute_ate(y, treatment)
    curve = qini_curve(y, treatment, score)
    metrics = curve_metrics(curve, ate)
    deciles = uplift_decile_table(y, treatment, score)
    top = top_fraction_table(curve)
    metrics.update(
        {
            "selected_decile_uplift": {
                str(int(row["decile"])): float(row["uplift"])
                for _, row in deciles.iterrows()
            },
            "top_fraction_uplift": {
                f"top_{int(round(row['fraction_selected'] * 100))}pct": float(
                    row["uplift"]
                )
                for _, row in top.iterrows()
            },
            "top_decile_share_of_positive_increment": float(
                deciles.loc[
                    deciles["decile"] == 1, "share_of_positive_increment"
                ].iloc[0]
            ),
        }
    )
    return metrics, curve, deciles, top


def propensity_weighted_balance(
    frame: pd.DataFrame, propensity: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    treatment = frame["treatment"].to_numpy()
    clipped = np.clip(propensity, 1e-4, 1 - 1e-4)
    weights = np.where(
        treatment == 1, 1.0 / clipped, 1.0 / (1.0 - clipped)
    )
    return smd_balance_table(frame), smd_balance_table(frame, weights=weights)
