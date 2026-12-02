"""Static, report-ready figures for the uplift analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


COLORS = {
    "navy": "#17324d",
    "teal": "#2a7f78",
    "orange": "#d17a22",
    "gray": "#7b8794",
    "red": "#b24a4a",
}
MODEL_COLORS = {
    "response_baseline": COLORS["gray"],
    "two_model": COLORS["teal"],
    "x_learner": COLORS["orange"],
}


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    matplotlib.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelcolor": COLORS["navy"],
            "axes.edgecolor": "#c8d0d8",
            "text.color": COLORS["navy"],
            "xtick.color": COLORS["navy"],
            "ytick.color": COLORS["navy"],
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_group_outcome_rates(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for outcome in ["visit", "conversion"]:
        grouped = frame.groupby("treatment")[outcome].mean()
        rows.extend(
            [
                {"outcome": outcome, "group": "Control", "rate": grouped.loc[0]},
                {
                    "outcome": outcome,
                    "group": "Treatment",
                    "rate": grouped.loc[1],
                },
            ]
        )
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, outcome in zip(axes, ["visit", "conversion"]):
        subset = table.loc[table["outcome"] == outcome]
        sns.barplot(
            data=subset,
            x="group",
            y="rate",
            hue="group",
            palette={"Control": COLORS["gray"], "Treatment": COLORS["teal"]},
            legend=False,
            ax=axis,
        )
        axis.set_title(f"{outcome.title()} rate by arm")
        axis.set_xlabel("")
        axis.set_ylabel("Observed rate")
        for container in axis.containers:
            axis.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    _save(fig, path)


def plot_love(
    unadjusted: pd.DataFrame, weighted: pd.DataFrame, path: Path
) -> None:
    combined = (
        unadjusted[["feature", "abs_smd"]]
        .rename(columns={"abs_smd": "Unadjusted"})
        .merge(
            weighted[["feature", "abs_smd"]].rename(
                columns={"abs_smd": "Stabilized IPW"}
            ),
            on="feature",
        )
    )
    long = combined.melt(
        id_vars="feature", var_name="balance", value_name="absolute_smd"
    )
    fig, axis = plt.subplots(figsize=(8.5, 5.8))
    sns.scatterplot(
        data=long,
        x="absolute_smd",
        y="feature",
        hue="balance",
        style="balance",
        s=65,
        palette={
            "Unadjusted": COLORS["orange"],
            "Stabilized IPW": COLORS["teal"],
        },
        ax=axis,
    )
    axis.axvline(0.1, color=COLORS["red"], linestyle="--", linewidth=1.3)
    axis.text(
        0.101,
        -0.6,
        "0.10 conventional screen",
        color=COLORS["red"],
        fontsize=8,
    )
    axis.set_xlabel("Absolute standardized mean difference")
    axis.set_ylabel("")
    axis.set_title("Covariate balance before and after propensity weighting")
    axis.legend(title="")
    _save(fig, path)


def plot_propensity(
    propensity: np.ndarray, treatment: np.ndarray, path: Path
) -> None:
    frame = pd.DataFrame(
        {
            "propensity": propensity,
            "arm": np.where(treatment == 1, "Treatment", "Control"),
        }
    )
    fig, axis = plt.subplots(figsize=(8, 4.8))
    sns.histplot(
        data=frame,
        x="propensity",
        hue="arm",
        bins=35,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        palette={"Control": COLORS["gray"], "Treatment": COLORS["teal"]},
        ax=axis,
    )
    axis.set_title("Estimated treatment propensity by observed arm")
    axis.set_xlabel("P(treatment | covariates)")
    axis.set_ylabel("Density")
    _save(fig, path)


def plot_qini_curves(
    curves: dict[str, pd.DataFrame], path: Path, outcome: str
) -> None:
    fig, axis = plt.subplots(figsize=(8.5, 5.4))
    for model_name, curve in curves.items():
        axis.plot(
            curve["fraction_selected"] * 100,
            curve["uplift"] * 1000,
            linewidth=2.1,
            label=model_name.replace("_", " ").title(),
            color=MODEL_COLORS.get(model_name, COLORS["navy"]),
        )
    if curves:
        ate = next(iter(curves.values())).iloc[-1]["uplift"]
        axis.axhline(
            ate * 1000,
            color=COLORS["red"],
            linestyle="--",
            linewidth=1.2,
            label="Random targeting ATE",
        )
    axis.set_xlabel("Top-ranked population selected (%)")
    axis.set_ylabel(f"Incremental {outcome}s per 1,000 users")
    axis.set_title(f"Empirical uplift curve: {outcome.title()}")
    axis.legend(loc="upper right")
    _save(fig, path)


def plot_uplift_deciles(deciles: pd.DataFrame, path: Path, outcome: str) -> None:
    frame = deciles.copy()
    frame["decile_label"] = frame["decile"].map(lambda x: f"D{int(x)}")
    fig, axis = plt.subplots(figsize=(9, 5))
    colors = [
        COLORS["teal"] if value >= 0 else COLORS["red"]
        for value in frame["uplift"]
    ]
    axis.bar(
        frame["decile_label"],
        frame["incremental_outcomes_per_1000"],
        color=colors,
    )
    axis.axhline(0, color=COLORS["navy"], linewidth=0.8)
    axis.set_xlabel("Predicted-uplift decile (D1 = highest)")
    axis.set_ylabel(f"Incremental {outcome}s per 1,000")
    axis.set_title(f"Observed uplift by predicted decile: {outcome.title()}")
    _save(fig, path)


def plot_feature_importance(
    importance: pd.Series, path: Path, outcome: str
) -> None:
    frame = (
        importance.rename("importance")
        .sort_values(ascending=False)
        .head(12)
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    fig, axis = plt.subplots(figsize=(8, 5.2))
    sns.barplot(
        data=frame, x="importance", y="feature", color=COLORS["teal"], ax=axis
    )
    axis.set_title(f"Best-model feature importance: {outcome.title()}")
    axis.set_xlabel("Average XGBoost gain importance")
    axis.set_ylabel("")
    _save(fig, path)


def plot_segment_profile(
    profile: pd.DataFrame, path: Path, outcome: str
) -> None:
    top_features = (
        profile.assign(distance=profile["high_minus_low"].abs())
        .sort_values("distance", ascending=False)
        .head(8)
    )
    long = top_features.melt(
        id_vars="feature",
        value_vars=["high_uplift_mean", "low_uplift_mean"],
        var_name="segment",
        value_name="standardized_mean",
    )
    long["segment"] = long["segment"].map(
        {
            "high_uplift_mean": "Top 20% predicted uplift",
            "low_uplift_mean": "Bottom 20% predicted uplift",
        }
    )
    fig, axis = plt.subplots(figsize=(9, 5.3))
    sns.barplot(
        data=long,
        x="feature",
        y="standardized_mean",
        hue="segment",
        palette={
            "Top 20% predicted uplift": COLORS["orange"],
            "Bottom 20% predicted uplift": COLORS["gray"],
        },
        ax=axis,
    )
    axis.axhline(0, color=COLORS["navy"], linewidth=0.8)
    axis.set_xlabel("")
    axis.set_ylabel("Feature mean in population SD units")
    axis.set_title(f"High- versus low-uplift profiles: {outcome.title()}")
    axis.legend(title="")
    _save(fig, path)
