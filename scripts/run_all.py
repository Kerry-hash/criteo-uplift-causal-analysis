"""One-command reproducible pipeline for the Criteo uplift analysis."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    CRITEO_TOTAL_ROWS,
    DATA_LICENSE,
    DATA_REVISION,
    DATA_SHA256,
    DATA_URL,
    DEFAULT_CSV_PATH,
    DEFAULT_GZ_PATH,
    FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    OFFICIAL_GZ_PATH,
    PRIMARY_OUTCOME,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SECONDARY_OUTCOME,
    SEED,
    SYNTHETIC_PATH,
    VALIDATION_FRACTION,
    VALIDATION_PREDICTIONS_PATH,
    ensure_directories,
)
from src.data import (
    download_official_data,
    environment_snapshot,
    fit_propensity_scores,
    generate_synthetic_rct,
    load_project_data,
    split_train_validation,
    validate_and_clean,
)
from src.evaluation import (
    bootstrap_ate,
    evaluate_scores,
    propensity_weighted_balance,
)
from src.models import build_models
from src.reporting import render_readme, render_resume_bullets
from src.visualize import (
    plot_feature_importance,
    plot_group_outcome_rates,
    plot_love,
    plot_propensity,
    plot_qini_curves,
    plot_segment_profile,
    plot_uplift_deciles,
    set_plot_style,
)


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _find_data(args):
    blockers = []
    attempts = []
    if args.data_path:
        path = Path(args.data_path)
        if not path.exists():
            raise FileNotFoundError(f"--data-path does not exist: {path}")
        return path, blockers, attempts
    for candidate in (DEFAULT_CSV_PATH, DEFAULT_GZ_PATH, OFFICIAL_GZ_PATH):
        if candidate.exists():
            return candidate, blockers, attempts
    if not args.no_download:
        started = time.perf_counter()
        succeeded, message = download_official_data(
            OFFICIAL_GZ_PATH, timeout_seconds=args.download_timeout
        )
        attempts.append(
            {
                "url": DATA_URL,
                "timeout_seconds": args.download_timeout,
                "succeeded": succeeded,
                "message": message,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            }
        )
        if succeeded:
            return OFFICIAL_GZ_PATH, blockers, attempts
        blockers.append(message)
    if args.no_synthetic:
        raise FileNotFoundError("No real Criteo data and --no-synthetic was supplied.")
    return None, blockers, attempts


def _standardized_profile(validation, score):
    low_cut = float(np.quantile(score, 0.20))
    high_cut = float(np.quantile(score, 0.80))
    high = validation.loc[score >= high_cut]
    low = validation.loc[score <= low_cut]
    rows = []
    for feature in FEATURES:
        mean = float(validation[feature].mean())
        std = float(validation[feature].std(ddof=0))
        scale = std if std > 0 else 1.0
        high_mean = float(high[feature].mean())
        low_mean = float(low[feature].mean())
        rows.append(
            {
                "feature": feature,
                "population_mean": mean,
                "high_uplift_mean": (high_mean - mean) / scale,
                "low_uplift_mean": (low_mean - mean) / scale,
                "high_minus_low": (high_mean - low_mean) / scale,
            }
        )
    summary = {
        "high_quantile_threshold": high_cut,
        "low_quantile_threshold": low_cut,
        "high_group_rows": int(len(high)),
        "low_group_rows": int(len(low)),
        "high_group_treatment_rate": float(high["treatment"].mean()),
        "low_group_treatment_rate": float(low["treatment"].mean()),
    }
    return pd.DataFrame(rows), summary


def run(args):
    ensure_directories()
    set_plot_style()
    warnings.filterwarnings("ignore", category=FutureWarning)
    started = time.perf_counter()
    data_path, blockers, download_attempts = _find_data(args)

    if args.force_synthetic:
        generate_synthetic_rct(
            n_rows=args.synthetic_rows, seed=args.seed, output_path=SYNTHETIC_PATH
        )
        loaded = load_project_data(
            SYNTHETIC_PATH,
            sample_size=args.sample_size,
            seed=args.seed,
            allow_synthetic=True,
            synthetic_rows=args.synthetic_rows,
        )
    else:
        loaded = load_project_data(
            data_path,
            sample_size=args.sample_size,
            seed=args.seed,
            allow_synthetic=not args.no_synthetic,
            synthetic_rows=args.synthetic_rows,
        )
        if data_path is None:
            blockers.append(
                "No real Criteo file was available after the download attempt; "
                "the deterministic synthetic RCT was used only for smoke testing."
            )

    frame, cleaning = validate_and_clean(loaded.frame)
    if len(frame) < 1_000:
        raise ValueError("At least 1,000 cleaned rows are required.")
    if frame["treatment"].nunique() < 2:
        raise ValueError("Both treatment and control are required.")
    is_synthetic = loaded.source_kind == "synthetic_rct"
    analysis_frame = frame
    if args.analysis_rows and args.analysis_rows < len(frame):
        analysis_frame = frame.sample(
            n=args.analysis_rows, random_state=args.seed
        ).reset_index(drop=True)

    eda = {
        "rows_after_cleaning": int(len(frame)),
        "analysis_rows": int(len(analysis_frame)),
        "treatment_count": int((analysis_frame["treatment"] == 1).sum()),
        "control_count": int((analysis_frame["treatment"] == 0).sum()),
        "treatment_share": float(analysis_frame["treatment"].mean()),
        "outcome_rates": {},
        "cleaning": cleaning,
    }
    for outcome in (PRIMARY_OUTCOME, SECONDARY_OUTCOME):
        grouped = analysis_frame.groupby("treatment")[outcome].mean()
        eda["outcome_rates"][outcome] = {
            "overall": float(analysis_frame[outcome].mean()),
            "control": float(grouped.loc[0]),
            "treatment": float(grouped.loc[1]),
            "unadjusted_difference": float(grouped.loc[1] - grouped.loc[0]),
        }
    exposure_grouped = analysis_frame.groupby("treatment")["exposure"].mean()
    eda["exposure_rate"] = {
        "overall": float(analysis_frame["exposure"].mean()),
        "control": float(exposure_grouped.loc[0]),
        "treatment": float(exposure_grouped.loc[1]),
    }

    propensity, _ = fit_propensity_scores(analysis_frame, seed=args.seed)
    unadjusted, weighted = propensity_weighted_balance(analysis_frame, propensity)
    tendency_auc = float(roc_auc_score(analysis_frame["treatment"], propensity))
    balance_summary = {
        "unadjusted_max_abs_smd": float(unadjusted["abs_smd"].max()),
        "weighted_max_abs_smd": float(weighted["abs_smd"].max()),
        "unadjusted_all_abs_smd_below_0_1": bool(
            (unadjusted["abs_smd"] < 0.1).all()
        ),
        "weighted_all_abs_smd_below_0_1": bool((weighted["abs_smd"] < 0.1).all()),
    }
    propensity_summary = {
        "auc": tendency_auc,
        "min": float(propensity.min()),
        "p01": float(np.quantile(propensity, 0.01)),
        "median": float(np.median(propensity)),
        "p99": float(np.quantile(propensity, 0.99)),
        "max": float(propensity.max()),
        "share_below_0_01": float((propensity < 0.01).mean()),
        "share_above_0_99": float((propensity > 0.99).mean()),
    }
    unadjusted.merge(
        weighted, on="feature", suffixes=("_unadjusted", "_weighted")
    ).to_csv(REPORTS_DIR / "balance_table.csv", index=False)
    plot_group_outcome_rates(analysis_frame, FIGURES_DIR / "outcome_rates.png")
    plot_love(unadjusted, weighted, FIGURES_DIR / "love_plot.png")
    plot_propensity(
        propensity,
        analysis_frame["treatment"].to_numpy(),
        FIGURES_DIR / "propensity_overlap.png",
    )

    metrics = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_outcome": PRIMARY_OUTCOME,
        "secondary_outcome": SECONDARY_OUTCOME,
        "data": {
            "source_path": loaded.source_path,
            "source_kind": loaded.source_kind,
            "is_synthetic_smoke_test": is_synthetic,
            "requested_sample_size": loaded.requested_sample_size,
            "rows_loaded": loaded.rows_loaded,
            "rows_in_source_estimate": loaded.rows_in_source_estimate,
            "sampling_note": loaded.sampling_note,
            "data_url": DATA_URL,
            "data_revision": DATA_REVISION,
            "data_sha256": DATA_SHA256,
            "data_page": "https://ailab.criteo.com/criteo-uplift-prediction-dataset/",
            "data_license": DATA_LICENSE,
            "criteo_total_rows": CRITEO_TOTAL_ROWS,
            "download_attempts": download_attempts,
            "blockers": blockers,
        },
        "config": {
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "n_bootstrap": args.n_bootstrap,
            "xgb_fixed_hyperparameters": True,
            "sample_size": args.sample_size,
            "synthetic_rows": args.synthetic_rows,
        },
        "environment": environment_snapshot(),
        "eda": eda,
        "balance": balance_summary,
        "propensity": propensity_summary,
        "outcomes": {},
    }

    comparison_rows = []
    all_curves = []
    all_segments = []
    primary_predictions = None
    for outcome_index, outcome in enumerate((PRIMARY_OUTCOME, SECONDARY_OUTCOME)):
        train, validation, split_meta = split_train_validation(
            analysis_frame,
            outcome=outcome,
            validation_fraction=args.validation_fraction,
            seed=args.seed + outcome_index,
        )
        if train[outcome].nunique() < 2:
            raise ValueError(f"Outcome {outcome} has only one class after split.")
        ate_info = bootstrap_ate(
            validation[outcome].to_numpy(),
            validation["treatment"].to_numpy(),
            n_bootstrap=args.n_bootstrap,
            seed=args.seed + 100 + outcome_index,
        )
        models = build_models(seed=args.seed + 1000 + outcome_index * 100)
        model_results = {}
        curves = {}
        prediction_columns = {}
        scores_by_model = {}
        for model in models:
            model_started = time.perf_counter()
            model.fit(train, outcome)
            score = model.predict_uplift(validation)
            model_metrics, curve, deciles, top = evaluate_scores(
                validation, outcome, score
            )
            elapsed = time.perf_counter() - model_started
            model_metrics["fit_and_score_seconds"] = round(elapsed, 2)
            model_results[model.name] = {
                "metrics": model_metrics,
                "decile_table": deciles.to_dict(orient="records"),
                "top_fraction_table": top.to_dict(orient="records"),
            }
            curve = curve.copy()
            curve["model"] = model.name
            curve["outcome"] = outcome
            curves[model.name] = curve
            all_curves.append(curve)
            prediction_columns[model.name] = score
            scores_by_model[model.name] = score
            comparison_rows.append(
                {
                    "outcome": outcome,
                    "model": model.name,
                    "ate": ate_info["estimate"],
                    "auuc": model_metrics["auuc"],
                    "auuc_gain_over_random": model_metrics[
                        "auuc_gain_over_random"
                    ],
                    "qini_coefficient": model_metrics["qini_coefficient"],
                    "top_10pct_uplift": model_metrics["top_fraction_uplift"][
                        "top_10pct"
                    ],
                    "top_20pct_uplift": model_metrics["top_fraction_uplift"][
                        "top_20pct"
                    ],
                    "top_30pct_uplift": model_metrics["top_fraction_uplift"][
                        "top_30pct"
                    ],
                    "fit_and_score_seconds": elapsed,
                }
            )
        best_model = max(
            model_results,
            key=lambda name: model_results[name]["metrics"]["qini_coefficient"],
        )
        best_model_object = next(
            model for model in models if model.name == best_model
        )
        best_score = scores_by_model[best_model]
        best_deciles = pd.DataFrame(model_results[best_model]["decile_table"])
        best_top = pd.DataFrame(model_results[best_model]["top_fraction_table"])
        best_deciles.to_csv(
            REPORTS_DIR / f"uplift_deciles_{outcome}.csv", index=False
        )
        best_top.to_csv(REPORTS_DIR / f"top_fraction_{outcome}.csv", index=False)
        plot_qini_curves(curves, FIGURES_DIR / f"qini_{outcome}.png", outcome)
        plot_uplift_deciles(
            best_deciles, FIGURES_DIR / f"uplift_decile_{outcome}.png", outcome
        )
        importance = best_model_object.feature_importance()
        importance.rename("importance").to_csv(
            REPORTS_DIR / f"feature_importance_{outcome}.csv", header=True
        )
        plot_feature_importance(
            importance, FIGURES_DIR / f"feature_importance_{outcome}.png", outcome
        )
        profile, segment_meta = _standardized_profile(validation, best_score)
        profile.to_csv(REPORTS_DIR / f"segments_{outcome}.csv", index=False)
        segment_meta.update(
            {
                "outcome": outcome,
                "best_model": best_model,
                "top_20pct_observed_uplift": model_results[best_model]["metrics"][
                    "top_fraction_uplift"
                ]["top_20pct"],
                "bottom_decile_observed_uplift": model_results[best_model][
                    "metrics"
                ]["selected_decile_uplift"]["10"],
            }
        )
        all_segments.append(segment_meta)
        if outcome == PRIMARY_OUTCOME:
            plot_segment_profile(
                profile, FIGURES_DIR / f"segment_profile_{outcome}.png", outcome
            )
            primary_predictions = validation[
                ["treatment", PRIMARY_OUTCOME, SECONDARY_OUTCOME]
            ].copy()
            for name, score in prediction_columns.items():
                primary_predictions[f"uplift_{name}"] = score
        metrics["outcomes"][outcome] = {
            "split": split_meta,
            "ate_bootstrap": ate_info,
            "best_model": best_model,
            "best_model_selection_metric": "qini_coefficient",
            "models": model_results,
            "segment_summary": segment_meta,
        }
    pd.DataFrame(comparison_rows).to_csv(
        REPORTS_DIR / "model_comparison.csv", index=False
    )
    pd.concat(all_curves, ignore_index=True).to_csv(
        REPORTS_DIR / "qini_curves.csv", index=False
    )
    pd.DataFrame(all_segments).to_csv(REPORTS_DIR / "segments.csv", index=False)
    if primary_predictions is not None:
        primary_predictions.to_csv(VALIDATION_PREDICTIONS_PATH, index=False)
    metrics["artifacts"] = {
        "metrics": "reports/metrics.json",
        "figures_dir": "reports/figures",
        "model_comparison": "reports/model_comparison.csv",
        "segments": "reports/segments.csv",
        "qini_curves": "reports/qini_curves.csv",
        "validation_predictions": str(
            VALIDATION_PREDICTIONS_PATH.relative_to(ROOT)
        ),
    }
    metrics["runtime_seconds"] = round(time.perf_counter() - started, 2)
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )
    render_readme(METRICS_PATH, ROOT / "README.md")
    render_resume_bullets(METRICS_PATH, ROOT / "docs" / "resume_bullets.md")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Criteo uplift modeling end to end."
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--sample-size", type=int, default=1_000_000)
    parser.add_argument("--analysis-rows", type=int, default=None)
    parser.add_argument("--synthetic-rows", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--validation-fraction", type=float, default=VALIDATION_FRACTION
    )
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--download-timeout", type=int, default=30)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--force-synthetic", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    if args.n_bootstrap < 50:
        raise ValueError("--n-bootstrap must be at least 50.")
    metrics = run(args)
    primary = metrics["outcomes"][metrics["primary_outcome"]]
    best = primary["best_model"]
    print(
        json.dumps(
            {
                "data_kind": metrics["data"]["source_kind"],
                "rows": metrics["eda"]["analysis_rows"],
                "best_model_visit": best,
                "visit_qini_coefficient": primary["models"][best]["metrics"][
                    "qini_coefficient"
                ],
                "visit_ate": primary["ate_bootstrap"]["estimate"],
                "metrics_path": str(METRICS_PATH),
                "runtime_seconds": metrics["runtime_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
