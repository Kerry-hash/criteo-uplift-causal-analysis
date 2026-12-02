"""Data loading, sampling, validation, and RCT diagnostics."""

from __future__ import annotations

import hashlib
import platform
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CRITEO_TOTAL_ROWS,
    DATA_SHA256,
    DATA_URL,
    FEATURES,
    REQUIRED_COLUMNS,
    SEED,
    SYNTHETIC_PATH,
)


@dataclass
class LoadedData:
    frame: pd.DataFrame
    source_path: str
    source_kind: str
    requested_sample_size: int
    rows_loaded: int
    rows_in_source_estimate: int | None
    sampling_note: str


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_rct(
    n_rows: int = 30_000,
    seed: int = SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a deterministic synthetic RCT for smoke testing only."""

    if n_rows < 500:
        raise ValueError("Synthetic RCT needs at least 500 rows.")
    rng = np.random.default_rng(seed)
    raw_features = rng.integers(0, 8, size=(n_rows, 12), dtype=np.int16)
    frame = pd.DataFrame(raw_features, columns=FEATURES)
    z = (raw_features - raw_features.mean(axis=0)) / np.maximum(
        raw_features.std(axis=0), 1e-6
    )
    treatment = rng.binomial(1, 0.5, size=n_rows).astype(np.int8)

    baseline_logit = -1.7 + 1.2 * z[:, 1] - 0.8 * z[:, 2] + 0.35 * z[:, 3]
    high_responder = raw_features[:, 0] >= 5
    low_responder = raw_features[:, 0] <= 2
    visit_effect = (
        0.70 * high_responder
        - 0.25 * low_responder
        + 0.08 * np.tanh(z[:, 3])
    )
    p_control_visit = sigmoid(baseline_logit)
    p_treatment_visit = sigmoid(baseline_logit + visit_effect)
    visit = rng.binomial(
        1, np.where(treatment == 1, p_treatment_visit, p_control_visit)
    ).astype(np.int8)

    conversion_logit = -4.5 + 0.9 * z[:, 1] + 0.45 * z[:, 2] + 0.20 * z[:, 4]
    conversion_effect = (
        0.35 * high_responder
        - 0.10 * low_responder
        + 0.03 * np.tanh(z[:, 2])
    )
    p_control_conversion = sigmoid(conversion_logit)
    p_treatment_conversion = sigmoid(conversion_logit + conversion_effect)
    conversion = rng.binomial(
        1,
        np.where(
            treatment == 1, p_treatment_conversion, p_control_conversion
        ),
    ).astype(np.int8)
    conversion = (conversion & visit).astype(np.int8)
    exposure = np.where(
        treatment == 1, rng.binomial(1, 0.65, size=n_rows), 0
    ).astype(np.int8)
    frame["treatment"] = treatment
    frame["conversion"] = conversion
    frame["visit"] = visit
    frame["exposure"] = exposure
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    return frame


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_official_data(
    destination: Path,
    timeout_seconds: int = 30,
) -> tuple[bool, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "criteo-uplift-causal-analysis/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            with partial.open("wb") as handle:
                while chunk := response.read(4 * 1024 * 1024):
                    handle.write(chunk)
        actual_sha = sha256_file(partial)
        if actual_sha != DATA_SHA256:
            partial.unlink(missing_ok=True)
            return False, f"Downloaded file failed SHA-256 verification: {actual_sha}"
        partial.replace(destination)
        return True, f"Downloaded and verified {destination.name}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        return False, f"Official download failed: {type(exc).__name__}: {exc}"


def _validate_schema(frame: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )


def read_sampled_csv(
    path: Path,
    sample_size: int,
    seed: int = SEED,
    expected_total_rows: int | None = None,
    chunk_size: int = 250_000,
) -> tuple[pd.DataFrame, str]:
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if expected_total_rows and sample_size < expected_total_rows:
        inclusion_probability = min(1.0, sample_size / expected_total_rows)
        rng = np.random.default_rng(seed)
        selected: list[pd.DataFrame] = []
        selected_rows = 0
        for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
            _validate_schema(chunk)
            keep = rng.random(len(chunk)) < inclusion_probability
            if keep.any():
                sampled_chunk = chunk.loc[keep].copy()
                selected.append(sampled_chunk)
                selected_rows += len(sampled_chunk)
        if not selected:
            raise ValueError("Sampling produced zero rows; check the input file.")
        frame = pd.concat(selected, ignore_index=True)
        if len(frame) > sample_size:
            frame = frame.sample(n=sample_size, random_state=seed).reset_index(
                drop=True
            )
        return frame, (
            f"Chunked probability sampling with p={inclusion_probability:.6f}; "
            "the full CSV was never materialized."
        )
    selected = []
    selected_rows = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        _validate_schema(chunk)
        remaining = sample_size - selected_rows
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunk = chunk.sample(n=remaining, random_state=seed)
        selected.append(chunk)
        selected_rows += len(chunk)
    if not selected:
        raise ValueError("Dataset is empty.")
    return pd.concat(selected, ignore_index=True), (
        "All rows read because the file was no larger than the requested cap."
    )


def validate_and_clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    _validate_schema(frame)
    cleaned = frame[REQUIRED_COLUMNS].copy()
    missing_by_column = cleaned.isna().sum().astype(int).to_dict()
    rows_before = len(cleaned)
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    for column in ["treatment", "visit", "conversion", "exposure"]:
        values = set(cleaned[column].unique().tolist())
        if not values.issubset({0, 1}):
            raise ValueError(f"{column} must be binary 0/1; found {sorted(values)}")
        cleaned[column] = cleaned[column].astype(np.int8)
    cleaned[FEATURES] = cleaned[FEATURES].astype(np.float32)
    diagnostics = {
        "rows_before_cleaning": int(rows_before),
        "rows_after_cleaning": int(len(cleaned)),
        "rows_dropped_missing": int(rows_before - len(cleaned)),
        "missing_by_column": {k: int(v) for k, v in missing_by_column.items()},
        "duplicate_feature_rows": int(cleaned.duplicated(subset=FEATURES).sum()),
    }
    return cleaned, diagnostics


def load_project_data(
    data_path: Path | None,
    sample_size: int,
    seed: int = SEED,
    allow_synthetic: bool = True,
    synthetic_rows: int = 30_000,
) -> LoadedData:
    path = Path(data_path) if data_path else None
    if path is not None and path.exists():
        source_kind = "synthetic_rct" if "synthetic" in path.name.lower() else "criteo"
        expected = None if source_kind == "synthetic_rct" else CRITEO_TOTAL_ROWS
        frame, note = read_sampled_csv(
            path, sample_size=sample_size, seed=seed, expected_total_rows=expected
        )
        return LoadedData(
            frame=frame,
            source_path=str(path.resolve()),
            source_kind=source_kind,
            requested_sample_size=sample_size,
            rows_loaded=len(frame),
            rows_in_source_estimate=expected,
            sampling_note=note,
        )
    if not allow_synthetic:
        raise FileNotFoundError(
            f"Data file not found: {path}. Download Criteo or provide --data-path."
        )
    frame = generate_synthetic_rct(
        n_rows=min(synthetic_rows, sample_size),
        seed=seed,
        output_path=SYNTHETIC_PATH,
    )
    return LoadedData(
        frame=frame,
        source_path=str(SYNTHETIC_PATH.resolve()),
        source_kind="synthetic_rct",
        requested_sample_size=sample_size,
        rows_loaded=len(frame),
        rows_in_source_estimate=len(frame),
        sampling_note=(
            "Deterministic synthetic RCT generated locally because no real "
            "Criteo file was available."
        ),
    )


def split_train_validation(
    frame: pd.DataFrame,
    outcome: str,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if outcome not in {"visit", "conversion"}:
        raise ValueError(f"Unsupported outcome: {outcome}")
    strata = frame["treatment"].astype(int) * 2 + frame[outcome].astype(int)
    train, validation = train_test_split(
        frame,
        test_size=validation_fraction,
        random_state=seed,
        stratify=strata,
    )
    split_meta = {
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "validation_fraction": float(validation_fraction),
        "stratified_by": f"treatment x {outcome}",
    }
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        split_meta,
    )


def fit_propensity_scores(
    frame: pd.DataFrame,
    seed: int = SEED,
) -> tuple[np.ndarray, object]:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1, max_iter=500, random_state=seed, solver="lbfgs"
        ),
    )
    model.fit(frame[FEATURES], frame["treatment"])
    return model.predict_proba(frame[FEATURES])[:, 1], model


def environment_snapshot() -> dict:
    from importlib import metadata

    packages = [
        "joblib",
        "matplotlib",
        "nbclient",
        "nbconvert",
        "nbformat",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "seaborn",
        "xgboost",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
    }
