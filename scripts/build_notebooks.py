"""Build the three analysis notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def notebook(cells: list):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
        }
    )
    return nb


def build_eda():
    return notebook(
        [
            md(
                """
# 01 EDA and RCT diagnostics

Check schema, missingness, group outcome rates, balance, and propensity
overlap. If only the smoke dataset exists, outputs are labelled synthetic.
"""
            ),
            code(
                """
from pathlib import Path
import sys

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CSV_PATH, DEFAULT_GZ_PATH, OFFICIAL_GZ_PATH, SYNTHETIC_PATH
from src.data import fit_propensity_scores, load_project_data, validate_and_clean
from src.evaluation import propensity_weighted_balance

candidates = [DEFAULT_CSV_PATH, DEFAULT_GZ_PATH, OFFICIAL_GZ_PATH, SYNTHETIC_PATH]
data_path = next((path for path in candidates if path.exists()), None)
if data_path is None:
    raise FileNotFoundError("Run scripts/run_all.py first.")
loaded = load_project_data(data_path, 100_000, seed=42)
frame, cleaning = validate_and_clean(loaded.frame)
print("source:", loaded.source_path)
print("source kind:", loaded.source_kind)
print("synthetic smoke test:", loaded.source_kind == "synthetic_rct")
print("rows:", len(frame))
display(pd.Series(cleaning, name="value"))
"""
            ),
            code(
                """
display(frame.head())
display(frame.isna().sum().to_frame("missing_count"))
rows = []
for outcome in ["visit", "conversion"]:
    for treatment, group in frame.groupby("treatment"):
        rows.append({
            "outcome": outcome,
            "arm": "treatment" if treatment == 1 else "control",
            "n": len(group),
            "rate": group[outcome].mean(),
        })
display(pd.DataFrame(rows))
"""
            ),
            code(
                """
propensity, _ = fit_propensity_scores(frame, seed=42)
unadjusted, weighted = propensity_weighted_balance(frame, propensity)
display(unadjusted[["feature", "smd", "abs_smd"]])
display(weighted[["feature", "smd", "abs_smd"]])
print("unadjusted max |SMD|:", unadjusted["abs_smd"].max())
print("weighted max |SMD|:", weighted["abs_smd"].max())
"""
            ),
            code(
                """
for name in ["outcome_rates.png", "love_plot.png", "propensity_overlap.png"]:
    display(Image(filename=str(ROOT / "reports" / "figures" / name)))
"""
            ),
        ]
    )


def build_modeling():
    return notebook(
        [
            md(
                """
# 02 Modeling and evaluation

Read measured artifacts from the one-click pipeline. Models use fixed
hyperparameters; validation is used for selection and reporting.
"""
            ),
            code(
                """
from pathlib import Path
import json
import sys

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
print("data kind:", metrics["data"]["source_kind"])
print("synthetic smoke test:", metrics["data"]["is_synthetic_smoke_test"])
"""
            ),
            code(
                """
comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
display(comparison)
"""
            ),
            code(
                """
for outcome in [metrics["primary_outcome"], metrics["secondary_outcome"]]:
    ate = metrics["outcomes"][outcome]["ate_bootstrap"]
    print(outcome, ate)
for outcome in [metrics["primary_outcome"], metrics["secondary_outcome"]]:
    for name in [f"qini_{outcome}.png", f"uplift_decile_{outcome}.png"]:
        display(Image(filename=str(ROOT / "reports" / "figures" / name)))
"""
            ),
            code(
                """
primary = metrics["outcomes"][metrics["primary_outcome"]]
best = primary["best_model"]
print("best model:", best)
display(pd.DataFrame(primary["models"][best]["top_fraction_table"]))
"""
            ),
        ]
    )


def build_business():
    return notebook(
        [
            md(
                """
# 03 Business insights

Translate measured uplift ranking into a budget-tier proposal. Anonymous
features limit interpretation to model rules, not customer personas.
"""
            ),
            code(
                """
from pathlib import Path
import json

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
primary = metrics["outcomes"][metrics["primary_outcome"]]
best = primary["best_model"]
print("data kind:", metrics["data"]["source_kind"])
print("synthetic smoke test:", metrics["data"]["is_synthetic_smoke_test"])
print("best model:", best)
display(pd.DataFrame([primary["segment_summary"]]))
"""
            ),
            code(
                """
top20 = primary["models"][best]["metrics"]["top_fraction_uplift"]["top_20pct"]
overall_ate = primary["ate_bootstrap"]["estimate"]
print("top 20% observed uplift:", top20)
print("overall validation ATE:", overall_ate)
print("ranking advantage:", top20 - overall_ate)
segments = pd.read_csv(ROOT / "reports" / "segments_visit.csv")
display(segments.sort_values("high_minus_low", key=lambda x: x.abs(), ascending=False))
display(Image(filename=str(ROOT / "reports" / "figures" / "segment_profile_visit.png")))
"""
            ),
            md(
                """
Use the top predicted-uplift tier only when its measured uplift exceeds random
targeting. Keep middle and low-uplift holdouts, and re-check cost and fairness.
"""
            ),
        ]
    )


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in {
        "01_eda.ipynb": build_eda(),
        "02_modeling_and_evaluation.ipynb": build_modeling(),
        "03_business_insights.ipynb": build_business(),
    }.items():
        nbf.write(content, NOTEBOOK_DIR / name)
        print(f"Built notebooks/{name}")


if __name__ == "__main__":
    main()
