"""Generate README and resume text from measured metrics."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def _pp(value: float, digits: int = 3) -> str:
    return f"{100 * value:.{digits}f} pp"


def render_readme(metrics_path: Path, output_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    data = metrics["data"]
    eda = metrics["eda"]
    balance = metrics["balance"]
    primary = metrics["outcomes"][metrics["primary_outcome"]]
    secondary = metrics["outcomes"][metrics["secondary_outcome"]]
    synthetic = data["source_kind"] == "synthetic_rct"
    status_badge = (
        "> [!IMPORTANT]\n"
        "> **当前仓库的数值结果来自合成 RCT smoke test。"
        "合成数据仅用于流程验证，不代表 Criteo 数据或真实业务结论。**\n"
        if synthetic
        else "> [!NOTE]\n"
        "> 当前结果来自本地真实 Criteo 数据运行，数据文件未提交到 Git。\n"
    )
    model_rows = []
    for model_name, result in primary["models"].items():
        model_rows.append(
            "| {name} | {qini:.5f} | {auuc:.5f} | {top10:.3f} | {top20:.3f} |".format(
                name=model_name,
                qini=result["metrics"]["qini_coefficient"],
                auuc=result["metrics"]["auuc"],
                top10=result["metrics"]["top_fraction_uplift"]["top_10pct"] * 1000,
                top20=result["metrics"]["top_fraction_uplift"]["top_20pct"] * 1000,
            )
        )
    model_table = "\n".join(model_rows)
    best_name = primary["best_model"]
    best = primary["models"][best_name]
    best_metrics = best["metrics"]
    top_rows = []
    for row in best["top_fraction_table"]:
        top_rows.append(
            "| {pct}% | {n:,} | {treat:.3%} | {control:.3%} | {uplift:.3f} |".format(
                pct=int(round(100 * row["fraction_selected"])),
                n=row["selected_count"],
                treat=row["treatment_rate"],
                control=row["control_rate"],
                uplift=row["incremental_outcomes_per_1000"],
            )
        )
    top_table = "\n".join(top_rows)
    primary_ate = primary["ate_bootstrap"]
    secondary_ate = secondary["ate_bootstrap"]
    blocker_text = "未记录网络错误。" if not data.get("blockers") else "；".join(
        data["blockers"]
    )
    content = f"""# Criteo Uplift Causal Analysis

{status_badge}

## 项目背景

营销活动最常见的决策错误，是把“高转化概率用户”直接当成“值得投放用户”。
本项目基于 Criteo Uplift Modeling Dataset，把问题定义为估计
`P(visit | treatment, X) - P(visit | control, X)`，而不是单纯预测 `P(visit | X)`。
主 outcome 为 `visit`，次 outcome 为 `conversion`。目标是比较 uplift 排序方法，
并把验证集上的增量排序转化为预算分配建议。

这是一份随机对照试验数据上的 ITT（intention-to-treat）分析。模型排序只描述当前
样本中的增量异质性；它不能单独证明长期业务因果效应，也不能替代线上增量实验。

## 数据来源

- 数据集：Criteo Uplift Modeling Dataset v2.1
- 官方说明：[Criteo AI Lab]({data["data_page"]})
- 固定 revision：`{data["data_revision"]}`
- 官方下载地址：`{data["data_url"]}`
- 文件 SHA-256：`{data["data_sha256"]}`
- License：{data["data_license"]}
- 原始数据规模：{data["criteo_total_rows"]:,} 行；不要一次性加载全部数据。

推荐手动放置路径：

```text
data/raw/criteo_uplift.csv
```

也可以放置官方压缩文件 `data/raw/criteo-research-uplift-v2.1.csv.gz`，或运行：

```bash
python scripts/download_data.py
```

数据文件被 `.gitignore` 排除。脚本会校验 SHA-256；校验失败时不会继续分析。

### 本次运行的数据状态

- 数据来源：`{data["source_path"]}`
- 数据类型：`{data["source_kind"]}`
- 本次载入行数：{data["rows_loaded"]:,}
- 请求采样上限：{data["requested_sample_size"]:,}
- 采样说明：{data["sampling_note"]}
- 阻塞记录：{blocker_text}

{"合成数据仅用于流程验证，不代表真实结论。以下所有指标只能说明代码与评估流程可运行。" if synthetic else "以下指标来自本次真实数据运行。"}

## 方法

1. 分块读取 CSV，按固定随机种子做概率抽样，默认上限 1,000,000 行。
2. 检查字段、缺失值、二元取值，并按 `treatment x outcome` 分层划分 70%/30%。
3. 计算各协变量的标准化均值差（SMD），并输出未调整与 stabilized IPW 后的 Love Plot。
4. Response baseline：在 treatment 组上预测 outcome 概率，按预测转化率排序。
5. Two-Model（T-learner）：分别拟合 treatment/control outcome 模型，预测差为 uplift。
6. X-Learner：先拟合双臂 outcome 模型，再插补个体效应并拟合两个效应模型，
   最后用倾向得分组合效应预测。
7. 固定 XGBoost 超参数，不在 validation 上做超参数搜索；validation 同时用于模型选择
   与报告。没有单独的测试集。
8. 用 percentile bootstrap 估计 ATE 置信区间，用 Qini/AUUC 与 uplift decile
   评估增量排序。

## 评估口径

设验证集按预测 uplift 从高到低排序，选中前 `q` 比例人群：

```text
uplift(q) = mean(Y | treatment, top q) - mean(Y | control, top q)
Qini(q)   = [sum(Y_t) - sum(Y_c) * n_t / n_c] / n
AUUC      = trapezoidal integral of uplift(q), q in [0, 1]
Qini系数  = integral(Qini(q), q) - ATE / 2
```

随机 targeting 的 uplift 近似为常数 ATE；Qini 随机线为 `q * ATE`。因此 Qini 系数
衡量排序曲线相对随机线的面积增益。Top-k 增量捕获以每 1,000 人的增量 outcome
展示，便于业务沟通。

## 主要结果

### 样本与 RCT 检查

| 指标 | 数值 |
|---|---:|
| 清洗后样本 | {eda["rows_after_cleaning"]:,} |
| Treatment 样本 | {eda["treatment_count"]:,} |
| Control 样本 | {eda["control_count"]:,} |
| Treatment 占比 | {_pct(eda["treatment_share"])} |
| Visit 总体比例 | {_pct(eda["outcome_rates"]["visit"]["overall"], 3)} |
| Conversion 总体比例 | {_pct(eda["outcome_rates"]["conversion"]["overall"], 3)} |
| Treatment exposure 比例 | {_pct(eda["exposure_rate"]["treatment"])} |
| Control exposure 比例 | {_pct(eda["exposure_rate"]["control"])} |
| 未调整最大绝对 SMD | {balance["unadjusted_max_abs_smd"]:.4f} |
| IPW 后最大绝对 SMD | {balance["weighted_max_abs_smd"]:.4f} |

Visit ATE 为 **{_pp(primary_ate["estimate"])}**，{int(primary_ate["confidence_level"] * 100)}%
percentile bootstrap 置信区间为 **[{_pp(primary_ate["ci_low"])}, {_pp(primary_ate["ci_high"])}]**
（{primary_ate["n_bootstrap"]} 次重采样）。

Conversion ATE 为 **{_pp(secondary_ate["estimate"])}**，置信区间为
**[{_pp(secondary_ate["ci_low"])}, {_pp(secondary_ate["ci_high"])}]**。

![组间 outcome rate](reports/figures/outcome_rates.png)

![Love plot](reports/figures/love_plot.png)

![倾向得分分布](reports/figures/propensity_overlap.png)

### Qini 与 AUUC（主 outcome：visit）

| 模型 | Qini 系数 | AUUC | Top 10% 每千人增量 | Top 20% 每千人增量 |
|---|---:|---:|---:|---:|
{model_table}

验证集按 Qini 系数选择最佳模型，本次为 **{best_name}**。

![Qini 曲线](reports/figures/qini_visit.png)

### Top-k 增量捕获

| 预算比例 | 人数 | Treatment rate | Control rate | 每千人增量 |
|---:|---:|---:|---:|---:|
{top_table}

![Uplift decile](reports/figures/uplift_decile_visit.png)

### 次 outcome：conversion

次 outcome 的最佳模型为 **{secondary["best_model"]}**，Qini 系数为
**{secondary["models"][secondary["best_model"]]["metrics"]["qini_coefficient"]:.5f}**。
Conversion 事件稀疏，排序不确定性通常高于 visit。

![Conversion Qini](reports/figures/qini_conversion.png)

## 业务解读

本次最佳模型在验证集上的 **Top 10%** 观测增量为
**{best_metrics["top_fraction_uplift"]["top_10pct"] * 1000:.3f} / 1,000 人**。
建议把预算分成三层：高增量层优先触达，中间层继续低成本 A/B，低增量层降低优先级。
匿名特征 `f0-f11` 没有业务语义，因此分群只代表模型规则。

![高增量与低增量画像](reports/figures/segment_profile_visit.png)

## 复现

```powershell
.\\run.ps1 --sample-size 1000000
```

在没有真实数据的环境中，可运行：

```powershell
.\\run.ps1 --force-synthetic --synthetic-rows 30000 --no-download
```

本机默认 `D:\\python\\python.exe` 存在 `SRE module mismatch`，实际使用
`D:\\R-4.4.1\\anaconda3\\python.exe`（Python {metrics["environment"]["python"]}）。

## 目录结构

```text
criteo-uplift-causal-analysis/
├── README.md
├── requirements.txt
├── run.ps1
├── data/raw/                 # 本地数据，已忽略
├── data/processed/           # 预测结果，已忽略
├── src/
├── scripts/
├── notebooks/
├── reports/
└── docs/resume_bullets.md
```

## 局限性

- 本次数据状态为 `{data["source_kind"]}`；若为合成数据，所有结果都不代表 Criteo 或真实市场。
- Criteo 数据由多个实验汇总并做了非均匀隐私抽样，仍需检查协变量平衡。
- 只做一次 fixed-seed train/validation 划分，没有多 seed 稳定性分析。
- 默认 1,000,000 行是内存友好的分析样本，不是完整 13,979,592 行总体。
- 匿名协变量限制业务画像解释。
- Qini/AUUC 是验证集排序指标，不是线上部署收益。

## GitHub 仓库简介建议

> Causal uplift analysis on Criteo RCT data: T-learner vs X-learner, Qini/AUUC evaluation, SMD balance diagnostics, and budget-targeting recommendations.

## GitHub Topics 建议

`causal-inference`, `uplift-modeling`, `criteo`, `x-learner`, `t-learner`,
`qini-curve`, `auuc`, `marketing-analytics`, `python`, `xgboost`
"""
    output_path.write_text(content, encoding="utf-8")


def render_resume_bullets(metrics_path: Path, output_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    data = metrics["data"]
    primary = metrics["outcomes"][metrics["primary_outcome"]]
    best_name = primary["best_model"]
    best = primary["models"][best_name]["metrics"]
    ate = primary["ate_bootstrap"]
    synthetic = data["source_kind"] == "synthetic_rct"
    qualification = (
        "当前真实 Criteo 下载受网络阻塞，结果来自合成 RCT smoke test，"
        "仅证明流程可复现，不宣称真实业务增益。"
        if synthetic
        else "结果来自本地真实 Criteo 抽样数据。"
    )
    content = f"""# 简历 Bullets

> {qualification}

- **S/T**：针对营销预算分配中“高转化不等于高增量”的问题，构建 Criteo RCT
  uplift 分析项目，将目标定义为 treatment 对 visit 的条件增量。
- **A**：实现 Response baseline、Two-Model/T-learner 与 X-Learner，使用分块采样、
  stratified train/validation、固定 random_state 和依赖锁定保证可复现。
- **A**：搭建 Qini、AUUC、uplift decile、Top-k 增量捕获、SMD Love Plot、
  propensity overlap 与 bootstrap ATE 的评估流水线。
- **R**：验证集选择的最佳模型为 `{best_name}`，visit Qini 系数
  `{best["qini_coefficient"]:.5f}`，ATE `{ate["estimate"] * 100:.3f} pp`，
  95% CI `[{ate["ci_low"] * 100:.3f}, {ate["ci_high"] * 100:.3f}] pp`。
- **工程化**：将官方数据固定 revision/SHA-256 校验、内存友好采样、一键运行脚本、
  静态报告与可执行 notebook 整合为可复现仓库；{qualification}
"""
    output_path.write_text(content, encoding="utf-8")
