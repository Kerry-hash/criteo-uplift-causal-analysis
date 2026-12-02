# Criteo Uplift Causal Analysis

> [!IMPORTANT]
> **当前仓库的数值结果来自合成 RCT smoke test。合成数据仅用于流程验证，不代表 Criteo 数据或真实业务结论。**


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
- 官方说明：[Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
- 固定 revision：`82811785048bb633de2d55c02bab4e57066e6423`
- 官方下载地址：`https://huggingface.co/datasets/criteo/criteo-uplift/resolve/82811785048bb633de2d55c02bab4e57066e6423/criteo-research-uplift-v2.1.csv.gz`
- 文件 SHA-256：`2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`
- License：CC BY-NC-SA 4.0
- 原始数据规模：13,979,592 行；不要一次性加载全部数据。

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

- 数据来源：`C:\Users\L1836\Documents\ChatGPT\找实习\criteo-uplift-causal-analysis\data\raw\synthetic_rct.csv`
- 数据类型：`synthetic_rct`
- 本次载入行数：30,000
- 请求采样上限：1,000,000
- 采样说明：All rows read because the file was no larger than the requested cap.
- 阻塞记录：未记录网络错误。

合成数据仅用于流程验证，不代表真实结论。以下所有指标只能说明代码与评估流程可运行。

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
| 清洗后样本 | 30,000 |
| Treatment 样本 | 15,009 |
| Control 样本 | 14,991 |
| Treatment 占比 | 50.03% |
| Visit 总体比例 | 24.763% |
| Conversion 总体比例 | 0.663% |
| Treatment exposure 比例 | 65.77% |
| Control exposure 比例 | 0.00% |
| 未调整最大绝对 SMD | 0.0250 |
| IPW 后最大绝对 SMD | 0.0000 |

Visit ATE 为 **2.400 pp**，95%
percentile bootstrap 置信区间为 **[0.551 pp, 4.175 pp]**
（500 次重采样）。

Conversion ATE 为 **0.132 pp**，置信区间为
**[-0.162 pp, 0.483 pp]**。

![组间 outcome rate](reports/figures/outcome_rates.png)

![Love plot](reports/figures/love_plot.png)

![倾向得分分布](reports/figures/propensity_overlap.png)

### Qini 与 AUUC（主 outcome：visit）

| 模型 | Qini 系数 | AUUC | Top 10% 每千人增量 | Top 20% 每千人增量 |
|---|---:|---:|---:|---:|
| response_baseline | -0.00287 | 0.04702 | 51.339 | 75.034 |
| two_model | -0.00033 | 0.06924 | 137.238 | 94.225 |
| x_learner | 0.00057 | 0.07078 | 134.643 | 117.965 |

验证集按 Qini 系数选择最佳模型，本次为 **x_learner**。

![Qini 曲线](reports/figures/qini_visit.png)

### Top-k 增量捕获

| 预算比例 | 人数 | Treatment rate | Control rate | 每千人增量 |
|---:|---:|---:|---:|---:|
| 10% | 900 | 49.888% | 36.424% | 134.643 |
| 20% | 1,800 | 45.130% | 33.333% | 117.965 |
| 30% | 2,700 | 40.304% | 29.666% | 106.377 |

![Uplift decile](reports/figures/uplift_decile_visit.png)

### 次 outcome：conversion

次 outcome 的最佳模型为 **x_learner**，Qini 系数为
**-0.00008**。
Conversion 事件稀疏，排序不确定性通常高于 visit。

![Conversion Qini](reports/figures/qini_conversion.png)

## 业务解读

本次最佳模型在验证集上的 **Top 10%** 观测增量为
**134.643 / 1,000 人**。
建议把预算分成三层：高增量层优先触达，中间层继续低成本 A/B，低增量层降低优先级。
匿名特征 `f0-f11` 没有业务语义，因此分群只代表模型规则。

![高增量与低增量画像](reports/figures/segment_profile_visit.png)

## 复现

```powershell
.\run.ps1 --sample-size 1000000
```

在没有真实数据的环境中，可运行：

```powershell
.\run.ps1 --force-synthetic --synthetic-rows 30000 --no-download
```

本机默认 `D:\python\python.exe` 存在 `SRE module mismatch`，实际使用
`D:\R-4.4.1\anaconda3\python.exe`（Python 3.13.5）。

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

- 本次数据状态为 `synthetic_rct`；若为合成数据，所有结果都不代表 Criteo 或真实市场。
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
