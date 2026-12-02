# 简历 Bullets

> 当前真实 Criteo 下载受网络阻塞，结果来自合成 RCT smoke test，仅证明流程可复现，不宣称真实业务增益。

- **S/T**：针对营销预算分配中“高转化不等于高增量”的问题，构建 Criteo RCT
  uplift 分析项目，将目标定义为 treatment 对 visit 的条件增量。
- **A**：实现 Response baseline、Two-Model/T-learner 与 X-Learner，使用分块采样、
  stratified train/validation、固定 random_state 和依赖锁定保证可复现。
- **A**：搭建 Qini、AUUC、uplift decile、Top-k 增量捕获、SMD Love Plot、
  propensity overlap 与 bootstrap ATE 的评估流水线。
- **R**：验证集选择的最佳模型为 `x_learner`，visit Qini 系数
  `0.00057`，ATE `2.400 pp`，
  95% CI `[0.551, 4.175] pp`。
- **工程化**：将官方数据固定 revision/SHA-256 校验、内存友好采样、一键运行脚本、
  静态报告与可执行 notebook 整合为可复现仓库；当前真实 Criteo 下载受网络阻塞，结果来自合成 RCT smoke test，仅证明流程可复现，不宣称真实业务增益。
