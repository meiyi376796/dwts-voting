# DWTS Voting

DWTS 观众投票份额反演与赛制评价项目。

项目以赛季内的**结算事件**为分析单位，将候选阵容、评分窗口、淘汰集合或决赛顺序、合成规则和并列处理方式显式编码，再通过逐周 Dirichlet 粒子滤波估计观众投票份额。在此基础上，项目提供结构可行界、滚动验证、模拟校准、规则比较、因素分析、政策评价及参数敏感性分析。

原始数据只读，所有清洗表、模型结果和诊断报告均由脚本生成。

## 环境要求

- Python 3.10+
- 依赖见 `requirements.txt`
- 无需安装为 Python 包，入口脚本会自动加载 `src/`

```bash
cd dwts-voting
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 快速开始

### 完整研究

```bash
python3 scripts/run_research.py
python3 scripts/run_sensitivity.py
```

第一条命令依次执行基础数据管线和完整研究管线；第二条命令使用研究生成的调参表，对排名靠前的参数配置进行敏感性分析。

### 快速检查

```bash
python3 scripts/run_research.py --quick
python3 scripts/run_sensitivity.py --quick
```

`--quick` 减少抽样数和 bootstrap 次数，仅用于流程检查，不应替代正式结果。

### 仅生成基础数据

```bash
python3 scripts/run_pipeline.py
```

生成清洗后的选手表、周面板、结算事件表、身份映射、数据审查和描述统计。已有清洗数据时，可使用：

```bash
python3 scripts/run_research.py --skip-foundation
```

所有入口均支持 `--help`；各入口可用的路径、抽样数和 bootstrap 次数等参数可通过命令行调整。

## 项目结构

```text
dwts-voting/
├── data/
│   ├── raw/                 # 原始 CSV，只读
│   └── processed/           # 清洗后的基础数据表
├── outputs/
│   ├── audit/               # 数据质量审查
│   ├── tables/              # 描述统计
│   ├── models/              # 推断、验证与模拟校准
│   ├── analysis/            # 规则、案例、因素与政策分析
│   └── sensitivity/         # 参数与 ESS 敏感性分析
├── scripts/
│   ├── run_pipeline.py      # 基础管线入口
│   ├── run_research.py      # 完整研究入口
│   └── run_sensitivity.py   # 敏感性分析入口
├── src/dwts_voting/         # 模块化实现
├── tests/                   # 自动化测试
├── requirements.txt
├── LICENSE
└── README.md
```

## 研究流程

1. **数据清洗与审查**：规范化身份和行业字段，构建选手表、活跃周面板及身份映射，保留原始文件和输入哈希。
2. **结算事件与证据登记**：确定候选阵容、评分窗口、淘汰集合、决赛顺序和行政离场。已核实的结转窗口、混合双淘汰与特殊流程由 `event_evidence.py` 逐场记录来源，异常窗口保留描述或待核实状态。
3. **规则与似然**：实现排名/百分比合成、直接淘汰、评委救人和并列处理，将观测事件转换为粒子似然。
4. **多种子调参**：在开发季 1–21 上使用共同随机数网格搜索，报告各种子 NLL 及种子间离散度。
5. **逐周粒子滤波**：结合评委信号和前一周状态估计投票份额，并保存先验、后验和事件诊断。
6. **验证与校准**：进行滚动结果验证、历史回代检查和已知真值模拟恢复。
7. **下游分析**：计算结构界，比较四种规则，分析争议案例、前向滤波—后向采样（FFBS）整季路径、因素模型及 ν 票差压缩政策。
8. **敏感性分析**：对平均训练 NLL 排名靠前的配置使用相同最终推断种子，比较份额、验证、规则和政策结论，并提供 ESS 达标子集诊断。

## 模块组织

| 模块 | 职责 |
|---|---|
| `schemas.py`、`paths.py` | 输入 schema、共享列定义与项目路径 |
| `preprocess.py`、`audit.py`、`descriptive.py` | 数据清洗、质量审查与描述统计 |
| `event_evidence.py`、`events.py`、`contexts.py` | 例外事件来源证据、结算事件与粒子上下文 |
| `rules.py`、`likelihood.py` | 确定性规则、概率事件引擎与预测指标 |
| `filter.py`、`validation.py` | 粒子滤波、滚动验证、多种子调参与消融 |
| `feasibility.py` | 百分比 LP 界与排名 MILP 界 |
| `counterfactual.py`、`season_paths.py` | 规则反事实、扰动、争议案例与 FFBS 路径 |
| `factors.py`、`reml.py` | 双通道交叉随机效应模型、最终名次模型与稀疏剖面 REML |
| `policy.py` | ν 票差压缩政策评价 |
| `calibration.py` | 已知真值模拟恢复检验 |
| `sensitivity.py` | 参数配置、份额差异、规则、政策和 ESS 敏感性管线 |
| `statistics.py` | season-block bootstrap 工具 |
| `serialization.py` | NumPy 与非有限值的严格 JSON 转换 |
| `pipeline.py`、`research_pipeline.py` | 基础与完整研究流程编排 |

## 数值诊断

### ESS 与补样

- 默认后验 ESS 目标为每事件初始提案数的 10%。
- ESS 不足或首批完全无兼容粒子时，继续从相同的更新前提议分布补样。
- 默认最多增加 20 个批次；仍未达标时标记为 `conditioned_low_ess`。
- `weekly_diagnostics.csv` 记录 ESS、目标达成状态、额外批次和预算耗尽状态。
- ESS 达标子集只用于敏感性诊断，不能替代全事件验证。

### 混合效应模型

双通道因素模型与最终名次模型使用稀疏剖面 REML（`reml.py`）。点估计记录收敛与边界状态；赛季块 bootstrap 记录成功与失败数，失败原因写入结果表的 `bootstrap_failure_reasons` 列。因素与名次模型的区间只使用收敛且参数有限的拟合。求解器先以 L-BFGS-B 优化，必要时用 Powell 复核。

这些诊断用于说明数值可靠性，不会将失败拟合静默转化为有效证据。

## 主要输出

### 基础与推断结果

| 文件 | 内容 |
|---|---|
| `outputs/run_summary.json` | 基础管线状态、输入哈希与数据规模 |
| `outputs/research_summary.json` | 主配置、核心结果和证据边界 |
| `outputs/models/fan_vote_estimates.csv` | 逐人逐周份额、先验与后验区间、代表份额 |
| `outputs/models/weekly_diagnostics.csv` | 事件似然、ESS、补样和预测诊断 |
| `outputs/models/hyperparameter_tuning.csv` | 多种子调参均值、离散度及各种子 NLL |
| `outputs/models/ablation_metrics.csv` | 完整与消融先验的开发季表现 |
| `outputs/models/validation_metrics.csv` | 开发季与留出季的淘汰/决赛滚动验证 |
| `outputs/models/historical_consistency.json` | 代表粒子回代相容率 |
| `outputs/models/feasibility_bounds.csv` | 规则推出的份额界、名次界与静态基线 |
| `outputs/models/simulation_calibration.csv` | 模拟恢复误差、区间覆盖率与回退次数 |

### 规则、因素与政策结果

| 文件 | 内容 |
|---|---|
| `outputs/analysis/rule_summary.csv` | 四规则配对差异的等季平均与 bootstrap 区间 |
| `outputs/analysis/rule_summary_single.csv` | 共同单淘汰周的四规则配对差异 |
| `outputs/analysis/alignment_summary.csv` | 评委与观众通道一致度 |
| `outputs/analysis/perturbation_summary.csv` | 受控份额转移的翻转率 |
| `outputs/analysis/controversial_cases.csv` | 争议案例风险与救人增量 |
| `outputs/analysis/finale_rule_comparison.csv` | 固定决赛阵容下的规则比较 |
| `outputs/analysis/factor_channel_coefficients.csv` | 双通道系数、通道差与 bootstrap 诊断 |
| `outputs/analysis/factor_variance_components.csv` | 随机效应方差分解 |
| `outputs/analysis/factor_sensitivity.csv` | 剔除特殊周/季后的因素系数稳健性 |
| `outputs/analysis/factor_partner_effects.csv` | 双通道职业舞伴效应及 bootstrap 区间 |
| `outputs/analysis/placement_model.csv` | 最终名次模型及收敛、bootstrap 诊断 |
| `outputs/analysis/policy_grid.csv` | ν 网格评价 |
| `outputs/analysis/policy_selection.json` | ν* 选择、留出评价与采用判断 |

### 敏感性结果

`outputs/sensitivity/` 包含各配置的投票份额、事件诊断、验证、规则和政策结果。

| 文件 | 内容 |
|---|---|
| `summary.json` | 配置、低 ESS 数量、留出指标、份额差异与政策结论汇总 |
| `estimate_comparisons.csv` | 相对参考配置的份额差异和周排序相关性 |
| `validation_metrics.csv` | 全部事件与 ESS 达标子集两种验证口径 |
| `rule_summary.csv` | 不同配置下的四规则配对比较 |
| `policy_selection.json` | 不同配置下的 ν 选择与采用判断 |

## 结果解释与证据边界

- **估计对象是投票份额，不是绝对票数。** 总票数和真实票数不可识别；`standard_votes_10000` 只是标准化指数。
- **滚动验证评价事件结果，不评价真实票数准确率。** 留出事件逐周使用此前信息更新，属于滚动结果验证。
- **概率评分与单点命中分别报告。** 留出季的 NLL 优势不代表命中率也优于基线；两者应分别引用，不用单一指标概括模型表现。
- **历史回代相容率不是独立验证。** 代表粒子从正似然粒子中选出，高相容率主要是构造性质。
- **模拟校准不等于现实验证。** 同机制模拟检查实现和恢复能力；冲击及持续误设场景用于暴露模型局限。
- **结构界不是后验区间。** LP/MILP 结果只由规则推出，部分界只能在严格排序极限下逼近。
- **单组最优参数不构成稳健性证明。** 份额大小、区间、决赛和政策结论应结合 `outputs/sensitivity/summary.json` 解读。
- **政策结论可能依赖推断参数。** 不同近优配置若给出不同采用判断，应报告为参数敏感，而不是选择单一有利结果。
- **关联不等于因果。** 行业、年龄和舞伴系数是条件关联；反事实规则比较不承诺真实政策效果。
- **赛制与窗口证据决定验证分母。** 第 33 季常规周采用暂定的直接淘汰假设；分段决赛、第 18 季第 2 周、20 场已排除的特殊流程和 25 场待核实窗口只作描述性估计，不进入验证分母。已核实的结转窗口与混合双淘汰按登记的联合似然进入。多人直接淘汰事件若沿用比赛周投票口径，淘汰事实的核实不等于投票窗口的核实。

完整机器可读口径见 `outputs/research_summary.json` 的 `evidence_contract`。

## 测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

当前共 87 项测试，覆盖：

- 确定性规则、概率事件引擎与真实数据回归
- 结转窗口、混合双淘汰、行政离场与特殊决赛
- 粒子滤波、预测指标、随机冠军基线与行顺序不变性
- 并列处理一致性、先验样本不受当期结果影响
- 共同种子调参、空首批补样与低 ESS 状态
- LP/MILP 结构可行界、最大熵点与 season-block bootstrap
- 四规则比较、扰动和 FFBS 路径
- 稀疏剖面 REML 的稠密 GLS/REML 对照与 bootstrap 诊断
- 政策选择、模拟校准、参数敏感性和 JSON 序列化

## 输入数据

```text
data/raw/2026_MCM_Problem_C_Data.csv
```

SHA-256：

```text
ea99caec6ea243bdb450a1971a95ba8a95701a93be7ff29f0ba3c57d72ddff52
```

基础管线每次运行都会重新计算输入哈希并执行数据质量审查。当前数据覆盖 34 季、421 名选手、2,777 个活跃选手周和 335 个结算事件。

## 许可证

本项目使用 [MIT License](LICENSE)。
