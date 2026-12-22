## 摘要

本报告设计并实现了一个与基因组基础模型研究方向相结合的**最小递归自我改进（RSI）闭环系统 RSI-VEP**。系统的优化对象不是模型权重，而是变异致病性判读 agent 的**循证决策 harness**：包括从 15 个变异效应打分器（CADD、phyloP/phastCons、GPN-MSA、NT/NT-v2、HyenaDNA、Evo2 系列、GENERator 系列）中选择证据、预处理、构造跨工具一致性特征、选择融合模型与决策阈值策略。反馈信号完全来自外部真值——ClinVar 编码区高置信标签的固定 dev 集（macro-F1 与失败样本）；LLM 变异算子阅读诊断信息后输出结构化编辑操作，系统以精英归档保存历代 harness，并在封存的独立测试集上只评测一次。

主实验使用 **Agnes-3.0-Flash API** 作为提案模型（5 seeds × 10 代），并保留本地 **Qwen3.5-4B**（3 seeds）作为小模型对照与消融。在 39,473 个编码区 ClinVar SNV（dev_fit 20,723 / dev_eval 6,908 / sealed test 11,842）上，种子 harness（仅 CADD 单阈值，dev 0.8973 / test 0.8961）经 RSI 迭代后被提升到：Agnes full 5 seeds 平均 **dev 0.9286±0.0003 / test 0.9263±0.0006**（test 相对种子 +0.0302；配对 bootstrap Δ=+0.0309，95%CI [+0.0265,+0.0357]）；full-agg 0.9259±0.0012，score-only 0.9267±0.0007，one-shot 0.9238±0.0010，random 0.9092±0.0073；4B 对照 full 0.9249±0.0018 / one-shot 0.9069±0.0063。**按 dev 选出的单一最优 harness 为 full_s4（dev 0.9291 / test 0.9271，15 个工具）**；它与专家 HGB（0.9276；Δ=-0.0006，95%CI [-0.0020,+0.0008]，p=0.435）及带派生特征 LR（0.9266；p=0.741）无显著差异，点估计低于专家 MLP（0.9293；Δ=-0.0023，p=0.035，但每模型 9 组比较下 Bonferroni 阈值约 0.0056，校正后不显著）。染色体留出测试（chr 5/6/12/17/20/22，n=9,793；训练 29,680）给出相同图景：Agnes 最优 full harness F1=0.9310，与 HGB（0.9317）、MLP（0.9316）基本持平。

最重要的发现是**提案模型能力与递归收益的强交互**：换用强提案模型后，单轮 one-shot 的 test 从 0.9069 跃升到 0.9238（5-seed 均值差 +0.0169；共同 seeds 0–2 上 +0.0176），而 10 代迭代相对 one-shot 的额外 test 增益从 4B 的 +0.0165~+0.0180（n=3，同 seed 配对 p=0.052–0.090，未达 0.05 显著，仅作趋势）缩小到 +0.0020~+0.0029（Agnes 5 seeds 同 seed 配对 p=0.005–0.030；best-vs-best bootstrap p=0.101）。需要强调：one-shot 仅用 1 次调用/6 个候选，而迭代每 seed 约 10 次调用、约 15–17 个入评候选，**两者候选与调用预算不等**，因此上述差值混入了预算与多轮反馈的贡献，不能纯粹归因于“迭代”本身。与此同时，迭代 harness 的 dev–test gap 从 4B 的 +0.0003±0.0011 扩大到 Agnes 的 +0.0023~+0.0024；Agnes 的 dev（0.9286）已略高于专家 HGB/MLP 的 dev（0.9281/0.9279）但 test 更低，提示存在 dev 选择过拟合。三种反馈形式（逐样本失败、聚合失败统计、仅标量指标）在两种模型下均无显著差异（Agnes test 0.9263/0.9259/0.9267；每模型 9 组比较未做多重校正，且封存 test 在分析阶段被 40 个 run 跨条件反复用于比较，bootstrap 区间与 p 值仅描述单次比较的抽样不确定性）。Agnes 保留 8–15 个宽证据（含 NT-v2、HyenaDNA），依赖秩变换、派生特征、阈值调优与 isotonic 校准；4B 倾向剔除弱工具、收敛到 5–6 个强工具——两种策略的 test 上限接近。

报告如实讨论单数据集与随机划分、结构化 DSL 表达力、有限 seeds 与多重比较、跨条件复用 test、预算不等、API 模型不可完全复现性与成本、以及安全审计边界等局限，并给出完整可复现代码、25+15 份正式运行日志与原始 LLM 响应。

**关键词**：递归自我改进；Harness 优化；LLM Agent；变异效应预测；基因组基础模型；ClinVar；可复现实验

---

## 1 引言与问题定位

### 1.1 从综述到可执行的最小闭环

《递归自我改进（RSI）》综述报告把 RSI 系统按递归深度分为四层：L0 仅做推理时修正；L1 修改自身可复用的 harness（提示词、规则、工作流、工具策略、决策框架）；L2 进一步修改改进器自身；L3 开放协同演化。综述同时指出，当前最现实、最可审计的落地点是 **L1 harness 级 RSI**：它不依赖昂贵的权重自编辑，能够在现有 LLM 之上运行，并且每次修改都可被 diff、验证、归档与回滚。然而综述也识别出三个核心疑点，需要通过受控实验回答，而不是停留在概念论证：

1. **闭环是否真的闭合**：在没有人类逐轮写规则的情况下，LLM 能否仅凭任务反馈持续提出有效的 harness 修改，并在真实任务上产生可重复的增益？
2. **反馈信号的质量与形式**：失败样本的逐样本明细（full）、聚合错误统计（full_agg）、仅标量指标（score_only）与无 LLM 的随机变异（random），哪一种真正驱动改进？更多反馈是否等于更好反馈？
3. **验证与泛化**：在有限的 dev 集上做十代搜索，增益是否只是验证集过拟合？封存 test 与留出染色体能否区分"真改进"与"记忆验证集"？
4. **能力边界**：提案模型能力（本地 4B 小模型 vs 强 API 模型）如何影响自我改进的幅度、递归迭代相对单轮提议的边际收益，以及它与人工专家基线的差距？

### 1.2 与自身研究方向的结合

笔者的研究方向为基因组基础模型与微生物组序列建模，关注 Evo/Evo 2、Genos/Genos-m、NTv3 等模型在下游功能预测与变异效应预测中的表现与使用方法。ClinVar 变异致病性判读是基因组基础模型最具应用价值的评测场景之一：一方面，GPN-MSA、Evo 2、GENERator 等模型都发布了零样本变异效应打分，如 HuggingFaceBio/clinvar-vep 数据集即汇集了 15 个此类打分器在 39,473 个编码区 ClinVar 变异上的预测；另一方面，临床解读并非"选一个最强模型"这么简单——不同打分器的量纲、方向、噪声、对不同变异类型的敏感度不同，且与 CADD、phyloP 等经典注释存在互补或冗余。

因此，本实验把"如何让一个变异判读 agent 选择证据、校准分数、融合多模型并做出决策"本身作为可被 RSI 优化的 **harness**。这既贴合课程对"优化模型自身参数或智能体 Harness"的要求，也直接回应了基因组基础模型落地时的一个真实问题：**当手头有十几个异质打分器时，agent 的运行框架应当如何自我改进，才能选对、用好并校准这些证据？**

### 1.3 贡献与报告结构

本实验的贡献可概括为四点：

- **系统设计**：提出并实现了一个语法约束、可校验、可 diff、可复现的 harness 表示与执行器，以及"LLM 诊断 → 结构化编辑 → 外部验证 → 精英归档"的完整 L1 RSI 闭环，同时支持本地 Ollama 模型与 OpenAI 兼容 API 模型（第 3、4 节）。
- **双提案模型受控实证**：在公开 ClinVar-VEP 基准上进行主实验（Agnes-3.0-Flash，5 seeds × 10 代）与本地小模型对照（Qwen3.5-4B，3 seeds × 10 代），覆盖 5 种反馈/搜索条件，报告主结果、学习曲线、配对 bootstrap、同 seed 配对 t 检验与染色体留出检验（第 5 节）。
- **关键机制发现**：量化"提案模型能力 × 递归迭代收益"的强交互——强模型让 one-shot 跃升 +0.017，却让 10 代迭代的额外 test 增益缩小约 6–8 倍（从 +0.017–0.018 到 +0.002–0.003），并伴随 dev–test gap 扩大；三种反馈表示在两种模型下均无显著差异。证据使用分析显示强模型保留宽证据集（含弱工具）而 4B 自主剔除它们，但二者 test 上限几乎相同（第 5.2、5.3、5.7 节）。
- **诚实的局限与失败分析**：记录无效/重复/行为等价编辑、反馈表示与提案能力的交互、选择过拟合、API 不可复现性与成本、与专家基线的差距及统计功效限制，讨论其方法论与 RSI 研究启示（第 5.5、6 节）。

---

## 2 相关工作与实验定位

### 2.1 Harness / 代码级 RSI

近年来，LLM 的代码生成与自我反思能力推动了以程序或 agent 框架为优化对象的 RSI 研究。STOP 让一个"改进器"脚手架程序调用 LLM 来改进自身代码，并观察到模型自发提出束搜索、遗传算法与模拟退火等策略；ADAS 提出 Meta Agent Search，在代码空间中自动设计并归档新的 agent；Gödel Agent 让 agent 读取并修改自身运行时逻辑；DGM 维护开放增长的 agent 代码归档，用编码基准经验验证并筛选修改，将 SWE-bench 从 20.0% 提升到 50.0%；SICA 让编码 agent 自主编辑自身代码库，在 SWE-bench Verified 子集上从 17% 提升到 53%；AlphaEvolve 则以多评价器异步进化发现新的矩阵乘法算法。提示词与文本层面，Promptbreeder 进化任务提示与变异提示，GEPA 通过自然语言反思与 Pareto 归档优化复合系统的提示词，在多个任务上以远少于 GRPO 的 rollout 取得更优效果。

这些工作证明了"修改 harness/代码 → 外部评测 → 保留改进"的可行性，但也留下开放问题：大多数系统依赖强闭源模型与大规模评测预算；它们的收益中有多少来自反馈信号本身、多少来自模型先验？结构化编辑与自由代码之间的取舍如何影响小模型 RSI 的有效性？本实验选择 L1 定位与**结构化 harness DSL**，正是为了在可控、可复现、可审计的条件下回答这些问题。

### 2.2 基因组变异效应预测与 ClinVar-VEP

ClinVar 汇总了临床提交的变异-表型关系与评审等级；其编码区子集常被用作变异效应预测（VEP）基准。GPN-MSA 利用多物种比对训练基因组语言模型并给出零样本变异打分；Evo 2 将基因组基础模型扩展到跨生命域的百万碱基上下文，并在变异效应预测任务上展示了零样本能力；GENERator/GENERanno 系列与 Nucleotide Transformer、HyenaDNA 等也提供了对应打分。HuggingFaceBio/clinvar-vep 数据集（coding 子集 39,473 条，平衡二分类：致病/可能致病 vs 良性/可能良性）汇集了 15 个此类打分器在同一组变异上的预计算分数，为本实验提供了"同一输入、多个异质证据工具、外部标签明确"的理想试验场。

---

## 3 任务与数据

### 3.1 数据与标签

实验数据为 HuggingFaceBio/clinvar-vep 的 `coding` 子集（经 ModelScope 镜像获取，Apache-2.0 许可；原始来源为 GenerTeam/variant-effect-prediction，由 GPN-MSA 等研究整理）。共 39,473 个编码区单核苷酸变异（SNV），二分类标签 `label=1` 表示 pathogenic / likely pathogenic（22,242 条，56.34%），`label=0` 表示 benign / likely benign（17,231 条，43.66%）。每条记录包含染色体、位置、ref/alt 碱基，以及 15 个预计算分值（完整列名与说明见附录 A）。

需要注意，该基准为回顾性 ClinVar 高置信子集，存在临床提交偏倚、标签噪声与可能的分布不均；它是"可验证的代理真值"，而非临床金标准。本报告在第 6 节明确讨论由此带来的外推限制。

### 3.2 固定数据划分与防泄漏原则

为避免迭代搜索"用尽"验证集，所有实验使用同一固定分层划分（seed=42）：

| 子集 | 样本数 | 阳性率 | 用途 |
|---|---:|---:|---|
| dev_fit | 20,723 | 56.35% | harness 内部 `fit()` 唯一可用的训练数据 |
| dev_eval | 6,908 | 56.34% | RSI 循环的反馈与选择集；所有候选在此打分 |
| test（封存） | 11,842 | 56.35% | 全程不参与任何选择；仅对最终产物评测一次 |

候选 harness 的 `fit(dev_fit, y)` 与 `predict(dev_eval)` 严格分离：阈值、标准化参数、分位点、模型权重都只能在 dev_fit 上估计；dev_eval 的标签只用于计算标量反馈与抽样失败案例，不进入任何拟合过程。这一协议排除了"在验证集上训练"的低级泄漏，但仍存在"用验证集做十代模型选择"的选择偏倚，因此需要封存 test 与后续统计检验来度量。

此外，考虑到同基因不同位点可能同时落入不同子集，我们补充了一项**染色体留出检验**：以整条染色体 5、6、12、17、20、22 为未见测试域（9,793 条），其余 29,680 条用于训练与拟合，比较种子、最优 harness 与专家基线在未见染色体上的表现（见第 5.5 节）。

### 3.3 证据工具概况与任务难度

15 个打分器在全体数据上的单工具 AUROC 差异极大（表 1）。GPN-MSA（0.9687）与 CADD（0.9633）最强；Evo2-7B（0.9254）、phyloP-100v（0.9232）、GENERator-v2-3B（0.9216）等紧随其后；NT（0.5809）、NT-v2（0.6653）信号较弱；HyenaDNA 的标准差仅约 2×10⁻⁶ 且 AUROC≈0.5001，实际上是近乎常数的退化特征——这是原始基准中一个真实而隐蔽的"陷阱"，为后续 RSI 能否从反馈中发现并剔除无效证据提供了检验。

**表 1　15 个证据工具的说明与单工具表现（全体 39,473 条）**

| 工具 | 类型/说明 | AUROC | 均值 ± 标准差 |
|---|---|---:|---|
| GPN-MSA | 多物种比对基因组 LM 零样本打分 | 0.9687 | 5.72 ± 4.92 |
| CADD | 整合保守性/调控/蛋白注释 | 0.9633 | 2.58 ± 1.77 |
| Evo2-7B | Evo 2 7B（微调版）零样本打分 | 0.9254 | 4.31 ± 4.08 |
| phyloP-100v | 100 脊椎动物保守性 | 0.9232 | 4.05 ± 3.90 |
| GENERator-v2-3B | GENERator v2 3B 零样本打分 | 0.9216 | 5.56 ± 5.39 |
| Evo2-7B-Base | Evo 2 7B base 零样本打分 | 0.9188 | 4.13 ± 3.99 |
| GENERator-3B | GENERator 3B 零样本打分 | 0.9181 | 5.31 ± 5.16 |
| GENERator-v2-1B | GENERator v2 1B 零样本打分 | 0.9109 | 4.89 ± 5.04 |
| phyloP-241m | 241 哺乳动物保守性 | 0.9076 | 4.27 ± 3.84 |
| GENERator-1B | GENERator 1B 零样本打分 | 0.9065 | 4.77 ± 4.95 |
| phastCons-100v | 100 脊椎动物保守元件后验 | 0.8759 | 0.698 ± 0.441 |
| Evo2-1B-Base | Evo 2 1B base 零样本打分 | 0.8653 | 3.41 ± 4.05 |
| NT-v2 | Nucleotide Transformer v2 | 0.6653 | 1.13 ± 2.43 |
| NT | Nucleotide Transformer v1 | 0.5809 | 0.57 ± 1.90 |
| HyenaDNA | HyenaDNA 打分（数值近常数） | 0.5001 | 0.0e+00 ± 2.0e-06 |

单看最强工具 GPN-MSA，调阈值后的 dev macro-F1 约 0.901；CADD 单阈值（种子 harness 使用 >3.0）约 0.897。多工具融合与阈值/校准策略可把专家基线推到 0.92–0.93，说明任务既有明确的改进空间，也存在由标签噪声决定的天花板。

---

## 4 系统设计

### 4.1 优化对象：Harness 的形式化表示

本实验把变异判读 harness 定义为一个结构化 JSON 对象 H，包含五个模块（校验器与取值约束见 `src/rsi_vep/schema.py`）：

1. **evidence（证据集合）**：从 15 个打分器中选取的子集，至少 1 个；
2. **preprocess（预处理）**：`standardize`（z-score 标准化）、`rank_transform`（训练集经验分位→正态分位）、`clip`（分位截尾，如 `[0.01, 0.99]`）；
3. **derived（跨工具派生特征）**：从证据 z 分数或经验分位构造的一致性特征，可选 `z_max`、`z_mean`、`z_min`、`z_top3`、`z_bottom3`、`z_std`、`vote_pos_1`、`vote_pos_2`、`vote_neg_1`、`rank_mean`；
4. **model（融合模型）**：8 种可选族——`single_threshold`（单工具方向+阈值规则）、`weighted_sum`（带截距的加权和+sigmoid）、`logistic`（L2 逻辑回归，C∈[10⁻³,100]）、`tree`、`gradient_boosting`（HistGradientBoosting，可调 max_iter/learning_rate/max_depth/min_samples_leaf/l2）、`random_forest`、`mlp`（1–3 层隐藏层、alpha、max_iter）、`ensemble`（两成员软投票，支持 logistic+RF/HGB 组合）；
5. **decision（决策策略）**：概率阈值（或 `threshold_mode="tune"` 在训练集上搜索最大化 macro-F1 的阈值）、`class_weight`（null/`balanced`）、`calibrate`（是否做 isotonic 概率校准）。

种子 harness 是一个合理但朴素的人工初版：仅使用 CADD 一个工具，采用固定阈值 `CADD > 3.0 → pathogenic`，无预处理、无派生特征、无校准（`SEED_HARNESS`）。这一起点对应"只根据最经典注释工具拍脑袋定阈值"的常见做法，既不太差（dev F1≈0.897），又给后续改进留出了清晰空间。

选择结构化 DSL 而非自由 Python 代码，是经过权衡的：其优点是每个候选都能在毫秒–秒级被确定性执行、可自动校验合法性、可逐字段 diff、无代码注入风险、便于本地小模型稳定输出；其代价是搜索空间被限定在预设的模型族与特征模板内，无法发现全新算法。第 6 节把这一点列为首要局限。

### 4.2 执行器与外部反馈

执行器 `HarnessRuntime` 严格实现以下协议：

- `fit(dev_fit, y_fit)`：估计缺失值中位数、z 标准化参数、分位变换器、截尾界、经验分布（用于 `rank_mean`）、派生特征参数；若 `calibrate=True`，用 3 折分层交叉验证在训练集内产生 out-of-fold 概率并拟合 isotonic 回归（避免验证集泄漏）；若 `threshold_mode="tune"`，在训练集（或校准后的 OOF）概率网格上搜索 macro-F1 最优阈值；
- `predict_proba(dev_eval)` / `predict(dev_eval)`：只使用 dev_eval 的证据列，输出概率与二值判读；
- 所有随机过程固定 `random_state=0`，同一配置在同一划分上结果完全可复现。

一次候选评估后，反馈包含：macro-F1（主指标）、accuracy、F1(pathogenic)、recall(pathogenic)、F1(benign)、AUROC、预测阳性率、真实阳性率、FN/FP 计数、当前阈值、证据/模型/复杂度元信息。需要强调的是，**评测器不调用任何 LLM**，因此反馈信号是低成本、确定性且与提案模型解耦的外部真值；这正对应综述中"确定性执行器/外部标签是最可靠验证器"的判断，也避免了自评循环论证。

### 4.3 变异算子：本地小模型与 API 强模型

变异算子是闭环中唯一产生新候选知识的组件。本实验使用两个能力档位明显不同的 LLM 作为提案器；除模型本身外，提示词、输出契约、编辑算子、归档与评价协议完全相同：

1. **主实验：Agnes-3.0-Flash（API，5 seeds）**。通过 OpenAI 兼容的 `/chat/completions` 接口调用（`scripts/run_agnes.py`，`OpenAICompatClient`；`response_format={"type":"json_object"}`，temperature=0.25，max_tokens=1600）。主实验运行 seeds 0–4 共 5 个随机种子（每条件 5 次独立 10 代循环，共 25 个 run）。API 凭据仅从环境变量 `AGNES_BASE_URL` / `AGNES_API_KEY` / `AGNES_MODEL` 读取，不写入代码、日志或报告。API 模型不保证逐位可复现，因此所有原始响应、候选配置、时间戳与指标均落盘保存。
2. **小模型对照：Qwen3.5-4B（本地 Ollama，3 seeds）**。本地 4-bit 量化推理（Ollama `/api/chat`，JSON mode，temperature=0.25，seed 固定），seeds 0–2。选择它作为对照是因为它可在无外网、无 API 成本条件下完全离线复现，且代表"小提案器"这一常见现实设定；其能力上限也自然构成了观察"递归收益是否只是在补偿弱提案器"的对照。

每代流程如下：

1. **父代采样**：60% 概率选归档当前最优，40% 从 top-4 中随机选择（保留探索）；
2. **构造提示词**（约 5–6 千字符；中文分词下约 7.7–8k tokens）：系统提示说明任务与 JSON 契约；用户提示包含（a）当前 harness 规范 JSON；（b）dev_eval 指标与错误数；（c）按 mode 提供的反馈；（d）15 个工具的简短语义与训练集统计表（均值/标准差/5%/95% 分位）；（e）10 个派生特征、8 种模型及参数范围与全部合法 op；（f）归档当前最优分数；
3. **输出与解析**：模型输出 `{"diagnosis": "...", "candidates": [{"hypothesis": "...", "ops": [...]}, ...]}`；每代请求 2 个候选（one-shot 基线一次请求 6 个）。每个候选依次应用编辑并校验，非法/重复候选在解析或入档前被丢弃；若首次未产生合法候选，将错误信息附回提示词重试一次（最多 2 次尝试）。需要注意，模型一次输出未必给出 2 个互异合法候选（有时只返回 1 个，或第 2 个因重复/非法在解析阶段即被过滤），因此**实际进入评测的候选数常低于“代数×每代请求数×seeds”的设计上限**；这些在解析阶段被丢弃的候选不会出现在逐候选日志中，候选口径的完整说明见 5.2 节。Agnes 5 个种子的正式运行中，进入评测后没有出现 schema/运行时错误，仅极少数候选因与归档重复被拒；
4. **评估与入档**：候选在 dev_fit 上拟合、在 dev_eval 上评 macro-F1；按分数去重入档（top-16）；若优于当前最优则更新 best；
5. **日志留痕**：逐代日志 `log_*.jsonl`、原始响应 `llm_raw/*.json`、归档 `archive_*.json`、汇总 `run_*.json`；循环结束后最优 harness 在 dev_fit+dev_eval 上重训，仅在封存 test 上评测一次。

提示词不包含"剔除 HyenaDNA""用 HGB"等人工答案，只给出 agent 可观测的训练统计量与工具语义。两个模型共享同一套提示模板（`src/rsi_vep/proposer.py`），因此两者对比主要反映提案模型能力差异。

### 4.4 反馈模式与消融设计

为回答"反馈信号形式是否重要"，本实验在完全相同的种子、数据划分、模型、代数（10 代）、每代候选数（2 个）与归档规则下比较五种条件（表 2）：

**表 2　反馈模式与消融条件**

| 条件 | 优化对象 | LLM 可见反馈 | 作用 |
|---|---|---|---|
| **full** | harness | 指标 + 8 个失败样本逐样本明细（4 FN + 4 FP，每行含全部 15 个工具原始分数、真值、预测概率） | 完整 RSI（定向反馈） |
| **full_agg** | harness | 指标 + 失败样本聚合统计（FN/FP 计数，各工具在全体/FN/FP 上的均值及 FN−all、FP−all 差值） | 测试"聚合后的失败信息"是否更易被小模型利用 |
| **score_only** | harness | 仅标量指标（分类别 F1、预测阳性率、错误数、阈值等，无任何失败样本信息） | 去除定向失败反馈的消融 |
| **random** | harness | 无 LLM；按预设随机算子做合法编辑（toggle 预处理/增删证据/替换模型/改阈值等） | 去除 LLM 的盲目搜索基线 |
| **one-shot** | harness | 仅从种子 harness 出发，一次 LLM 调用带完整失败反馈生成 6 个候选，取 dev 最优 | 有 LLM、无迭代的基线 |

此外设置多组人工**专家基线**（不经过 RSI）：种子单阈值、单工具 GPN-MSA 调阈值、逻辑回归（原始/标准化/分位/截尾/加派生特征）、随机森林、梯度提升（含派生特征）、两成员集成、MLP、单决策树。所有方法使用相同数据划分与评测代码。

### 4.5 实现结构与可复现性

```
rsi-vep-harness/
├── data/                      # clinvar_coding.parquet + splits.json + 数据集说明
├── src/rsi_vep/
│   ├── schema.py              # harness 定义、校验、编辑算子、随机变异、种子 harness
│   ├── runtime.py             # 确定性执行器（预处理、派生特征、8 类模型、isotonic 校准、阈值）
│   ├── evaluator.py           # 拟合-评测协议与逐样本记录（全部 15 个工具分数）
│   ├── metrics.py             # 指标与 bootstrap 置信区间
│   ├── data.py                # 数据加载与固定分层划分
│   ├── llm.py                 # OllamaClient（本地）+ OpenAICompatClient（API）
│   ├── proposer.py            # 提示词、逐样本/聚合失败反馈、解析与重试
│   ├── archive.py             # 精英归档与父代采样
│   └── loop.py                # RSI 主循环、one-shot 基线、封存 test 评估
├── scripts/
│   ├── run_baselines.py       # 单工具统计 + 专家基线
│   ├── run_rsi.py             # 单次运行（Ollama）
│   ├── run_agnes.py           # API 模型并行实验矩阵（5 seeds）
│   ├── run_extra.py / run_fast.py / run_all.py  # 本地 4B 完整实验矩阵
│   ├── analyze_results.py     # 通用分析（--runs-dir / --out-prefix）
│   ├── compare_models.py      # 两模型对比与配对 t 检验
│   └── make_figures.py        # 报告图
├── tests/test_runtime.py      # 10 项单元测试
├── results/
│   ├── runs_agnes/            # Agnes 主实验 25 个 run 的日志/归档/原始响应（5 seeds）
│   ├── runs/                  # Qwen3.5-4B 对照 15 个 run（3 seeds）
│   ├── summary_agnes.json / summary.json
│   └── comparison_models.json / baselines.json / score_analysis.json
├── docs/                      # 技术报告 Markdown 与图
├── requirements.txt / pyproject.toml / LICENSE / README.md
```

依赖仅包括 numpy/pandas/pyarrow/scikit-learn/scipy/matplotlib/requests，评测全程 CPU 可跑；API 模型需设置环境变量。单元测试 `python tests/test_runtime.py` 10 项全部通过。所有运行日志、候选配置与原始 LLM 响应均随仓库提供，表 3–8 的每个数字都可从 `results/runs*` 复算。

---

## 5 实验结果与分析

### 5.1 总体表现：强提案模型把 10 代闭环推到接近专家基线

表 3 汇总两种提案模型在各条件下的 dev 与封存 test 表现（Agnes 5 seeds；4B 3 seeds；均为同一数据划分、同一执行器与评测协议），图 2 给出学习曲线，图 3 给出 test 分布，表 4 给出配对 bootstrap 检验。

**表 3　主结果（均值±标准差；封存 test 仅评测一次；Agnes=Agnes-3.0-Flash 主实验 5 seeds，4B=Qwen3.5-4B 本地对照 3 seeds；候选列为“有效/入评/设计上限”，口径见 5.2 节；标准差按总体标准差 ddof=0 计算）**

| 方法 | seeds | Dev F1 | Test F1 | AUROC | 相对 seed | 候选（有效/入评/上限） |
|---|---:|---|---|---:|---:|---:|
| 种子 harness（CADD>3.0） | — | 0.8973 | 0.8961 | 0.9606 | — | — |
| Full RSI · Agnes | 5 | 0.9286±0.0003 | 0.9263±0.0006 | 0.9784 | +0.0302 | 75/75/100 |
| Full-agg · Agnes | 5 | 0.9282±0.0009 | 0.9259±0.0012 | 0.9781 | +0.0298 | 82/82/100 |
| Score-only · Agnes | 5 | 0.9282±0.0006 | 0.9267±0.0007 | 0.9784 | +0.0306 | 84/86/100 |
| One-shot · Agnes | 5 | 0.9233±0.0019 | 0.9238±0.0010 | 0.9765 | +0.0277 | 27/30/30 |
| Random · Agnes | 5 | 0.9123±0.0047 | 0.9092±0.0073 | 0.9652 | +0.0131 | 95/100/100 |
| Full RSI · 4B | 3 | 0.9252±0.0023 | 0.9249±0.0018 | 0.9771 | +0.0287 | 44/46/60 |
| Full-agg · 4B | 3 | 0.9250±0.0013 | 0.9234±0.0012 | 0.9768 | +0.0273 | 39/39/60 |
| Score-only · 4B | 3 | 0.9254±0.0025 | 0.9237±0.0022 | 0.9764 | +0.0276 | 44/44/60 |
| One-shot · 4B | 3 | 0.9100±0.0037 | 0.9069±0.0063 | 0.9637 | +0.0108 | 16/18/18 |
| Random · 4B | 3 | 0.9142±0.0052 | 0.9128±0.0075 | 0.9684 | +0.0167 | 56/60/60 |
| 专家 LR（15 工具） | 1 | 0.9196 | 0.9220 | 0.9761 | — | — |
| 专家 LR+派生 | 1 | 0.9242 | 0.9266 | 0.9771 | — | — |
| 专家 随机森林 | 1 | 0.9274 | 0.9265 | 0.9776 | — | — |
| 专家 HGB | 1 | 0.9281 | 0.9276 | 0.9788 | — | — |
| 专家 LR+HGB | 1 | 0.9262 | 0.9268 | 0.9784 | — | — |
| 专家 MLP | 1 | 0.9279 | 0.9293 | 0.9789 | — | — |

Agnes-3.0-Flash 的完整 RSI（full）在 5 个种子下把 dev macro-F1 从种子 0.8973 提升到 **0.9286±0.0003**，把封存 test 从 0.8961 提升到 **0.9263±0.0006**（+0.0302）；AUROC 0.9784。配对 bootstrap（表 4）显示按 dev 选出的 full_s4 相对种子 test 提升 Δ=+0.0309，95%CI [+0.0265,+0.0357]，p<0.001。full-agg（0.9259±0.0012）与 score-only（0.9267±0.0007）处于同一水平；4B 小模型对照的 full 为 test 0.9249±0.0018（3 seeds），其 3 个种子的 dev–test 关系与 Agnes 类似，但 test 均值低约 0.0014（dev 低 0.0034）。

与专家基线相比：**按 dev 选出的单一最优 harness 为 full_s4（dev 0.9291 / test 0.9271，15 个证据）**，其 test 0.9271 与专家梯度提升（0.9276；Δ=-0.0006，95%CI [-0.0020,+0.0008]，p=0.435）及带派生特征逻辑回归（0.9266；p=0.741）在统计上不可区分，显著优于标准化 LR（0.9220；Δ=+0.0051，p=0.0007，Bonferroni 校正后仍显著），点估计低于最优专家 MLP（0.9293；Δ=-0.0023，95%CI [-0.0045,-0.0001]，p=0.035，但校正后不显著）。表 4 每个模型包含 9 组比较，若按 Bonferroni 校正（α≈0.0056），Agnes 下仅“vs 种子”“vs 随机”“vs 标准化 LR”等 p<0.0056 的比较保持显著；“full 低于 MLP”只能表述为点估计较低、证据不足以断言差异。4B 对照呈现同样的方向（其 full 最优为 full_s0：dev 0.9284 / test 0.9267；vs HGB 0.9276，p=0.426；vs MLP 0.9293，Δ=-0.0026，p=0.045；vs LR 0.9220，p=0.0013）。因此，两种提案模型驱动的 harness 闭环都达到了"与强人工基线同档、但未显示超越最优 MLP"的水平；换用更强的 Agnes 模型主要把 dev 抬高约 0.003，test 仅小幅改善（见 5.2、5.7）。

留出染色体与 dev–test 检查（5.4 节）给出相同结论：Agnes 最优 full harness 在 6 条未见染色体上 F1=0.9310，与专家 HGB（0.9317）和 MLP（0.9316）基本持平，明显高于种子（0.8997）与随机基线（0.9207）。

![图 1　RSI-VEP 系统架构与迭代闭环（主实验为 Agnes-3.0-Flash API 提案器，Qwen3.5-4B 为本地对照）](figures/fig1_system.png)

### 5.2 消融：反馈表示无显著差异；迭代相对 one-shot 仅余小幅但一致的增益

**三种 LLM 反馈条件之间**：在 Agnes 下，full（test 0.9263±0.0006）、full-agg（0.9259±0.0012）与 score-only（0.9267±0.0007）的均值差不超过 0.0008，远小于跨种子波动；表 4 的 best-vs-best 配对检验也不显著（full vs full-agg p=0.591；full vs score-only p=0.301）。4B 下三者差异同样仅 0.0012–0.0015。综合两个提案模型，**没有证据表明逐样本失败明细、聚合失败统计或仅标量指标之间存在稳定的性能优劣**；反馈内容的呈现方式更多影响搜索路径（图 2）：Agnes 的 full 在第 1 代即达 0.9231、第 3 代 0.9273、第 5 代后进入平台；full-agg 第 1 代 0.9264 后缓慢爬升到第 10 代 0.9282；score-only 第 1 代 0.9245、第 3 代 0.9270、第 10 代 0.9282。4B 下 full 更早收敛（第 2–5 代到平台），full-agg 平滑到第 10 代，score-only 中期追赶。强提案模型下，第 1 代候选已普遍在 0.92 以上，10 代探索空间迅速收窄，三种反馈的差异被压缩到千分位以内。

**与随机搜索相比**：无 LLM 的随机合法编辑在 Agnes 的 5 seeds 下 test 仅 0.9092±0.0073（4B 3 seeds 为 0.9128±0.0075，差异来自新增 seeds 3/4 较低），显著低于所有 LLM 条件（Agnes full 最优 vs random 最优 Δ=+0.0079，95%CI [+0.0046,+0.0113]，p<0.001）。随机搜索虽能通过偶然切换模型获得有限提升，但无法定向发现 GPN-MSA、Evo2-7B、GENERator-v2-3B 等关键现代基因组模型（归档精英使用率仅 0–9%，见 5.3 节）；LLM 的语义诊断不可替代。

**与单轮 LLM 提议相比**：这是本实验最关键的发现之一（表 8）。强提案模型下，one-shot 一次调用即可达到 test 0.9238±0.0010、dev 0.9233±0.0019，显著高于 4B one-shot 的 0.9069/0.9100（共同 seeds 0–2 上 test +0.0176、dev +0.0134）。然而，10 代迭代相对 one-shot 的额外收益缩小到很小：Agnes 上同 seed 配对差为 full +0.0024（配对 t=3.30，p=0.030）、full-agg +0.0020（p=0.005）、score-only +0.0029（p=0.012）；且 best-vs-best 的 bootstrap 检验不显著（full 最优 vs one-shot 最优 Δ=+0.0022，95%CI [-0.0004,+0.0046]，p=0.101）。相比之下，4B 的迭代相对 one-shot 增益点估计为 +0.0165~+0.0180，但仅 3 个 seed，同 seed 配对 t 检验 p=0.052–0.090，均未达 0.05 显著，只能作为趋势证据（4B 的 best-vs-best bootstrap p<0.001 则更显著，反映 4B 种子间方差较大）。此外必须说明：**one-shot 只请求 1 次、6 个候选，而迭代每 seed 约 10 次调用、15–17 个入评候选（full 75、full-agg 82、score-only 86 vs one-shot 30，5 seeds 合计）**，二者预算与 dev 评估次数不等；因此“迭代收益缩小约 6–8 倍”是包含候选/调用预算差异的观测对比，不能纯净归因于迭代本身，需预算匹配的 one-shot 对照才能分离。即便如此，方向仍然清楚：当单次强提议已能给出强 harness 时，继续多代搜索更多是在 dev_eval 上做局部微调，而非发现质变结构。

**表 4　配对 bootstrap 检验（封存 test，n=11,842，3000 次重采样；best 指按 dev 选出的各方法最优 harness；每模型 9 组比较均未做多重校正，Bonferroni 阈值≈0.0056）**

| 比较（封存 test，n=11,842） | Agnes-3.0-Flash（5 seeds）：ΔF1 [95%CI], p | Qwen3.5-4B（3 seeds）：ΔF1 [95%CI], p |
|---|---|---|
| Full 最优 vs 种子 harness | Δ=+0.0309 [+0.0265, +0.0357], p=0 | Δ=+0.0306 [+0.0260, +0.0353], p=0 |
| Full 最优 vs 专家 HGB | Δ=-0.0006 [-0.0020, +0.0008], p=0.435 | Δ=-0.0010 [-0.0032, +0.0013], p=0.426 |
| Full 最优 vs 专家 MLP | Δ=-0.0023 [-0.0045, -0.0001], p=0.0353 | Δ=-0.0026 [-0.0051, -0.0001], p=0.0453 |
| Full 最优 vs 专家 LR | Δ=+0.0051 [+0.0022, +0.0080], p=0.000667 | Δ=+0.0047 [+0.0018, +0.0078], p=0.00133 |
| Full 最优 vs 专家 LR+派生 | Δ=+0.0004 [-0.0021, +0.0030], p=0.741 | Δ=+0.0000 [-0.0026, +0.0029], p=0.969 |
| Full 最优 vs Full-agg 最优 | Δ=+0.0007 [-0.0019, +0.0032], p=0.591 | Δ=+0.0027 [+0.0005, +0.0050], p=0.0173 |
| Full 最优 vs Score-only 最优 | Δ=+0.0014 [-0.0011, +0.0040], p=0.301 | Δ=+0.0003 [-0.0020, +0.0027], p=0.792 |
| Full 最优 vs Random 最优 | Δ=+0.0079 [+0.0046, +0.0113], p=0 | Δ=+0.0075 [+0.0042, +0.0111], p=0 |
| Full 最优 vs One-shot 最优 | Δ=+0.0022 [-0.0004, +0.0046], p=0.101 | Δ=+0.0109 [+0.0073, +0.0146], p=0 |

**候选计数口径与失败模式**（表 3 末列）：设计上限为“代数×每代请求候选数×seeds”（10 代×2×seeds，one-shot 为 1 次×6×seeds），但模型一次输出未必给出 2 个互异合法候选，且部分候选会在 JSON 解析/校验阶段被过滤、不会进入逐候选日志，因此**实际入评候选数低于设计上限**。按“有效/入评/上限”口径：Agnes full 为 75/75/100（5 seeds，平均 15/seed），full-agg 82/82/100，score-only 84/86/100（2 个入评候选因与归档重复被拒），one-shot 27/30/30，random 95/100/100；4B full 为 44/46/60（2 个重复），full-agg 39/39/60，score-only 44/44/60，one-shot 16/18/18，random 56/60/60。也就是说，旧版本表中的“合法率 100%”只应读作“**入评后有效候选/入评候选**”，不能理解为设计上限的 100% 都成功生成并通过校验；若以设计上限为分母，Agnes full/full-agg/score-only 的入评率分别为 75%、82%、86%（含解析阶段丢弃，具体丢弃数未逐条记录），one-shot 为 90%，random 为 95%。正式运行中入评后无 schema 错误或运行时异常，被拒候选基本为归档重复配置；这反映结构化 op 语法 + 校验器 + 单次错误回传重试对两个模型总体足够稳健，但“每代稳定产出 2 个合法候选”并不成立。早期开发曾发现 ensemble+calibrate 组合实现缺陷并修复后重跑全部结果，说明运行时校验与单元测试对 RSI 系统是必需的。

![图 2　两个提案模型下的 dev 最优学习曲线（左：Qwen3.5-4B 3 seeds；右：Agnes-3.0-Flash 5 seeds；均值±标准差；虚线=专家 HGB dev，点线=种子，紫色点划线=one-shot 均值）](figures/fig2_learning_curves.png)

![图 3　封存 test 表现：两提案模型×方法（柱=跨 seed 均值；误差棒=±1 SD；黑点=各 seed；虚线为专家基线）](figures/fig3_test_comparison.png)

### 5.3 它学到了什么：强模型"宽证据 + 校准"，小模型"精证据 + 剪枝"

图 4 与表 5 统计了归档精英对各证据工具的使用率，揭示出两种模型截然不同但殊途同归的策略：

- **共同核心**：CADD 在两个模型所有 LLM 条件的精英中使用率均为 100%；GPN-MSA（Agnes full 96%、4B full 79%）、phyloP-100v（91%/66%）、Evo2-7B（86%/66%）、GENERator-v2-3B（89%/43%）、phyloP-241m（76%/28%）构成主要互补证据。两个模型都大量使用标准/分位预处理、派生一致性特征（z_mean/z_max/z_std/vote_pos_2/rank_mean）与树模型/集成/校准。
- **Agnes 保留宽证据集，甚至容纳弱工具**：Agnes full 精英中 NT-v2 使用率 71%、NT 41%、HyenaDNA 18%、Evo2-1B-Base 47%、GENERator-1B 42%——这些工具在 4B 精英中均为 0%。Agnes 的最优 harness 普遍包含 8–15 个工具（如 full_s0 含 9 个工具：CADD、GPN-MSA、phyloP-100v、phyloP-241m、phastCons-100v、NT-v2、Evo2-7B、GENERator-v2-3B、Evo2-1B-Base），再通过秩变换/截尾标准化、派生特征、HGB 强正则与 isotonic 校准吸收噪声；其诊断文本也常明确讨论"HyenaDNA 近似常数""移除无效特征"等。
- **4B 倾向精证据与剪枝**：4B 的 LLM 精英平均仅保留 5.3–5.7 个工具，HyenaDNA、NT、NT-v2、Evo2-1B-Base、GENERator-1B 等使用率几乎全为 0；最优配置集中在 5–6 个强工具 + HGB/RF/MLP/LR，简单可解释。
- **模型族与预处理**：Agnes full 归档精英中梯度提升 43/76、逻辑回归 18/76、集成 7/76、随机森林 5/76、单阈值 3/76；预处理以 rank（43/76）与 standardize（27/76）为主，clip 次之；full_agg/score_only 中 HGB 41–45 个、RF/集成/LR 次之。4B full 中 HGB 23/47、加权和 8/47、RF 7/47、单阈值 6/47。random 停留在单阈值 32/80、ensemble 22/80，极少使用校准/派生特征，说明"跨组件协同修改"是 LLM 相对随机变异的优势。
- **"用得上"不等于"有效"**：Agnes 能把 NT/HyenaDNA 等噪声特征拟合进 dev（dev 0.9286），但 test 只比 4B 的 5–6 工具方案高约 0.0014；两者 test 上限十分接近（0.9249 vs 0.9263）。这提示：在验证器/测试分布固定的情况下，更强的搜索能力更容易在 dev 上榨取弱特征，却不一定转化为真实泛化——与综述中"验证器瓶颈与选择过拟合"的判断一致。

**表 5　归档精英中各证据工具的使用率（Agnes 5 seeds vs 4B 3 seeds；按 Agnes full 使用率排序）**

| 证据工具 | Agnes full | Agnes full_agg | Agnes score_only | Agnes random | （对照）4B full |
|---|---:|---:|---:|---:|---:|
| CADD | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| GPN-MSA | 0.96 | 0.80 | 0.96 | 0.00 | 0.79 |
| phyloP-100v | 0.91 | 0.89 | 0.80 | 0.01 | 0.66 |
| GENERator-v2-3B | 0.89 | 0.93 | 0.85 | 0.09 | 0.43 |
| Evo2-7B | 0.86 | 0.95 | 0.76 | 0.00 | 0.66 |
| phyloP-241m | 0.76 | 0.94 | 0.82 | 0.19 | 0.28 |
| NT-v2 | 0.71 | 0.40 | 0.68 | 0.00 | 0.00 |
| phastCons-100v | 0.64 | 0.39 | 0.62 | 0.16 | 0.23 |
| Evo2-7B-Base | 0.64 | 0.60 | 0.72 | 0.00 | 0.00 |
| GENERator-3B | 0.50 | 0.79 | 0.46 | 0.11 | 0.00 |
| Evo2-1B-Base | 0.47 | 0.45 | 0.42 | 0.14 | 0.00 |
| GENERator-1B | 0.42 | 0.51 | 0.38 | 0.01 | 0.00 |
| NT | 0.41 | 0.34 | 0.23 | 0.01 | 0.00 |
| GENERator-v2-1B | 0.41 | 0.45 | 0.63 | 0.04 | 0.00 |
| HyenaDNA | 0.18 | 0.09 | 0.06 | 0.01 | 0.00 |

![图 4　归档精英证据工具使用率：（a）Qwen3.5-4B（3 seeds）；（b）Agnes-3.0-Flash（5 seeds）](figures/fig4_evidence_selection.png)

**轨迹案例（Agnes full_s0）**：表 6 列出 full_s0 关键候选。第 1 代即达 0.9173/0.9232（引入 phyloP-100v、GPN-MSA、Evo2-7B/GENERator 等并标准化/切 HGB）；第 3 代加入 phyloP-241m、phastCons-100v、NT 等并继续调参，dev 达 0.9283；第 6 代移除 HyenaDNA、调整 HGB 正则/复杂度，达到该 run 内最优 0.9290（对应 test 0.9265；在 5 个 full 种子中 dev 仅次于 full_s4 的 0.9291，按 dev 的全局最优是 full_s4）。其诊断写道："*移除无效特征 HyenaDNA 并放宽正则化/增强模型复杂度，以提升对 FN 样本（中等 CADD 但高 GPN/phyloP）的召回*"；第 7 代则提出"*增加正则化并降低学习率以减轻 GBM 在 15 维特征空间中的过拟合，特别是针对 GPM 工具的高噪声特征*"（0.9262，未超过）。第 8–10 代尝试 rank_transform、class_weight=balanced、引入 GENERator-3B 等（0.9253–0.9278），均未刷新最优——说明强模型下第 6 代左右已触及当前 DSL/特征空间的平台，后续编辑更多是在平台附近震荡。

**表 6　Agnes full_s0 关键迭代轨迹（dev_eval）**

| 代 | 候选 | 父代 | dev F1 | 配置 diff | LLM 假设（节选） |
|---:|---|---|---:|---|---|
| 1 | g1-c0 | g0-seed | 0.9173 | evidence+phyloP-100v,GPN-MSA,Evo2-7B; preprocess:standardize=True;… | 引入高可靠性的保守性证据（phyloP/GPN-MSA）并采用逻辑回归融合，利用保守性与蛋白质注释的互补性减少单证据噪声 |
| 1 | g1-c1 | g0-seed | 0.9232 | evidence+GPN-MSA,GENERator-v2-3B,Evo2-7B-Base; preprocess:clip=[0.… | 使用梯度提升模型处理非线性关系，引入更多基因组语言模型证据（GENERator系列）以捕获深层序列效应，并启用阈值自动搜 |
| 2 | g2-c0 | g0-seed | 0.9183 | evidence+GPN-MSA,Evo2-7B,GENERator-3B,phyloP-100v; preprocess:stan… | 引入多证据融合与线性模型，利用各工具在不同维度（保守性、蛋白结构、基因组语言模型）的互补信号，并通过标准化处理消除量纲差 |
| 2 | g2-c1 | g0-seed | 0.9214 | evidence+GPN-MSA,Evo2-7B,GENERator-3B,phyloP-100v,NT-v2; derived:z… | 使用梯度提升树自动捕捉特征间的非线性交互关系，并增加派生特征（如一致性指标）以显式编码工具间的共识度，从而降低由单一噪声 |
| 3 | g3-c0 | g1-c1 | 0.9283 | evidence-Evo2-7B-Base; evidence+phyloP-100v,phyloP-241m,phastCons-… | 引入多序列保守性证据（phyloP/phastCons）和更多样化的基础模型（NT, Evo2, GENERator）， |
| 5 | g5-c0 | g3-c0 | 0.9279 | preprocess:rank_transform=True | 通过 rank_transform（分位正态化）预处理来消除不同工具分数分布的长尾和尺度差异，提高模型对极端值的鲁棒性， |
| 6 | g6-c0 | g5-c1 | 0.9290 | evidence-HyenaDNA; model:gradient_boosting→gradient_boosting | 移除无效特征 HyenaDNA 并放宽正则化/增强模型复杂度，以提升对 FN 样本（中等 CADD 但高 GPN/phy |
| 8 | g8-c0 | g6-c0 | 0.9277 | preprocess:rank_transform=True; derived:z_mean,z_std,vote_pos_2,vo… | 通过启用 rank_transform 将各工具分数转换为训练集经验分位数，消除不同量纲（如 HyenaDNA 接近 0 |
| 10 | g10-c0 | g6-c0 | 0.9278 | evidence+GENERator-3B; preprocess:rank_transform=True; decision:cl… | 引入更高阶的基因组语言模型（GENERator-3B）作为新证据，并启用秩变换预处理以缓解长尾分布影响，提升对边缘FN样 |

### 5.4 泛化检查：dev–test 一致性与留出染色体

**dev–test 差距**：Agnes full 的 dev–test gap 为 +0.0024±0.0006（full-agg +0.0023±0.0007，score-only +0.0015±0.0010），而 one-shot 为 -0.0005±0.0016；4B full 仅 +0.0003±0.0011。也就是说，强模型 + 迭代搜索（full，5 seeds 均值）在 dev_eval 上比 one-shot 高 0.0053（0.9286 vs 0.9233），但 test 只高 0.0025（0.9263 vs 0.9238），其余约一半"增益"是 dev 选择偏差；同时需记住 one-shot 与迭代的候选/调用预算不等（见 5.2、5.5、5.7 节）。这与综述中"验证集被反复用于选择会逐渐耗尽"的担忧一致，也解释了为何 5 个种子下 Agnes 的 dev 已超过专家 HGB/MLP 的 dev（0.9281/0.9279），test 却仍略低。

**染色体留出**（表 7）：训练/拟合仅用其余 29,680 条，测试用完全未见的 6 条染色体（9,793 条）。Agnes full 最优 F1=0.9310（AUROC 0.9801），score-only 0.9307；4B full 0.9303；random 0.9207；专家 LR 0.9232、HGB 0.9317、MLP 0.9316。留出染色体绝对分数略高于随机划分 test（约 +0.002–0.005），排序与结论不变：两个模型的最优 harness 都稳定优于种子/随机/单轮，并与 HGB/MLP 基本持平（差 0.0006–0.0014），未见"仅在 dev 所在染色体上有效"的退化；留出染色体上各方法 F1 均略高于随机划分 test（Agnes full +0.0047、专家 HGB +0.0041、MLP +0.0023、LR +0.0012），这主要反映两套测试子集（整条染色体 vs 随机分层）的构成/难度差异，并非同一划分下 dev–test gap 的扩大（同一 run 的 dev–test gap 已在本节前段给出）。需要强调这些染色体仍来自同一 ClinVar 数据源、同一标注体系与同一批预计算分数，不能替代跨人群、跨基因家族、非编码区或外部临床验证。

**表 7　染色体留出测试（chr 5/6/12/17/20/22，n=9,793；训练 29,680）**

| 方法 | Agnes-3.0-Flash（留出染色体 F1） | Qwen3.5-4B（留出染色体 F1） | 留出 AUROC（Agnes） |
|---|---:|---:|---:|
| 种子 harness | 0.8997 | 0.8997 | 0.9607 |
| Full 最优 | 0.9310 | 0.9303 | 0.9801 |
| Score-only 最优 | 0.9307 | 0.9306 | 0.9796 |
| Random 最优 | 0.9207 | 0.9207 | 0.9751 |
| 专家 LR | 0.9232 | 0.9232 | 0.9772 |
| 专家 HGB | 0.9317 | 0.9317 | 0.9801 |
| 专家 MLP | 0.9316 | 0.9316 | 0.9804 |

### 5.5 失败分析与统计功效讨论

**错误结构**：Agnes full_s0 在封存 test 上 TP=6274、TN=4713、FP=456、FN=399（准确率 0.9278，855 个错误）；4B full_s0 为 TP=6250、TN=4738、FP=431、FN=423（854 个错误）；4B score-only_s0 为 FP=475、FN=381（856 个错误）。三者的总错误数几乎相同，差异集中在 FN/FP 的平衡（强模型 fn 略少、fp 略多），说明两种方案触及的主要是同一批标签边界与多工具冲突样本，继续提升需要更好的证据（新模型/新特征/外部分布信息）而非仅换优化器。

**平台期与停止问题**：Agnes full 平均第 5–7 代进入平台（第 6 代后仅第 10 代再有小幅提升），full_s0 在第 6 代达到最优后 4 代 4 个候选无一刷新；4B full 平均第 5 代到平台，full_s0 第 2 代即最优后 8 代无提升。无论强弱模型，10 代预算中约一半以上的后段迭代处于"高成本、零/微收益"状态——若加入简单的平台检测与停止规则（综述提到的序贯检验/停止问题），在平台出现后（约第 5–7 代）停止可节省约 **30–50%** 的 API 调用与评测成本（full 种子约第 5–6 代进入平台，对应节省 40–50%；full-agg/score-only 部分种子到第 8–10 代才刷新，对应约 30–40%），而 test 基本不损失。

**统计功效、多重比较与选择偏差**：Agnes 的 5 个种子使均值标准误缩小到约 0.0003（full test std 0.0006），足以检出同 seed 配对下 +0.002~0.003 的迭代增益（p=0.005–0.030）；但表 4 每个模型做了 9 组 best-vs-best 比较且未做多重校正，p=0.035/0.045 这类边缘结果在 Bonferroni 阈值（0.05/9≈0.0056）下不显著，因此报告对"略低于专家 MLP"一律弱化为点估计描述，不宣称存在显著差距。best-vs-best 检验还受赢家诅咒影响：例如 4B 下 "full 最优 vs full-agg 最优" 曾出现 p=0.017，而两者的 3-seed 均值差仅 0.0015。4B 的种子数仅 3，同 seed 迭代 vs one-shot 的配对 p=0.052–0.090 均不显著，只能当趋势。另需承认两点分析层面的限制：（i）one-shot 与迭代的候选/调用预算不等（6 候选/1 次 vs 约 15–17 评估候选/约 10 次调用），因而迭代相对 one-shot 的差值混入了预算效应；（ii）封存 test 虽对每个 run 只在最后评测一次，但在分析阶段被全部 40 个 run（Agnes 25 + 4B 15）跨条件、跨模型、跨多组检验反复使用，**并不是一个只使用过一次的独立推断集**；bootstrap CI 与 p 值只反映单次比较的抽样方差，未校正跨条件选择与多重检验。更稳健的做法是预算匹配对照、独立重复划分/嵌套交叉验证与预注册分析；本报告因此对反馈模态排序保持保留，仅把方向一致且经得起校正的结论（LLM 闭环显著优于随机；“强模型使迭代相对 one-shot 的观测增益变小”作为带预算限定的观测发现）作为主要结论。

**行为等价但配置不同的无效编辑**：在 `single_threshold` 模型下增删 `evidence` 不会改变预测（该模型只用 `params.score`）；`weighted_sum` 添加未给权重的证据同样无效。4B 与 Agnes 日志中都能看到这类候选，它们通过语法校验且配置不同（占用归档槽位与候选预算）却与父代预测等价。未来应在归档去重时增加"预测等价"检查，并在提示词中明确字段依赖。

**API 特性带来的新不确定性**：Agnes 是远端服务，官方不承诺固定权重版本与完全确定性（即使 temperature=0.25、5 seeds 独立运行，同一 seed 的两次响应也不保证逐字相同）；因此无法像 4B 一样在本地逐位复现，只能依靠原始响应与配置落盘来保证"可审计复现"。此外，中文提示词在 API 分词下约 7.7k tokens/次，5 seeds × 10 代成本远高于本地小模型；对课程/个人复现而言，4B 结果可作为无 API 降级复现路径。

### 5.6 成本与效率

Agnes 主实验每个 10 代 run 平均约 10–11 次 LLM 调用、7.9–9.5 万 prompt tokens + 0.5–0.6 万 completion tokens（中文提示词被分词为约 7.7k tokens/次），纯 LLM 生成耗时约 75–105 s；加上 CPU 端的交叉验证、isotonic 校准、集成/HGB 拟合（部分 run 在 5 路并行下 wall time 达 280–700 s，独立运行约 200–300 s），5 seeds × 3 种反馈条件共 15 个 run 约 12 分钟完成（5 路并行）。full-agg 平均 10.6 次调用、约 8.0–8.5 万 prompt tokens；score-only 约 6.9 万 prompt tokens（少了失败样本表）；one-shot 每 seed 仅 1–2 次调用、约 7.7k prompt + 1.4k completion tokens、wall time 14–43 s。4B 本地对照每个 run 约 10–11 次调用、4.0 万 prompt + 4.7k completion tokens、LLM 生成约 100 s、wall time 150–330 s；random 无 LLM，wall time 约 13–75 s。

从"单位算力收益"看：两边的主要提升都来自前 1–3 代或单次强提议。Agnes 下较强 one-shot 花 1/10 的调用即取得 full 约 87% 的测试增益（相对种子：0.0277/0.0302），但多出的 9 代换来的 +0.0025 需要更高的 token 预算；若引入平台期停止规则，可在 full 的平台期（约第 5–6 代）停止，节省约 40–50% 成本（与 5.5 节统一口径：总体约 30–50%，取决于所选条件与种子）。这提示 L1 RSI 的实际性价比强烈依赖提案模型能力与停止策略：**弱模型时迭代是主力，强模型时高质量单轮 + 统计门控可能更划算**。

### 5.7 提案模型能力 × 递归深度：一个反直觉但重要的发现

表 8 把同 seed 配对的迭代 vs one-shot 差异并列。它直接回答了综述报告中提出的疑问："RSI 的瓶颈究竟在提案器，还是在验证器/选择？"在本实验设定下：

1. **提案器能力与递归收益存在强交互（但受预算不等限制）**：4B 模型下，one-shot 仅 test 0.9069，迭代 10 代点估计再多 +0.0165~+0.0180（n=3，同 seed 配对 p=0.052–0.090，未达 0.05 显著，仅趋势）；换用 Agnes-3.0-Flash 后，one-shot 跃升到 0.9238（均值 +0.0169；共同 seeds 上 +0.0176），迭代的额外收益只剩 +0.0020~+0.0029（配对 p=0.005–0.030；best-vs-best p=0.101）。方向上，4B 时期的迭代收益很大程度上是在弥补提案器写不出好 harness 的缺陷；但 one-shot（6 候选/1 次调用）与迭代（约 15–17 入评候选/约 10 次调用）预算不等，这一差值混入了候选预算与评估次数的贡献，不能纯粹归因于“递归迭代”本身。
2. **强提案器同时放大了 dev 选择偏差**：分两个口径看——（a）模型升级：Agnes 相对 4B 在共同 seeds 0–2 上的 dev 提升为 +0.0033~+0.0034（full/full-agg/score-only），而 test 仅 +0.0010~+0.0031；（b）同一 Agnes 模型内：迭代相比 one-shot 的 dev 提升为 +0.0049~+0.0053（0.9282–0.9286 vs 0.9233），test 仅 +0.0020~+0.0029，约一半落到 dev 选择偏差。dev–test gap 从 4B full 的 +0.0003 扩大到 Agnes full 的 +0.0024（full-agg +0.0023，score-only +0.0015），one-shot 的 test 反而略高于 dev（-0.0005）。搜索能力越强，越能在 dev_eval 上“精修”弱特征（如保留 NT-v2/HyenaDNA 并校准），但这部分精修大多不转化为 test 收益。
3. **最终上限仍由任务/数据/验证器决定**：无论 4B 还是 Agnes、无论 3 seeds 还是 5 seeds、无论 full 还是 score-only，最优 test 都停在 0.924–0.927 区间，点估计低于专家 MLP 0.9293 约 0.002–0.003（Agnes 最优 full_s4 Δ=-0.0023，p=0.035，多重校正后不显著），且总错误数几乎相同。继续提升需要更强证据/特征（新基础模型、序列上下文、基因级约束）或更独立的验证信号，而非单纯提高提案模型规模或增加迭代代数。

**表 8　迭代方法相对 one-shot 的同 seed 配对增益（test macro-F1；Agnes 5 seeds / 4B 3 seeds；注：one-shot 仅 1 次调用/6 候选，迭代每 seed 约 10 次调用/15–17 入评候选，预算不等；4B 行 n=3 且 p>0.05，仅作趋势）**

| 对比（同 seed 配对，test macro-F1） | 平均 Δ | 配对 t | p | 逐 seed Δ |
|---|---:|---:|---:|---|
| Agnes：Full vs one-shot | +0.0024 | 3.30 | 0.0299 | [0.0016, 0.001, 0.0015, 0.003, 0.0051] |
| Agnes：Full-agg vs one-shot | +0.0020 | 5.65 | 0.0048 | [0.0008, 0.0025, 0.0024, 0.0028, 0.0016] |
| Agnes：Score-only vs one-shot | +0.0029 | 4.41 | 0.0116 | [0.0008, 0.0031, 0.0021, 0.0041, 0.0043] |
| 4B：Full vs one-shot | +0.0180 | 4.22 | 0.0518 | [0.0238, 0.0097, 0.0204] |
| 4B：Full-agg vs one-shot | +0.0165 | 3.11 | 0.0896 | [0.0217, 0.0059, 0.0219] |
| 4B：Score-only vs one-shot | +0.0168 | 3.65 | 0.0675 | [0.0235, 0.008, 0.019] |

## 6 局限性与风险分析

### 6.1 递归层级与提案模型依赖

本系统是明确的 L1 实现：被修改的是 harness，提案模型（Agnes API / Qwen3.5-4B）与验证器（ClinVar dev_eval 标签 + macro-F1）全程固定；不涉及权重更新、自我改写提案器或验证器，也没有 L2/L3 的"改进改进器"效应。实验进一步显示：在验证器固定且任务标签含噪时，改进曲线在 2–7 代后即饱和；当提案模型从 4B 升到 Agnes 时，one-shot 已接近迭代最终值，迭代搜索的观测边际收益大幅缩小。但需注意 one-shot 与迭代的候选/调用预算不等（6 候选/1 次 vs 约 15–17 入评候选/约 10 次调用），不能把二者的差值完全归因于递归本身；
这一发现仍提醒我们不要把"迭代跑分"直接等同于"递归自我改进"：在 L1 层面，真正的贡献需要与**预算匹配的强单轮/随机候选**严格对照；而迈向 L2/L3 需要先解决元层评价问题，而非简单增加代数或换更大模型。

### 6.2 结构化搜索空间的表达力受限

为可校验、可复现与低风险，harness 被限制在预设 JSON schema 内：证据从 15 个工具中选，模型从 8 个 sklearn 家族中选，派生特征只有 10 个模板。因此系统无法发明新的决策结构（如条件规则、样本级门控、跨模型不确定性交互）或新的校准算法。Agnes 只能通过在 15 维特征上加法/正则/HGB 来"榨取"更多 dev 信息，甚至把 NT-v2、HyenaDNA 等弱工具纳入；4B 则通过剪枝得到更简洁的方案。两者 test 上限相近，说明在当前 DSL 内已接近其特征表达能力天花板；要突破 0.929 的专家 MLP 水平，需要更丰富的表示（例如带沙箱的受限代码搜索）或新信息源（如 hg38 序列上下文、基因约束/单倍剂量不足特征、非编码注释），而非继续在现有字段上迭代。更自由的代码搜索（DGM/SICA/AlphaEvolve 式）能拓展空间，但带来非法代码、安全与信用分配挑战；两者之间的折中（受限代码片段、更强结构化 DSL、模块化可组合 harness）是后续方向。

### 6.3 单任务、单数据划分与外推限制

全部实验仅在 ClinVar 编码区 SNV 的单一固定划分上完成（39,473 条；随机分层，seed=42）：临床提交存在选择偏倚、标签噪声与人群/基因组分布不均；同一基因、同一位点的不同变异可能同时落入训练与测试（随机划分），虽然染色体留出检验提供了一定补充（chr 5/6/12/17/20/22，F1 与随机划分同序），但仍不足以证明对全新基因家族、非编码区、插入缺失、不同祖先人群或真实临床工作流的外推。15 个打分器均为数据集提供的预计算零样本分数，系统并未在线调用 Evo 2/Genos 等模型，无法检验模型版本更新、参考基因组版本差异、缺失值与预测不确定性；真实部署时还需考虑临床可解释性、监管与责任边界。

### 6.4 统计功效、多重比较与选择过拟合

Agnes 的 5 seeds 使均值标准误缩小到约 0.0003–0.0005，从而检测到 +0.002~0.003 的迭代增益；但 3 seeds 的 4B 条件对 +0.001 量级差异仍无统计功效，best-vs-best 比较受赢家诅咒影响（见 5.5 节）。更严重的是，跨条件/跨模型分析中同一封存 test 被反复使用：每个 run 虽只在最后评测一次 test，但 40 个 run（Agnes 25 + 4B 15）的 test 结果被一起用于方法排序、9 组/模型（共 18 组）配对 bootstrap 及同 seed 配对 t 检验，均未做多重比较校正；因此本报告的 p 值与 CI 仅具单次比较的描述性意义，不能当作预注册确证性推断。Agnes 的 dev 0.9286 已超过专家 HGB/MLP 的 dev（0.9281/0.9279）但 test 仍低约 0.001–0.003，dev–test gap 从 4B 的 +0.0003 扩大到 +0.0023–0.0024，正是选择过拟合的直接信号。未来应采用预算匹配对照、在线序贯检验、e-value/多重检验控制、独立重复划分/嵌套交叉验证与效应量阈值，并把"验证集消耗"计入 RSI 成本模型。

### 6.5 反馈表示、API 复现性与成本

三种反馈形式的均值差异小于种子方差，本实验无法断言逐样本明细优于聚合统计或标量指标；更强提案模型下差异进一步压缩到 0.0008 内。这意味着"反馈越多越细越好"的直觉不成立，反馈的价值取决于提案模型能否将其转化为有效编辑，以及是否存在过多噪声/上下文成本（中文提示词 7.7k tokens/次）。API 模型的权重版本、tokenizer、服务端行为可能变化，无法保证与报告逐位一致；本研究通过保存所有原始响应、请求参数与配置来实现"可审计复现"，但长期复现将依赖供应商稳定性。按 token 计费时 Agnes 10 代 run 的 prompt 用量约 8.2 万 tokens/次，5 seeds × 3 条件已是不小开销；实际部署应在**等预算**条件下比较"强单轮（多候选重采样）vs 多代迭代"的性价比并加入停止规则。4B 本地对照保留了零 API 成本的复现路径，但 4B 输出质量与平台期表现与强模型不同，不能混用两套结论。

### 6.6 安全、可审计性与运行时边界

本系统通过 DSL 解释执行而非执行任意生成代码，避免了远程代码执行、文件访问或凭据泄漏风险；候选仅在内存中拟合/评测，测试标签不传给 harness，API 凭据只存在于环境变量/临时 shell 文件（不进入仓库、日志或报告）。但若扩展到自由代码或工具调用，必须引入容器级沙箱、文件系统/网络权限限制、不可篡改审计日志与回滚机制；此外 LLM 诊断与假设可能出现错误归因（如把标签噪声归因于某工具），需要保留原始响应与配置快照供人工复核。API 调用还会将提示词（包含公开的变异统计与失败样本，无患者隐私信息）发送给第三方服务，用于机构/临床数据时需额外数据合规评估。

---

## 7 结论与展望

本实验构建并验证了一个以基因组变异致病性判读为任务、以 harness 为优化对象、以外部 ClinVar 标签为反馈、以两个能力档位的 LLM（Agnes-3.0-Flash API 主实验 5 seeds；Qwen3.5-4B 本地对照 3 seeds）为变异算子的最小 RSI 闭环。主要结论如下：

1. **闭环有效且可复现，但不同提案模型的上限接近**：种子 harness（dev 0.8973 / test 0.8961）经 10 代自主迭代后，Agnes full 平均达到 dev 0.9286±0.0003 / 封存 test 0.9263±0.0006（test 相对种子 +0.0302；配对 bootstrap Δ=+0.0309，95%CI [+0.0265,+0.0357]），4B full 达到 dev 0.9252±0.0023 / test 0.9249±0.0018；两者在留出染色体（n=9,793）上同样显著优于种子并在 0.930–0.931 与专家 HGB/MLP 持平。按 dev 选出的单一最优 harness 为 Agnes full_s4（dev 0.9291 / test 0.9271）：与 HGB（0.9276，Δ=-0.0006，p=0.435）、LR+派生（0.9266，p=0.741）无显著差异；点估计低于 MLP（0.9293，Δ=-0.0023，未校正 p=0.035，每模型 9 组比较下 Bonferroni 校正后不显著）。
2. **核心机制：提案器越强，迭代相对 one-shot 的观测收益越小（受预算不等限制）**：强模型把 one-shot 从 0.9069 拉到 0.9238（5-seed 均值 +0.0169；共同 seeds 0–2 上 +0.0176），同时把 10 代迭代相对 one-shot 的增益点估计从 4B 的 +0.0165~+0.0180（n=3，配对 p=0.052–0.090，不显著，趋势性）压缩到 +0.0020~+0.0029（Agnes 5 seeds 配对 p=0.005–0.030；best-vs-best p=0.101）。但 one-shot 仅 6 候选/1 次调用、迭代约 15–17 入评候选/约 10 次调用，预算不等，因此该压缩不能纯粹归因于递归维度；即便如此，方向仍提示强提案器下多代搜索更偏向 dev 局部精修，并把 dev–test gap 从 +0.0003 扩大到 +0.0023~+0.0024，瓶颈转向验证器/选择偏差与搜索空间上限。
3. **反馈表示不是决定因素，学习到的策略却因模型而异**：三种反馈（full/full-agg/score-only）在两个模型下均无显著差异（Agnes test 0.9263/0.9259/0.9267；每模型 9 组比较未做多重校正，且封存 test 被 40 个 run 跨条件复用，见 5.5、6.4 节）；Agnes 保留 8–15 个宽证据并依赖秩变换/派生特征/校准，甚至纳入 NT-v2、HyenaDNA 等弱工具；4B 倾向剪枝到 5–6 个强工具。二者达到几乎相同的 test 上限，说明"用得上弱特征"与"泛化更好"是两回事。
4. **任务上限与外推限制明确**：所有方法在 test 上停在 0.924–0.927，错误数约 855（n=11,842），点估计低于专家 MLP 约 0.002–0.003（多重校正后不显著）；继续提升需要新信息源（序列上下文、基因约束、更多基础模型）或更独立的验证信号，而非仅增加迭代代数或模型规模。单数据集、单划分、ClinVar 标签噪声、DSL 表达力、跨条件复用 test、预算不等与 API 不可复现性构成主要局限。

后续工作可从四方面推进：一是把 harness 扩展为带沙箱的受限规则/代码程序，允许条件决策、样本级门控与更丰富的交互特征，同时保留可校验与可审计性；二是引入新证据与新任务（非编码变异、indel、跨人群/跨基因划分、深度突变扫描湿实验闭环），检验当验证信号更强时，强提案器下迭代是否重新获得价值；三是把平台期检测、序贯检验与统计门控内建到循环中，控制 dev 选择偏差并降低 API token 成本；四是研究 L2 元层改进——让系统在改进 harness 的同时改进提案/验证策略，但需先解决元层评价这一开放问题。

## 参考文献

[1] Zhang, J., Hu, S., Lu, C., et al. Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents. arXiv:2505.22954, 2025.

[2] Robeyns, M., Szummer, M., Aitchison, L. A Self-Improving Coding Agent. arXiv:2504.15228, 2025.

[3] Hu, S., Lu, C., Clune, J. Automated Design of Agentic Systems. arXiv:2408.08435, 2024.

[4] Yin, X., Wang, X., Pan, L., et al. Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement. arXiv:2410.04444, 2024.

[5] Zelikman, E., Lorch, E., Mackey, L., Kalai, A. T. Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation. arXiv:2310.02304, 2023.

[6] Novikov, A., Vũ, N., Eisenberger, M., et al. AlphaEvolve: A coding agent for scientific and algorithmic discovery. arXiv:2506.13131, 2025.

[7] Agrawal, L. A., Tan, S., Soylu, D., et al. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. arXiv:2507.19457, 2025.

[8] Fernando, C., Banarse, D., Michalewski, H., et al. Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution. arXiv:2309.16797, 2023.

[9] Gao, Z., Qi, Z., Cui, Y. Trustworthy Recursive Self-Improvement with Statistical Guarantees. arXiv:2611.10787, 2026.

[10] Brixi, G., Durrant, M. G., Ku, J., et al. Genome modelling and design across all domains of life with Evo 2. Nature, 2026, 652: 1349–. DOI: 10.1038/s41586-026-10176-5.

[11] Nguyen, E., Poli, M., Durrant, M. G., et al. Sequence modeling and design from molecular to genome scale with Evo. Science, 2024, 386: eado9336.

[12] Benegas, G., Albors, C., Aw, A. J., et al. A DNA language model based on multispecies alignment predicts the effects of genome-wide variants. Nature Biotechnology, 2025. DOI: 10.1038/s41587-024-02511-w.

[13] Landrum, M. J., Chitipiralla, S., Kaur, K., et al. ClinVar: updates to support classifications of both germline and somatic variants. Nucleic Acids Research, 2025. DOI: 10.1093/nar/gkae1090.

[14] HuggingFaceBio/clinvar-vep: A ClinVar variant-effect-prediction benchmark (coding 39,473 variants; non-coding 15,258 variants). 2026. Accessed via ModelScope mirror.

---

## 附录 A　Harness Schema 与编辑操作

**A.1 完整配置示例（按 dev 选出的全局最优 harness：Agnes full_s4，seed 4，gen 3；dev 0.9291 / test 0.9271）**

```json
{
 "evidence": [
  "CADD",
  "phyloP-100v",
  "phyloP-241m",
  "phastCons-100v",
  "GPN-MSA",
  "NT",
  "NT-v2",
  "HyenaDNA",
  "Evo2-1B-Base",
  "Evo2-7B-Base",
  "Evo2-7B",
  "GENERator-1B",
  "GENERator-3B",
  "GENERator-v2-1B",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_mean",
  "z_max",
  "z_std"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 4,
   "min_samples_leaf": 50,
   "l2_regularization": 0.1
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": false
 }
}
```

**A.2 合法编辑操作**

- 证据：`set_evidence` / `add_evidence` / `remove_evidence`
- 预处理：`set_preprocess`（key ∈ {standardize, rank_transform, clip}）
- 派生特征：`set_derived`
- 模型：`set_model`（整体替换 type+params）
- 决策：`set_decision`（key ∈ {threshold, threshold_mode, class_weight, calibrate}）
- 加权和：`set_weight` / `set_param`（仅 weighted_sum）

所有操作应用后都会经过 `validate_harness` 归一化与边界检查；非法或与父代完全相同的候选被拒绝并记录原因。

## 附录 B　复现命令

```bash
# 1) 环境（Python 3.10+；评测仅需 CPU）
pip install -r requirements.txt

# 2) 数据（仓库已包含 clinvar_coding.parquet；也可从 ModelScope 下载）
# https://www.modelscope.cn/datasets/HuggingFaceBio/clinvar-vep

# 3) 专家基线与单工具统计
python scripts/run_baselines.py
python tests/test_runtime.py

# 4) 本地小模型对照（Ollama，默认 Qwen3.5:4B）
python scripts/run_rsi.py --method full --seed 0 --gens 10 --n-candidates 2
python scripts/run_extra.py

# 5) API 强模型主实验（凭据只通过环境变量传入，不写入仓库）
export AGNES_BASE_URL="https://<your-endpoint>/v1"
export AGNES_API_KEY="<your-key>"
export AGNES_MODEL="agnes-3.0-flash"
python scripts/run_agnes.py --out-dir results/runs_agnes --seeds 0 1 2 3 4 \
    --methods full full_agg score_only random oneshot --gens 10 --n-candidates 2 --workers 5

# 6) 汇总分析、模型对比与图
python scripts/analyze_results.py --runs-dir results/runs --out-prefix summary
python scripts/analyze_results.py --runs-dir results/runs_agnes --out-prefix summary_agnes
python scripts/compare_models.py
python scripts/make_figures.py
```

## 附录 C　各方法最优 harness 配置（按模型）

**Agnes-3.0-Flash（5 seeds） · full · full_s4**（dev 0.9291 / test 0.9271，gradient_boosting，15 个证据）
```json
{
 "evidence": [
  "CADD",
  "phyloP-100v",
  "phyloP-241m",
  "phastCons-100v",
  "GPN-MSA",
  "NT",
  "NT-v2",
  "HyenaDNA",
  "Evo2-1B-Base",
  "Evo2-7B-Base",
  "Evo2-7B",
  "GENERator-1B",
  "GENERator-3B",
  "GENERator-v2-1B",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_mean",
  "z_max",
  "z_std"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 4,
   "min_samples_leaf": 50,
   "l2_regularization": 0.1
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Agnes-3.0-Flash（5 seeds） · full_agg · full_agg_s3**（dev 0.9292 / test 0.9264，random_forest，12 个证据）
```json
{
 "evidence": [
  "CADD",
  "phyloP-100v",
  "phyloP-241m",
  "phastCons-100v",
  "GPN-MSA",
  "Evo2-1B-Base",
  "Evo2-7B-Base",
  "Evo2-7B",
  "GENERator-1B",
  "GENERator-3B",
  "GENERator-v2-1B",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_max",
  "z_mean",
  "z_std",
  "rank_mean",
  "vote_pos_1"
 ],
 "model": {
  "type": "random_forest",
  "params": {
   "n_estimators": 300,
   "max_depth": 12,
   "min_samples_leaf": 10
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Agnes-3.0-Flash（5 seeds） · score_only · score_only_s0**（dev 0.9287 / test 0.9257，gradient_boosting，8 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "Evo2-7B-Base",
  "GENERator-v2-3B",
  "phyloP-241m",
  "Evo2-7B",
  "GENERator-v2-1B",
  "NT-v2"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_mean",
  "z_max",
  "z_top3",
  "z_std",
  "rank_mean"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 4,
   "min_samples_leaf": 30,
   "l2_regularization": 1.0
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Agnes-3.0-Flash（5 seeds） · oneshot · oneshot_s0**（dev 0.9256 / test 0.9249，gradient_boosting，5 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "GENERator-v2-3B",
  "phyloP-241m",
  "phastCons-100v"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_top3",
  "vote_pos_1"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 200,
   "learning_rate": 0.08,
   "max_depth": 4,
   "min_samples_leaf": 40,
   "l2_regularization": 0.0
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Qwen3.5-4B（3 seeds） · full · full_s0**（dev 0.9284 / test 0.9267，gradient_boosting，6 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "GENERator-v2-3B",
  "phyloP-100v",
  "phyloP-241m",
  "Evo2-7B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 200,
   "learning_rate": 0.05,
   "max_depth": 6,
   "min_samples_leaf": 30,
   "l2_regularization": 0.1
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Qwen3.5-4B（3 seeds） · full_agg · full_agg_s2**（dev 0.9260 / test 0.9240，gradient_boosting，5 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "Evo2-7B",
  "phyloP-100v",
  "phyloP-241m"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": [
   0.05,
   0.95
  ]
 },
 "derived": [
  "z_max",
  "vote_pos_1"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 400,
   "learning_rate": 0.03,
   "max_depth": 8,
   "min_samples_leaf": 5,
   "l2_regularization": 0.001
  }
 },
 "decision": {
  "threshold": 0.48,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Qwen3.5-4B（3 seeds） · score_only · score_only_s0**（dev 0.9289 / test 0.9264，mlp，7 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "phyloP-100v",
  "phastCons-100v",
  "Evo2-7B-Base",
  "GENERator-v2-3B",
  "phyloP-241m"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_max",
  "z_mean",
  "z_std",
  "vote_pos_2"
 ],
 "model": {
  "type": "mlp",
  "params": {
   "hidden": [
    128,
    64
   ],
   "alpha": 0.0005,
   "max_iter": 300
  }
 },
 "decision": {
  "threshold": 0.45,
  "threshold_mode": "tune",
  "class_weight": "balanced",
  "calibrate": true
 }
}
```

**Qwen3.5-4B（3 seeds） · oneshot · oneshot_s1**（dev 0.9152 / test 0.9158，gradient_boosting，2 个证据）
```json
{
 "evidence": [
  "CADD",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 200,
   "learning_rate": 0.08,
   "max_depth": 6,
   "min_samples_leaf": 30,
   "l2_regularization": 0.01
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Agnes-3.0-Flash（5 seeds） · random · random_s1**（dev 0.9204 / test 0.9192，ensemble，4 个证据）
```json
{
 "evidence": [
  "CADD",
  "phyloP-241m",
  "Evo2-1B-Base",
  "GENERator-v2-1B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_top3"
 ],
 "model": {
  "type": "ensemble",
  "params": {
   "member_a": "logistic",
   "member_b": "gradient_boosting",
   "weight_a": 0.5,
   "C": 1.0,
   "max_iter": 200,
   "learning_rate": 0.08,
   "max_depth": 4
  }
 },
 "decision": {
  "threshold": 0.537,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```

**Qwen3.5-4B（3 seeds） · random · random_s1**（dev 0.9204 / test 0.9192，ensemble，4 个证据）
```json
{
 "evidence": [
  "CADD",
  "phyloP-241m",
  "Evo2-1B-Base",
  "GENERator-v2-1B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_top3"
 ],
 "model": {
  "type": "ensemble",
  "params": {
   "member_a": "logistic",
   "member_b": "gradient_boosting",
   "weight_a": 0.5,
   "C": 1.0,
   "max_iter": 200,
   "learning_rate": 0.08,
   "max_depth": 4
  }
 },
 "decision": {
  "threshold": 0.537,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": false
 }
}
```
