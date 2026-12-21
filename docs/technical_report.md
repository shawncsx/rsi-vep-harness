# 面向基因组变异致病性判读的 Harness 级最小 RSI 闭环：设计、实现与实证

**课程：深度学习（期末大作业·最小闭环实验技术报告）**

**姓名：陈朔翔　　学院：深圳大学人工智能学院　　专业：人工智能**

**代码仓库：https://github.com/shawncsx/rsi-vep-harness**

---

## 摘要

本报告设计并实现了一个与基因组基础模型研究方向相结合的**最小递归自我改进（RSI）闭环系统 RSI-VEP**。系统的优化对象不是模型权重，而是变异致病性判读 agent 的**循证决策 harness**：包括从 15 个变异效应打分器（CADD、phyloP/phastCons、GPN-MSA、NT/NT-v2、HyenaDNA、Evo2 系列、GENERator 系列）中选择证据、预处理、构造跨工具一致性特征、选择融合模型与决策阈值策略。反馈信号完全来自外部真值——ClinVar 编码区高置信标签的固定 dev 集（macro-F1 与失败样本）；一个本地部署的开源 LLM（Qwen3.5-4B，经 Ollama 量化推理）作为变异算子，阅读诊断信息后输出结构化编辑操作；系统以精英归档保存历代 harness，并在封存的独立测试集上只评测一次。

在 39,473 个编码区 ClinVar SNV（dev_fit 20,723 / dev_eval 6,908 / sealed test 11,842）上，种子 harness（仅用 CADD 单阈值，dev macro-F1 = 0.8973，test = 0.8961）经 10 代自主迭代后，完整 RSI（逐样本失败反馈）在 3 个随机种子下将 dev macro-F1 提升到 **0.9252±0.0023**，封存 test 为 **0.9249±0.0018**（相对种子 +0.0287；配对 bootstrap Δ=+0.0306，95%CI [+0.0260, +0.0353]），dev–test 差距仅 0.0003±0.0011，未见明显过拟合；三个种子均收敛到以梯度提升（HGB）为核心的融合 harness，并稳定剔除退化/弱信号工具（HyenaDNA、NT、NT-v2 在 LLM 归档精英中的使用率均为 0）。消融表明：三种基于 LLM 的闭环（full 0.9249、full_agg 0.9234、score_only 0.9237 test）都明显优于随机合法变异（0.9128）与单轮无迭代提议（0.9069），但三种反馈表示之间的均值差异仅 0.001–0.0015，在 3 seeds 下不足以区分；反馈的粒度与形式主要改变搜索路径（full 早期上升最快、full_agg 平滑持续到第 10 代），并不改变最终性能上限。与人工专家基线相比，最优 full harness 的 test macro-F1（0.9267）与梯度提升（0.9276，p=0.43）及带派生特征逻辑回归（0.9266，p=0.97）无显著差异，略低于 MLP（0.9293，Δ=-0.0026，p=0.045）；在留出染色体测试中三者依然基本持平（full 0.9303 vs HGB 0.9317、MLP 0.9316）。这些结果表明：在极小本地算力下，L1 harness 级 RSI 能以无人类逐轮干预的方式达到接近专家基线的性能，并学到可解释、可迁移的证据选择结构；但其上限受限于结构化搜索空间表达力、4B 提案模型能力、验证器信号与统计功效。报告最后如实讨论了上述局限及安全边界。

**关键词**：递归自我改进；Harness 优化；LLM Agent；变异效应预测；基因组基础模型；ClinVar；可复现实验

---

## 1 引言与问题定位

### 1.1 从综述到可执行的最小闭环

《递归自我改进（RSI）》综述报告把 RSI 系统按递归深度分为四层：L0 仅做推理时修正；L1 修改自身可复用的 harness（提示词、规则、工作流、工具策略、决策框架）；L2 进一步修改改进器自身；L3 开放协同演化。综述同时指出，当前最现实、最可审计的落地点是 **L1 harness 级 RSI**：它不依赖昂贵的权重自编辑，能够在现有 LLM 之上运行，并且每次修改都可被 diff、验证、归档与回滚。然而综述也识别出三个核心疑点，需要通过受控实验回答，而不是停留在概念论证：

1. **闭环是否真的闭合**：在没有人类逐轮写规则的情况下，LLM 能否仅凭任务反馈持续提出有效的 harness 修改，并在真实任务上产生可重复的增益？
2. **反馈信号的质量与形式**：失败样本的逐样本明细（full）、聚合错误统计（full_agg）、仅标量指标（score_only）与无 LLM 的随机变异（random），哪一种真正驱动改进？更多反馈是否等于更好反馈？
3. **验证与泛化**：在有限的 dev 集上做十代搜索，增益是否只是验证集过拟合？封存 test 与留出染色体能否区分"真改进"与"记忆验证集"？
4. **能力边界**：一个只有 40 亿参数、本地量化部署的提案模型，能把 harness 改到什么程度？与人工专家基线、单轮 LLM 提议相比差距如何？

### 1.2 与自身研究方向的结合

笔者的研究方向为基因组基础模型与微生物组序列建模，关注 Evo/Evo 2、Genos/Genos-m、NTv3 等模型在下游功能预测与变异效应预测中的表现与使用方法。ClinVar 变异致病性判读是基因组基础模型最具应用价值的评测场景之一：一方面，GPN-MSA、Evo 2、GENERator 等模型都发布了零样本变异效应打分，如 HuggingFaceBio/clinvar-vep 数据集即汇集了 15 个此类打分器在 39,473 个编码区 ClinVar 变异上的预测；另一方面，临床解读并非"选一个最强模型"这么简单——不同打分器的量纲、方向、噪声、对不同变异类型的敏感度不同，且与 CADD、phyloP 等经典注释存在互补或冗余。

因此，本实验把"如何让一个变异判读 agent 选择证据、校准分数、融合多模型并做出决策"本身作为可被 RSI 优化的 **harness**。这既贴合课程对"优化模型自身参数或智能体 Harness"的要求，也直接回应了基因组基础模型落地时的一个真实问题：**当手头有十几个异质打分器时，agent 的运行框架应当如何自我改进，才能选对、用好并校准这些证据？**

### 1.3 贡献与报告结构

本实验的贡献可概括为四点：

- **系统设计**：提出并实现了一个语法约束、可校验、可 diff、可复现的 harness 表示与执行器，以及"LLM 诊断 → 结构化编辑 → 外部验证 → 精英归档"的完整 L1 RSI 闭环（第 3、4 节）。
- **真实任务实证**：在公开 ClinVar-VEP 基准上进行了 3 seeds × 10 代 × 4 种反馈/搜索条件的受控实验，报告主结果、学习曲线、配对 bootstrap 检验与染色体留出检验（第 5 节）。
- **机制分析**：量化归档精英的证据使用规律与模型选择偏好，展示系统如何自主发现并丢弃退化工具、收敛到一致的可解释组合，并通过轨迹案例说明失败反馈如何被诊断与利用（第 5.3、5.4 节）。
- **诚实的局限与失败分析**：记录非法编辑、静默无效编辑、反馈表示导致的性能差异、与专家基线的差距及统计功效限制，讨论其方法论与 RSI 研究启示（第 5.6、6 节）。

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
| dev_eval | 6,908 | 56.35% | RSI 循环的反馈与选择集；所有候选在此打分 |
| test（封存） | 11,842 | 56.34% | 全程不参与任何选择；仅对最终产物评测一次 |

候选 harness 的 `fit(dev_fit, y)` 与 `predict(dev_eval)` 严格分离：阈值、标准化参数、分位点、模型权重都只能在 dev_fit 上估计；dev_eval 的标签只用于计算标量反馈与抽样失败案例，不进入任何拟合过程。这一协议排除了"在验证集上训练"的低级泄漏，但仍存在"用验证集做十代模型选择"的选择偏倚，因此需要封存 test 与后续统计检验来度量。

此外，考虑到同基因不同位点可能同时落入不同子集，我们补充了一项**染色体留出检验**：以整条染色体 5、6、12、17、20、22 为未见测试域（9,250 条），其余 30,223 条用于训练与拟合，比较种子、最优 harness 与专家基线在未见染色体上的表现（见第 5.5 节）。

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

### 4.3 变异算子：本地 LLM 的结构化诊断与编辑

变异算子由本地部署的 **Qwen3.5-4B**（经 Ollama 量化推理，约 66 tok/s 解码）担任。每代流程如下：

1. **父代采样**：从归档中采样一个父代 harness——60% 概率选当前归档最优，40% 从 top-4 中随机选择（保留探索）；
2. **构造提示词**：系统提示说明任务与输出 JSON 契约；用户提示包含（a）当前 harness 的规范 JSON；（b）dev_eval 指标与错误数；（c）按 mode 提供的反馈（见 4.4）；（d）15 个工具的简短语义与训练集统计表（均值/标准差/5%/95% 分位）；（e）10 个派生特征、8 种模型及参数范围、所有合法编辑 op 的说明；（f）归档当前最优分数。提示词约 2–3 千 token，包含足够上下文让模型识别退化工具（例如 HyenaDNA 的标准差比其它工具小 7 个数量级）；
3. **输出与解析**：要求 LLM 在 JSON 模式（Ollama `format="json"`，temperature=0.25，固定 seed）下输出 `{"diagnosis": "...", "candidates": [{"hypothesis": "...", "ops": [...]}, ...]}`；每代请求 2 个候选；每个候选的 ops 依次应用并校验，非法或与父代相同的候选被丢弃；若首次输出没有产生任何合法候选，将错误信息附回提示词重试一次；
4. **评估与入档**：每个合法候选在 dev_fit 上拟合、在 dev_eval 上评测；结果按 macro-F1 入档（去重、保留 top-16）；若优于当前最优则更新 best；
5. **日志与留痕**：逐代记录 `log_*.jsonl`（每个候选的 ops、diff、指标、配置）、`llm_raw/`（原始响应、解析错误、诊断文本）、`archive_*.json`、`run_*.json`；循环结束后，最优 harness 在 dev_fit+dev_eval 上重新拟合，并在封存 test 上评测一次。

提示词中刻意不加入"应该剔除 HyenaDNA"或"用随机森林"等人工答案，只提供与真实 agent 相同的可观测统计量（训练集均值/标准差等）与工具语义。原始提示词模板见 `src/rsi_vep/proposer.py`，全部候选与模型响应见仓库 `results/runs/`。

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

代码仓库结构如下：

```
rsi-vep-harness/
├── data/                      # clinvar_coding.parquet + splits.json + 数据集说明
├── src/rsi_vep/
│   ├── schema.py              # harness 定义、校验、编辑算子、随机变异、种子 harness
│   ├── runtime.py             # 确定性执行器（预处理、派生特征、模型、校准、阈值）
│   ├── evaluator.py           # 拟合-评测协议与逐样本记录
│   ├── metrics.py             # 指标与 bootstrap 置信区间
│   ├── data.py                # 数据加载与固定分层划分
│   ├── llm.py                 # Ollama 客户端（JSON 模式、种子、用量统计）
│   ├── proposer.py            # 提示词构造、失败样本格式化、输出解析与重试
│   ├── archive.py             # 精英归档与父代采样
│   └── loop.py                # RSI 主循环、one-shot 基线、封存 test 评估
├── scripts/                   # run_baselines / run_rsi / run_extra / analyze_results / make_figures
├── tests/test_runtime.py      # 10 项单元测试（schema、编辑、运行时、可复现性）
├── results/                   # 所有原始运行日志、归档、LLM 原始输出与汇总
├── docs/                      # 技术报告与图
└── README.md
```

依赖仅包括 numpy/pandas/pyarrow/scikit-learn/scipy/matplotlib/requests 与本地 Ollama 服务；评测全程 CPU 可跑（仅提案阶段需要 LLM）。单元测试 `python tests/test_runtime.py` 10 项全部通过。由于 Qwen3.5-4B 经 4-bit 量化并在不同硬件上推理，LLM 输出可能有个别差异；但所有随机种子、温度、原始响应与候选配置均已落盘，表 2 的每个数字都可以从仓库 `results/runs/` 中复算。

---

## 5 实验结果与分析

### 5.1 总体表现：从单工具种子到接近专家基线

表 3 汇总了所有条件在固定 dev_eval 与封存 test 上的表现，图 2 给出逐代最优曲线，图 3 给出 test 上各方法的分布与置信区间。

**表 3　主结果（3 seeds；均值±标准差；封存 test 仅评测一次）**

| 方法 | seeds | Dev macro-F1 | Test macro-F1 | Test AUROC | Test 相对 seed | 候选合法率 |
|---|---:|---|---|---:|---:|---:|
| 种子 harness（CADD>3.0） | 1 | 0.8973 | 0.8961 | 0.9606 | — | — |
| Full RSI（指标+逐样本失败样本） | 3 | 0.9252±0.0023 | 0.9249±0.0018 | 0.9771 | +0.0287 | 95.7% |
| Full-agg（指标+失败聚合统计） | 3 | 0.9250±0.0013 | 0.9234±0.0012 | 0.9768 | +0.0273 | 100.0% |
| Score-only（仅标量指标） | 3 | 0.9254±0.0025 | 0.9237±0.0022 | 0.9764 | +0.0276 | 100.0% |
| Random（无 LLM 随机合法编辑） | 3 | 0.9142±0.0052 | 0.9128±0.0075 | 0.9684 | +0.0167 | 93.3% |
| One-shot（单轮 LLM 提议） | 3 | 0.9100±0.0037 | 0.9069±0.0063 | 0.9637 | +0.0108 | 88.9% |
| 专家：LR（标准化，15 工具） | 1 | 0.9196 | 0.9220 | 0.9761 | — | — |
| 专家：LR（+派生特征） | 1 | 0.9242 | 0.9266 | 0.9771 | — | — |
| 专家：随机森林 | 1 | 0.9274 | 0.9265 | 0.9776 | — | — |
| 专家：梯度提升（HGB） | 1 | 0.9281 | 0.9276 | 0.9788 | — | — |
| 专家：LR+HGB 集成 | 1 | 0.9262 | 0.9268 | 0.9784 | — | — |
| 专家：MLP（标准化） | 1 | 0.9279 | 0.9293 | 0.9789 | — | — |

完整 RSI（full）在 3 个种子下把 dev macro-F1 从种子 0.8973 提升到 **0.9252±0.0023**（单次 0.9284 / 0.9245 / 0.9228），把封存 test 从 0.8961 提升到 **0.9249±0.0018**（0.9267 / 0.9255 / 0.9225），提升幅度 +0.027–0.031；AUROC 从 0.9606 升至 0.9771。配对 bootstrap 检验（表 4）显示，最优 full harness 相对种子 test 提升 Δ=+0.0306，95%CI [+0.0260, +0.0353]，p<0.001。三个种子的 dev–test gap 仅 0.0003±0.0011，没有出现“dev 涨、test 跌”的过拟合迹象（更细的检查见 5.4）。

与人工专家基线相比（表 3、表 4）：最优 full harness（test 0.9267）与专家梯度提升（0.9276；Δ=-0.0010，95%CI [-0.0032, +0.0013]，p=0.426）和带派生特征的逻辑回归（0.9266；p=0.969）在统计上不可区分，显著优于标准化逻辑回归（0.9220；Δ=+0.0047，p=0.0013）；但略低于最优的专家 MLP（0.9293；Δ=-0.0026，95%CI [-0.0051, -0.0001]，p=0.045）。换句话说，一个仅 4B 参数的本地模型驱动 10 代 harness 自我修改，已经把性能推到与人工设计强基线同一水平线，但没有稳定超越专家调参的最优模型。

![图 1　RSI-VEP 系统架构与迭代闭环](figures/fig1_system.png)

### 5.2 消融：迭代与 LLM 诊断是主要收益来源，反馈表示改变搜索路径

**三种 LLM 反馈条件之间**：full（test 0.9249±0.0018）、full_agg（0.9234±0.0012）与 score_only（0.9237±0.0022）的均值差距仅 0.0012–0.0015，小于各自跨种子标准差；在 3 seeds 下无法得出“逐样本失败反馈优于标量反馈”的结论。表 4 中“full 最优 vs full_agg 最优”的 Δ=+0.0027（p=0.017）与“full 最优 vs score_only 最优”的 Δ=+0.0003（p=0.792）都是**在各自种子上挑最优后再比较**的结果，存在赢家诅咒（winner's curse），不能外推为方法级优劣。

**与随机搜索相比**：无 LLM 的随机合法编辑（random）从种子 0.8973 提升到 dev 0.9142±0.0052 / test 0.9128±0.0075——这说明在结构良好的 DSL 中盲目变异也能取得部分改进（尤其偶然把模型切到 ensemble/单阈值），但显著低于所有 LLM 条件（full 最优 vs random 最优 Δ=+0.0075，p<0.001）。从证据使用统计（5.3 节、图 4）可看出本质差异：random 归档精英中 GPN-MSA 与 Evo2-7B 的使用率为 **0**，它从未发现这两个关键现代基因组模型，而 LLM 条件对二者的使用率为 47%–79%。

**与单轮 LLM 提议相比**：one-shot 从种子出发只调用一次 LLM（生成 6 个候选取 dev 最优），仅达到 dev 0.9100±0.0037 / test 0.9069±0.0063（相对种子 +0.0108），显著低于完整 multi-gen RSI（full 最优 vs one-shot 最优 Δ=+0.0109，p<0.001）。原因直观可见：单轮提议通常只做 1–2 处小修改（平均仅选 1.33 个证据、多为单个工具阈值/简单模型），而迭代闭环经过多代累积，平均选出 5.3–5.7 个互补工具并配合合适的预处理与非线性融合器。**迭代本身是主要收益来源**。

**反馈形式改变轨迹而非终点**（图 2）：full 在早期上升最快（第 2 代 3 seeds 均值 0.9188，full_s0 更在第 2 代即达 0.9284），之后基本饱和（full 平均在第 5 代达到平台 0.9252）；full_agg 的聚合失败统计让模型稳步改进，均值直到第 10 代才达到 0.9250（最优单次出现在第 9–10 代）；score_only 前两代较慢，第 3–8 代追赶至 0.9254。这一“殊途同归”提示：在信息充分的 15 维统计表 + 标量指标下，4B 模型已足以识别“需要多工具、需要标准化/分位变换、需要非线性模型”这类高层改进；失败样本明细或聚合统计更多是提供方向性提示（例如指出某工具的 FN/FP 偏移），而非最终性能的决定因素。逐样本明细（full）的价值在 full_s0 的早期诊断中体现得最明显（见 5.3 轨迹），但其噪声与上下文成本也更高。

**候选合法率与失败模式**：full 的 46 个候选有 44 个通过校验/去重（95.7%，2 个为与归档重复），full_agg 39/39（100%），score_only 44/44（100%），random 56/60（93.3%，4 个重复），one-shot 16/18（88.9%）。在本实验最终版本中未出现 schema/运行时错误；被拒绝的候选全部是重复配置。开发早期曾发现 ensemble+calibrate 组合的实现缺陷导致候选运行时报错，修复后重跑了全部正式实验，这也说明 RSI 系统的变异空间必须配套充分的单元测试与运行时校验。

**表 4　配对 bootstrap 检验（封存 test，n=11,842，3000 次重采样）**

| 比较（封存 test，n=11,842） | Δmacro-F1 | 95% CI | 双侧 p |
|---|---:|---|---:|
| Full 最优 vs 种子 harness | +0.0306 | [+0.0260, +0.0353] | 0 |
| Full 最优 vs 专家 HGB | -0.0010 | [-0.0032, +0.0013] | 0.426 |
| Full 最优 vs 专家 MLP | -0.0026 | [-0.0051, -0.0001] | 0.0453 |
| Full 最优 vs 专家 LR | +0.0047 | [+0.0018, +0.0078] | 0.00133 |
| Full 最优 vs 专家 LR(+派生) | +0.0000 | [-0.0026, +0.0029] | 0.969 |
| Full 最优 vs Full-agg 最优 | +0.0027 | [+0.0005, +0.0050] | 0.0173 |
| Full 最优 vs Score-only 最优 | +0.0003 | [-0.0020, +0.0027] | 0.792 |
| Full 最优 vs Random 最优 | +0.0075 | [+0.0042, +0.0111] | 0 |
| Full 最优 vs One-shot 最优 | +0.0109 | [+0.0073, +0.0146] | 0 |

![图 2　不同反馈机制下的 dev 最优学习曲线（3 seeds 均值±标准差）](figures/fig2_learning_curves.png)

![图 3　封存 test 上各方法 macro-F1（柱=均值/单次；误差棒=种子范围或 95% bootstrap CI）](figures/fig3_test_comparison.png)

### 5.3 它学到了什么：可解释的证据组合与协同修改

图 4 与表 5 统计了每个条件归档精英中包含各证据工具的比例。LLM 条件呈现高度一致的选择规律：

- **必选核心**：CADD 出现在几乎所有 LLM 精英中（full 100%、score_only 100%、full_agg 98%），GPN-MSA（78%–81%）与 phyloP-100v（66%–73%）紧随其后；三者构成了跨越经典注释、多物种比对 LM 与保守性打分的稳定核心。
- **重要互补**：Evo2-7B（full 66%、full_agg 48%、score_only 47%）与 GENERator-v2-3B（full 43%、full_agg 36%、score_only 87%）作为基因组基础模型零样本证据被大量保留；phastCons-100v、phyloP-241m 与 Evo2-7B-Base 视 seed 与反馈形式提供边际补充。三个 full 种子的最优配置中均包含 CADD、GPN-MSA、phyloP-100v 与 HGB，具体互补工具略有差异（s0：GENERator-v2-3B、phyloP-241m、Evo2-7B；s1：Evo2-7B、phyloP-241m、phastCons-100v；s2：GENERator-v2-3B、phastCons-100v），说明核心结构稳健、边缘选择存在等价替代。
- **自主剔除坏工具**：HyenaDNA、NT、NT-v2 以及 Evo2-1B-Base、GENERator-1B/3B、GENERator-v2-1B 在 LLM 归档精英中的使用率几乎全部为 0；尤其是标准差仅约 2×10⁻⁶ 的 HyenaDNA 与 AUROC 仅 0.58/0.67 的 NT/NT-v2 被彻底丢弃。相反，random 条件因为无法评估工具语义，偶尔纳入 Evo2-1B-Base（23%）却从未选中 GPN-MSA/Evo2-7B。
- **模型与预处理的协同进化**：full 归档精英中梯度提升占 23/47、随机森林 7/47、加权和 8/47、单阈值 6/47、逻辑回归 2/47、MLP 1/47；score_only 中随机森林 11、HGB 10、LR 10、ensemble 4；random 则以 ensemble（20/48）和单阈值（16/48）为主且预处理大量保持 raw。LLM 的编辑往往同时改动证据、预处理与模型族（例如“加入 GPN-MSA/Evo2-7B + standardize + 切换 HGB”），这种多组件协同是局部随机变异难以做到的。

**表 5　归档精英中各证据工具的使用率（仅列至少在一个条件中 ≥8% 的工具）**

| 证据工具 | full | full_agg | score_only | random |
|---|---:|---:|---:|---:|
| CADD | 1.00 | 0.98 | 1.00 | 1.00 |
| GPN-MSA | 0.79 | 0.81 | 0.78 | 0.00 |
| phyloP-100v | 0.66 | 0.69 | 0.73 | 0.02 |
| Evo2-7B | 0.66 | 0.48 | 0.47 | 0.00 |
| GENERator-v2-3B | 0.43 | 0.36 | 0.87 | 0.15 |
| phyloP-241m | 0.28 | 0.26 | 0.11 | 0.31 |
| phastCons-100v | 0.23 | 0.12 | 0.51 | 0.00 |
| Evo2-1B-Base | 0.00 | 0.00 | 0.00 | 0.23 |
| Evo2-7B-Base | 0.00 | 0.00 | 0.33 | 0.00 |
| GENERator-3B | 0.00 | 0.00 | 0.02 | 0.19 |

![图 4　归档精英的证据工具使用率（★=最优 full harness 最终选中的工具）](figures/fig4_evidence_selection.png)

**轨迹案例（full_s0）**：表 6 列出 full_s0 的早期关键候选与假设。第 1 代的 LLM 诊断写道：“*失败样本显示 CADD 在低分段漏报严重（FN），高分段误报较多（FP），表明单工具决策对复杂变异特征捕捉不足且阈值未针对多源证据优化*”；它提出的候选之一尝试加权和（0.7041，较差），另一个尝试“标准化 + MLP + 一致性特征”（0.9079）。第 2 代基于失败反馈提出：“*引入高信息量的保守性序列模型（phyloP/Evo2）并标准化数据，以解决量纲差异和非线性交互问题*”，得到 `evidence={CADD, GPN-MSA, phyloP-100v, phyloP-241m, Evo2-7B, GENERator-v2-3B} + standardize + HGB`，dev 一举达到 0.9284。此后第 3–10 代围绕阈值 tune、秩变换、isotonic 校准、派生特征 z_max/vote_pos_2 等继续探索（0.918–0.9281），但均未超过第 2 代——包括一个值得注意的“阈值/校准修复”类候选（g2-c1，0.3039）说明 LLM 的局部假设并非总能奏效；系统依靠归档保留了好候选没有被后续失败拖累。

**表 6　full_s0 关键迭代轨迹（dev_eval）**

| 代 | 候选 | 父代 | dev F1 | 配置 diff | LLM 假设（节选） |
|---:|---|---|---:|---|---|
| 1 | g1-c0 | g0-seed | 0.7041 | evidence+GPN-MSA,GENERator-v2-3B; model:single_threshold→weighted_sum | 引入高区分度的语言模型证据并采用线性加权融合，以弥补单工具在复杂变异上的表达能力不足。 |
| 1 | g1-c1 | g0-seed | 0.9079 | preprocess:standardize=True; derived:z_max,z_mean,vote_pos_2; model:sing… | 将异构证据统一为标准化 z-score 并构造一致性特征，配合非线性模型（MLP）以学习复杂的证据交互关系。 |
| 2 | g2-c0 | g1-c0 | 0.9284 | evidence+phyloP-100v,phyloP-241m,Evo2-7B; preprocess:standardize=True; m… | 引入高信息量的保守性序列模型（phyloP/Evo2）并标准化数据，以解决量纲差异和非线性交互问题 |
| 2 | g2-c1 | g1-c0 | 0.3039 | derived:z_max,vote_pos_2; decision:threshold_mode=tune,calibrate=True | 通过概率校准和阈值自适应优化，纠正模型对 Benign 类的过度自信（高 FP） |
| 3 | g3-c0 | g2-c0 | 0.9275 | derived:z_max,z_mean; decision:threshold_mode=tune | 通过启用阈值自动搜索（tune）和添加派生特征（z_max, z_mean），让模型在训练集上寻找针对宏观 F1 最… |
| 5 | g5-c0 | g2-c0 | 0.9269 | derived:z_max,vote_pos_2; model:gradient_boosting→gradient_boosting; dec… | 通过引入派生特征（如最大 z-score）增强模型对极端高置信度变异特征的敏感度，并调整阈值以平衡召回率。 |
| 6 | g6-c0 | g5-c0 | 0.9207 | decision:threshold=0.65,threshold_mode=fixed,calibrate=True | 通过启用概率校准（isotonic）解决模型输出分布偏差，并显式设置更严格的致病阈值以过滤假阳性，同时保留所有证据工… |
| 7 | g7-c0 | g5-c0 | 0.9281 | preprocess:rank_transform=True; decision:threshold_mode=fixed,class_weig… | 当前模型对高置信度证据（z>2）的依赖不足，且存在类别不平衡导致的阈值偏移。通过启用 rank_transform … |
| 9 | g9-c1 | g5-c0 | 0.9275 | preprocess:rank_transform=True; model:gradient_boosting→random_forest; d… | 引入秩变换预处理以消除量纲差异，并替换为随机森林模型以增强对非线性交互特征（如 z_max 与 vote_pos_2… |
| 10 | g10-c0 | g2-c0 | 0.9278 | derived:z_max,z_mean,vote_pos_2; model:gradient_boosting→gradient_boosti… | 引入基于训练集统计分布的标准化派生特征（z-score），以消除不同工具间量纲和尺度的差异，提升梯度提升树对非线性交… |
| 10 | g10-c1 | g2-c0 | 0.9279 | decision:threshold_mode=tune,calibrate=True | 采用概率校准（Isotonic Regression）修正模型输出的概率分布，解决当前高置信度预测（如 FP 样本中… |

### 5.4 泛化检查：dev–test 一致性与留出染色体

所有条件的 dev–test gap 都接近 0：full 为 0.0003±0.0011，full_agg 0.0016±0.0004，score_only 0.0017±0.0009，random 0.0014±0.0033，one-shot 0.0031±0.0026。考虑到 dev_eval 仅 6,908 条，这样的差距不足以单独排除小规模选择过拟合，但至少没有出现明显恶化。

更强的检查是**染色体留出**：训练/拟合仅用其余 30,223 条，测试用完全未见的 6 条染色体（9,250 条）。表 7 显示：种子 0.8997；full 最优 0.9303（AUROC 0.9788）；score_only 最优 0.9306；random 最优 0.9207；专家 LR 0.9232、HGB 0.9317、MLP 0.9316。留出染色体上的绝对分数略高于随机划分 test（约 +0.004），排序与结论完全一致：full harness 稳定优于种子与随机/单轮基线，并与专家 HGB/MLP 基本持平（差 0.0013–0.0014），没有出现“只在 dev 所在染色体上有效”的现象。不过这些留出染色体仍来自同一 ClinVar 数据源与同一批预计算打分，不能替代跨人群、跨基因家族或非编码区的外部验证。

**表 7　染色体留出测试（chr 5/6/12/17/20/22，n=9,250）**

| 方法 | 留出染色体 macro-F1 | AUROC | Accuracy |
|---|---:|---:|---:|
| 种子 harness | 0.8997 | 0.9607 | 0.9000 |
| Full 最优 | 0.9303 | 0.9788 | 0.9309 |
| Score-only 最优 | 0.9306 | 0.9799 | 0.9313 |
| Random 最优 | 0.9207 | 0.9751 | 0.9214 |
| 专家 LR | 0.9232 | 0.9772 | 0.9237 |
| 专家 HGB | 0.9317 | 0.9801 | 0.9322 |
| 专家 MLP | 0.9316 | 0.9804 | 0.9321 |

### 5.5 失败分析与统计功效讨论

**错误结构**：full_s0 在封存 test 上 TP=6250、TN=4738、FP=431、FN=423（准确率 0.9279，854 个错误），正负类错误基本均衡；full_agg_s2 为 FP=466、FN=419（错误 885）；score_only_s0 为 FP=475、FN=381（错误 856），偏向更高的召回。三者的错误集合高度重叠（都集中在标签边界与多工具冲突的变异），但在 FN/FP 平衡上略有差异，说明不同反馈形式诱导出的决策边界偏置不同（full_agg/score_only 更倾向平衡类别，full_s0 的固定 0.5 阈值则较保守）。

**平台期与停止问题**：full 平均第 5 代达到平台，full_s0 第 2 代即达最优、其后 8 代 16 个候选无一超越；full_agg 与 score_only 的平台出现在第 8–10 代。继续迭代带来的是对 dev_eval 的更多次比较与更高的选择过拟合风险，而非真实提升。这与综述提到的“何时停止”（TRUST、序贯检验等）问题高度吻合：若在第 5 代借助简单的平台检测停止，可节省约 50% 的 LLM 调用与评测，而最终 test 分数不变。

**统计功效**：每个条件仅 3 seeds，约 40–60 个候选；0.001 量级的均值差异远小于种子间标准差（0.0013–0.0025），无法据此排序 full/full_agg/score_only。表 4 的配对检验基于单次最优 harness 在 11,842 条 test 上的预测，回答的是“这两个具体 harness 谁更好”，不能回答“哪种 RSI 方法总体更好”——后者需要更多 seeds 或每次运行独立划分 test。本报告因此不对三种 LLM 反馈形式做优劣断言，只报告观察到的轨迹差异与一致的结论（三者均显著优于随机/单轮，接近专家）。

**行为等价但配置不同的无效编辑**：例如在 `single_threshold` 模型下增删 `evidence` 不会改变任何预测（该模型只用 `params.score`）；`weighted_sum` 添加未给权重的证据也同样无效。日志中可以看到这类候选（如 full_s1 g1 的某些候选），它们能通过语法校验并进入归档去重（配置不同），却与父代预测完全相同，浪费了候选预算。未来应在归档去重时增加“预测等价”检查，并让提示词明确“当前模型只使用哪些字段”。

**LLM 诊断的可靠性**：LLM 的失败诊断文本通常具体且方向合理（如“FN 集中在 CADD 低分段”“FP 由高 GPN-MSA/CADD 驱动”“阈值未针对宏 F1 优化”），但并不保证编辑正确（如 full_s0 g2-c1 的校准+阈值调整反而降至 0.3039）。这说明诊断质量与编辑成功率之间仍有鸿沟，尤其在 4B 模型上；归档机制与外部验证器是吸收这种不可靠性的关键安全垫。

### 5.6 成本与效率

以 full 为例：平均每次运行 10.7 次 LLM 调用、约 39.4k prompt tokens + 4.7k completion tokens，纯 LLM 生成时间平均 103 s；加上执行器在 CPU 上的交叉验证/校准/模型拟合，单次 10 代运行 wall time 约 190–330 s（平均 238 s；部分运行因并行重跑存在资源竞争，wall time 偏高）。full_agg 平均 11.3 次调用、39.3k+5.5k tokens、144 s LLM 时间；score_only 平均 11.0 次调用、29.9k+4.9k tokens、127 s（提示词少了失败样本表）；random 无 LLM，3 个种子合计仅在秒–分钟级完成；one-shot 每种子仅 1 次 LLM 调用、wall time 14–40 s。按最终增益折算，full 用约 10 次调用、约 44k tokens 换来 test +0.0287（相对种子），其中几乎全部增益在前 2–5 代获得；若加入平台期停止规则，边际成本还能显著下降。

---

## 6 局限性与风险分析

### 6.1 递归层级与反馈上限

本系统是明确的 L1 实现：被修改的是 harness，提案模型（Qwen3.5-4B）与验证器（ClinVar dev_eval 标签 + macro-F1）全程固定。它不涉及权重更新、自我改写提案器或验证器，因此无法体现 L2/L3 的"改进改进器"效应。实验也印证了综述的判断：在验证器固定且任务标签存在噪声时，改进曲线会在若干代后趋于平台（详见 5.2 与 5.6），继续迭代更可能是在 dev_eval 的抽样波动上做选择，而非持续提升真实能力。要迈向更高层级的 RSI，需要解决元层评价与统计门控问题，而不是简单增加代数。

### 6.2 结构化搜索空间的表达力受限

为了可校验、可复现与低风险，harness 被限制在预设的 JSON schema 内：证据只能从 15 个给定打分器中选，模型只能从 8 个 sklearn 家族中选，派生特征只有 10 个模板。因此系统不可能发明新的特征交互、新的校准方法或新的决策结构。例如它无法构造"当 GPN-MSA 与 CADD 分歧时回退到 Evo2 与 phyloP 投票"这类条件规则，也无法学习样本级门控。这解释了为什么最优 full harness（test 0.923）没有明显超过人工精心设计的 HGB/MLP 基线（0.928–0.929）：专家基线使用了同样的特征但可调超参数空间更大，而结构化 harness 的搜索收益主要来自"选对证据、选对预处理与模型族、调对阈值策略"。更自由的代码搜索（DGM/SICA 式）可能突破这一上限，但会引入非法代码、安全与信用分配问题；两者之间的折中（例如在沙箱中允许受限代码片段或更丰富的规则 DSL）是值得探索的方向。

### 6.3 单任务、单数据划分与外推限制

全部实验只在 ClinVar 编码区 SNV 的单一固定划分上进行：39,473 条记录来自临床数据库，存在提交偏倚、标签噪声与人群/基因组分布不均；随机分层划分可能把同一基因甚至同一位点的不同变异分到 dev 与 test，虽然染色体留出检验提供了一定补充，但仍不足以证明对全新基因、非编码区、插入缺失、不同祖先人群或真实临床工作流的泛化。15 个打分本身也是预计算好的固定值，系统并未真正调用基因组基础模型在线推理，也不涉及这些模型自身的训练数据泄漏风险；在真实部署中，打分器版本、参考基因组版本、缺失值与不确定性都会更加复杂。

### 6.4 统计功效与"选择过拟合"

每个条件只有 3 个随机种子，每个种子 10 代、2 候选/代；虽然报告了 bootstrap 置信区间与配对检验，但种子数较少使方法间的小差异（例如 0.001–0.003 的 macro-F1 差）难以获得统计显著性。更重要的是，RSI 循环本身是在 dev_eval 上反复做模型选择：10 代 × 2 候选 × 3 seeds 共大量候选比较，即使 test 封存且 dev–test 差距很小，仍不能排除"在 dev_eval 上过拟合"的成分；第 5.5 节的 dev–test gap 与留出染色体结果只能作为初步证据。未来应采用在线序贯检验、e-value/多重检验控制、独立重复划分与更大力度的效应量门槛（见综述报告第 6 节）。

### 6.5 提案模型的能力与反馈表示敏感性

使用 4B 本地量化模型使实验可复现、低成本且不依赖外部 API，但也带来明显限制：其诊断文本虽然合理（常能指出"仅用单一证据""阈值未优化""尺度不一致"等），但具体编辑有时出现无效应修改（例如把模型从 `single_threshold` 切换到其他证据却不切换模型类型，预测完全不变）、参数选择保守或重复、偶发非法候选。不同反馈形式的表现差异（第 5.2 节）也可能部分反映的是小模型对长上下文与复杂表格的解析能力，而非反馈信息本身的理论价值；换用更强提案模型或让模型分步"读表—归纳—修改"可能改变结论。

### 6.6 安全性、可审计性与运行时边界

本系统通过 DSL 解释执行而非执行任意生成代码，因此没有远程代码执行或文件访问风险；候选只在内存中拟合、评测，测试集标签不传给 harness。但若扩展到自由代码或工具调用，必须引入容器级沙箱、文件系统/网络权限限制、不可篡改审计日志与回滚机制；此外 LLM 生成的诊断与假设可能包含错误归因，需要保留原始响应与配置快照以供人工复核。本实验将全部 `llm_raw` 落盘，正是为了满足可审计性。

---

## 7 结论与展望

本实验构建并验证了一个以基因组变异致病性判读为任务、以 harness 为优化对象、以外部 ClinVar 标签为反馈、以本地 4B LLM 为变异算子的最小 RSI 闭环。主要结论如下：

1. **闭环可以闭合，增益真实且可复现**：无需人类逐代写规则，完整 RSI 在 3 个种子下均把种子 harness（dev 0.8973 / test 0.8961）提升到 dev 0.9252±0.0023 / 封存 test 0.9249±0.0018（test 相对种子 +0.0287，配对 bootstrap Δ=+0.0306，95%CI [+0.0260,+0.0353]），dev–test 一致，留出染色体上同样有效（full 0.9303 vs 种子 0.8997），未见明显过拟合。
2. **系统学到了可解释、可迁移的结构**：3 个 full 种子的最优 harness 均为梯度提升模型，均选择 CADD、GPN-MSA、phyloP-100v 为核心证据，并以 Evo2-7B、GENERator-v2-3B、phastCons-100v、phyloP-241m 作为互补；归档精英彻底剔除了 HyenaDNA、NT、NT-v2 等退化/弱工具。随机变异基线从未发现 GPN-MSA/Evo2-7B，说明 LLM 的领域语义诊断在证据选择上不可替代。
3. **迭代与 LLM 诊断是主要收益来源；反馈表示影响路径而非上限**：三种 LLM 闭环（full 0.9249、full_agg 0.9234、score_only 0.9237 test）均显著优于随机变异（0.9128）与单轮提议（0.9069），但三者之间差异仅 0.0012–0.0015，在 3 seeds 下不足以区分；full 收敛最快（第 2–5 代），full_agg 平滑改进至第 10 代，score_only 中期追赶。逐样本失败反馈的诊断更具体，但噪声/上下文成本更高；4B 提案模型难以把细节诊断稳定转化为更优编辑。
4. **接近但未超越最优专家基线**：最优 full harness（0.9267）与专家 HGB（0.9276，p=0.43）、LR+派生特征（0.9266，p=0.97）统计不可区分，显著优于标准化 LR（0.9220），但略低于专家 MLP（0.9293，p=0.045）；留出染色体上同样与 HGB/MLP 持平（差约 0.0014）。结构化 DSL 的表达力限制、4B 提案模型能力与验证器信号质量是主要制约。

后续工作可从四方面推进：一是把 harness 扩展为带沙箱的受限规则/代码程序，允许条件决策、样本级门控与更丰富的交互特征，同时保留可校验与可审计性；二是改进反馈表示（如错误聚类、分工具分位对比、对照案例）并尝试更强提案模型或“诊断—验证—编辑”分步协议，检验反馈形式与提案能力的交互；三是引入统计门控与平台期停止规则，并在多折/跨染色体划分上验证，控制选择过拟合、降低 token 成本；四是将闭环扩展到真实科研流程——结合 Evo 2/Genos 等基因组基础模型的在线推理与不确定性估计，把高信息量变异送入深度突变扫描或湿实验验证，构建“计算预测—外部实验—harness 更新”的延迟反馈 RSI。

---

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

**A.1 完整配置示例（full_s0 最优 harness，见附录 C）**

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
# 1) 环境（Python 3.10+）
pip install -r requirements.txt

# 2) 数据（仓库已包含 clinvar_coding.parquet；也可从 ModelScope 下载）
# https://www.modelscope.cn/datasets/HuggingFaceBio/clinvar-vep

# 3) （可选）本地 LLM：安装 Ollama 并导入一个 instruct 模型（默认 Qwen3.5:4B）
#    python scripts/run_rsi.py --model <your-ollama-model>

# 4) 专家基线与单工具统计
python scripts/run_baselines.py

# 5) 完整 RSI 实验矩阵（full / full_agg / score_only / random / oneshot，各 3 seeds）
python scripts/run_extra.py

# 6) 汇总统计、图与技术报告
python scripts/analyze_results.py
python scripts/make_figures.py

# 7) 单元测试
python tests/test_runtime.py
```

## 附录 C　各 seed 最优 harness 配置

**full_s0**（dev 0.9284 / test 0.9267，gradient_boosting，6 个证据）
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

**full_s1**（dev 0.9245 / test 0.9255，gradient_boosting，6 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "phyloP-100v",
  "phyloP-241m",
  "phastCons-100v",
  "Evo2-7B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": [
   0.05,
   0.95
  ]
 },
 "derived": [
  "z_max",
  "z_mean",
  "vote_pos_2"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 6,
   "min_samples_leaf": 20,
   "l2_regularization": 0.1
  }
 },
 "decision": {
  "threshold": 0.45,
  "threshold_mode": "fixed",
  "class_weight": "balanced",
  "calibrate": false
 }
}
```

**full_s2**（dev 0.9228 / test 0.9225，gradient_boosting，5 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "phyloP-100v",
  "phastCons-100v",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_max",
  "vote_pos_2"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 6,
   "min_samples_leaf": 30,
   "l2_regularization": 0.0
  }
 },
 "decision": {
  "threshold": 0.45,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": true
 }
}
```

**full_agg_s0**（dev 0.9258 / test 0.9246，random_forest，7 个证据）
```json
{
 "evidence": [
  "CADD",
  "phyloP-100v",
  "phyloP-241m",
  "phastCons-100v",
  "GPN-MSA",
  "Evo2-7B",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_max",
  "z_mean",
  "vote_pos_1",
  "z_std"
 ],
 "model": {
  "type": "random_forest",
  "params": {
   "n_estimators": 500,
   "max_depth": 12,
   "min_samples_leaf": 30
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

**full_agg_s1**（dev 0.9232 / test 0.9217，gradient_boosting，4 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "phyloP-100v",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": true,
  "clip": null
 },
 "derived": [
  "z_max",
  "z_mean",
  "vote_pos_1"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 300,
   "learning_rate": 0.05,
   "max_depth": 6,
   "min_samples_leaf": 20,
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

**full_agg_s2**（dev 0.9260 / test 0.9240，gradient_boosting，5 个证据）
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

**score_only_s0**（dev 0.9289 / test 0.9264，mlp，7 个证据）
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

**score_only_s1**（dev 0.9243 / test 0.9238，random_forest，5 个证据）
```json
{
 "evidence": [
  "CADD",
  "GENERator-v2-3B",
  "GPN-MSA",
  "phyloP-100v",
  "Evo2-7B"
 ],
 "preprocess": {
  "standardize": true,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_mean",
  "z_max"
 ],
 "model": {
  "type": "random_forest",
  "params": {
   "n_estimators": 200,
   "max_depth": 10,
   "min_samples_leaf": 5
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "fixed",
  "class_weight": "balanced",
  "calibrate": false
 }
}
```

**score_only_s2**（dev 0.9231 / test 0.9211，gradient_boosting，4 个证据）
```json
{
 "evidence": [
  "CADD",
  "GPN-MSA",
  "Evo2-7B-Base",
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
  "vote_pos_2",
  "z_std"
 ],
 "model": {
  "type": "gradient_boosting",
  "params": {
   "max_iter": 500,
   "learning_rate": 0.05,
   "max_depth": 6,
   "min_samples_leaf": 20,
   "l2_regularization": 0.1
  }
 },
 "decision": {
  "threshold": 0.45,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": true
 }
}
```

**random_s0**（dev 0.9145 / test 0.9170，ensemble，3 个证据）
```json
{
 "evidence": [
  "CADD",
  "GENERator-3B",
  "GENERator-v2-3B"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_mean"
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
  "threshold": 0.5,
  "threshold_mode": "tune",
  "class_weight": null,
  "calibrate": false
 }
}
```

**random_s1**（dev 0.9204 / test 0.9192，ensemble，4 个证据）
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

**random_s2**（dev 0.9076 / test 0.9022，single_threshold，1 个证据）
```json
{
 "evidence": [
  "CADD"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_min"
 ],
 "model": {
  "type": "single_threshold",
  "params": {
   "score": "CADD",
   "direction": 1,
   "value": 3.0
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

**oneshot_s0**（dev 0.9081 / test 0.9029，logistic，1 个证据）
```json
{
 "evidence": [
  "CADD"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": false,
  "clip": null
 },
 "derived": [],
 "model": {
  "type": "logistic",
  "params": {
   "C": 1.0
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

**oneshot_s1**（dev 0.9152 / test 0.9158，gradient_boosting，2 个证据）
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

**oneshot_s2**（dev 0.9067 / test 0.9021，logistic，1 个证据）
```json
{
 "evidence": [
  "CADD"
 ],
 "preprocess": {
  "standardize": false,
  "rank_transform": false,
  "clip": null
 },
 "derived": [
  "z_max",
  "z_mean"
 ],
 "model": {
  "type": "logistic",
  "params": {
   "C": 1.0
  }
 },
 "decision": {
  "threshold": 0.5,
  "threshold_mode": "fixed",
  "class_weight": null,
  "calibrate": true
 }
}
```
