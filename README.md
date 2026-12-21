# RSI-VEP：面向基因组变异致病性判读的 Harness 级最小 RSI 闭环

本仓库是深圳大学《深度学习》期末大作业"最小闭环实验"的完整可复现代码与实验结果。

**核心思想**：递归自我改进（RSI）不一定要更新模型权重。我们把一个 ClinVar 变异致病性判读 agent 的**循证决策 harness**（证据工具选择、预处理、跨工具一致性特征、融合模型、阈值/校准策略）表示为可校验的结构化 JSON 对象；由一个本地开源 LLM（Qwen3.5-4B，Ollama 推理）阅读外部验证集反馈后自主提出结构化修改，经确定性执行器在固定 dev 集上评测后进入精英归档，迭代 10 代；最终只在**封存的独立测试集**上评测一次。整个过程没有人类规则编写或逐轮干预。

- 综述报告：`reports/1_RSI综述报告_陈朔翔.pdf`（另见工作区 `reports/`）
- 技术报告：`docs/technical_report.md`（与本仓库一同提交）
- LLM 提案模型：本地 Ollama `Qwen3.5:4B`（可在 `--model` 中替换）
- 数据：HuggingFaceBio/clinvar-vep `coding` 子集（39,473 个 ClinVar 编码区 SNV，15 个预计算变异效应打分器；Apache-2.0；已随仓库附带 `data/clinvar_coding.parquet`）

## 实验设计速览

| 组件 | 设计 |
|---|---|
| 优化对象 | Harness H = `evidence`（15 选 k）+ `preprocess`（standardize / rank_transform / clip）+ `derived`（10 种一致性特征）+ `model`（8 类：single_threshold / weighted_sum / logistic / tree / gradient_boosting / random_forest / mlp / ensemble）+ `decision`（threshold / threshold_mode / class_weight / calibrate） |
| 种子 harness | 仅用 CADD 单阈值 `CADD > 3.0 → pathogenic`（dev macro-F1 = 0.8973） |
| 数据划分 | 固定分层（seed=42）：dev_fit 20,723（仅用于 fit）/ dev_eval 6,908（反馈与选择）/ 封存 test 11,842（仅最终评测一次）；另做染色体留出检验（chr 5/6/12/17/20/22，9,250 条） |
| 反馈信号 | dev_eval macro-F1（主指标）+ 分类别 F1/AUROC/预测阳性率/FN、FP 计数；full 模式另附 8 个失败样本（4 FN + 4 FP，含全部 15 个工具原始分数） |
| 变异算子 | 本地 Qwen3.5-4B，JSON 模式，temperature 0.25，固定 seed；每代从归档采样父代（60% 最优 / 40% top-4），输出 1–2 个结构化候选；非法编辑或无效编辑被校验器拒绝，允许带错误信息重试一次 |
| 归档 | top-16 精英（规范化配置去重），按 dev macro-F1 排序 |
| 消融/对照 | full（逐样本失败反馈）、full_agg（失败样本聚合统计）、score_only（仅标量指标）、random（无 LLM 随机合法编辑）、one-shot（单轮 LLM 提议）、专家基线（LR / HGB / RF / MLP / 集成等） |
| 统计 | 3 seeds/条件；封存 test 报告 bootstrap 95% CI；关键比较做配对 bootstrap 检验；dev–test gap 与留出染色体检验 |

## 目录结构

```
rsi-vep-harness/
├── data/                      # clinvar_coding.parquet, splits.json, DATASET_README.md
├── src/rsi_vep/
│   ├── schema.py              # harness 定义/校验/编辑算子/随机变异/种子
│   ├── runtime.py             # 确定性执行器（预处理/派生特征/8类模型/校准/阈值）
│   ├── evaluator.py           # fit(dev_fit) → predict(dev_eval/test) 与逐样本记录
│   ├── metrics.py             # 指标 + bootstrap CI
│   ├── data.py                # 加载与固定划分
│   ├── llm.py                 # Ollama /api/chat JSON 客户端
│   ├── proposer.py            # 提示词/失败样本格式化/解析与重试
│   ├── archive.py             # 精英归档与父代采样
│   └── loop.py                # RSI 主循环与 one-shot 基线
├── scripts/
│   ├── run_baselines.py       # 单工具统计 + 专家基线（dev & test）
│   ├── run_rsi.py             # 单次运行任意方法
│   ├── run_all.py / run_extra.py / run_fast.py  # 3 seeds 完整实验矩阵
│   ├── analyze_results.py     # 汇总主表、学习曲线、证据统计、配对检验、留出染色体
│   └── make_figures.py        # 生成技术报告图
├── tests/test_runtime.py      # 10 项单元测试
├── results/
│   ├── runs/                  # 正式实验：逐候选日志、归档、LLM 原始输出、run JSON
│   ├── baselines.json         # 专家基线
│   ├── score_analysis.json    # 数据与单工具统计
│   ├── summary.json / summary_tables.md
├── docs/
│   ├── technical_report.md    # 技术报告（Markdown 版）
│   └── figures/               # 技术报告图
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## 快速开始

```bash
# 1) 环境（Python 3.10+；评测仅需 CPU）
pip install -r requirements.txt

# 2) 单元测试（不需要 Ollama/完整数据，约 10s）
python tests/test_runtime.py

# 3) 专家基线 + 单工具统计
python scripts/run_baselines.py

# 4) 本地 LLM（任选其一）
#    安装 Ollama，并导入一个 instruct 模型（默认脚本使用 Qwen3.5:4B）
#    例如：ollama list 确认存在 Qwen3.5:4B（或给 run_rsi.py 传 --model <name>）

# 5) 单个 RSI 运行（约 3–5 分钟 / 10 代）
python scripts/run_rsi.py --method full --seed 0 --gens 10 --n-candidates 2

# 6) 完整实验矩阵（full / full_agg / score_only / random / one-shot × 3 seeds）
python scripts/run_extra.py   # full + full_agg + score_only + random + oneshot
# 或按需单独运行：
python scripts/run_rsi.py --method score_only --seed 0 --gens 10
python scripts/run_rsi.py --method full_agg --seed 0
python scripts/run_rsi.py --method random --seed 0
python scripts/run_rsi.py --method oneshot --seed 0 --n-candidates 6

# 7) 汇总与绘图
python scripts/analyze_results.py
python scripts/make_figures.py
```

> 复现说明：LLM 输出受量化与硬件影响可能存在细微差异；所有正式运行的原始响应保存在 `results/runs/llm_raw/`，逐候选日志与归档保存在 `results/runs/`，汇总数字可通过 `analyze_results.py` 从这些文件完全复算。不同模式下每代耗时约 10–30 秒（4B 模型本地推理），单次 10 代运行约 3–5 分钟。

## 主要结果

封存 test 集（n=11,842）上的主结果（3 seeds，均值±标准差；seed harness：dev 0.8973 / test 0.8961）：

| 方法 | Dev macro-F1 | Test macro-F1 | Test AUROC | 相对 seed 提升 | 候选合法率 |
|---|---|---|---|---|---|
| **Full RSI**（指标 + 逐样本失败反馈） | 0.9252 ± 0.0023 | **0.9249 ± 0.0018** | 0.9771 | +0.0287 | 95.7% |
| Full-agg（指标 + 失败样本聚合统计） | 0.9250 ± 0.0013 | 0.9234 ± 0.0012 | 0.9768 | +0.0273 | 100.0% |
| Score-only（仅标量指标） | 0.9254 ± 0.0025 | 0.9237 ± 0.0022 | 0.9764 | +0.0276 | 100.0% |
| Random（无 LLM 随机合法编辑） | 0.9142 ± 0.0052 | 0.9128 ± 0.0075 | 0.9684 | +0.0167 | 93.3% |
| One-shot（单轮 LLM，无迭代） | 0.9100 ± 0.0037 | 0.9069 ± 0.0063 | 0.9637 | +0.0108 | 88.9% |

参考专家基线（单次，相同划分）：逻辑回归（标准化，15 工具）test 0.9220；逻辑回归 + 派生特征 test 0.9266；梯度提升（HGB）test 0.9276；随机森林 test 0.9265；MLP test 0.9293。最优 Full RSI harness（test 0.9267）与 HGB（Δ=-0.0010，配对 bootstrap p=0.43）及 LR+派生特征（p=0.97）无显著差异，略低于 MLP（p=0.045）。

**主要发现**：

- **闭环有效且可复现**：种子 harness（仅 CADD 单阈值，dev 0.8973）经 10 代自主迭代达到 dev 0.9252 / test 0.9249；相对种子 test 提升 +0.0287（配对 bootstrap Δ=+0.0306，95%CI [+0.0260, +0.0353]）；dev–test gap 仅 0.0003±0.0011，封存 test 与染色体留出检验（full 0.9303 vs seed 0.8997）结论一致。
- **可解释的证据选择**：3 个 full 种子的最优 harness 均为梯度提升模型，核心证据稳定包含 CADD、GPN-MSA、phyloP-100v，并以 Evo2-7B、GENERator-v2-3B、phastCons-100v、phyloP-241m 互补；HyenaDNA、NT、NT-v2 等退化/弱工具在 LLM 归档精英中的使用率降至 0。
- **迭代 + LLM 诊断是收益主因**：三种 LLM 闭环均显著优于随机变异（test 0.9128）与单轮提议（0.9069）；但 full/full_agg/score_only 之间均值差异仅 0.0012–0.0015（3 seeds 下不足以区分），反馈形式主要改变收敛路径（full 2–5 代即达平台，full_agg 持续到第 10 代）。
- **与 4B 本地提案模型 / 结构化 DSL 的边界**：满增益在 2–5 代内取得，之后进入平台期；最优 full harness 接近但未稳定超越专家 HGB/MLP，受限于 DSL 表达力、提案模型能力与验证器信号。


详细结果、学习曲线、消融分析、证据使用统计、失败案例与局限性讨论见 `docs/technical_report.md`。

## 数据与致谢

- 数据集：HuggingFaceBio/clinvar-vep（ModelScope 镜像）`coding` 子集；原始来源 GenerTeam/variant-effect-prediction（GPN-MSA 研究整理）；ClinVar 公共数据。
- 相关模型/方法：Evo 2、GPN-MSA、GENERator、Nucleotide Transformer、HyenaDNA 等（打分均为数据集提供的预计算零样本分数）。
- RSI 方法灵感：STOP、ADAS、Gödel Agent、Darwin Gödel Machine、SICA、GEPA、AlphaEvolve 等；详见综述报告与技术报告参考文献。

## 许可

代码采用 MIT License（见 `LICENSE`）；`data/clinvar_coding.parquet` 依随原数据集 Apache-2.0 许可。
