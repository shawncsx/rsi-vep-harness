# RSI-VEP：面向基因组变异致病性判读的 Harness 级最小 RSI 闭环

本仓库是深圳大学《深度学习》期末大作业"最小闭环实验"的完整可复现代码与实验结果。

**核心思想**：递归自我改进（RSI）不一定要更新模型权重。我们把一个 ClinVar 变异致病性判读 agent 的**循证决策 harness**（证据工具选择、预处理、跨工具一致性特征、融合模型、阈值/校准策略）表示为可校验的结构化 JSON 对象；由 LLM 阅读外部验证集反馈后自主提出结构化修改，经确定性执行器在固定 dev 集上评测后进入精英归档，迭代 10 代；最终只在**封存的独立测试集**上评测一次。整个过程没有人类规则编写或逐轮干预。

- 技术报告：`docs/technical_report.md`（工作区 `reports/2_最小RSI闭环实验技术报告_陈朔翔.pdf`）
- 综述报告：`reports/1_RSI综述报告_陈朔翔.pdf`（工作区 `reports/`）
- 提案模型（两个能力档位）：
  - **Agnes-3.0-Flash（API，主实验，5 seeds）**：`scripts/run_agnes.py`，通过 OpenAI 兼容接口调用；凭据只从环境变量 `AGNES_BASE_URL` / `AGNES_API_KEY` / `AGNES_MODEL` 读取，**不写入仓库、日志或报告**
  - **Qwen3.5-4B（本地 Ollama，对照，3 seeds）**：`scripts/run_rsi.py` / `run_extra.py`
- 数据：HuggingFaceBio/clinvar-vep `coding` 子集（39,473 个 ClinVar 编码区 SNV，15 个预计算变异效应打分器；Apache-2.0；已随仓库附带 `data/clinvar_coding.parquet`）

## 实验设计速览

| 组件 | 设计 |
|---|---|
| 优化对象 | Harness H = `evidence`（15 选 k）+ `preprocess`（standardize / rank_transform / clip）+ `derived`（10 种一致性特征）+ `model`（8 类：single_threshold / weighted_sum / logistic / tree / gradient_boosting / random_forest / mlp / ensemble）+ `decision`（threshold / threshold_mode / class_weight / calibrate） |
| 种子 harness | 仅用 CADD 单阈值 `CADD > 3.0 → pathogenic`（dev macro-F1 = 0.8973） |
| 数据划分 | 固定分层（seed=42）：dev_fit 20,723（仅用于 fit）/ dev_eval 6,908（反馈与选择）/ 封存 test 11,842（仅最终评测一次）；另做染色体留出检验（chr 5/6/12/17/20/22，9,793 条；训练 29,680 条） |
| 反馈信号 | dev_eval macro-F1（主指标）+ 分类别 F1/AUROC/预测阳性率/FN、FP 计数；full 模式另附 8 个失败样本（4 FN + 4 FP，含全部 15 个工具原始分数）；full_agg 附失败样本的逐工具均值对比表；score_only 仅标量指标 |
| 变异算子 | Agnes-3.0-Flash API（主实验 5 seeds）与 Qwen3.5-4B Ollama（对照 3 seeds），JSON 模式，temperature 0.25；每代从归档采样父代（60% 最优 / 40% top-4），输出 1–2 个结构化候选；非法/重复候选被校验器拒绝，允许带错误信息重试一次 |
| 归档 | top-16 精英（规范化配置去重），按 dev macro-F1 排序 |
| 消融/对照 | full（逐样本失败反馈）、full_agg（失败聚合统计）、score_only（仅标量指标）、random（无 LLM 随机合法编辑）、one-shot（单轮 LLM 8 个请求 6 候选）、专家基线（LR / HGB / RF / MLP / 集成等） |
| 统计 | Agnes 5 seeds / 4B 3 seeds；封存 test 配对 bootstrap；同 seed 配对 t 检验；dev–test gap 与留出染色体检验 |
| 统计脚本 | `analyze_results.py`（通用）、`compare_models.py`（跨模型与配对检验）、`make_figures.py` |

## 目录结构

```
rsi-vep-harness/
├── data/                      # clinvar_coding.parquet, splits.json, DATASET_README.md
├── src/rsi_vep/
│   ├── schema.py              # harness 定义/校验/编辑算子/随机变异/种子
│   ├── runtime.py             # 确定性执行器（预处理/派生特征/8类模型/校准/阈值）
│   ├── evaluator.py           # fit(dev_fit) → predict(dev_eval/test) 与逐样本记录（全 15 工具）
│   ├── metrics.py             # 指标 + bootstrap CI
│   ├── data.py                # 加载与固定划分
│   ├── llm.py                 # OllamaClient（本地）+ OpenAICompatClient（API）
│   ├── proposer.py            # 提示词/逐样本与聚合失败反馈/解析与重试
│   ├── archive.py             # 精英归档与父代采样
│   └── loop.py                # RSI 主循环与 one-shot 基线
├── scripts/
│   ├── run_baselines.py       # 单工具统计 + 专家基线（dev & test）
│   ├── run_rsi.py             # 单次运行（Ollama）
│   ├── run_agnes.py           # API 模型并行实验矩阵（5 seeds）
│   ├── run_all.py / run_extra.py / run_fast.py  # 本地 4B 完整实验矩阵（3 seeds）
│   ├── analyze_results.py     # 汇总主表、学习曲线、证据统计、配对检验、留出染色体
│   ├── compare_models.py      # 两提案模型对比与同 seed 配对 t 检验
│   └── make_figures.py        # 生成技术报告图
├── tests/test_runtime.py      # 10 项单元测试
├── results/
│   ├── runs_agnes/            # Agnes 主实验 25 个 run（日志、归档、原始响应、run JSON）
│   ├── runs/                  # Qwen3.5-4B 对照 15 个 run
│   ├── summary_agnes.json / summary_agnes_tables.md
│   ├── summary.json / summary_tables.md
│   ├── comparison_models.json / comparison_models.md
│   ├── baselines.json         # 专家基线
│   └── score_analysis.json    # 数据与单工具统计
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

# 2) 单元测试（不需要 Ollama/API，约 10s）
python tests/test_runtime.py

# 3) 专家基线 + 单工具统计
python scripts/run_baselines.py

# 4) 本地小模型对照（Ollama，默认 Qwen3.5:4B）
python scripts/run_rsi.py --method full --seed 0 --gens 10 --n-candidates 2
python scripts/run_extra.py

# 5) API 强模型主实验（凭据只通过环境变量传入，不写入仓库）
export AGNES_BASE_URL="https://<your-endpoint>/v1"
export AGNES_API_KEY="<your-key>"
export AGNES_MODEL="agnes-3.0-flash"
python scripts/run_agnes.py --out-dir results/runs_agnes --seeds 0 1 2 3 4 \
    --methods full full_agg score_only random oneshot --gens 10 --n-candidates 2 --workers 5

# 6) 汇总、模型对比与绘图
python scripts/analyze_results.py --runs-dir results/runs --out-prefix summary
python scripts/analyze_results.py --runs-dir results/runs_agnes --out-prefix summary_agnes
python scripts/compare_models.py
python scripts/make_figures.py
```

> 复现说明：所有正式运行的原始响应、候选日志与归档已保存在 `results/runs_agnes/`（Agnes）与 `results/runs/`（4B）；`summary_*.json` 等汇总均可由脚本从这些文件复算。API 模型不保证逐位可复现（服务端权重/tokenizer 可能更新），4B 本地结果提供离线降级复现路径。

## 主要结果

封存 test 集（n=11,842）主结果（seed harness：dev 0.8973 / test 0.8961；均值±标准差）：

| 方法 | Agnes-3.0-Flash（5 seeds）Dev / Test | Qwen3.5-4B（3 seeds）Dev / Test | 备注 |
|---|---|---|---|
| **Full RSI**（指标 + 逐样本失败反馈） | **0.9286±0.0003 / 0.9263±0.0006** | 0.9252±0.0023 / 0.9249±0.0018 | test 相对 seed：Agnes +0.0302 / 4B +0.0287 |
| Full-agg（指标 + 失败聚合） | 0.9282±0.0009 / 0.9259±0.0012 | 0.9250±0.0013 / 0.9234±0.0012 | |
| Score-only（仅标量指标） | 0.9282±0.0006 / 0.9267±0.0007 | 0.9254±0.0025 / 0.9237±0.0022 | |
| One-shot（单轮 LLM，无迭代） | 0.9233±0.0019 / 0.9238±0.0010 | 0.9100±0.0037 / 0.9069±0.0063 | 强模型单轮跃升 +0.0176 |
| Random（无 LLM 随机合法编辑） | 0.9123±0.0047 / 0.9092±0.0073 | 0.9142±0.0052 / 0.9128±0.0075 | 4B 列取 seeds 0–2 |

候选口径：设计上限=代数×每代请求数×seeds（LLM 条件 10×2×seeds；one-shot 6×seeds）；实际入评数常低于上限（模型一次未必给出 2 个互异合法候选，部分在解析阶段被过滤）。表内“有效/入评/上限”见技术报告表 3：Agnes full/full-agg/score-only 为 75/75/100、82/82/100、84/86/100，one-shot 27/30/30。

参考专家基线（相同划分，单次）：LR（标准化，15 工具）test 0.9220；LR + 派生特征 0.9266；梯度提升（HGB）0.9276；随机森林 0.9265；集成 0.9268；MLP 0.9293。

**主要发现**：

- **闭环有效且可复现**：Agnes Full RSI 从种子 dev 0.8973 升至 dev 0.9286±0.0003、封存 test 0.9263±0.0006（相对种子 +0.0302；配对 bootstrap Δ=+0.0309，95%CI [+0.0265,+0.0357]）；按 dev 选出的单一最优 harness 为 full_s4（dev 0.9291 / test 0.9271，15 个工具）：与专家 HGB（0.9276，Δ=-0.0006，p=0.435）、LR+派生（0.9266，p=0.741）统计不可区分；点估计低于专家 MLP（0.9293，Δ=-0.0023，未校正 p=0.035，每模型 9 组比较 Bonferroni 校正后不显著）。染色体留出测试同样持平（Agnes full 0.9310 vs HGB 0.9317、MLP 0.9316；种子 0.8997）。
- **核心机制发现——提案器越强，递归迭代的边际收益越小**：强模型把 one-shot 从 0.9069 拉到 0.9238（5-seed 均值 +0.0169；共同 seeds 0–2 上 +0.0176），同时把 10 代迭代相对 one-shot 的额外 test 增益从 4B 的 +0.0165~+0.0180（n=3，配对 p=0.052–0.090，不显著，趋势性）压缩到 +0.0020~+0.0029（Agnes 5 seeds 配对 p=0.005–0.030；best-vs-best p=0.101）；dev–test gap 从 +0.0003 扩大到 +0.0023~+0.0024。注意 one-shot 仅 6 候选/1 次调用、迭代约 15–17 入评候选/约 10 次调用，预算不等，该差值混入预算效应；封存 test 也在分析阶段被 40 个 run 跨条件复用于多组未校正比较。
- **反馈表示不是决定因素**：三种反馈（full / full-agg / score-only）在两种模型下均无显著差异（Agnes test 0.9263/0.9259/0.9267），但轨迹不同（full 早期快、3–6 代进入平台；full-agg 平滑到第 10 代）。
- **学到的证据策略随模型而变但上限相近**：Agnes 保留 8–15 个宽证据（含 NT-v2 71%、HyenaDNA 18%），依赖秩变换、派生特征、HGB 与 isotonic 校准在 dev 上精修；4B 剪枝到 5–6 个强工具（HyenaDNA/NT/NT-v2 使用率为 0），方案更简洁。二者 test 上限仅差约 0.0014，点估计低于专家 MLP 约 0.002–0.003（校正后不显著）；说明"用得上弱特征"不等于泛化更好，任务上限受证据与验证器约束。
- **成本与停止**：Agnes 10 代 run 约 10–11 次调用、约 7.9–9.5 万 prompt tokens，full 在第 5–7 代进入平台；one-shot 用约 1/10 调用即取得大部分测试增益。实际部署应评估"强单轮 + 统计门控"与多代迭代的性价比，并加入平台期停止规则。

详细结果、学习曲线、消融分析、证据使用统计、轨迹案例与局限性讨论见 `docs/technical_report.md`。

## 数据与致谢

- 数据集：HuggingFaceBio/clinvar-vep（ModelScope 镜像）`coding` 子集；原始来源 GenerTeam/variant-effect-prediction（GPN-MSA 研究整理）；ClinVar 公共数据。
- 相关模型/方法：Evo 2、GPN-MSA、GENERator、Nucleotide Transformer、HyenaDNA 等（打分均为数据集提供的预计算零样本分数）。
- RSI 方法灵感：STOP、ADAS、Gödel Agent、Darwin Gödel Machine、SICA、GEPA、AlphaEvolve 等；详见综述报告与技术报告参考文献。

## 许可

代码采用 MIT License（见 `LICENSE`）；`data/clinvar_coding.parquet` 依随原数据集 Apache-2.0 许可。
