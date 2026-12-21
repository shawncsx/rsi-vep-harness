"""LLM 变异算子：阅读当前 harness、指标与失败样本，输出结构化编辑候选。

反馈模式
--------
* full       : 标量指标（macro-F1 / 分类别 F1 / 预测阳性率）+ 若干条具体失败样本（FN/FP）
* score_only : 只有标量指标，看不到任何失败样本
* random     : 不调用 LLM，随机采样合法编辑（由 loop 直接调用 schema.random_ops）

提示词只描述任务契约与工具语义，不包含任何人工设计的解题规则；
LLM 自主从失败样本中归纳错误模式并提出修改。
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from .llm import OllamaClient
from .schema import (
    DERIVED_FEATURES,
    MODEL_TYPES,
    SCORE_DESCRIPTIONS,
    SCORES,
    HarnessError,
    apply_ops,
)

SYSTEM = """你是一个递归自我改进（RSI）系统中的"变异算子"。
你的工作对象是一个 ClinVar 变异致病性判读 agent 的 harness（循证决策框架）。这个 harness 决定：
(1) 读取哪些证据工具（15 个基因组变异效应打分器）；
(2) 如何预处理分数、是否构造跨工具一致性特征；
(3) 用什么学习器融合证据给出致病概率；
(4) 用什么阈值策略给出 pathogenic(1) / benign(0) 判读。

你的唯一目标：通过修改 harness，让它在留出验证集 dev_eval 上的 macro-F1 尽可能高。
你只能修改 harness 配置，不能修改数据、标签或评测器。你看到的是 dev 集反馈，测试集不可见。

工作方式：
1. 先根据当前配置、指标与（可能提供的）失败样本，诊断当前 harness 最具体的缺陷；
2. 每个候选只针对一个明确假设，做最小而有效的修改；
3. 不同候选应针对不同缺陷或使用不同手段，不要提交重复方案；
4. 若指标已接近平台，可尝试不同模型族、正则化/复杂度、阈值策略、特征变换、集成等。

只输出一个 JSON 对象，格式严格如下（不要输出任何 JSON 之外的文字）：
{
  "diagnosis": "对当前 harness 主要缺陷的 1-2 句诊断",
  "candidates": [
    {"hypothesis": "该候选针对的错误模式或改进假设", "ops": [ {...}, {...} ]}
  ]
}"""

OPS_DOC = """## 可用编辑操作（每个候选 ops 是 1-4 条操作的列表，按顺序应用）
1. 证据集合：
   {"op":"set_evidence","value":["CADD","GPN-MSA",...]}       // 整体替换 evidence
   {"op":"add_evidence","value":"Evo2-7B"}                     // 加入一个证据工具
   {"op":"remove_evidence","value":"HyenaDNA"}                 // 移除一个证据工具
2. 预处理（三选/可叠加）：
   {"op":"set_preprocess","key":"standardize","value":true}    // 标准化 z-score
   {"op":"set_preprocess","key":"rank_transform","value":true} // 训练集经验分位→正态分位
   {"op":"set_preprocess","key":"clip","value":[0.01,0.99]}    // 分位截尾；null 表示取消
3. 派生特征（可选）：
   {"op":"set_derived","value":["z_max","z_mean"]}             // 整体替换
4. 模型（整体替换 model）：
   {"op":"set_model","value":{"type":"<类型>","params":{...}}}
5. 决策：
   {"op":"set_decision","key":"threshold","value":0.5}         // 概率阈值 0.01-0.99
   {"op":"set_decision","key":"threshold_mode","value":"fixed"|"tune"}  // tune=在训练集上自动搜索最优 macro-F1 阈值
   {"op":"set_decision","key":"class_weight","value":null|"balanced"}
   {"op":"set_decision","key":"calibrate","value":true|false}  // isotonic 概率校准
6. 加权和模型权重：
   {"op":"set_weight","key":"CADD","value":0.5}                // 仅 weighted_sum 模型有效
"""

MODEL_DOC = """## 模型类型（set_model 的 type / params）
注意：只有 "single_threshold" 只使用 params.score 指定的单个工具（此时修改 evidence 不会改变它的预测）；其余模型都会使用 evidence 中全部工具与 derived 特征。
- "single_threshold": params {"score":"CADD","direction":1|-1,"value":3.0}  // 单工具阈值规则
- "weighted_sum": params {"weights":{"CADD":1.0,...},"intercept":-2.0}      // 线性加权和 + sigmoid
- "logistic": params {"C":1.0}                                             // L2 逻辑回归
- "tree": params {"max_depth":5,"min_samples_leaf":20}                    // 单棵决策树
- "gradient_boosting": params {"max_iter":200,"learning_rate":0.08,"max_depth":4,"min_samples_leaf":40,"l2_regularization":0.0}
- "random_forest": params {"n_estimators":200,"max_depth":10,"min_samples_leaf":5}
- "mlp": params {"hidden":[64,32],"alpha":0.001,"max_iter":200}            // 神经网络（通常需要 standardize）
- "ensemble": params {"member_a":"logistic"|"random_forest","member_b":"gradient_boosting"|"random_forest"|"logistic","weight_a":0.5,"C":1.0,"max_iter":200,"learning_rate":0.08,"max_depth":4}
参数都可以省略，省略时使用默认值。"""

DERIVED_DOC = """## 派生特征（基于 evidence 中各分数在训练集上的 z 值计算）
- z_max: 各证据 z 最大值; z_mean: 平均 z; z_min: 最小 z; z_top3: 最大3个z均值; z_bottom3: 最小3个z均值
- z_std: 跨证据 z 标准差; vote_pos_1: z>1 的个数; vote_pos_2: z>2 的个数; vote_neg_1: z<-1 的个数
- rank_mean: 各证据在训练集经验分布中分位数的均值"""


def _fmt_num(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    ax = abs(x)
    if ax != 0 and ax < 1e-2:
        return f"{x:.2e}"
    return f"{x:.2f}"


def fmt_feature_table(stats: dict[str, dict[str, float]]) -> str:
    lines = ["| 证据 | 说明 | 训练集均值 | 训练集标准差 | 5%分位 | 95%分位 |", "|---|---|---|---|---|---|"]
    for s in SCORES:
        st = stats[s]
        lines.append(
            f"| {s} | {SCORE_DESCRIPTIONS[s]} | {_fmt_num(st['mean'])} | {_fmt_num(st['std'])} | "
            f"{_fmt_num(st['q05'])} | {_fmt_num(st['q95'])} |"
        )
    return "\n".join(lines)


def fmt_metrics(m: dict[str, Any]) -> str:
    return (
        f"- macro-F1 = {m['macro_f1']:.4f}（主指标）\n"
        f"- accuracy = {m['accuracy']:.4f}\n"
        f"- F1(pathogenic) = {m['f1_pathogenic']:.4f}，recall(pathogenic) = {m['recall_pathogenic']:.4f}\n"
        f"- F1(benign) = {m['f1_benign']:.4f}\n"
        f"- AUROC = {m['auroc']:.4f}\n"
        f"- 预测为 pathogenic 的比例 = {m['pred_pos_rate']:.3f}（dev_eval 真实阳性率 = {m['true_pos_rate']:.3f}）\n"
        f"- 错误数：FN={m['fn']}，FP={m['fp']}（n={m['n']}）\n"
        f"- 当前决策阈值 = {m['threshold']}"
    )


def fmt_failures(records: pd.DataFrame, evidence: list[str], n: int = 8, rng: np.random.Generator | None = None) -> str:
    rng = rng or np.random.default_rng(0)
    fn = records[records["error_type"] == "FN"]
    fp = records[records["error_type"] == "FP"]
    n_fn = min(len(fn), max(1, n // 2)) if len(fn) else 0
    n_fp = min(len(fp), n - n_fn) if len(fp) else 0
    # 若某一类错误不足，用另一类补齐
    if n_fn + n_fp < n:
        rest = n - n_fn - n_fp
        if n_fn < len(fn):
            n_fn = min(len(fn), n_fn + rest)
        elif n_fp < len(fp):
            n_fp = min(len(fp), n_fp + rest)
    picks = []
    for pool, k in [(fn, n_fn), (fp, n_fp)]:
        if k > 0 and len(pool):
            idx = rng.choice(pool.index.to_numpy(), size=min(k, len(pool)), replace=False)
            picks.extend(sorted(idx.tolist()))
    cols = list(evidence)
    lines = ["错误类型 | 真值 | 预测概率 | " + " | ".join(cols), "---" * (len(cols) + 2)]
    for idx in picks:
        row = records.loc[idx]
        vals = " | ".join(_fmt_num(float(row[c])) for c in cols)
        lines.append(f"{row['error_type']} | {int(row['label'])} | {row['proba']:.3f} | {vals}")
    return "\n".join(lines)


def fmt_failure_summary(records: pd.DataFrame, evidence: list[str], stats: dict[str, dict[str, float]] | None = None) -> str:
    """把失败样本压缩成逐工具的均值对比表（full_agg 反馈）。"""
    fn = records[records["error_type"] == "FN"]
    fp = records[records["error_type"] == "FP"]
    lines = [
        f"错误总数：FN={len(fn)}，FP={len(fp)}（n={len(records)}）",
        "下表为整个 dev_eval（all）/ 假阴性子集（FN，真值为 1 但被判为 benign）/ 假阳性子集（FP，真值为 0 但被判为 pathogenic）在各证据工具上的平均分，以及 FN−all、FP−all 的均值差：",
        "| 证据 | all均值 | FN均值 | FP均值 | FN−all | FP−all |",
        "|---|---|---|---|---|---|",
    ]
    for s in evidence:
        a = float(records[s].mean())
        f1 = float(fn[s].mean()) if len(fn) else float("nan")
        f2 = float(fp[s].mean()) if len(fp) else float("nan")
        pad = 0.0
        if stats and s in stats:
            pad = float(stats[s]["mean"])
        lines.append(
            f"| {s} | {_fmt_num(a)} | {_fmt_num(f1)} | {_fmt_num(f2)} | {_fmt_num(f1 - a if len(fn) else float('nan'))} | {_fmt_num(f2 - a if len(fp) else float('nan'))} |"
        )
    return "\n".join(lines)


def build_prompt(
    harness: dict[str, Any],
    metrics: dict[str, Any],
    stats: dict[str, dict[str, float]],
    n_candidates: int,
    feedback: str = "full",
    failures_text: str | None = None,
    extra_context: str = "",
) -> str:
    parts = [
        "## 任务",
        "数据：ClinVar 编码区单核苷酸变异（SNV），label=1 为 pathogenic/likely pathogenic，label=0 为 benign/likely benign。"
        "每个变异已有 15 个变异效应打分器的零样本分数（均为分值越高越倾向致病，但量纲、尺度、噪声与可靠性不同）。",
        "目标：修改 harness 使 dev_eval 上的 macro-F1 最大。harness 只能在 dev_fit 上拟合参数，不得使用 dev_eval 标签训练。",
        "",
        "## 当前 harness（JSON）",
        "```json",
        json.dumps(harness, ensure_ascii=False, indent=1),
        "```",
        "",
        "## 当前 harness 在 dev_eval 上的表现",
        fmt_metrics(metrics),
    ]
    if feedback == "full" and failures_text:
        parts += [
            "",
            "## dev_eval 失败样本（真值与当前判读不一致的个体，特征为原始分数）",
            failures_text,
            "",
            "分析建议：对比失败样本的分数与总体统计，判断是证据集合、预处理/尺度、模型表达能力、"
            "类别不平衡还是决策阈值导致的错误；也可以在失败样本上验证你对某些工具可靠性的猜测。",
        ]
    elif feedback == "full_agg":
        parts += [
            "",
            "## dev_eval 失败样本的聚合统计（非逐样本明细）",
            failures_text or "（无失败样本）",
            "",
            "分析建议：FN−all 为负说明该工具在漏判的致病变异上平均分偏低（未能召回）；FP−all 为正说明该工具在误判的良性变异上平均分偏高（过度报警）。据此判断应加强/削弱哪些工具、引入何种预处理、模型或阈值。",
        ]
    elif feedback == "score_only":
        parts += [
            "",
            "## 说明",
            "本次只提供标量指标，不提供任何具体失败样本。请依据指标结构（分类别 F1、预测阳性率、错误数）与任务知识提出改进。",
        ]
    if extra_context:
        parts += ["", extra_context]
    parts += [
        "",
        "## 可用证据工具及训练集统计",
        fmt_feature_table(stats),
        "",
        DERIVED_DOC,
        "",
        MODEL_DOC,
        "",
        OPS_DOC,
        "",
        "## 输出要求",
        f"提出 {n_candidates} 个互不相同、合法且可执行的候选。每个候选的 ops 必须能在当前 harness 上依次成功应用，"
        "且不能与当前 harness 完全相同。只输出 JSON。",
    ]
    return "\n".join(parts)


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text)
        text = re.sub(r"```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("输出中没有 JSON 对象")
    return json.loads(text[start : end + 1])


def parse_candidates(
    text: str, harness: dict[str, Any], n_candidates: int
) -> tuple[list[dict[str, Any]], list[str], str]:
    errors: list[str] = []
    try:
        payload = _extract_json(text)
    except Exception as exc:  # noqa: BLE001
        return [], [f"JSON 解析失败：{exc}"], ""
    if not isinstance(payload, dict):
        return [], ["顶层不是 JSON 对象"], ""
    diagnosis = str(payload.get("diagnosis", ""))[:400]
    raw_cands = payload.get("candidates", [])
    if not isinstance(raw_cands, list):
        return [], ["candidates 不是列表"], diagnosis
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, c in enumerate(raw_cands[: n_candidates + 2]):
        if not isinstance(c, dict):
            errors.append(f"候选{i} 不是对象")
            continue
        ops = c.get("ops")
        if not isinstance(ops, list) or not ops:
            errors.append(f"候选{i} 缺少非空 ops")
            continue
        try:
            child = apply_ops(harness, ops)
        except HarnessError as exc:
            errors.append(f"候选{i} 非法：{exc}")
            continue
        key = json.dumps(child, sort_keys=True, ensure_ascii=False)
        if key in seen:
            errors.append(f"候选{i} 与同批候选重复")
            continue
        seen.add(key)
        out.append(
            {
                "ops": ops,
                "hypothesis": str(c.get("hypothesis", ""))[:300],
                "child": child,
                "diagnosis": diagnosis,
            }
        )
        if len(out) >= n_candidates:
            break
    if not out and not errors:
        errors.append("输出中没有 candidates")
    return out, errors, diagnosis


def propose(
    client: OllamaClient,
    harness: dict[str, Any],
    metrics: dict[str, Any],
    stats: dict[str, dict[str, float]],
    n_candidates: int = 2,
    feedback: str = "full",
    failures_text: str | None = None,
    extra_context: str = "",
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """调用 LLM 提议候选，解析失败时带错误信息重试一次。"""
    user = build_prompt(harness, metrics, stats, n_candidates, feedback, failures_text, extra_context)
    meta: dict[str, Any] = {"user_prompt_chars": len(user), "raw": [], "errors": [], "attempts": 0}
    all_cands: list[dict[str, Any]] = []
    last_diag = ""
    for attempt in range(2):
        meta["attempts"] = attempt + 1
        prompt = user
        if attempt > 0:
            prompt += (
                "\n\n## 上一次输出存在的问题（请修正后重新输出完整 JSON）\n"
                + "\n".join(f"- {e}" for e in (meta["errors"][-6:] or ["未能解析出合法候选"]))
            )
        text = client.chat_json(SYSTEM, prompt, seed=seed * 1000 + attempt)
        meta["raw"].append(text)
        cands, errors, diag = parse_candidates(text, harness, n_candidates)
        last_diag = diag or last_diag
        meta["errors"].extend(errors)
        for c in cands:
            if c["child"] not in [x["child"] for x in all_cands]:
                all_cands.append(c)
        if len(all_cands) >= max(1, n_candidates // 2) or (len(all_cands) >= 1 and attempt >= 1):
            break
    meta["diagnosis"] = last_diag
    return all_cands[:n_candidates], meta
