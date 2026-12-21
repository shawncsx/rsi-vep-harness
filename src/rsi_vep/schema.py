"""Harness 的结构定义、校验、变异算子与差异摘要。

优化对象（harness）是一个"变异致病性判读 agent 的循证决策框架"：
  1. evidence    —— 允许访问哪些证据工具（15 个预计算的变异效应打分器）；
  2. preprocess  —— 如何把不同量纲/分布的分数变得可比（标准化 / 分位变换 / 截尾）；
  3. derived     —— 是否构造跨工具的一致性特征（最大 z、投票数等）；
  4. model       —— 用何种可学习决策器把证据融合成致病概率；
  5. decision    —— 阈值策略、类别权重与校准。

harness 是一个结构化 JSON 对象（而非自由文本 prompt），因此所有改动都可以被
程序化校验、执行、diff、归档与复现。LLM 变异算子只能输出结构化的编辑操作。
"""
from __future__ import annotations

import copy
import json
import random
from typing import Any

SCORES: list[str] = [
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
    "GENERator-v2-3B",
]

# 仅用于提示词中的工具说明（不泄露任何统计结论）
SCORE_DESCRIPTIONS: dict[str, str] = {
    "CADD": "CADD 组合注释打分（整合保守性、调控、蛋白注释）",
    "phyloP-100v": "phyloP 100 脊椎动物多序列保守性",
    "phyloP-241m": "phyloP 241 哺乳动物多序列保守性",
    "phastCons-100v": "phastCons 100 脊椎动物保守元件后验概率",
    "GPN-MSA": "GPN-MSA 多物种比对基因组语言模型零样本打分",
    "NT": "Nucleotide Transformer (v1) 零样本打分",
    "NT-v2": "Nucleotide Transformer v2 零样本打分",
    "HyenaDNA": "HyenaDNA 基因组语言模型零样本打分",
    "Evo2-1B-Base": "Evo 2 1B base 基因组基础模型零样本打分",
    "Evo2-7B-Base": "Evo 2 7B base 基因组基础模型零样本打分",
    "Evo2-7B": "Evo 2 7B（指令/偏好微调后）基因组基础模型零样本打分",
    "GENERator-1B": "GENERator 1B 基因组基础模型零样本打分",
    "GENERator-3B": "GENERator 3B 基因组基础模型零样本打分",
    "GENERator-v2-1B": "GENERator v2 1B 基因组基础模型零样本打分",
    "GENERator-v2-3B": "GENERator v2 3B 基因组基础模型零样本打分",
}

DERIVED_FEATURES: list[str] = [
    "z_max",        # 各证据 z 分数的最大值
    "z_mean",       # 平均 z
    "z_min",        # 最小 z
    "z_top3",       # 最大 3 个 z 的均值
    "z_bottom3",    # 最小 3 个 z 的均值
    "z_std",        # 跨证据 z 分数的标准差（一致性）
    "vote_pos_1",   # z>1 的证据个数
    "vote_pos_2",   # z>2 的证据个数
    "vote_neg_1",   # z<-1 的证据个数
    "rank_mean",    # 各证据在训练集经验分布中的分位数均值
]

MODEL_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "single_threshold": {"score": "CADD", "direction": 1, "value": 3.0},
    "weighted_sum": {"weights": {s: 1.0 for s in SCORES}, "intercept": 0.0},
    "logistic": {"C": 1.0},
    "tree": {"max_depth": 5, "min_samples_leaf": 20},
    "gradient_boosting": {
        "max_iter": 200,
        "learning_rate": 0.08,
        "max_depth": 4,
        "min_samples_leaf": 40,
        "l2_regularization": 0.0,
    },
    "random_forest": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5},
    "mlp": {"hidden": [64, 32], "alpha": 1e-3, "max_iter": 200},
    "ensemble": {
        "member_a": "logistic",
        "member_b": "gradient_boosting",
        "weight_a": 0.5,
        "C": 1.0,
        "max_iter": 200,
        "learning_rate": 0.08,
        "max_depth": 4,
    },
}

PARAM_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "logistic": {"C": (1e-3, 100.0)},
    "tree": {"max_depth": (2, 12), "min_samples_leaf": (5, 500)},
    "gradient_boosting": {
        "max_iter": (50, 800),
        "learning_rate": (0.01, 0.5),
        "max_depth": (2, 10),
        "min_samples_leaf": (5, 500),
        "l2_regularization": (0.0, 10.0),
    },
    "random_forest": {
        "n_estimators": (50, 600),
        "max_depth": (2, 30),
        "min_samples_leaf": (2, 200),
    },
    "mlp": {"alpha": (1e-6, 1.0), "max_iter": (50, 600)},
    "ensemble": {
        "weight_a": (0.0, 1.0),
        "C": (1e-3, 100.0),
        "max_iter": (50, 800),
        "learning_rate": (0.01, 0.5),
        "max_depth": (2, 10),
    },
}

MODEL_TYPES = list(MODEL_PARAM_DEFAULTS.keys())
THRESHOLD_MODES = ("fixed", "tune")
CLASS_WEIGHTS = (None, "balanced")


class HarnessError(ValueError):
    pass


def default_model_params(model_type: str) -> dict[str, Any]:
    if model_type not in MODEL_PARAM_DEFAULTS:
        raise HarnessError(f"未知模型类型 {model_type}，可选：{MODEL_TYPES}")
    return copy.deepcopy(MODEL_PARAM_DEFAULTS[model_type])


def validate_harness(h: dict[str, Any]) -> dict[str, Any]:
    """校验并归一化 harness 配置；非法时抛 HarnessError。"""
    if not isinstance(h, dict):
        raise HarnessError("harness 必须是 JSON 对象")
    out: dict[str, Any] = {}

    ev = h.get("evidence")
    if not isinstance(ev, list) or not ev:
        raise HarnessError("evidence 必须是非空列表")
    clean_ev = []
    for s in ev:
        if s not in SCORES:
            raise HarnessError(f"未知证据字段 {s}")
        if s not in clean_ev:
            clean_ev.append(s)
    out["evidence"] = clean_ev

    pp = h.get("preprocess", {})
    if not isinstance(pp, dict):
        raise HarnessError("preprocess 必须是对象")
    clip = pp.get("clip", None)
    if clip is not None:
        if (
            not isinstance(clip, (list, tuple))
            or len(clip) != 2
            or not all(isinstance(x, (int, float)) for x in clip)
            or not (0.0 <= float(clip[0]) < float(clip[1]) <= 1.0)
        ):
            raise HarnessError("preprocess.clip 必须是 null 或 [lo, hi]，0<=lo<hi<=1")
        clip = [float(clip[0]), float(clip[1])]
    out["preprocess"] = {
        "standardize": bool(pp.get("standardize", False)),
        "rank_transform": bool(pp.get("rank_transform", False)),
        "clip": clip,
    }
    if out["preprocess"]["rank_transform"] and out["preprocess"]["clip"] is not None:
        # 允许共存：先截尾再做分位变换；但语义上冗余，保留亦可
        pass

    der = h.get("derived", [])
    if not isinstance(der, list) or any(d not in DERIVED_FEATURES for d in der):
        raise HarnessError(f"derived 只能取自 {DERIVED_FEATURES}")
    out["derived"] = list(dict.fromkeys(der))

    model = h.get("model")
    if not isinstance(model, dict):
        raise HarnessError("model 必须是对象")
    mtype = model.get("type")
    if mtype not in MODEL_TYPES:
        raise HarnessError(f"未知模型类型 {mtype}，可选：{MODEL_TYPES}")
    raw_params = model.get("params", {})
    if not isinstance(raw_params, dict):
        raise HarnessError("model.params 必须是对象")
    params = default_model_params(mtype)
    for k, v in raw_params.items():
        if k not in params:
            raise HarnessError(f"模型 {mtype} 不支持参数 {k}；允许：{list(params)}")
        params[k] = v
    # 逐参数合法性
    if mtype == "single_threshold":
        if params["score"] not in SCORES:
            raise HarnessError("single_threshold.score 非法")
        if params["score"] not in out["evidence"]:
            raise HarnessError("single_threshold.score 必须在 evidence 中")
        if params["direction"] not in (1, -1, "+", "-"):
            raise HarnessError("single_threshold.direction 只能取 1 或 -1")
        params["direction"] = 1 if params["direction"] in (1, "+") else -1
        try:
            params["value"] = float(params["value"])
        except Exception as exc:  # noqa: BLE001
            raise HarnessError("single_threshold.value 必须是数值") from exc
    elif mtype == "weighted_sum":
        weights = params.get("weights")
        if not isinstance(weights, dict):
            raise HarnessError("weighted_sum.weights 必须是 {score: weight} 对象")
        clean_w: dict[str, float] = {}
        for k, v in weights.items():
            if k not in SCORES:
                raise HarnessError(f"weighted_sum 权重键非法 {k}")
            if k not in out["evidence"]:
                continue  # 未选入 evidence 的权重自动忽略
            try:
                fv = float(v)
            except Exception as exc:  # noqa: BLE001
                raise HarnessError("weight 必须是数值") from exc
            if abs(fv) > 1e4:
                raise HarnessError("weight 绝对值过大（>1e4）")
            clean_w[k] = float(round(fv, 4))
        if not clean_w:
            raise HarnessError("weighted_sum 至少需要一个在 evidence 中的权重")
        params["weights"] = clean_w
        try:
            params["intercept"] = float(round(float(params.get("intercept", 0.0)), 4))
        except Exception as exc:  # noqa: BLE001
            raise HarnessError("intercept 必须是数值") from exc
    else:
        for k, (lo, hi) in PARAM_RANGES.get(mtype, {}).items():
            if k in params:
                try:
                    fv = float(params[k])
                except Exception as exc:  # noqa: BLE001
                    raise HarnessError(f"参数 {k} 必须是数值") from exc
                if not (lo <= fv <= hi):
                    raise HarnessError(f"参数 {k}={fv} 越界 [{lo}, {hi}]")
                params[k] = int(round(fv)) if k in ("max_iter", "max_depth", "min_samples_leaf", "n_estimators") else fv
        if mtype == "mlp":
            hidden = params.get("hidden")
            if (
                not isinstance(hidden, (list, tuple))
                or not (1 <= len(hidden) <= 3)
                or any(not isinstance(x, int) or not (4 <= x <= 512) for x in hidden)
            ):
                raise HarnessError("mlp.hidden 必须是 1-3 个 4-512 的整数")
            params["hidden"] = [int(x) for x in hidden]
        if mtype == "ensemble":
            if params["member_a"] not in ("logistic", "random_forest"):
                raise HarnessError("ensemble.member_a 只能是 logistic 或 random_forest")
            if params["member_b"] not in ("gradient_boosting", "random_forest", "logistic"):
                raise HarnessError("ensemble.member_b 只能是 gradient_boosting / random_forest / logistic")
            if params["member_a"] == params["member_b"]:
                raise HarnessError("ensemble 两个成员不能相同")
            params["weight_a"] = float(params["weight_a"])
    out["model"] = {"type": mtype, "params": params}

    dec = h.get("decision", {})
    if not isinstance(dec, dict):
        raise HarnessError("decision 必须是对象")
    try:
        thr = float(dec.get("threshold", 0.5))
    except Exception as exc:  # noqa: BLE001
        raise HarnessError("decision.threshold 必须是数值") from exc
    if not (0.01 <= thr <= 0.99):
        raise HarnessError("decision.threshold 应在 [0.01, 0.99]")
    mode = dec.get("threshold_mode", "fixed")
    if mode not in THRESHOLD_MODES:
        raise HarnessError("threshold_mode 只能是 fixed 或 tune")
    cw = dec.get("class_weight", None)
    if cw not in CLASS_WEIGHTS:
        raise HarnessError("class_weight 只能是 null 或 'balanced'")
    out["decision"] = {
        "threshold": round(thr, 4),
        "threshold_mode": mode,
        "class_weight": cw,
        "calibrate": bool(dec.get("calibrate", False)),
    }
    return out


def canonical(h: dict[str, Any]) -> str:
    return json.dumps(validate_harness(h), ensure_ascii=False, sort_keys=True)


def diff_summary(old: dict[str, Any], new: dict[str, Any]) -> str:
    old, new = validate_harness(old), validate_harness(new)
    bits: list[str] = []
    if old["evidence"] != new["evidence"]:
        removed = [s for s in old["evidence"] if s not in new["evidence"]]
        added = [s for s in new["evidence"] if s not in old["evidence"]]
        if removed:
            bits.append("evidence-" + ",".join(removed))
        if added:
            bits.append("evidence+" + ",".join(added))
    if old["preprocess"] != new["preprocess"]:
        keys = [k for k in new["preprocess"] if old["preprocess"][k] != new["preprocess"][k]]
        bits.append("preprocess:" + ",".join(f"{k}={new['preprocess'][k]}" for k in keys))
    if old["derived"] != new["derived"]:
        bits.append("derived:" + ",".join(new["derived"]))
    if old["model"] != new["model"]:
        bits.append(f"model:{old['model']['type']}→{new['model']['type']}")
    if old["decision"] != new["decision"]:
        keys = [k for k in new["decision"] if old["decision"][k] != new["decision"][k]]
        bits.append("decision:" + ",".join(f"{k}={new['decision'][k]}" for k in keys))
    return "; ".join(bits) if bits else "(无变化)"


def apply_ops(h: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    """应用一组结构化编辑操作，返回通过校验的新 harness（不修改入参）。"""
    new = copy.deepcopy(validate_harness(h))
    if not isinstance(ops, list):
        raise HarnessError("ops 必须是列表")
    for op in ops:
        if not isinstance(op, dict):
            raise HarnessError("每条 op 必须是对象")
        kind = op.get("op")
        if kind == "set_evidence":
            new["evidence"] = op.get("value")
        elif kind == "add_evidence":
            val = op.get("value")
            if val not in SCORES:
                raise HarnessError(f"未知证据字段 {val}")
            if val not in new["evidence"]:
                new["evidence"].append(val)
        elif kind == "remove_evidence":
            val = op.get("value")
            if val not in new["evidence"]:
                raise HarnessError(f"evidence 中不存在 {val}")
            if len(new["evidence"]) <= 1:
                raise HarnessError("evidence 至少保留一个")
            new["evidence"].remove(val)
        elif kind == "set_preprocess":
            key = op.get("key")
            if key not in ("standardize", "rank_transform", "clip"):
                raise HarnessError("set_preprocess.key 只能是 standardize/rank_transform/clip")
            new["preprocess"][key] = op.get("value")
        elif kind == "set_derived":
            new["derived"] = op.get("value")
        elif kind == "set_model":
            new["model"] = op.get("value")
        elif kind == "set_decision":
            key = op.get("key")
            if key not in ("threshold", "threshold_mode", "class_weight", "calibrate"):
                raise HarnessError("set_decision.key 非法")
            new["decision"][key] = op.get("value")
        elif kind == "set_weight":
            key = op.get("key")
            if key not in SCORES:
                raise HarnessError(f"set_weight.key 非法 {key}")
            if new["model"]["type"] != "weighted_sum":
                raise HarnessError("set_weight 只在 weighted_sum 模型下有效")
            if key not in new["evidence"]:
                raise HarnessError(f"{key} 不在 evidence 中")
            new["model"]["params"]["weights"][key] = op.get("value")
        elif kind == "set_param":
            key = op.get("key")
            if new["model"]["type"] == "weighted_sum" and key == "intercept":
                new["model"]["params"]["intercept"] = op.get("value")
            else:
                new["model"]["params"][key] = op.get("value")
        else:
            raise HarnessError(f"未知操作 {kind}")
        try:
            new = validate_harness(new)
        except HarnessError:
            raise
    if canonical(new) == canonical(validate_harness(h)):
        raise HarnessError("候选与父代相同（无有效修改）")
    return new


# --------------------------------------------------------------------------- #
# 随机变异基线（不调用 LLM，只做合法编辑）
# --------------------------------------------------------------------------- #
def random_ops(rng: random.Random, h: dict[str, Any]) -> list[dict[str, Any]]:
    h = validate_harness(h)
    for _ in range(20):
        ops: list[dict[str, Any]] = []
        n_ops = rng.randint(1, 2)
        for _ in range(n_ops):
            kind = rng.choice(
                [
                    "toggle_standardize",
                    "toggle_rank",
                    "toggle_clip",
                    "evidence_add",
                    "evidence_remove",
                    "derived",
                    "model_change",
                    "threshold",
                    "threshold_mode",
                    "class_weight",
                ]
            )
            if kind == "toggle_standardize":
                ops.append({"op": "set_preprocess", "key": "standardize", "value": not h["preprocess"]["standardize"]})
            elif kind == "toggle_rank":
                ops.append({"op": "set_preprocess", "key": "rank_transform", "value": not h["preprocess"]["rank_transform"]})
            elif kind == "toggle_clip":
                cur = h["preprocess"]["clip"]
                val = None if cur is not None else [rng.choice([0.0, 0.001, 0.01, 0.05]), rng.choice([0.95, 0.99, 0.999, 1.0])]
                ops.append({"op": "set_preprocess", "key": "clip", "value": val})
            elif kind == "evidence_add" and len(h["evidence"]) < len(SCORES):
                cand = rng.choice([s for s in SCORES if s not in h["evidence"]])
                ops.append({"op": "add_evidence", "value": cand})
            elif kind == "evidence_remove" and len(h["evidence"]) > 1:
                ops.append({"op": "remove_evidence", "value": rng.choice(h["evidence"])})
            elif kind == "derived":
                if h["derived"] and rng.random() < 0.5:
                    d = rng.choice(h["derived"])
                    ops.append({"op": "set_derived", "value": [x for x in h["derived"] if x != d]})
                else:
                    d = rng.choice(DERIVED_FEATURES)
                    ops.append({"op": "set_derived", "value": list(dict.fromkeys(h["derived"] + [d]))})
            elif kind == "model_change":
                mtype = rng.choice([m for m in MODEL_TYPES if m != h["model"]["type"]])
                params = default_model_params(mtype)
                if mtype in ("gradient_boosting", "random_forest", "tree", "logistic"):
                    for k, (lo, hi) in PARAM_RANGES.get(mtype, {}).items():
                        if rng.random() < 0.5:
                            if k in ("max_iter", "max_depth", "min_samples_leaf", "n_estimators"):
                                params[k] = int(rng.randint(int(lo), int(min(hi, 200 if k == "max_iter" else hi))))
                            else:
                                params[k] = round(rng.uniform(lo, min(hi, 1.0 if k == "C" else hi)), 4)
                if mtype == "single_threshold":
                    params["score"] = rng.choice(h["evidence"])
                ops.append({"op": "set_model", "value": {"type": mtype, "params": params}})
            elif kind == "threshold":
                val = round(rng.uniform(0.15, 0.85), 3)
                ops.append({"op": "set_decision", "key": "threshold", "value": val})
                ops.append({"op": "set_decision", "key": "threshold_mode", "value": "fixed"})
            elif kind == "threshold_mode":
                ops.append({"op": "set_decision", "key": "threshold_mode", "value": rng.choice(THRESHOLD_MODES)})
            elif kind == "class_weight":
                ops.append({"op": "set_decision", "key": "class_weight", "value": rng.choice(CLASS_WEIGHTS)})
        try:
            apply_ops(h, ops)
            return ops
        except HarnessError:
            continue
    # 兜底：翻转阈值模式
    return [{"op": "set_decision", "key": "threshold_mode", "value": "tune" if h["decision"]["threshold_mode"] == "fixed" else "fixed"}]


# 种子 harness：只使用单一证据 CADD，并采用人工设定的阈值
SEED_HARNESS: dict[str, Any] = {
    "evidence": ["CADD"],
    "preprocess": {"standardize": False, "rank_transform": False, "clip": None},
    "derived": [],
    "model": {"type": "single_threshold", "params": {"score": "CADD", "direction": 1, "value": 3.0}},
    "decision": {"threshold": 0.5, "threshold_mode": "fixed", "class_weight": None, "calibrate": False},
}
