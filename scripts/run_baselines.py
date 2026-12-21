#!/usr/bin/env python3
"""数据探查、单工具 AUC、专家基线（dev + test）与统计量落盘。

用法：python scripts/run_baselines.py
输出：results/score_analysis.json, results/baselines.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import get_split_frames, load_data  # noqa: E402
from rsi_vep.evaluator import evaluate_config  # noqa: E402
from rsi_vep.metrics import bootstrap_ci  # noqa: E402
from rsi_vep.schema import SCORES, SEED_HARNESS, validate_harness  # noqa: E402


def make_cfg(evidence=None, standardize=False, model_type="logistic", params=None, threshold_mode="tune", derived=None, clip=None, rank_transform=False, class_weight=None, calibrate=False, threshold=0.5):
    return {
        "evidence": evidence or SCORES,
        "preprocess": {"standardize": standardize, "rank_transform": rank_transform, "clip": clip},
        "derived": derived or [],
        "model": {"type": model_type, "params": params or {}},
        "decision": {
            "threshold": threshold,
            "threshold_mode": threshold_mode,
            "class_weight": class_weight,
            "calibrate": calibrate,
        },
    }


def main() -> None:
    df = load_data()
    frames = get_split_frames(df)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    # ---------- 数据集与单工具统计 ----------
    y = df["label"].to_numpy()
    score_stats = {}
    for s in SCORES:
        x = df[s].to_numpy(dtype=float)
        m = frames["dev_eval"]
        score_stats[s] = {
            "auroc_all": round(float(roc_auc_score(y, x)), 4),
            "auroc_dev_eval": round(float(roc_auc_score(m["label"], m[s])), 4),
            "pearson_all": round(float(np.corrcoef(x, y)[0, 1]), 4),
            "mean": round(float(x.mean()), 6),
            "std": round(float(x.std()), 6),
            "min": round(float(x.min()), 4),
            "max": round(float(x.max()), 4),
            "n_unique": int(len(np.unique(x))),
        }
    data_summary = {
        "n_total": int(len(df)),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "splits": {k: int(len(v)) for k, v in frames.items()},
        "split_pos_rate": {k: round(float(v["label"].mean()), 4) for k, v in frames.items()},
        "chrom_counts": {str(k): int(v) for k, v in df["chrom"].value_counts().sort_index().items()},
        "score_stats": score_stats,
    }
    with open(os.path.join(ROOT, "results", "score_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(data_summary, f, ensure_ascii=False, indent=2)

    # ---------- 专家基线 ----------
    baselines = {
        "seed_single_cadd3": validate_harness(SEED_HARNESS),
        "single_gpnmsa_tuned": make_cfg(["GPN-MSA"], model_type="weighted_sum", params={"weights": {"GPN-MSA": 1.0}, "intercept": 0.0}, threshold_mode="tune", standardize=True),
        "logistic_raw_all": make_cfg(SCORES, standardize=False, model_type="logistic", params={"C": 1.0}),
        "logistic_std_all": make_cfg(SCORES, standardize=True, model_type="logistic", params={"C": 1.0}),
        "logistic_std_rank": make_cfg(SCORES, rank_transform=True, model_type="logistic", params={"C": 1.0}),
        "logistic_std_clip": make_cfg(SCORES, standardize=True, clip=[0.01, 0.99], model_type="logistic", params={"C": 1.0}),
        "logistic_derived": make_cfg(SCORES, standardize=True, model_type="logistic", params={"C": 1.0}, derived=["z_max", "z_mean", "z_top3", "z_std", "vote_pos_1", "vote_pos_2", "vote_neg_1"]),
        "gradient_boosting_all": make_cfg(SCORES, model_type="gradient_boosting", params={}),
        "gradient_boosting_derived": make_cfg(SCORES, standardize=True, model_type="gradient_boosting", params={}, derived=["z_max", "z_mean", "z_top3", "z_std", "vote_pos_1", "vote_pos_2", "vote_neg_1"]),
        "random_forest_all": make_cfg(SCORES, standardize=True, model_type="random_forest", params={}),
        "ensemble_lr_hgb": make_cfg(SCORES, standardize=True, model_type="ensemble", params={"member_a": "logistic", "member_b": "gradient_boosting", "weight_a": 0.5}),
        "mlp_std_all": make_cfg(SCORES, standardize=True, model_type="mlp", params={"hidden": [64, 32], "alpha": 0.001, "max_iter": 200}),
        "tree_all": make_cfg(SCORES, model_type="tree", params={"max_depth": 6, "min_samples_leaf": 20}),
    }
    out = {}
    for name, cfg in baselines.items():
        dev = evaluate_config(cfg, frames, mode="dev")
        test = evaluate_config(cfg, frames, mode="test", return_records=True)
        rec = test.pop("_records")
        ci = bootstrap_ci(rec["label"].to_numpy(), rec["pred"].to_numpy(), metric="macro_f1")
        out[name] = {
            "config": cfg,
            "dev": dev,
            "test": test,
            "test_macro_f1_ci95": [round(ci[0], 4), round(ci[1], 4)],
        }
        print(f"{name:28s} dev_f1={dev['macro_f1']:.4f} test_f1={test['macro_f1']:.4f} test_auc={test['auroc']:.4f} CI=({ci[0]:.4f},{ci[1]:.4f})", flush=True)
    with open(os.path.join(ROOT, "results", "baselines.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
