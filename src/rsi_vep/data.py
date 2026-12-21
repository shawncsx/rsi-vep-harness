"""数据读取与固定数据划分。

数据：HuggingFaceBio/clinvar-vep 的 coding 子集（39,473 个编码区 ClinVar SNV；
label=1 为 pathogenic/likely pathogenic，label=0 为 benign/likely benign；
附 15 个预计算的变异效应打分器零样本分数）。

划分（固定 seed=42，分层）：
  dev_fit   17,960 条 —— harness 内部的拟合集（只用于 fit）
  dev_eval   7,697 条 —— RSI 循环的反馈/选择集（只用来打分与挑选候选）
  test      13,816 条 —— 全程封存，只在最终报告时使用
另设 chrom-heldout：以若干整条染色体为未见测试域，用于稳健性检查。
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import SCORES

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(ROOT, "data", "clinvar_coding.parquet")
SPLIT_PATH = os.path.join(ROOT, "data", "splits.json")

FEATURE_COLS = SCORES + ["label"]

CHROM_HELDOUT = ["5", "6", "12", "17", "20", "22"]


def load_data(path: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path or DATA_PATH)
    df["chrom"] = df["chrom"].astype(str)
    return df


def make_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.30) -> dict[str, list[int]]:
    idx = np.arange(len(df))
    y = df["label"].to_numpy()
    train_pool, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    dev_fit, dev_eval = train_test_split(
        train_pool, test_size=0.25, random_state=seed, stratify=y[train_pool]
    )
    return {
        "dev_fit": sorted(int(i) for i in dev_fit),
        "dev_eval": sorted(int(i) for i in dev_eval),
        "test": sorted(int(i) for i in test),
    }


def ensure_splits(df: pd.DataFrame, seed: int = 42) -> dict[str, list[int]]:
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH, "r", encoding="utf-8") as f:
            splits = json.load(f)
        if len(splits.get("test", [])) > 0 and splits.get("seed", seed) == seed:
            return splits
    splits = make_splits(df, seed=seed)
    splits["seed"] = seed
    os.makedirs(os.path.dirname(SPLIT_PATH), exist_ok=True)
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f)
    return splits


def get_split_frames(df: pd.DataFrame | None = None, seed: int = 42) -> dict[str, pd.DataFrame]:
    df = load_data() if df is None else df
    sp = ensure_splits(df, seed=seed)
    return {name: df.iloc[sp[name]].reset_index(drop=True) for name in ("dev_fit", "dev_eval", "test")}


def feature_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """供提示词展示的训练集各证据均值/标准差。"""
    out: dict[str, dict[str, float]] = {}
    for s in SCORES:
        x = df[s].to_numpy(dtype=float)
        out[s] = {
            "mean": round(float(np.mean(x)), 4),
            "std": round(float(np.std(x)), 6),
            "q05": round(float(np.quantile(x, 0.05)), 4),
            "q95": round(float(np.quantile(x, 0.95)), 4),
        }
    return out
