#!/usr/bin/env python3
"""批量运行完整实验矩阵（可断点续跑：已存在的 run_*.json 会跳过）。

矩阵：
  - full       × seeds [0,1,2] × 10 gens × 2 candidates（完整 RSI：指标 + 失败样本 + 归档）
  - score_only × seeds [0,1,2] × 10 gens × 2 candidates（去掉失败样本）
  - random     × seeds [0,1,2] × 10 gens × 2 candidates（无 LLM 随机变异）
  - oneshot    × seeds [0,1,2] × 6 candidates（单轮 LLM，无迭代）
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import get_split_frames  # noqa: E402
from rsi_vep.llm import OllamaClient  # noqa: E402
from rsi_vep.loop import run_loop, run_oneshot  # noqa: E402

SEEDS = [0, 1, 2]
GENS = 10
N_CAND = 2
OUT = os.path.join(ROOT, "results", "runs")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    frames = get_split_frames()
    client = OllamaClient(model="Qwen3.5:4B", temperature=0.25)
    t0 = time.time()
    for method in ["full", "score_only", "random"]:
        for seed in SEEDS:
            path = os.path.join(OUT, f"run_{method}_s{seed}.json")
            if os.path.exists(path):
                print(f"skip existing {path}", flush=True)
                continue
            print(f"\n===== {method} seed={seed} =====", flush=True)
            run_loop(method, frames, seed=seed, gens=GENS, n_candidates=N_CAND, client=client, out_dir=OUT)
    for seed in SEEDS:
        path = os.path.join(OUT, f"run_oneshot_s{seed}.json")
        if os.path.exists(path):
            print(f"skip existing {path}", flush=True)
            continue
        print(f"\n===== oneshot seed={seed} =====", flush=True)
        run_oneshot(frames, seed=seed, n_candidates=6, client=client, out_dir=OUT)
    summary = {"n_runs": len([f for f in os.listdir(OUT) if f.startswith("run_")]), "wall_s": round(time.time() - t0, 1), "llm_usage": client.usage.as_dict()}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("ALL DONE", summary, flush=True)


if __name__ == "__main__":
    main()
