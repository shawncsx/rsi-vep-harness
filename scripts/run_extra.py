#!/usr/bin/env python3
"""完整正式实验脚本：full（失败样本含全部 15 个工具分数）、full_agg（聚合失败反馈）、score_only、random 与 oneshot，各 3 seeds。"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import get_split_frames  # noqa: E402
from rsi_vep.llm import OllamaClient  # noqa: E402
from rsi_vep.loop import run_loop, run_oneshot  # noqa: E402

OUT = os.path.join(ROOT, "results", "runs")
SEEDS = [0, 1, 2]
GENS = 10
N_CAND = 2


def main() -> None:
    frames = get_split_frames()
    client = OllamaClient(model="Qwen3.5:4B", temperature=0.25)
    t0 = time.time()
    for method in ["full", "full_agg", "score_only", "random"]:
        for seed in SEEDS:
            print(f"\n===== {method} seed={seed} =====", flush=True)
            run_loop(method, frames, seed=seed, gens=GENS, n_candidates=N_CAND, client=None if method == "random" else client, out_dir=OUT)
    for seed in SEEDS:
        print(f"\n===== oneshot seed={seed} =====", flush=True)
        run_oneshot(frames, seed=seed, n_candidates=6, client=client, out_dir=OUT)
    print("EXTRA DONE", round(time.time() - t0, 1), client.usage.as_dict(), flush=True)


if __name__ == "__main__":
    main()
