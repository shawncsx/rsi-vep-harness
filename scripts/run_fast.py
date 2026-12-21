#!/usr/bin/env python3
"""并行补充脚本：仅运行 score_only（3 seeds）→ random（3 seeds）→ oneshot（3 seeds）。"""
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


def main() -> None:
    frames = get_split_frames()
    client = OllamaClient(model="Qwen3.5:4B", temperature=0.25)
    t0 = time.time()
    for seed in [0, 1, 2]:
        print(f"\n===== score_only seed={seed} =====", flush=True)
        run_loop("score_only", frames, seed=seed, gens=10, n_candidates=2, client=client, out_dir=OUT)
    for seed in [0, 1, 2]:
        print(f"\n===== random seed={seed} =====", flush=True)
        run_loop("random", frames, seed=seed, gens=10, n_candidates=2, client=None, out_dir=OUT)
    for seed in [0, 1, 2]:
        print(f"\n===== oneshot seed={seed} =====", flush=True)
        run_oneshot(frames, seed=seed, n_candidates=6, client=client, out_dir=OUT)
    print("FAST DONE", round(time.time() - t0, 1), client.usage.as_dict(), flush=True)


if __name__ == "__main__":
    main()
