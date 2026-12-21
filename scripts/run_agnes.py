#!/usr/bin/env python3
"""用 OpenAI 兼容 API 模型（默认 Agnes agnes-3.0-flash）并行运行完整 RSI 实验矩阵。

凭据只从环境变量读取：
  AGNES_BASE_URL, AGNES_API_KEY, AGNES_MODEL（可在 shell 里 source 临时 env 文件）

用法：
  python scripts/run_agnes.py --out-dir results/runs_agnes --seeds 0 1 2 \
      --methods full full_agg score_only random oneshot --gens 10 --n-candidates 2 --workers 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import get_split_frames  # noqa: E402
from rsi_vep.llm import OpenAICompatClient  # noqa: E402
from rsi_vep.loop import run_loop, run_oneshot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "runs_agnes"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["full", "full_agg", "score_only", "random", "oneshot"])
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--n-candidates", type=int, default=2)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    frames = get_split_frames()

    jobs = []
    for method in args.methods:
        for seed in args.seeds:
            tag = f"oneshot_s{seed}" if method == "oneshot" else f"{method}_s{seed}"
            path = os.path.join(out_dir, f"run_{tag}.json")
            if os.path.exists(path) and not args.force:
                print(f"skip existing {tag}", flush=True)
                continue
            jobs.append((method, seed))

    def run_job(job):
        method, seed = job
        t0 = time.time()
        client = None if method == "random" else OpenAICompatClient(model=args.model, temperature=args.temperature)
        if method == "oneshot":
            res = run_oneshot(frames, seed=seed, n_candidates=6, client=client, out_dir=out_dir, verbose=False)
        else:
            res = run_loop(
                method, frames, seed=seed, gens=args.gens, n_candidates=args.n_candidates,
                client=client, out_dir=out_dir, verbose=False,
            )
        return {
            "tag": res["tag"], "method": method, "seed": seed,
            "dev_f1": res["best"]["dev_metrics"]["macro_f1"],
            "test_f1": res["test_metrics"]["macro_f1"],
            "wall_s": round(time.time() - t0, 1),
        }

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                r = fut.result()
                print(f"[{r['tag']}] dev={r['dev_f1']:.4f} test={r['test_f1']:.4f} wall={r['wall_s']}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print("JOB ERROR", futs[fut], repr(exc), flush=True)
    print(f"ALL DONE n_jobs={len(jobs)} wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
