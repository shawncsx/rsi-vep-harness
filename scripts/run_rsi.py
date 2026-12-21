#!/usr/bin/env python3
"""运行单个 RSI 实验（full / score_only / random / oneshot）。

示例：
    python scripts/run_rsi.py --method full --seed 0 --gens 10 --n-candidates 2
    python scripts/run_rsi.py --method score_only --seed 0 --gens 10
    python scripts/run_rsi.py --method random --seed 0 --gens 10
    python scripts/run_rsi.py --method oneshot --seed 0 --n-candidates 6
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import get_split_frames  # noqa: E402
from rsi_vep.llm import OllamaClient  # noqa: E402
from rsi_vep.loop import run_loop, run_oneshot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["full", "full_agg", "score_only", "random", "oneshot"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--n-candidates", type=int, default=2)
    ap.add_argument("--n-fail-cases", type=int, default=8)
    ap.add_argument("--model", default="Qwen3.5:4B")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "runs"))
    ap.add_argument("--temperature", type=float, default=0.25)
    args = ap.parse_args()

    frames = get_split_frames()
    client = None
    if args.method != "random":
        client = OllamaClient(model=args.model, url=args.url, temperature=args.temperature)
    if args.method == "oneshot":
        run_oneshot(
            frames,
            seed=args.seed,
            n_candidates=args.n_candidates,
            client=client,
            out_dir=args.out_dir,
            n_fail_cases=args.n_fail_cases,
        )
    else:
        run_loop(
            args.method,
            frames,
            seed=args.seed,
            gens=args.gens,
            n_candidates=args.n_candidates,
            client=client,
            out_dir=args.out_dir,
            n_fail_cases=args.n_fail_cases,
        )


if __name__ == "__main__":
    main()
