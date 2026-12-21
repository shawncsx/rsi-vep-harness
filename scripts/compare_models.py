#!/usr/bin/env python3
"""对比两个提案模型（Agnes-3.0-Flash 主实验 vs Qwen3.5-4B 小模型对照）的正式结果。

输出 results/comparison_models.json / comparison_models.md：
  - 两模型在各方法上的均值±标准差（Agnes 5 seeds；4B 3 seeds；共同 seeds 0-2 单独对比）
  - 同 seed 配对差异（Agnes 5 seeds 内迭代 vs one-shot；共同 seeds 上 Agnes vs 4B）
  - dev–test gap 与配对 t 检验
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_runs(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", d, "run_*.json"))):
        x = json.load(open(p, "r", encoding="utf-8"))
        out[x["tag"]] = x
    return out


def main() -> None:
    a = load_runs("runs_agnes")
    b = load_runs("runs")
    methods = ["full", "full_agg", "score_only", "oneshot", "random"]

    def vals(runs, method, key, seeds=None):
        d = {}
        for tag, r in runs.items():
            if r["method"] != method:
                continue
            if seeds is not None and r["seed"] not in seeds:
                continue
            d[r["seed"]] = r["best"]["dev_metrics"]["macro_f1"] if key == "dev" else r["test_metrics"]["macro_f1"]
        return d

    summary = {"means": {}, "paired": {}}
    lines = ["# 两提案模型对比", "", "| 模型 | 方法 | n | Dev macro-F1 | Test macro-F1 | Gap(dev-test) |", "|---|---|---:|---|---|---|"]
    for name, runs in [("Agnes-3.0-Flash", a), ("Qwen3.5-4B", b)]:
        summary["means"][name] = {}
        for m in methods:
            if m not in {r["method"] for r in runs.values()}:
                continue
            devs = vals(runs, m, "dev"); tests = vals(runs, m, "test")
            keys = sorted(set(devs) & set(tests))
            dv = [devs[k] for k in keys]; tv = [tests[k] for k in keys]
            rec = {"n": len(keys), "dev_mean": float(np.mean(dv)), "dev_std": float(np.std(dv)),
                   "test_mean": float(np.mean(tv)), "test_std": float(np.std(tv)),
                   "gap_mean": float(np.mean(np.array(dv) - np.array(tv))),
                   "per_seed": {str(k): [round(devs[k], 4), round(tests[k], 4)] for k in keys}}
            summary["means"][name][m] = rec
            lines.append(f"| {name} | {m} | {len(keys)} | {rec['dev_mean']:.4f}±{rec['dev_std']:.4f} | {rec['test_mean']:.4f}±{rec['test_std']:.4f} | {rec['gap_mean']:+.4f} |")

    # 共同 seeds 0-2 对比
    common = [0, 1, 2]
    lines += ["", "## 共同 seeds 0–2 上的差值（Agnes − 4B）", "", "| 方法 | Dev Δ | Test Δ | Seed-level 列表 |", "|---|---:|---:|---|"]
    summary["common_seeds"] = {}
    for m in methods:
        if m == "random":
            continue
        da, db = vals(a, m, "dev", common), vals(b, m, "dev", common)
        ta, tb = vals(a, m, "test", common), vals(b, m, "test", common)
        ks = sorted(set(da) & set(db) & set(ta) & set(tb))
        dd = [da[k] - db[k] for k in ks]; td = [ta[k] - tb[k] for k in ks]
        summary["common_seeds"][m] = {"dev_deltas": dd, "test_deltas": td, "dev_delta_mean": float(np.mean(dd)), "test_delta_mean": float(np.mean(td))}
        lines.append(f"| {m} | {np.mean(dd):+.4f} | {np.mean(td):+.4f} | test: {[round(x,4) for x in td]} |")

    # Agnes 5 seeds 内：迭代 vs one-shot（同 seed 配对）
    lines += ["", "## Agnes 5 seeds：迭代方法 vs one-shot（同 seed 配对）", "", "| 对比 | Test Δ 均值 | 配对 t | p | Test Δ 列表 |", "|---|---:|---:|---:|---|"]
    os_t = vals(a, "oneshot", "test")
    for m in ["full", "full_agg", "score_only"]:
        mt = vals(a, m, "test")
        ks = sorted(set(mt) & set(os_t))
        diff = np.array([mt[k] - os_t[k] for k in ks])
        t, p = stats.ttest_rel([mt[k] for k in ks], [os_t[k] for k in ks])
        summary["paired"][f"Agnes_{m}_vs_oneshot_test"] = {"mean_diff": float(diff.mean()), "t": float(t), "p": float(p), "diffs": [float(x) for x in diff]}
        lines.append(f"| {m} vs oneshot | {diff.mean():+.4f} | {t:.2f} | {p:.4f} | {[round(float(x),4) for x in diff]} |")

    # 4B 3 seeds：迭代 vs one-shot
    os_tb = vals(b, "oneshot", "test")
    for m in ["full", "full_agg", "score_only"]:
        mt = vals(b, m, "test")
        ks = sorted(set(mt) & set(os_tb))
        diff = np.array([mt[k] - os_tb[k] for k in ks])
        t, p = stats.ttest_rel([mt[k] for k in ks], [os_tb[k] for k in ks])
        summary["paired"][f"4B_{m}_vs_oneshot_test"] = {"mean_diff": float(diff.mean()), "t": float(t), "p": float(p), "diffs": [float(x) for x in diff]}
        lines.append(f"| 4B {m} vs oneshot | {diff.mean():+.4f} | {t:.2f} | {p:.4f} | {[round(float(x),4) for x in diff]} |")

    with open(os.path.join(ROOT, "results", "comparison_models.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT, "results", "comparison_models.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
