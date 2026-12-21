#!/usr/bin/env python3
"""汇总所有实验 run，计算主表、学习曲线、消融对比、证据使用统计与配对 bootstrap 检验。

用法：python scripts/analyze_results.py
输出：results/summary.json, results/summary_tables.md
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.data import CHROM_HELDOUT, get_split_frames, load_data  # noqa: E402
from rsi_vep.evaluator import evaluate_config  # noqa: E402
from rsi_vep.metrics import bootstrap_ci  # noqa: E402
from rsi_vep.schema import SCORES, SEED_HARNESS, validate_harness  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "results", "runs")


def _f1_from_counts(tp, tn, fp, fn):
    tp = np.asarray(tp, dtype=float); tn = np.asarray(tn, dtype=float)
    fp = np.asarray(fp, dtype=float); fn = np.asarray(fn, dtype=float)
    denom_p = 2 * tp + fp + fn
    denom_n = 2 * tn + fn + fp
    f1p = np.where(denom_p > 0, 2 * tp / np.maximum(denom_p, 1e-12), 0.0)
    f1n = np.where(denom_n > 0, 2 * tn / np.maximum(denom_n, 1e-12), 0.0)
    return 0.5 * (f1p + f1n)


def fast_bootstrap_ci(y, pred, n_boot: int = 2000, seed: int = 0):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(int)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    tp = ((y == 1) & (pred == 1))[idx].sum(1)
    tn = ((y == 0) & (pred == 0))[idx].sum(1)
    fp = ((y == 0) & (pred == 1))[idx].sum(1)
    fn = ((y == 1) & (pred == 0))[idx].sum(1)
    vals = _f1_from_counts(tp, tn, fp, fn)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 3000, seed: int = 0):
    from sklearn.metrics import f1_score
    y = np.asarray(y).astype(int); a = np.asarray(pred_a).astype(int); b = np.asarray(pred_b).astype(int)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ya = y[idx]; aa = a[idx]; bb = b[idx]
    def counts(p):
        tp = ((ya == 1) & (p == 1)).sum(1); tn = ((ya == 0) & (p == 0)).sum(1)
        fp = ((ya == 0) & (p == 1)).sum(1); fn = ((ya == 1) & (p == 0)).sum(1)
        return _f1_from_counts(tp, tn, fp, fn)
    diffs = counts(aa) - counts(bb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"delta": float(f1_score(y, a, average="macro") - f1_score(y, b, average="macro")),
            "ci95": [float(lo), float(hi)], "p_value": float(min(1.0, p))}


def main() -> None:
    global RUNS_DIR
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "results", "runs"))
    ap.add_argument("--out-prefix", default="summary")
    args = ap.parse_args()
    RUNS_DIR = args.runs_dir
    frames = get_split_frames()
    y_test = frames["test"]["label"].to_numpy()
    y_seed_test = None
    runs = {}
    for path in sorted(glob.glob(os.path.join(RUNS_DIR, "run_*.json"))):
        d = json.load(open(path, "r", encoding="utf-8"))
        tag = d["tag"]; method = d["method"]
        config = d["best"]["config"]
        m_test = d["test_metrics"]
        runs[tag] = {
            "tag": tag,
            "method": method,
            "seed": d["seed"],
            "best_hid": d["best"]["hid"],
            "best_gen": d["best"].get("gen", 1 if method == "oneshot" else 0),
            "dev_f1": d["best"]["dev_metrics"]["macro_f1"],
            "dev_acc": d["best"]["dev_metrics"]["accuracy"],
            "dev_auroc": d["best"]["dev_metrics"]["auroc"],
            "test_f1": m_test["macro_f1"],
            "test_acc": m_test["accuracy"],
            "test_auroc": m_test["auroc"],
            "test_ci95": None,
            "seed_test_f1": 0.8961095609436374,
            "gain_dev": d["best"]["dev_metrics"]["macro_f1"] - 0.8973333333333333,
            "gain_test": m_test["macro_f1"] - 0.8961095609436374,
            "dev_test_gap": d["best"]["dev_metrics"]["macro_f1"] - m_test["macro_f1"],
            "config": config,
            "n_evidence": len(config["evidence"]),
            "model_type": config["model"]["type"],
            "wall_s": d.get("wall_s"),
            "llm_usage": d.get("llm_usage_run"),
            "history": d.get("history", []),
            "archive_full": d.get("archive_full", []),
            "candidates": d.get("candidates") if method == "oneshot" else None,
        }

    eval_cache = {}
    def cached_test_predictions(config):
        key = json.dumps(validate_harness(config), sort_keys=True, ensure_ascii=False)
        if key not in eval_cache:
            mm = evaluate_config(config, frames, mode="test", return_records=True)
            recs = mm.pop("_records")
            eval_cache[key] = (mm, recs["pred"].to_numpy())
        mm, pred = eval_cache[key]
        return dict(mm), pred.copy()

    # ---------------- 方法汇总（均值±标准差，跨 seed） ----------------
    methods: dict[str, dict] = {}
    for method in ["full", "full_agg", "score_only", "random", "oneshot"]:
        items = [r for r in runs.values() if r["method"] == method]
        if not items:
            continue
        def ms(key):
            vals = [r[key] for r in items if r[key] is not None]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "values": [float(v) for v in vals]}
        methods[method] = {
            "n_seeds": len(items),
            "dev_f1": ms("dev_f1"),
            "test_f1": ms("test_f1"),
            "test_auroc": ms("test_auroc"),
            "gain_dev": ms("gain_dev"),
            "gain_test": ms("gain_test"),
            "dev_test_gap": ms("dev_test_gap"),
            "best_gen": ms("best_gen"),
            "n_evidence": ms("n_evidence"),
        }
        if method in ("full", "full_agg", "score_only"):
            us = [r["llm_usage"] for r in items if r["llm_usage"]]
            methods[method]["llm"] = {
                "calls_mean": float(np.mean([u["calls"] for u in us])),
                "prompt_tokens_mean": float(np.mean([u["prompt_tokens"] for u in us])),
                "completion_tokens_mean": float(np.mean([u["completion_tokens"] for u in us])),
                "time_s_mean": float(np.mean([u["total_time_s"] for u in us])),
            }
            methods[method]["wall_s_mean"] = float(np.mean([r["wall_s"] for r in items if r["wall_s"]]))
        # 候选合法性
        if method == "oneshot":
            rates = [len(r["candidates"] or []) / 6.0 for r in items]
            methods[method]["candidate_valid_rate"] = float(np.mean(rates)) if rates else 0.0
            methods[method]["n_candidates_total"] = 6 * len(items)
            methods[method]["n_candidates_valid"] = int(sum(len(r["candidates"] or []) for r in items))
        else:
            valid = total = 0
            for r in items:
                log_path = os.path.join(RUNS_DIR, f"log_{r['tag']}.jsonl")
                if os.path.exists(log_path):
                    for line in open(log_path, "r", encoding="utf-8"):
                        e = json.loads(line)
                        if e.get("event") == "eval" and e.get("gen", 0) > 0:
                            total += 1
                            valid += 1 if e.get("valid") else 0
            methods[method]["candidate_valid_rate"] = valid / max(total, 1)
            methods[method]["n_candidates_total"] = total
            methods[method]["n_candidates_valid"] = valid

    # ---------------- 学习曲线（逐代 archive best，跨 seed 均值） ----------------
    curves: dict[str, dict] = {}
    for method in ["full", "full_agg", "score_only", "random"]:
        items = [r for r in runs.values() if r["method"] == method]
        if not items:
            continue
        max_gen = max(len(r["history"]) for r in items)
        best_by_gen = defaultdict(list)
        genmax_by_gen = defaultdict(list)
        for r in items:
            best_by_gen[0].append(0.897333)
            genmax_by_gen[0].append(0.897333)
            for h in r["history"]:
                best_by_gen[h["gen"]].append(h["archive_best_f1"])
                genmax_by_gen[h["gen"]].append(h["gen_max_f1"] if h.get("gen_max_f1") is not None else h["archive_best_f1"])
        curves[method] = {
            "gens": list(range(0, max_gen + 1)),
            "best_mean": [float(np.mean(best_by_gen[g])) for g in range(0, max_gen + 1)],
            "best_std": [float(np.std(best_by_gen[g])) for g in range(0, max_gen + 1)],
            "genmax_mean": [float(np.mean(genmax_by_gen[g])) for g in range(0, max_gen + 1)],
        }

    # ---------------- 证据使用与模型选择统计 ----------------
    evidence_stats: dict[str, dict] = {}
    for method in ["full", "full_agg", "score_only", "random"]:
        items = [r for r in runs.values() if r["method"] == method]
        elite_sets = []
        cand_sets = []
        elite_models = Counter()
        elite_prep = Counter()
        elite_decision = Counter()
        for r in items:
            for a in r["archive_full"]:
                cfg = a["config"]
                elite_sets.append(set(cfg["evidence"]))
                elite_models[cfg["model"]["type"]] += 1
                elite_prep["rank" if cfg["preprocess"]["rank_transform"] else ("std" if cfg["preprocess"]["standardize"] else "raw")] += 1
                elite_decision[cfg["decision"]["threshold_mode"]] += 1
            log_path = os.path.join(RUNS_DIR, f"log_{r['tag']}.jsonl")
            if os.path.exists(log_path):
                for line in open(log_path, "r", encoding="utf-8"):
                    e = json.loads(line)
                    if e.get("event") == "eval" and e.get("valid") and e.get("gen", 0) > 0:
                        cand_sets.append(set(e["config"]["evidence"]))
        evidence_stats[method] = {
            "elite_inclusion_rate": {s: float(np.mean([s in es for es in elite_sets])) if elite_sets else 0.0 for s in SCORES},
            "candidate_inclusion_rate": {s: float(np.mean([s in cs for cs in cand_sets])) if cand_sets else 0.0 for s in SCORES},
            "elite_model_types": dict(elite_models),
            "elite_preprocess": dict(elite_prep),
            "elite_decision": dict(elite_decision),
            "n_elites": len(elite_sets),
            "n_valid_candidates": len(cand_sets),
        }

    # ---------------- 最终 full 最优 vs 基线：配对 bootstrap ----------------
    baselines = json.load(open(os.path.join(ROOT, "results", "baselines.json"), "r", encoding="utf-8"))
    full_items = sorted([r for r in runs.values() if r["method"] == "full"], key=lambda r: -r["dev_f1"])
    stat_tests = {}
    if full_items:
        best_full = full_items[0]
        _, pred_a = cached_test_predictions(best_full["config"])
        _, pred_seed = cached_test_predictions(validate_harness(SEED_HARNESS))
        stat_tests["full_best_vs_seed"] = paired_bootstrap(y_test, pred_a, pred_seed)
        for bname in ["gradient_boosting_all", "mlp_std_all", "logistic_std_all", "logistic_derived"]:
            _, pred_b = cached_test_predictions(baselines[bname]["config"])
            stat_tests[f"full_best_vs_{bname}"] = paired_bootstrap(y_test, pred_a, pred_b)
        for method in ["full_agg", "score_only", "random", "oneshot"]:
            items = sorted([r for r in runs.values() if r["method"] == method], key=lambda r: -r["dev_f1"])
            if items:
                _, pred_m = cached_test_predictions(items[0]["config"])
                stat_tests[f"full_best_vs_{method}_best"] = paired_bootstrap(y_test, pred_a, pred_m)

    # ---------------- 染色体留出稳健性检查 ----------------
    df = load_data()
    ho_mask = df["chrom"].isin(CHROM_HELDOUT).to_numpy()
    train_ho = df.loc[~ho_mask].reset_index(drop=True)
    ho_frames = {
        "dev_fit": train_ho,
        "dev_eval": train_ho.iloc[:0].copy(),
        "test": df.loc[ho_mask].reset_index(drop=True),
    }
    chrom_ho = {"heldout_chroms": CHROM_HELDOUT, "n_train": int((~ho_mask).sum()), "n_test": int(ho_mask.sum()), "results": {}}
    configs_to_check = {"seed": validate_harness(SEED_HARNESS)}
    if full_items:
        configs_to_check["full_best"] = full_items[0]["config"]
    for m in ["score_only", "random"]:
        items = sorted([r for r in runs.values() if r["method"] == m], key=lambda r: -r["dev_f1"])
        if items:
            configs_to_check[f"{m}_best"] = items[0]["config"]
    for bname in ["gradient_boosting_all", "mlp_std_all", "logistic_std_all"]:
        configs_to_check[bname] = baselines[bname]["config"]
    for name, cfg in configs_to_check.items():
        mm = evaluate_config(cfg, ho_frames, mode="test")
        mm.pop("_records", None)
        chrom_ho["results"][name] = {k: mm[k] for k in ["macro_f1", "accuracy", "auroc", "pred_pos_rate"]}

    # ---------------- 代表性轨迹（full_s0） ----------------
    traj = []
    log_path = os.path.join(RUNS_DIR, "log_full_s0.jsonl")
    if os.path.exists(log_path):
        for line in open(log_path, "r", encoding="utf-8"):
            e = json.loads(line)
            if e.get("event") == "eval" and e.get("gen", 0) > 0:
                traj.append({
                    "gen": e["gen"], "hid": e["hid"], "parent": e["parent"], "valid": e["valid"],
                    "macro_f1": e["metrics"].get("macro_f1"), "model_type": e["metrics"].get("model_type"),
                    "n_evidence": e["metrics"].get("n_evidence"),
                    "diff": e.get("diff"), "hypothesis": e.get("hypothesis"), "ops": e.get("ops"),
                })

    # ---------------- 写出 ----------------
    summary = {
        "runs": runs,
        "methods": methods,
        "curves": curves,
        "evidence_stats": evidence_stats,
        "stat_tests": stat_tests,
        "chrom_heldout": chrom_ho,
        "trajectory_full_s0": traj,
        "baselines": {k: {"dev_f1": v["dev"]["macro_f1"], "test_f1": v["test"]["macro_f1"],
                          "test_auroc": v["test"]["auroc"], "test_ci95": v["test_macro_f1_ci95"]}
                      for k, v in baselines.items()},
    }
    with open(os.path.join(ROOT, "results", f"{args.out_prefix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # markdown 表
    lines = ["# 结果汇总", "", "## 主结果（跨 seed 均值 ± 标准差）", "", "| 方法 | Dev macro-F1 | Test macro-F1 | Test AUROC | Test 相对 seed 提升 | 候选合法率 |", "|---|---|---|---|---|---|"]
    for m, s in methods.items():
        lines.append(f"| {m} | {s['dev_f1']['mean']:.4f} ± {s['dev_f1']['std']:.4f} | {s['test_f1']['mean']:.4f} ± {s['test_f1']['std']:.4f} | {s['test_auroc']['mean']:.4f} | {s['gain_test']['mean']:+.4f} | {s['candidate_valid_rate']*100:.1f}% |")
    lines += ["", "## 配对 bootstrap 检验", ""]
    for k, v in stat_tests.items():
        lines.append(f"- {k}: ΔF1={v['delta']:+.4f}, 95%CI={v['ci95'][0]:+.4f}..{v['ci95'][1]:+.4f}, p={v['p_value']:.3g}")
    lines += ["", "## 染色体留出测试", ""]
    for k, v in chrom_ho["results"].items():
        lines.append(f"- {k}: F1={v['macro_f1']:.4f}, AUROC={v['auroc']:.4f}")
    with open(os.path.join(ROOT, "results", f"{args.out_prefix}_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten results/{args.out_prefix}.json")


if __name__ == "__main__":
    main()
