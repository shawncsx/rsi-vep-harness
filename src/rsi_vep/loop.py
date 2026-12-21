"""RSI 主循环：propose → evaluate → select → archive。

每代流程（无人类介入）：
  1. 从归档中采样父代（偏向最优，同时保留探索）；
  2. 若为 full / score_only：把父代配置、dev_eval 指标与（full 时）失败样本交给 LLM 变异算子，
     由它输出结构化编辑候选；若为 random：随机采样合法编辑；
  3. 每个候选在 dev_fit 上拟合、在固定 dev_eval 上评测（唯一的外部反馈信号）；
  4. 按 dev_eval macro-F1 入档、去重、保留 top-k；
  5. 记录逐候选与逐代日志；循环结束后只在封存的 test 上评测最终最优 harness。
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Any

import numpy as np

from .archive import Archive, Individual
from .data import feature_stats
from .evaluator import evaluate_config
from .llm import OllamaClient
from .proposer import build_prompt, fmt_failure_summary, fmt_failures, propose
from .schema import SCORES, SEED_HARNESS, canonical, diff_summary, random_ops, validate_harness


def _strip_records(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def _log(path: str, obj: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def run_loop(
    method: str,
    frames: dict[str, Any],
    seed: int = 0,
    gens: int = 10,
    n_candidates: int = 2,
    client: OllamaClient | None = None,
    out_dir: str = "results/runs",
    archive_size: int = 16,
    n_fail_cases: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    if method not in ("full", "full_agg", "score_only", "random"):
        raise ValueError(method)
    if method != "random" and client is None:
        raise ValueError("full/full_agg/score_only 需要 LLM client")
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "llm_raw")
    os.makedirs(raw_dir, exist_ok=True)
    tag = f"{method}_s{seed}"
    log_path = os.path.join(out_dir, f"log_{tag}.jsonl")
    open(log_path, "w", encoding="utf-8").close()

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    stats = feature_stats(frames["dev_fit"])
    archive = Archive(max_size=archive_size)
    t_start = time.time()

    # ---------------- 第 0 代：种子 harness ----------------
    seed_cfg = validate_harness(SEED_HARNESS)
    m0 = evaluate_config(seed_cfg, frames, mode="dev")
    seed_ind = Individual(hid="g0-seed", config=seed_cfg, metrics=m0, gen=0, origin="seed")
    archive.add(seed_ind)
    _log(log_path, {"event": "eval", "gen": 0, "hid": "g0-seed", "origin": "seed", "valid": True, "metrics": m0, "config": seed_cfg})
    if verbose:
        print(f"[{tag}] seed macro-F1={m0['macro_f1']:.4f} acc={m0['accuracy']:.4f}", flush=True)

    best = seed_ind
    history: list[dict[str, Any]] = []
    llm_usage_before = client.usage.as_dict() if client else None

    for gen in range(1, gens + 1):
        parent = archive.sample_parent(rng)
        # 为了 full 反馈，重新拿到父代在 dev_eval 上的逐样本记录
        records = None
        failures_text = None
        if method == "full":
            pm = evaluate_config(parent.config, frames, mode="dev", return_records=True)
            records = pm["_records"]
            failures_text = fmt_failures(records, SCORES, n=n_fail_cases, rng=np_rng)
        elif method == "full_agg":
            pm = evaluate_config(parent.config, frames, mode="dev", return_records=True)
            records = pm["_records"]
            failures_text = fmt_failure_summary(records, SCORES, stats)
        extra = (
            f"## 归档上下文\n当前归档共 {len(archive)} 个 harness，归档最优 macro-F1 = {archive.best().score:.4f}，"
            f"父代 {parent.hid} 的 dev_eval macro-F1 = {parent.score:.4f}。"
        )

        candidates: list[dict[str, Any]] = []
        meta: dict[str, Any] = {"attempts": 0, "errors": [], "raw": [], "diagnosis": ""}
        if method == "random":
            for _ in range(n_candidates):
                ops = random_ops(rng, parent.config)
                try:
                    from .schema import apply_ops

                    child = apply_ops(parent.config, ops)
                    candidates.append({"ops": ops, "hypothesis": "random edit", "child": child, "diagnosis": "random"})
                except Exception:  # noqa: BLE001
                    continue
        else:
            assert client is not None
            candidates, meta = propose(
                client,
                parent.config,
                parent.metrics,
                stats,
                n_candidates=n_candidates,
                feedback=method if method in ("full", "full_agg") else "score_only",
                failures_text=failures_text,
                extra_context=extra,
                seed=seed * 100 + gen,
            )
            raw_path = os.path.join(raw_dir, f"{tag}_g{gen:02d}.json")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "gen": gen,
                        "parent": parent.hid,
                        "method": method,
                        "attempts": meta.get("attempts", 0),
                        "errors": meta.get("errors", []),
                        "diagnosis": meta.get("diagnosis", ""),
                        "raw_responses": meta.get("raw", []),
                        "prompt_chars": meta.get("user_prompt_chars", len(failures_text or "")),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        n_valid = 0
        gen_scores: list[float] = []
        seen_keys = {canonical(i.config) for i in archive.items.values()}
        for j, c in enumerate(candidates):
            hid = f"g{gen}-c{j}"
            diff = diff_summary(parent.config, c["child"])
            key = canonical(c["child"])
            dup = key in seen_keys
            seen_keys.add(key)
            m = evaluate_config(c["child"], frames, mode="dev")
            ok = bool(m.get("ok", False))
            if ok and not dup:
                n_valid += 1
                gen_scores.append(m["macro_f1"])
                ind = Individual(
                    hid=hid,
                    config=c["child"],
                    metrics=m,
                    gen=gen,
                    parent=parent.hid,
                    origin="random" if method == "random" else "llm",
                    hypothesis=c.get("hypothesis", ""),
                    diagnosis=c.get("diagnosis", ""),
                    diff=diff,
                )
                added = archive.add(ind)
                if m["macro_f1"] > best.score:
                    best = ind
            else:
                added = False
            _log(
                log_path,
                {
                    "event": "eval",
                    "gen": gen,
                    "hid": hid,
                    "parent": parent.hid,
                    "origin": "random" if method == "random" else "llm",
                    "valid": ok and not dup,
                    "ok": ok,
                    "duplicate": dup,
                    "error": m.get("error"),
                    "hypothesis": c.get("hypothesis", ""),
                    "diagnosis": c.get("diagnosis", ""),
                    "diff": diff,
                    "ops": c.get("ops", []),
                    "metrics": m,
                    "config": c["child"],
                },
            )
            if verbose:
                print(
                    f"[{tag}] g{gen} {hid} parent={parent.hid} valid={ok and not dup} "
                    f"macro-F1={m['macro_f1']:.4f} | {diff[:90]}",
                    flush=True,
                )

        ab = archive.best()
        assert ab is not None
        summary = {
            "event": "gen_summary",
            "gen": gen,
            "parent": parent.hid,
            "n_llm_outputs": len(candidates),
            "n_invalid_or_dup": len(candidates) - n_valid,
            "gen_mean_f1": float(np.mean(gen_scores)) if gen_scores else None,
            "gen_max_f1": float(np.max(gen_scores)) if gen_scores else None,
            "archive_best_f1": ab.score,
            "archive_best_hid": ab.hid,
            "archive_size": len(archive),
            "elapsed_s": round(time.time() - t_start, 1),
            "llm_attempts": meta.get("attempts", 0),
            "llm_errors": meta.get("errors", [])[:5],
        }
        history.append(summary)
        _log(log_path, summary)

    # ---------------- 最终：只用封存 test 评测最优 harness ----------------
    test_m = evaluate_config(best.config, frames, mode="test")
    seed_test_m = evaluate_config(seed_cfg, frames, mode="test")
    result = {
        "tag": tag,
        "method": method,
        "seed": seed,
        "gens": gens,
        "n_candidates": n_candidates,
        "llm_model": client.model if client else None,
        "wall_s": round(time.time() - t_start, 1),
        "history": history,
        "best": {"hid": best.hid, "gen": best.gen, "dev_metrics": best.metrics, "config": best.config},
        "test_metrics": test_m,
        "seed_test_metrics": seed_test_m,
        "archive": archive.history(),
        "archive_full": [
            {**i.summary(), "config": i.config, "metrics": i.metrics}
            for i in sorted(archive.items.values(), key=lambda x: (-x.score, x.gen))
        ],
        "llm_usage": client.usage.as_dict() if client else None,
        "llm_usage_run": (
            {
                k: client.usage.as_dict()[k] - (llm_usage_before or {}).get(k, 0)
                for k in client.usage.as_dict()
            }
            if client
            else None
        ),
    }
    with open(os.path.join(out_dir, f"run_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, f"best_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(best.config, f, ensure_ascii=False, indent=2)
    archive.save(os.path.join(out_dir, f"archive_{tag}.json"))
    if verbose:
        print(
            f"[{tag}] DONE best={best.hid} dev F1={best.score:.4f} | test F1={test_m['macro_f1']:.4f} "
            f"test AUROC={test_m['auroc']:.4f} wall={result['wall_s']}s",
            flush=True,
        )
    return result


def run_oneshot(
    frames: dict[str, Any],
    seed: int = 0,
    n_candidates: int = 6,
    client: OllamaClient | None = None,
    out_dir: str = "results/runs",
    n_fail_cases: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    """单轮基线：没有迭代，只从种子 harness 出发做一次 LLM 提议（带完整失败反馈）。"""
    assert client is not None
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "llm_raw")
    os.makedirs(raw_dir, exist_ok=True)
    tag = f"oneshot_s{seed}"
    rng = np.random.default_rng(seed)
    stats = feature_stats(frames["dev_fit"])
    seed_cfg = validate_harness(SEED_HARNESS)
    pm = evaluate_config(seed_cfg, frames, mode="dev", return_records=True)
    records = pm["_records"]
    failures_text = fmt_failures(records, SCORES, n=n_fail_cases, rng=rng)
    t0 = time.time()
    usage_before = client.usage.as_dict()
    cands, meta = propose(
        client,
        seed_cfg,
        pm,
        stats,
        n_candidates=n_candidates,
        feedback="full",
        failures_text=failures_text,
        extra_context="这是单轮（one-shot）提议：没有多代迭代，请一次给出你认为最好的候选。",
        seed=seed * 100 + 99,
    )
    with open(os.path.join(raw_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {k: v for k, v in meta.items() if k != "raw"}, "raw": meta.get("raw", [])}, f, ensure_ascii=False, indent=2)
    evals = []
    best_cfg, best_m, best_i = seed_cfg, pm, -1
    for j, c in enumerate(cands):
        m = evaluate_config(c["child"], frames, mode="dev")
        evals.append(
            {
                "hid": f"os-c{j}",
                "hypothesis": c.get("hypothesis", ""),
                "ops": c["ops"],
                "diff": diff_summary(seed_cfg, c["child"]),
                "metrics": _strip_records(m),
                "config": c["child"],
            }
        )
        if m.get("ok") and m["macro_f1"] > best_m["macro_f1"]:
            best_cfg, best_m, best_i = c["child"], m, j
    test_m = evaluate_config(best_cfg, frames, mode="test")
    result = {
        "tag": tag,
        "method": "oneshot",
        "seed": seed,
        "n_candidates_requested": n_candidates,
        "n_candidates_valid": len(cands),
        "llm_errors": meta.get("errors", []),
        "diagnosis": meta.get("diagnosis", ""),
        "seed_dev_metrics": _strip_records(pm),
        "seed_test_metrics": evaluate_config(seed_cfg, frames, mode="test"),
        "candidates": evals,
        "best": {"hid": f"os-c{best_i}" if best_i >= 0 else "seed", "dev_metrics": _strip_records(best_m), "config": best_cfg},
        "test_metrics": test_m,
        "llm_usage": {k: client.usage.as_dict()[k] - usage_before[k] for k in client.usage.as_dict()},
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, f"run_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, f"best_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[{tag}] candidates valid={len(cands)} best dev F1={_strip_records(best_m)['macro_f1']:.4f} test F1={test_m['macro_f1']:.4f}", flush=True)
    return result
