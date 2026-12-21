#!/usr/bin/env python3
"""从 results/summary.json 生成技术报告图（PNG, 220 dpi）。

用法：python scripts/make_figures.py
输出：docs/figures/fig1_system.png, fig2_learning_curves.png, fig3_test_comparison.png, fig4_evidence_selection.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from rsi_vep.schema import SCORES  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
})
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(ROOT, "results", "summary.json"), "r", encoding="utf-8"))
B = json.load(open(os.path.join(ROOT, "results", "baselines.json"), "r", encoding="utf-8"))

COLORS = {"full": "#c0392b", "full_agg": "#e67e22", "score_only": "#2c6fbb", "random": "#7f8c8d", "oneshot": "#8e44ad", "seed": "#95a5a6"}


def box(ax, x, y, w, h, title, body="", fc="#eef3fb", ec="#2c5aa0", tfs=10.5, fs=8.6, lw=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", lw=lw, ec=ec, fc=fc, ls=ls))
    if body:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color="#1b2a41")
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=fs, color="#33475b", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color="#1b2a41")


def arrow(ax, p1, p2, label="", rad=0.0, color="#2c5aa0", fs=8.2, lx=0.0, ly=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def fig1_system():
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    box(ax, 0.02, 0.40, 0.21, 0.24, "数据与固定划分", "ClinVar coding 39,473 SNV\ndev_fit 20,723\ndev_eval 6,908\ntest 11,842（封存）", fc="#eef4fb", ec="#2c5aa0")
    box(ax, 0.30, 0.66, 0.26, 0.24, "Harness H（优化对象）", "evidence：15 选 k\npreprocess：std / rank / clip\nderived：共识特征\nmodel：LR / RF / HGB / MLP / 集成\ndecision：阈值 / 类别权重 / 校准", fc="#fdf1e3", ec="#c27a1a", fs=8.0)
    box(ax, 0.64, 0.66, 0.33, 0.24, "执行器 Runtime", "在 dev_fit 上 fit\n在 dev_eval 上 predict\n→ macro-F1 / AUROC / FN、FP\n（确定性、无 LLM 评测）", fc="#e9f6ec", ec="#2e7d32")
    box(ax, 0.64, 0.36, 0.33, 0.20, "反馈信号", "full：指标 + 8 个失败样本（FN/FP）\nscore_only：仅标量指标\nrandom：无 LLM，随机合法编辑", fc="#fff7ec", ec="#b9770e", fs=8.0)
    box(ax, 0.30, 0.36, 0.26, 0.20, "变异算子（本地 LLM）", "Qwen3.5-4B via Ollama\n诊断错误 → 输出 JSON ops\n1–2 个候选/代", fc="#f3e9f7", ec="#7b3fa0")
    box(ax, 0.30, 0.05, 0.26, 0.20, "归档与父代采样", "top-16 精英（去重）\n60% 选最优 / 40% 选 top-4", fc="#e8f1fb", ec="#2c5aa0")
    box(ax, 0.64, 0.05, 0.33, 0.20, "最终评估（封存 test）", "最优 harness 在 dev_fit+dev_eval 重训\n只在 test 上评测一次\n并做配对 bootstrap 与留出染色体检查", fc="#f4f6f7", ec="#566573", fs=8.0)
    arrow(ax, (0.23, 0.56), (0.30, 0.70), "读取数据", rad=-0.1, lx=-0.01, ly=0.055)
    arrow(ax, (0.56, 0.78), (0.64, 0.78), "候选 H′")
    arrow(ax, (0.805, 0.66), (0.805, 0.56), "指标 + 失败样本")
    arrow(ax, (0.64, 0.46), (0.56, 0.46), "反馈 f", color="#2e7d32")
    arrow(ax, (0.40, 0.36), (0.40, 0.25), "候选 H′", color="#7b3fa0")
    arrow(ax, (0.30, 0.15), (0.22, 0.40), "采样父代", rad=-0.1, color="#2c5aa0")
    arrow(ax, (0.56, 0.15), (0.64, 0.15), "最优 H*", color="#566573")
    ax.text(0.5, 0.965, "RSI-VEP：Harness 级最小递归自我改进闭环（L1：改进 harness，不改模型权重）",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1b2a41")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_system.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig2_curves():
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    labels = {"full": "Full RSI（指标+失败样本）", "full_agg": "Full-agg（指标+失败聚合统计）", "score_only": "Score-only（仅标量指标）", "random": "Random（无 LLM）"}
    for m in ["full", "full_agg", "score_only", "random"]:
        c = S["curves"].get(m)
        if not c:
            continue
        x = np.array(c["gens"]); y = np.array(c["best_mean"]); sd = np.array(c["best_std"])
        ax.plot(x, y, marker="o", ms=4, lw=1.9, color=COLORS[m], label=labels[m])
        ax.fill_between(x, y - sd, y + sd, color=COLORS[m], alpha=0.14, lw=0)
    ax.axhline(0.8973, ls=":", lw=1.2, color="#555555")
    ax.text(6.2, 0.8962, "seed harness 0.8973", fontsize=8, color="#444444", va="top")
    hgb_dev = B["gradient_boosting_all"]["dev"]["macro_f1"]
    ax.axhline(hgb_dev, ls="--", lw=1.2, color="#2e7d32")
    ax.text(0.15, hgb_dev + 0.0005, f"expert HGB (dev) {hgb_dev:.4f}", fontsize=8, color="#2e7d32", va="bottom")
    if "oneshot" in S["methods"]:
        os_dev = S["methods"]["oneshot"]["dev_f1"]["mean"]
        ax.axhline(os_dev, ls="-.", lw=1.1, color=COLORS["oneshot"])
        ax.text(0.15, os_dev - 0.0006, f"one-shot (dev) {os_dev:.4f}", fontsize=8, color=COLORS["oneshot"], va="top")
    ax.set_xlabel("迭代代数（generation）")
    ax.set_ylabel("archive best dev macro-F1")
    ax.set_xticks(range(0, 11))
    ax.set_ylim(0.893, 0.932)
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title("图 2  不同反馈机制下的 dev 最优曲线（3 seeds 均值 ± 标准差）", fontsize=10.5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_learning_curves.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3_test_bars():
    groups = [("Seed\nharness", [r["test_f1"] for r in S["runs"].values() if r["method"] == "full"], "#95a5a6", None)]
    # per-method seeds
    labels = [("Full RSI", "full"), ("Full-agg", "full_agg"), ("Score-only", "score_only"), ("Random", "random"), ("One-shot", "oneshot")]
    names, means, stds, pts, cols, cis = [], [], [], [], [], []
    for name, m in labels:
        items = [r for r in S["runs"].values() if r["method"] == m]
        vals = [r["test_f1"] for r in items]
        names.append(name); means.append(np.mean(vals)); stds.append(np.std(vals));
        pts.append(vals); cols.append(COLORS[m])
        # 均值 CI 用各 run test_f1 的 min/max 简易误差
        cis.append((min(vals), max(vals)))
    # baselines
    for name, key in [("Expert LR", "logistic_derived"), ("Expert HGB", "gradient_boosting_all"), ("Expert MLP", "mlp_std_all")]:
        names.append(name); b = B[key]
        means.append(b["test"]["macro_f1"]); stds.append(0); pts.append([b["test"]["macro_f1"]])
        cols.append("#2e7d32"); cis.append(tuple(b["test_macro_f1_ci95"]))
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    ax.bar(x, means, color=cols, alpha=0.82, width=0.62, edgecolor="white")
    for i, (v, p) in enumerate(zip(means, pts)):
        if len(p) > 1:
            ax.errorbar(i, v, yerr=[[v - cis[i][0]], [cis[i][1] - v]], color="#333333", capsize=3, lw=1.1)
            ax.scatter(np.full(len(p), i) + np.linspace(-0.12, 0.12, len(p)), p, s=18, color="white", edgecolor="#222222", zorder=4, lw=0.8)
        else:
            lo, hi = cis[i]
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color="#333333", capsize=3, lw=1.1)
    seed = B["seed_single_cadd3"]["test"]["macro_f1"]
    ax.axhline(seed, ls=":", lw=1.2, color="#555555")
    ax.text(len(names) - 0.45, seed - 0.0022, f"seed test = {seed:.4f}", fontsize=8, color="#444444", ha="right")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.6)
    ax.set_ylabel("test macro-F1")
    ax.set_ylim(0.885, 0.945)
    ax.set_title("图 3  封存 test 集上的最终表现（柱=跨 seed 均值/单次值；误差棒=范围或 95% bootstrap CI）", fontsize=10.2)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_test_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4_evidence():
    es = S["evidence_stats"]
    methods = [m for m in ["full", "full_agg", "score_only", "random"] if m in es]
    order = sorted(SCORES, key=lambda s: -(es["full"]["elite_inclusion_rate"][s] if "full" in es else 0))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    y = np.arange(len(order))
    h = 0.26
    cols = {"full": "#c0392b", "full_agg": "#e67e22", "score_only": "#2c6fbb", "random": "#7f8c8d"}
    for k, m in enumerate(methods):
        vals = [es[m]["elite_inclusion_rate"][s] for s in order]
        ax.barh(y + (k - (len(methods) - 1) / 2) * h, vals, height=h, color=cols[m], alpha=0.85, label=m)
    best_full = max([r for r in S["runs"].values() if r["method"] == "full"], key=lambda r: r["dev_f1"])
    chosen = set(best_full["config"]["evidence"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} ★" if s in chosen else s for s in order], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("进入归档精英的比例（包含该证据工具）")
    ax.set_xlim(0, 1.02)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("图 4  归档精英的证据工具使用率（★=最优 full harness 最终选中的 6 个工具）", fontsize=10.2)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_evidence_selection.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_system()
    fig2_curves()
    fig3_test_bars()
    fig4_evidence()
    print("figures written to", OUT)
