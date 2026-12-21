#!/usr/bin/env python3
"""从 results/summary.json（Qwen3.5-4B 对照）与 results/summary_agnes.json（Agnes 主实验）生成技术报告图。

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
    "font.size": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
})
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
S4 = json.load(open(os.path.join(ROOT, "results", "summary.json"), "r", encoding="utf-8"))
SA = json.load(open(os.path.join(ROOT, "results", "summary_agnes.json"), "r", encoding="utf-8"))
B = json.load(open(os.path.join(ROOT, "results", "baselines.json"), "r", encoding="utf-8"))

COLORS = {"full": "#c0392b", "full_agg": "#e67e22", "score_only": "#2c6fbb", "random": "#7f8c8d", "oneshot": "#8e44ad"}
MODEL_COL = {"4b": "#8fb3d9", "agnes": "#c0392b"}


def box(ax, x, y, w, h, title, body="", fc="#eef3fb", ec="#2c5aa0", tfs=10.3, fs=8.3, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", lw=lw, ec=ec, fc=fc))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color="#1b2a41")
    if body:
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center", fontsize=fs, color="#33475b", linespacing=1.35)


def arrow(ax, p1, p2, label="", rad=0.0, color="#2c5aa0", fs=8.0, lx=0.0, ly=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def fig1_system():
    fig, ax = plt.subplots(figsize=(9.8, 5.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    box(ax, 0.02, 0.38, 0.21, 0.25, "数据与固定划分", "ClinVar coding 39,473 SNV\ndev_fit 20,723\ndev_eval 6,908\ntest 11,842（封存）", fc="#eef4fb", ec="#2c5aa0")
    box(ax, 0.295, 0.66, 0.27, 0.25, "Harness H（优化对象）", "evidence：15 选 k\npreprocess：std / rank / clip\nderived：共识特征\nmodel：LR / RF / HGB / MLP / 集成\ndecision：阈值 / 类别权重 / 校准", fc="#fdf1e3", ec="#c27a1a", fs=7.7)
    box(ax, 0.64, 0.66, 0.34, 0.25, "执行器 Runtime", "在 dev_fit 上 fit，在 dev_eval 上 predict\n→ macro-F1 / AUROC / FN、FP\n（确定性、无 LLM 评测）", fc="#e9f6ec", ec="#2e7d32")
    box(ax, 0.64, 0.35, 0.34, 0.21, "反馈信号", "full：指标 + 8 个失败样本（15 工具全字段）\nfull_agg：指标 + 失败聚合统计\nscore_only：仅标量指标", fc="#fff7ec", ec="#b9770e", fs=7.9)
    box(ax, 0.295, 0.35, 0.27, 0.21, "变异算子（LLM）", "主实验：Agnes-3.0-Flash（API，5 seeds）\n对照：Qwen3.5-4B（本地 Ollama，3 seeds）\n诊断 → 输出 JSON ops，1–2 候选/代", fc="#f3e9f7", ec="#7b3fa0", fs=7.7)
    box(ax, 0.295, 0.04, 0.27, 0.21, "归档与父代采样", "top-16 精英（去重）\n60% 选最优 / 40% 选 top-4", fc="#e8f1fb", ec="#2c5aa0", fs=7.9)
    box(ax, 0.64, 0.04, 0.34, 0.21, "最终评估（封存 test）", "最优 harness 在 dev_fit+dev_eval 重训\n只在 test 上评测一次\n并做配对 bootstrap 与留出染色体检查", fc="#f4f6f7", ec="#566573", fs=7.9)
    arrow(ax, (0.23, 0.54), (0.295, 0.70), "读取数据", rad=-0.1, lx=-0.012, ly=0.055)
    arrow(ax, (0.565, 0.785), (0.64, 0.785), "候选 H′")
    arrow(ax, (0.81, 0.66), (0.81, 0.56), "指标 + 失败样本")
    arrow(ax, (0.64, 0.455), (0.565, 0.455), "反馈 f", color="#2e7d32")
    arrow(ax, (0.43, 0.35), (0.43, 0.25), "候选 H′", color="#7b3fa0")
    arrow(ax, (0.295, 0.145), (0.23, 0.38), "采样父代", rad=-0.1, color="#2c5aa0")
    arrow(ax, (0.565, 0.145), (0.64, 0.145), "最优 H*", color="#566573")
    ax.text(0.5, 0.965, "RSI-VEP：Harness 级最小 RSI 闭环（L1：改 harness，不改模型权重）",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1b2a41")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_system.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _panel_curves(ax, summary, title, seeds_label):
    labels = {"full": "Full RSI（指标+逐样本失败样本）", "full_agg": "Full-agg（指标+失败聚合统计）",
              "score_only": "Score-only（仅标量指标）", "random": "Random（无 LLM）"}
    for m in ["full", "full_agg", "score_only", "random"]:
        c = summary["curves"].get(m)
        if not c:
            continue
        x = np.array(c["gens"]); y = np.array(c["best_mean"]); sd = np.array(c["best_std"])
        ax.plot(x, y, marker="o", ms=3.2, lw=1.7, color=COLORS[m], label=labels[m])
        ax.fill_between(x, y - sd, y + sd, color=COLORS[m], alpha=0.13, lw=0)
    oneshot = summary["methods"]["oneshot"]["dev_f1"]["mean"]
    ax.axhline(oneshot, ls="-.", lw=1.1, color=COLORS["oneshot"])
    ax.text(9.8, oneshot - 0.0007, f"one-shot 均值 {oneshot:.4f}", fontsize=7.5, color=COLORS["oneshot"], ha="right", va="top")
    ax.axhline(0.8973, ls=":", lw=1.1, color="#555555")
    ax.text(0.2, 0.8962, "seed 0.8973", fontsize=7.5, color="#444444", va="top")
    hgb = B["gradient_boosting_all"]["dev"]["macro_f1"]
    ax.axhline(hgb, ls="--", lw=1.1, color="#2e7d32")
    ax.text(0.2, hgb + 0.0005, f"expert HGB (dev) {hgb:.4f}", fontsize=7.5, color="#2e7d32", va="bottom")
    ax.set_title(f"{title}（{seeds_label}）", fontsize=9.8)
    ax.set_xlabel("迭代代数（generation）")
    ax.set_xticks(range(0, 11))
    ax.set_ylim(0.893, 0.932)


def fig2_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    _panel_curves(axes[0], S4, "（a）Qwen3.5-4B 本地小模型", "3 seeds")
    _panel_curves(axes[1], SA, "（b）Agnes-3.0-Flash API 强模型", "5 seeds")
    axes[0].set_ylabel("archive best dev macro-F1")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig2_learning_curves.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3_test_bars():
    methods = ["full", "full_agg", "score_only", "oneshot", "random"]
    labels = ["Full RSI", "Full-agg", "Score-only", "One-shot", "Random"]
    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for k, (model, summ, key) in enumerate([("Qwen3.5-4B", S4, "4b"), ("Agnes-3.0-Flash", SA, "agnes")]):
        means, stds, pts = [], [], []
        for m in methods:
            items = [r for r in summ["runs"].values() if r["method"] == m]
            vals = [r["test_f1"] for r in items]
            means.append(np.mean(vals)); stds.append(np.std(vals)); pts.append(vals)
        pos = x + (k - 0.5) * width
        ax.bar(pos, means, width, color=MODEL_COL[key], alpha=0.9, edgecolor="white", label=model)
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#333333", capsize=2.5, lw=1.0)
        for px, v in zip(pos, pts):
            jitter = np.linspace(-0.06, 0.06, len(v))
            ax.scatter(px + jitter, v, s=10, color="#1a1a1a", alpha=0.55, zorder=4, lw=0)
        for px, mu in zip(pos, means):
            ax.text(px, mu + 0.0014, f"{mu:.4f}", ha="center", va="bottom", fontsize=7.4, color="#222222")
    for yv, lab, col in [
        (B["logistic_derived"]["test"]["macro_f1"], f"专家 LR+派生 {B['logistic_derived']['test']['macro_f1']:.4f}", "#8e44ad"),
        (B["gradient_boosting_all"]["test"]["macro_f1"], f"专家 HGB {B['gradient_boosting_all']['test']['macro_f1']:.4f}", "#2e7d32"),
        (B["mlp_std_all"]["test"]["macro_f1"], f"专家 MLP {B['mlp_std_all']['test']['macro_f1']:.4f}", "#1b2a41"),
    ]:
        ax.axhline(yv, ls="--", lw=1.0, color=col, alpha=0.85)
        ax.plot([], [], ls="--", lw=1.0, color=col, label=lab)
    seed = B["seed_single_cadd3"]["test"]["macro_f1"]
    ax.axhline(seed, ls=":", lw=1.0, color="#666666")
    ax.text(-0.45, seed + 0.0003, f"seed test {seed:.4f}", fontsize=7.2, color="#555555", ha="left", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("封存 test macro-F1")
    ax.set_ylim(0.893, 0.9335)
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.set_title("封存 test 表现：两提案模型 × 方法（柱=跨 seed 均值；误差棒=±1 SD；黑点=各 seed）", fontsize=9.8)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_test_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4_evidence():
    es4, esa = S4["evidence_stats"], SA["evidence_stats"]
    order = sorted(SCORES, key=lambda s: -esa["full"]["elite_inclusion_rate"][s])
    methods = ["full", "full_agg", "score_only", "random"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.0), sharey=True)
    y = np.arange(len(order))
    h = 0.20
    for ax, es, title in [(axes[0], es4, "（a）Qwen3.5-4B（3 seeds）"), (axes[1], esa, "（b）Agnes-3.0-Flash（5 seeds）")]:
        for k, m in enumerate(methods):
            vals = [es[m]["elite_inclusion_rate"][s] for s in order]
            ax.barh(y + (k - 1.5) * h, vals, height=h, color=COLORS[m], alpha=0.86, label=m)
        ax.set_xlim(0, 1.02)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("归档精英中包含该工具的比率")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order, fontsize=8.0)
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, "fig4_evidence_selection.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_system()
    fig2_curves()
    fig3_test_bars()
    fig4_evidence()
    print("figures written to", OUT)
