"""Harness 评价器：在一个固定数据划分上拟合、预测并汇总指标。"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from .metrics import binary_metrics
from .runtime import run_harness
from .schema import SCORES, validate_harness


def evaluate_config(
    harness: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    mode: str = "dev",
    return_records: bool = False,
) -> dict[str, Any]:
    """mode='dev': fit on dev_fit, evaluate on dev_eval.
    mode='test': fit on dev_fit+dev_eval, evaluate on test.
    """
    h = validate_harness(harness)
    if mode == "dev":
        train_df, eval_df = frames["dev_fit"], frames["dev_eval"]
    elif mode == "test":
        train_df = pd.concat([frames["dev_fit"], frames["dev_eval"]], ignore_index=True)
        eval_df = frames["test"]
    else:
        raise ValueError(mode)
    t0 = time.time()
    res = run_harness(h, train_df, train_df["label"].to_numpy(), eval_df)
    if res["error"] is not None:
        return {
            "ok": False,
            "error": res["error"],
            "macro_f1": 0.0,
            "n": len(eval_df),
            "model_type": h["model"]["type"],
            "n_evidence": len(h["evidence"]),
            "n_derived": len(h["derived"]),
            "config_chars": len(json.dumps(h, ensure_ascii=False)),
            "threshold": None,
            "fit_seconds": res["fit_seconds"],
            "elapsed_s": round(time.time() - t0, 3),
        }
    y_true = eval_df["label"].to_numpy()
    m = binary_metrics(y_true, res["proba"], res["pred"])
    m.update(
        {
            "ok": True,
            "error": None,
            "threshold": res["threshold"],
            "fit_seconds": res["fit_seconds"],
            "elapsed_s": round(time.time() - t0, 3),
            "model_type": h["model"]["type"],
            "n_evidence": len(h["evidence"]),
            "n_derived": len(h["derived"]),
            "config_chars": len(json.dumps(h, ensure_ascii=False)),
            "preprocessed": bool(
                h["preprocess"]["standardize"]
                or h["preprocess"]["rank_transform"]
                or h["preprocess"]["clip"] is not None
            ),
            "threshold_mode": h["decision"]["threshold_mode"],
            "class_weight": h["decision"]["class_weight"],
            "calibrate": h["decision"]["calibrate"],
        }
    )
    if return_records:
        rec = pd.DataFrame(
            {
                "row": np.arange(len(eval_df)),
                "label": y_true,
                "proba": res["proba"],
                "pred": res["pred"],
            }
        )
        for s in SCORES:
            if s in eval_df.columns:
                rec[s] = eval_df[s].to_numpy()
        rec["error_type"] = np.where(
            rec["pred"] == rec["label"], "", np.where(rec["label"] == 1, "FN", "FP")
        )
        m["_records"] = rec
    return m
