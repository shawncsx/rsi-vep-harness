"""基础单元测试：不依赖 Ollama 或完整数据。运行：python tests/test_runtime.py"""
from __future__ import annotations

import os
import random
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rsi_vep.runtime import HarnessRuntime, run_harness  # noqa: E402
from rsi_vep.schema import (  # noqa: E402
    DERIVED_FEATURES,
    SCORES,
    SEED_HARNESS,
    HarnessError,
    apply_ops,
    canonical,
    diff_summary,
    random_ops,
    validate_harness,
)


def make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    cols = {}
    for s in SCORES:
        cols[s] = rng.normal(size=n) + 0.8 * y + (0.0 if s != "HyenaDNA" else 1e-7 * rng.normal(size=n))
    df = pd.DataFrame(cols)
    df["label"] = y
    return df


class TestSchema(unittest.TestCase):
    def test_seed_valid(self):
        h = validate_harness(SEED_HARNESS)
        self.assertEqual(h["model"]["type"], "single_threshold")
        self.assertEqual(h["evidence"], ["CADD"])

    def test_invalid_edits(self):
        h = validate_harness(SEED_HARNESS)
        with self.assertRaises(HarnessError):
            apply_ops(h, [{"op": "remove_evidence", "value": "CADD"}])
        with self.assertRaises(HarnessError):
            apply_ops(h, [{"op": "set_evidence", "value": ["NOT_A_SCORE"]}])
        with self.assertRaises(HarnessError):
            apply_ops(h, [{"op": "set_decision", "key": "threshold", "value": 2.0}])
        with self.assertRaises(HarnessError):
            apply_ops(h, [{"op": "set_model", "value": {"type": "logistic", "params": {"C": -1}}}])
        with self.assertRaises(HarnessError):
            # 与父代完全相同的无效应编辑
            apply_ops(h, [{"op": "set_decision", "key": "threshold", "value": 0.5}])

    def test_edit_and_diff(self):
        h = validate_harness(SEED_HARNESS)
        h2 = apply_ops(h, [
            {"op": "add_evidence", "value": "GPN-MSA"},
            {"op": "set_preprocess", "key": "standardize", "value": True},
            {"op": "set_model", "value": {"type": "logistic", "params": {"C": 0.5}}},
            {"op": "set_decision", "key": "threshold_mode", "value": "tune"},
        ])
        self.assertEqual(h2["model"]["type"], "logistic")
        self.assertEqual(h2["model"]["params"]["C"], 0.5)
        self.assertIn("model:single_threshold→logistic", diff_summary(h, h2))
        self.assertNotEqual(canonical(h), canonical(h2))

    def test_defaults_filled(self):
        h = validate_harness({**SEED_HARNESS, "model": {"type": "gradient_boosting", "params": {"max_depth": 3}}})
        self.assertEqual(h["model"]["params"]["max_depth"], 3)
        self.assertIn("max_iter", h["model"]["params"])

    def test_random_ops_always_valid(self):
        h = validate_harness(SEED_HARNESS)
        rng = random.Random(0)
        for _ in range(100):
            ops = random_ops(rng, h)
            child = apply_ops(h, ops)
            self.assertEqual(child, validate_harness(child))

    def test_derived_names(self):
        self.assertEqual(len(DERIVED_FEATURES), 10)


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.train = make_df(400, seed=0)
        self.test = make_df(150, seed=1)

    def test_seed_threshold(self):
        h = validate_harness(SEED_HARNESS)
        m = run_harness(h, self.train, self.train["label"].to_numpy(), self.test)
        self.assertIsNone(m["error"])
        self.assertEqual(len(m["pred"]), len(self.test))
        self.assertTrue(set(np.unique(m["pred"])).issubset({0, 1}))

    def test_all_model_types(self):
        base = validate_harness({
            "evidence": SCORES,
            "preprocess": {"standardize": True, "rank_transform": False, "clip": None},
            "derived": ["z_max", "z_mean", "vote_pos_2", "rank_mean"],
            "model": {"type": "logistic", "params": {"C": 1.0}},
            "decision": {"threshold": 0.5, "threshold_mode": "tune", "class_weight": "balanced", "calibrate": False},
        })
        for mtype in ["logistic", "tree", "gradient_boosting", "random_forest", "mlp", "ensemble", "weighted_sum"]:
            params = {}
            if mtype == "weighted_sum":
                params = {"weights": {s: 0.1 for s in SCORES}, "intercept": 0.0}
            if mtype == "mlp":
                params = {"hidden": [16, 8], "max_iter": 50}
            if mtype == "ensemble":
                params = {"member_a": "logistic", "member_b": "gradient_boosting", "weight_a": 0.4}
            if mtype == "random_forest":
                params = {"n_estimators": 50}
            if mtype == "gradient_boosting":
                params = {"max_iter": 50}
            h = dict(base)
            h["model"] = {"type": mtype, "params": params}
            m = run_harness(validate_harness(h), self.train, self.train["label"].to_numpy(), self.test)
            self.assertIsNone(m["error"], f"{mtype}: {m['error']}")
            self.assertEqual(len(m["proba"]), len(self.test))

    def test_deterministic(self):
        h = validate_harness({
            "evidence": ["CADD", "GPN-MSA"],
            "preprocess": {"standardize": False, "rank_transform": False, "clip": None},
            "derived": [],
            "model": {"type": "gradient_boosting", "params": {"max_iter": 50}},
            "decision": {"threshold": 0.5, "threshold_mode": "tune", "class_weight": None, "calibrate": False},
        })
        m1 = run_harness(h, self.train, self.train["label"].to_numpy(), self.test)
        m2 = run_harness(h, self.train, self.train["label"].to_numpy(), self.test)
        np.testing.assert_allclose(m1["proba"], m2["proba"])
        self.assertEqual(m1["threshold"], m2["threshold"])

    def test_double_threshold_uses_evidence_field(self):
        h = validate_harness({**SEED_HARNESS, "evidence": ["CADD", "GPN-MSA"]})
        h["model"]["params"]["score"] = "GPN-MSA"
        m = run_harness(h, self.train, self.train["label"].to_numpy(), self.test)
        self.assertIsNone(m["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
