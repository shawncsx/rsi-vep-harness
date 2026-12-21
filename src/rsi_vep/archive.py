"""精英归档：去重、按 macro-F1 保留 top-k、供父代采样。"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

from .schema import canonical


@dataclass
class Individual:
    hid: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    gen: int
    parent: str | None = None
    origin: str = "seed"
    hypothesis: str = ""
    diagnosis: str = ""
    diff: str = ""

    @property
    def score(self) -> float:
        return float(self.metrics.get("macro_f1", 0.0))

    def summary(self) -> dict[str, Any]:
        return {
            "hid": self.hid,
            "gen": self.gen,
            "parent": self.parent,
            "origin": self.origin,
            "score": round(self.score, 5),
            "macro_f1": round(self.score, 5),
            "accuracy": round(float(self.metrics.get("accuracy", 0.0)), 5),
            "auroc": round(float(self.metrics.get("auroc", 0.0)), 5),
            "n_evidence": self.metrics.get("n_evidence"),
            "model_type": self.metrics.get("model_type"),
            "hypothesis": self.hypothesis,
            "diagnosis": self.diagnosis,
            "diff": self.diff,
        }


class Archive:
    def __init__(self, max_size: int = 16):
        self.max_size = max_size
        self.items: dict[str, Individual] = {}

    def __len__(self) -> int:
        return len(self.items)

    def add(self, ind: Individual) -> bool:
        key = canonical(ind.config)
        if key in self.items:
            return False
        self.items[key] = ind
        if len(self.items) > self.max_size:
            ordered = sorted(self.items.items(), key=lambda kv: (-kv[1].score, kv[1].gen))
            self.items = dict(ordered[: self.max_size])
        return True

    def best(self) -> Individual | None:
        if not self.items:
            return None
        return max(self.items.values(), key=lambda x: x.score)

    def top(self, k: int = 5) -> list[Individual]:
        return sorted(self.items.values(), key=lambda x: -x.score)[:k]

    def sample_parent(self, rng: random.Random) -> Individual:
        best = self.best()
        assert best is not None
        top = self.top(4)
        if len(top) == 1 or rng.random() < 0.6:
            return best
        others = [x for x in top if x.hid != best.hid]
        return rng.choice(others)

    def history(self) -> list[dict[str, Any]]:
        return [i.summary() for i in sorted(self.items.values(), key=lambda x: (-x.score, x.gen))]

    def save(self, path: str) -> None:
        payload = [
            {
                **i.summary(),
                "config": i.config,
                "metrics": i.metrics,
            }
            for i in sorted(self.items.values(), key=lambda x: (-x.score, x.gen))
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
