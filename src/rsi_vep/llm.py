"""本地 LLM 客户端（Ollama /api/chat），带 JSON 模式、重试与用量统计。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import requests


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_time_s: float = 0.0
    errors: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_time_s": round(self.total_time_s, 2),
            "errors": self.errors,
        }


class OllamaClient:
    def __init__(
        self,
        model: str = "Qwen3.5:4B",
        url: str = "http://127.0.0.1:11434",
        num_ctx: int = 8192,
        temperature: float = 0.25,
        top_p: float = 0.9,
        num_predict: int = 900,
        timeout: int = 300,
        think: bool = False,
    ):
        self.model = model
        self.url = url.rstrip("/")
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.top_p = top_p
        self.num_predict = num_predict
        self.timeout = timeout
        self.think = think
        self.usage = Usage()

    def chat_json(
        self,
        system: str,
        user: str,
        seed: int = 0,
        temperature: float | None = None,
        num_predict: int | None = None,
        max_retries: int = 2,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature if temperature is None else temperature,
                "top_p": self.top_p,
                "seed": int(seed),
                "num_predict": self.num_predict if num_predict is None else num_predict,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.time()
            try:
                resp = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                self.usage.calls += 1
                self.usage.prompt_tokens += int(data.get("prompt_eval_count", 0) or 0)
                self.usage.completion_tokens += int(data.get("eval_count", 0) or 0)
                self.usage.total_time_s += time.time() - t0
                return str(data.get("message", {}).get("content", ""))
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                self.usage.errors += 1
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Ollama 调用失败：{last_err}")
