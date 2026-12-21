"""本地 LLM 客户端（Ollama /api/chat），带 JSON 模式、重试与用量统计。"""
from __future__ import annotations

import json
import os
import time
import threading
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

class OpenAICompatClient:
    """OpenAI 兼容 /chat/completions 客户端（用于更强提案模型，如 Agnes API）。

    只从环境变量读取 base_url / api_key，不把凭据写入仓库或日志。
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        base_url_env: str = "AGNES_BASE_URL",
        api_key_env: str = "AGNES_API_KEY",
        temperature: float = 0.25,
        max_tokens: int = 1600,
        timeout: int = 180,
        max_retries: int = 4,
        json_mode: bool = True,
    ):
        self.model = model or os.environ.get("AGNES_MODEL", "agnes-3.0-flash")
        self.base_url = (base_url or os.environ.get(base_url_env, "")).rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        if not self.base_url:
            raise RuntimeError(f"缺少 base_url：请设置环境变量 {base_url_env}")
        if not self.api_key:
            raise RuntimeError(f"缺少 API key：请设置环境变量 {api_key_env}")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.json_mode = json_mode
        self.usage = Usage()
        self._lock = threading.Lock()

    def chat_json(
        self,
        system: str,
        user: str,
        seed: int = 0,
        temperature: float | None = None,
        num_predict: int | None = None,
        max_retries: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if num_predict is None else num_predict,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err: Exception | None = None
        retries = self.max_retries if max_retries is None else max_retries
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"] or ""
                u = data.get("usage", {}) or {}
                with self._lock:
                    self.usage.calls += 1
                    self.usage.prompt_tokens += int(u.get("prompt_tokens", 0) or 0)
                    self.usage.completion_tokens += int(u.get("completion_tokens", 0) or 0)
                    self.usage.total_time_s += time.time() - t0
                return text
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                with self._lock:
                    self.usage.errors += 1
                time.sleep(min(2 ** attempt, 12) + 0.2 * attempt)
        raise RuntimeError(f"API 调用失败（{self.model}）：{last_err}")
