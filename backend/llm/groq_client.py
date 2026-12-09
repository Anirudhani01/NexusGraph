"""Groq client (OpenAI-compatible API) with the same cache/usage behaviour as GeminiClient.

Free tier limits: ~1000 requests/day and 8000 tokens/minute, so besides the on-disk cache we
track a rolling one-minute token window and wait before a call that would exceed it.
"""
import hashlib
import json
import threading
import time
from collections import deque
from pathlib import Path

import httpx

from backend.config import settings
from backend.llm.gemini_client import Usage

URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    def __init__(self, cache_dir: str | None = None, model: str | None = None):
        self.cache = Path(cache_dir or ".cache/groq")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = model or settings.groq_model
        self.usage = Usage()
        self._lock = threading.Lock()
        self._window: deque[list] = deque()  # [time, tokens] over the last 60 s (entry is corrected after the call)

    def _path(self, model: str, prompt: str, schema_name: str) -> Path:
        return self.cache / (hashlib.sha256(f"{model}\n{schema_name}\n{prompt}".encode()).hexdigest() + ".json")

    def _wait_for_tokens(self, need: int):
        while True:
            with self._lock:
                now = time.time()
                while self._window and now - self._window[0][0] > 60:
                    self._window.popleft()
                used = sum(t for _, t in self._window)
                if used + need <= settings.groq_tpm_limit or not self._window:
                    entry = [now, need]
                    self._window.append(entry)
                    return entry
                wait = 60 - (now - self._window[0][0]) + 0.5
            time.sleep(max(wait, 0.5))

    def _post(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"}
        for attempt in range(5):
            entry = self._wait_for_tokens(len(json.dumps(payload["messages"])) // 3 + payload.get("max_completion_tokens", 1000))
            r = httpx.post(URL, headers=headers, json=payload, timeout=120)
            if r.status_code == 200:  # replace the worst-case reservation with what was really used
                entry[1] = r.json().get("usage", {}).get("total_tokens", entry[1])
            if r.status_code == 429:
                # per-minute limits clear quickly; a daily limit will keep failing and finally raise
                time.sleep(min(float(r.headers.get("retry-after", 2**attempt * 2)), 60))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Groq rate limit not cleared after retries (possibly the daily quota)")

    def _record(self, body: dict):
        u = body.get("usage", {})
        self.usage.calls += 1
        self.usage.input_tokens += u.get("prompt_tokens", 0)
        self.usage.output_tokens += u.get("completion_tokens", 0)
        m = self.usage.by_model.setdefault(body.get("model", self.model), {"calls": 0, "in": 0, "out": 0})
        m["calls"] += 1; m["in"] += u.get("prompt_tokens", 0); m["out"] += u.get("completion_tokens", 0)

    def generate(self, prompt: str, model: str | None = None, max_tokens: int = 1000) -> str:
        model = model or self.model
        path = self._path(model, prompt, "text")
        if path.exists():
            self.usage.cache_hits += 1
            return json.loads(path.read_text())["text"]
        body = self._post({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "reasoning_effort": "low", "max_completion_tokens": max_tokens})
        self._record(body)
        text = body["choices"][0]["message"]["content"] or ""
        path.write_text(json.dumps({"text": text}))
        return text

    def is_cached_structured(self, prompt: str, schema, model: str | None = None) -> bool:
        model = model or self.model
        return self._path(model, prompt, schema.__name__ + json.dumps(schema.model_json_schema(), sort_keys=True)).exists()

    def structured(self, prompt: str, schema, model: str | None = None, max_tokens: int = 1200):
        """Return an instance of the pydantic `schema` class (JSON-schema constrained output)."""
        model = model or self.model
        sj = schema.model_json_schema()
        path = self._path(model, prompt, schema.__name__ + json.dumps(sj, sort_keys=True))
        if path.exists():
            self.usage.cache_hits += 1
            return schema.model_validate_json(path.read_text())
        body = self._post({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "reasoning_effort": "low", "max_completion_tokens": max_tokens,
                           "response_format": {"type": "json_schema",
                                               "json_schema": {"name": schema.__name__, "schema": sj}}})
        self._record(body)
        out = schema.model_validate_json(body["choices"][0]["message"]["content"])
        path.write_text(out.model_dump_json())
        return out
