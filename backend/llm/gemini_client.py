"""Gemini wrapper: disk cache, retry with backoff, rate limiting, usage counting.

Calls are cached (newer Gemini models ignore temperature, so the cache is what
makes experiments reproducible) by (model, prompt, schema) so
experiments are reproducible and API usage stays low.
"""
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import settings


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_model: dict = field(default_factory=dict)


def _text(content) -> str:
    """Newer Gemini models return a list of content parts; join the text parts."""
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)


class GeminiClient:
    def __init__(self, cache_dir: str | None = None):
        self.cache = Path(cache_dir or settings.llm_cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.usage = Usage()
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._models: dict[str, ChatGoogleGenerativeAI] = {}

    def _model(self, name: str) -> ChatGoogleGenerativeAI:
        if name not in self._models:
            self._models[name] = ChatGoogleGenerativeAI(
                model=name, google_api_key=settings.google_api_key, temperature=0, max_retries=1, timeout=90
            )
        return self._models[name]

    def _key(self, model: str, prompt: str, schema_name: str) -> Path:
        h = hashlib.sha256(f"{model}\n{schema_name}\n{prompt}".encode()).hexdigest()
        return self.cache / f"{h}.json"

    def _throttle(self):
        with self._lock:
            wait = max(settings.llm_min_interval_s, 60 / settings.gemini_rpm) - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()

    def _invoke(self, llm, prompt):
        for attempt in range(settings.llm_max_retries):
            try:
                self._throttle()
                return llm.invoke(prompt)
            except Exception as e:
                msg = str(e)
                daily = "RESOURCE_EXHAUSTED" in msg and ("PerDay" in msg or "per day" in msg.lower())
                if attempt == settings.llm_max_retries - 1 or "NOT_FOUND" in msg or "INVALID_ARGUMENT" in msg or daily:
                    raise
                time.sleep(2**attempt)

    def _record(self, model: str, msg):
        meta = getattr(msg, "usage_metadata", None) or {}
        i, o = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
        self.usage.calls += 1
        self.usage.input_tokens += i
        self.usage.output_tokens += o
        m = self.usage.by_model.setdefault(model, {"calls": 0, "in": 0, "out": 0})
        m["calls"] += 1
        m["in"] += i
        m["out"] += o

    def generate(self, prompt: str, model: str | None = None) -> str:
        model = model or settings.llm_fast_model
        path = self._key(model, prompt, "text")
        if path.exists():
            self.usage.cache_hits += 1
            return json.loads(path.read_text())["text"]
        msg = self._invoke(self._model(model), prompt)
        self._record(model, msg)
        text = _text(msg.content)
        path.write_text(json.dumps({"text": text}))
        return text

    def is_cached_structured(self, prompt: str, schema, model: str | None = None) -> bool:
        """True if this exact structured call is already on disk (so running it costs no API request)."""
        model = model or settings.llm_fast_model
        return self._key(model, prompt, schema.__name__ + json.dumps(schema.model_json_schema(), sort_keys=True)).exists()

    def structured(self, prompt: str, schema, model: str | None = None):
        """Return an instance of the pydantic `schema` class."""
        model = model or settings.llm_fast_model
        path = self._key(model, prompt, schema.__name__ + json.dumps(schema.model_json_schema(), sort_keys=True))
        if path.exists():
            self.usage.cache_hits += 1
            return schema.model_validate_json(path.read_text())
        llm = self._model(model).with_structured_output(schema, include_raw=True)
        out = self._invoke(llm, prompt)
        if out.get("parsed") is None:
            raise ValueError(f"Structured output failed: {out.get('parsing_error')}")
        self._record(model, out["raw"])
        path.write_text(out["parsed"].model_dump_json())
        return out["parsed"]
