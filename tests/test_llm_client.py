from pydantic import BaseModel

from backend.llm.gemini_client import GeminiClient, _text


def test_text_joins_parts():
    assert _text("a") == "a"
    assert _text([{"type": "text", "text": "o"}, {"type": "text", "text": "k"}]) == "ok"


def test_cache_hit_avoids_call(tmp_path, monkeypatch):
    c = GeminiClient(cache_dir=str(tmp_path))
    calls = []

    class Msg:
        content = "hello"
        usage_metadata = {"input_tokens": 3, "output_tokens": 2}

    monkeypatch.setattr(c, "_invoke", lambda llm, p: calls.append(p) or Msg())
    monkeypatch.setattr(c, "_model", lambda name: None)
    assert c.generate("q", model="m") == "hello"
    assert c.generate("q", model="m") == "hello"
    assert len(calls) == 1 and c.usage.calls == 1 and c.usage.cache_hits == 1
    assert c.usage.input_tokens == 3 and c.usage.output_tokens == 2
