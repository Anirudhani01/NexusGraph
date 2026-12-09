from pydantic import BaseModel

from backend.llm.groq_client import GroqClient


class Out(BaseModel):
    team: str


def _body(content):
    return {"model": "m", "choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


def test_generate_caches_and_counts(tmp_path, monkeypatch):
    c = GroqClient(cache_dir=str(tmp_path))
    calls = []
    monkeypatch.setattr(c, "_post", lambda payload: calls.append(payload) or _body("hello"))
    assert c.generate("q") == c.generate("q") == "hello"
    assert len(calls) == 1 and c.usage.calls == 1 and c.usage.cache_hits == 1
    assert c.usage.input_tokens == 5 and c.usage.output_tokens == 3


def test_structured_sends_json_schema_and_parses(tmp_path, monkeypatch):
    c = GroqClient(cache_dir=str(tmp_path))
    seen = {}
    monkeypatch.setattr(c, "_post", lambda p: seen.update(p) or _body('{"team": "Pune Platform"}'))
    assert c.structured("q", Out).team == "Pune Platform"
    assert seen["response_format"]["json_schema"]["name"] == "Out"
    assert c.structured("q", Out).team == "Pune Platform" and c.usage.calls == 1  # second is cached


def test_token_window_waits_instead_of_exceeding_limit(tmp_path, monkeypatch):
    import backend.llm.groq_client as g
    c = GroqClient(cache_dir=str(tmp_path))
    monkeypatch.setattr(g.settings, "groq_tpm_limit", 1000)
    sleeps = []
    clock = {"t": 1000.0}
    monkeypatch.setattr(g.time, "time", lambda: clock["t"])
    monkeypatch.setattr(g.time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__("t", clock["t"] + s)))
    c._wait_for_tokens(800)
    c._wait_for_tokens(800)  # would exceed 1000/min -> must wait for the first to age out
    assert sleeps and sum(sleeps) >= 60
