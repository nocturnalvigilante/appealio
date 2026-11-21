"""appealio/llm.py: cost table, call logging and the decision model, with the OpenAI client mocked
(no network, no key)."""
import json
import math
from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from appealio import llm


class FakeCompletions:
    def __init__(self, top=None, parsed=None):
        self.top, self.parsed, self.calls = top, parsed, []

    def create(self, **kw):
        self.calls.append(kw)
        lp = NS(content=[NS(top_logprobs=[NS(token=t, logprob=v) for t, v in (self.top or [])])])
        return NS(usage=NS(prompt_tokens=1000, completion_tokens=1),
                  choices=[NS(logprobs=lp, message=NS(content="A"))])

    def parse(self, **kw):
        self.calls.append(kw)
        return NS(usage=NS(prompt_tokens=2000, completion_tokens=500), choices=[NS(message=NS(parsed=self.parsed, content=None))])


class FakeClient:
    def __init__(self, **kw):
        self.chat = NS(completions=FakeCompletions(**kw))
        self.embeddings = NS(create=lambda model, input: NS(usage=NS(prompt_tokens=10 * len(input)),
                                                            data=[NS(embedding=[1.0, 0.0])] * len(input)))


@pytest.fixture
def log(tmp_path, monkeypatch):
    f = tmp_path / "calls.jsonl"
    monkeypatch.setattr(llm, "_LOG", f)
    return f


def rows(f):
    return [json.loads(l) for l in f.open()]


def test_price_table():
    assert llm.price("gpt-4.1-mini", 1_000_000, 0) == pytest.approx(0.40)
    assert llm.price("gpt-5", 1_000_000, 1_000_000) == pytest.approx(11.25)
    assert llm.price("ft:gpt-4.1-mini:org::abc", 1_000_000, 0) == pytest.approx(0.80)  # fine-tune prefix
    assert llm.price("unknown-model", 10, 10) == 0.0


def test_log_writes_record(log):
    llm.log("unit", "gpt-5-mini", 1000, 100, t0=0.0)
    r = rows(log)[0]
    assert r["step"] == "unit" and r["in"] == 1000 and r["out"] == 100
    assert r["usd"] == pytest.approx((1000 * 0.25 + 100 * 2.0) / 1e6)
    llm.log("unit", "anthropic/claude-x", 1, 1, t0=0.0, usd=0.5)  # OpenRouter billed cost wins
    assert rows(log)[1]["usd"] == 0.5 and rows(log)[1]["provider"] == "openrouter"


def test_decide_probabilities_and_cost(log, monkeypatch):
    fake = FakeClient(top=[("A", math.log(.75)), ("B", math.log(.25)), ("C", -9.0)])
    monkeypatch.setattr(llm, "_client", fake)
    p = llm.decide("unit_decide", "state", "q?", {"yes": "Yes", "no": "No"})
    assert p["yes"] == pytest.approx(.75) and p["no"] == pytest.approx(.25)
    kw = fake.chat.completions.calls[0]
    assert kw["max_tokens"] == 1 and kw["temperature"] == 0 and kw["top_logprobs"] == 20
    assert "logit_bias" not in kw
    r = rows(log)[0]
    assert r["step"] == "unit_decide" and r["usd"] == pytest.approx(1000 * 0.40 / 1e6 + 1 * 1.60 / 1e6, abs=1e-8)


def test_decide_missing_option_floor_vs_bound(log, monkeypatch):
    monkeypatch.setattr(llm, "_client", FakeClient(top=[("A", 0.0), (" A", -20.0)]))
    assert llm.decide("u", "s", "q", {"yes": "Y", "no": "N"})["no"] == pytest.approx(0.0)  # saturates
    b = llm.decide("u", "s", "q", {"yes": "Y", "no": "N"}, bound_missing=True)["no"]
    assert b == pytest.approx(math.exp(-20) / (1 + math.exp(-20)))  # bounded by the smallest top-20 log-prob


def test_decide_constrain_sends_logit_bias(log, monkeypatch):
    fake = FakeClient(top=[("A", 0.0), ("B", -3.0)])
    monkeypatch.setattr(llm, "_client", fake)
    llm.decide("u", "s", "q", {"yes": "Y", "no": "N"}, constrain=True)
    assert fake.chat.completions.calls[0]["logit_bias"] == {"32": 100, "33": 100}  # o200k ids of "A", "B"


def test_parse_logs_cost(log, monkeypatch):
    class Out(BaseModel):
        x: int
    monkeypatch.setattr(llm, "_client", FakeClient(parsed=Out(x=3)))
    assert llm.parse("unit_parse", "sys", "user", Out, model="gpt-5-mini").x == 3
    assert rows(log)[0]["usd"] == pytest.approx((2000 * 0.25 + 500 * 2.0) / 1e6)


def test_embed_logs_cost(log, monkeypatch):
    monkeypatch.setattr(llm, "_client", FakeClient())
    v = llm.embed(["a", "b"], step="unit_embed")
    assert len(v) == 2 and rows(log)[0]["model"] == llm.EMBED_MODEL
    # 20 tokens cost $4e-7; the log used to round to 6 decimals and recorded $0 (bug found by this test)
    assert rows(log)[0]["usd"] == pytest.approx(20 * 0.02 / 1e6, abs=1e-9)
