"""appealio/budget.py: the hard spending guard, driven through the real OpenAI SDK with a fake HTTP server
(httpx.MockTransport). No network, no key, no money."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

try:
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest
from openai import OpenAI

from appealio import budget


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger.json")
    for p in ("OPENAI", "OPENROUTER"):
        monkeypatch.delenv(f"APPEALIO_CAP_{p}", raising=False)
    return tmp_path / "ledger.json"


class Server:
    """Fake API: records what reached it and answers with fixed token usage."""

    def __init__(self, status=200, prompt=1000, completion=500, cost=None):
        self.status, self.prompt, self.completion, self.cost = status, prompt, completion, cost
        self.seen, self.lock = [], threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        with self.lock:
            self.seen.append((request.url.path, body))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "x"}})
        usage = {"prompt_tokens": self.prompt, "completion_tokens": self.completion,
                 "total_tokens": self.prompt + self.completion}
        if self.cost is not None:
            usage["cost"] = self.cost
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"object": "list", "model": body["model"], "usage": usage,
                                             "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]})
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"], "usage": usage,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})


def client(server, openrouter=False, retries=0):
    http = httpx.Client(transport=budget.GuardedTransport(httpx.MockTransport(server)))
    kw = {"base_url": "https://openrouter.ai/api/v1"} if openrouter else {}
    return OpenAI(api_key="sk-test", http_client=http, max_retries=retries, **kw)


def chat(c, model="gpt-5-mini", **kw):
    return c.chat.completions.create(model=model, messages=[{"role": "user", "content": "hi"}], **kw)


def test_caps_are_the_agreed_numbers():
    assert budget.CAPS == {"openai": 33.00, "openrouter": 20.00}


def test_actual_cost_is_recorded():
    s = Server(prompt=1000, completion=500)
    chat(client(s), max_completion_tokens=1000)
    raw = json.loads(budget.LEDGER.read_text())
    assert raw["spent"]["openai"] == pytest.approx((1000 * 0.25 + 500 * 2.0) / 1e6)
    assert raw["reserved"] == {} and raw["calls"] == 1


def test_openrouter_uses_billed_cost():
    s = Server(cost=0.0123)
    chat(client(s, openrouter=True), model="anthropic/claude-sonnet-5.5", max_tokens=100)
    assert budget.status()["openrouter"]["spent"] == pytest.approx(0.0123)
    assert budget.status()["openai"]["spent"] == 0


def test_call_over_cap_is_never_sent(monkeypatch):
    monkeypatch.setenv("APPEALIO_CAP_OPENAI", "0.60")   # 0.60 - 0.50 margin = $0.10 usable
    s = Server()
    with pytest.raises(budget.BudgetExceeded):
        chat(client(s), model="gpt-5", max_completion_tokens=20_000)   # worst case 0.22 > 0.10
    assert s.seen == []
    assert budget.status()["refused"] == 1


def test_env_cannot_raise_cap(monkeypatch):
    monkeypatch.setenv("APPEALIO_CAP_OPENAI", "1000")
    assert budget.status()["openai"]["cap"] == 33.00


def test_missing_output_limit_is_injected():
    s = Server()
    chat(client(s))
    assert s.seen[0][1]["max_completion_tokens"] == budget.DEFAULT_MAX_OUT
    chat(client(s, openrouter=True), model="google/gemini-3.8-flash")
    assert s.seen[1][1]["max_tokens"] == budget.DEFAULT_MAX_OUT


def test_unknown_model_refused():
    s = Server()
    with pytest.raises(budget.BudgetExceeded):
        chat(client(s, openrouter=True), model="anthropic/claude-opus-5.5", max_tokens=10)
    assert s.seen == []


def test_batch_and_finetune_blocked():
    s = Server()
    c = client(s)
    with pytest.raises(budget.BudgetExceeded):
        c.batches.create(input_file_id="f", endpoint="/v1/chat/completions", completion_window="24h")
    with pytest.raises(budget.BudgetExceeded):
        c.fine_tuning.jobs.create(training_file="f", model="gpt-4.1-mini")
    assert s.seen == []


def test_server_error_charged_full_worst_case_each_retry():
    s = Server(status=500)
    with pytest.raises(Exception):
        chat(client(s, retries=2), model="gpt-5-mini", max_completion_tokens=1000)
    assert len(s.seen) == 3                            # every retry attempt was reserved and charged
    st = budget.status()
    assert st["openai"]["spent"] > 3 * 1000 * 2.0 / 1e6 and st["openai"]["reserved"] == 0


def test_rate_limit_not_charged():
    s = Server(status=429)
    with pytest.raises(Exception):
        chat(client(s), max_completion_tokens=1000)
    assert budget.status()["openai"]["spent"] == 0


def test_parallel_calls_never_pass_cap(monkeypatch):
    monkeypatch.setenv("APPEALIO_CAP_OPENAI", "1.50")  # $1.00 usable after the margin
    s = Server(prompt=10, completion=40_000)           # each call really costs $0.08
    c = client(s)
    refused = []

    def one(_):
        try:
            chat(c, max_completion_tokens=40_000)
        except budget.BudgetExceeded:
            refused.append(1)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, range(60)))
    st = budget.status()
    assert st["openai"]["spent"] <= 1.00 and st["openai"]["reserved"] == 0
    assert refused and len(s.seen) + len(refused) == 60
    assert st["openai"]["spent"] == pytest.approx(len(s.seen) * 0.08)


def test_llm_module_clients_are_guarded():
    from appealio import llm
    assert isinstance(llm._client._client._transport, budget.GuardedTransport)


def test_bad_request_is_charged_in_full():
    s = Server(status=400)                             # e.g. "max_tokens reached": tokens may be billed
    with pytest.raises(Exception):
        chat(client(s), max_completion_tokens=1000)
    assert budget.status()["openai"]["spent"] > 1000 * 2.0 / 1e6
