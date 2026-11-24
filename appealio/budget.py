"""Hard spending guard for every hosted model call.

Caps (USD, per provider, for the confirmation runs approved by the instructor):
    OpenAI      $33.00
    OpenRouter  $20.00

How it works
- Every HTTP request that the OpenAI SDK sends (both the OpenAI and the OpenRouter client in llm.py)
  goes through GuardedTransport. That covers parse/create/embeddings and any script that calls
  llm.client() directly, and it sees every retry attempt separately.
- Before a request is sent, its WORST-CASE cost is reserved: every byte of the request body counted as
  one input token (an over-count) plus the maximum output tokens at the model's list price plus 10%.
  If a request carries no output limit, one is added (64,000 tokens; the largest output in all logs
  is about 47,000). If spent + reserved + this request would pass (cap - margin), the request is
  refused with BudgetExceeded and is never sent.
- After the response, the reservation is replaced by the actual cost (OpenRouter's billed cost, or
  tokens x list price for OpenAI, cached tokens charged at full price). A failed request is charged
  its full reservation unless the API refused it outright (HTTP 401, 403, 404 or 429: auth, missing
  model or rate limit, never billed). Any other error, including 400, is charged in full.
- Unknown models, batch jobs, fine-tuning jobs and any other paid endpoint are refused (fail closed).
- The ledger (logs/budget_ledger.json) is shared by all threads and processes on this machine through
  a file lock. Spent never decreases. Run paid jobs from ONE machine only: each machine has its own ledger.

Commands:
    python -m appealio.budget status        # spent / reserved / remaining per provider
    python -m appealio.budget release-stale # charge (not refund) reservations left by dead processes
"""
import fcntl
import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

try:                    # openai>=3 ships its own fork, httpx2; older versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx

ROOT = Path(__file__).resolve().parent.parent

CAPS = {"openai": 33.00, "openrouter": 20.00}
MARGIN = 0.50          # stop this far below each cap, as a buffer for any price error
SAFETY = 1.10          # worst-case reservations are priced at list price + 10%
DEFAULT_MAX_OUT = 64_000

# USD per 1M tokens (input, output). OpenAI: list prices (same as llm.PRICES).
# OpenRouter: from https://openrouter.ai/api/v1/models, checked 2026-11-23.
PRICES = {
    "openai": {
        "gpt-5": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0), "gpt-5-nano": (0.05, 0.40),
        "gpt-4.1": (2.0, 8.0), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
        "ft:gpt-4.1-mini": (0.80, 3.20), "text-embedding-3-small": (0.02, 0.0),
    },
    "openrouter": {
        "anthropic/claude-sonnet-5.5": (2.0, 10.0), "anthropic/claude-haiku-5.5": (0.10, 0.50),
        "google/gemini-3.8-flash": (0.825, 4.125), "deepseek/deepseek-v3.2": (0.26, 0.38),
        "deepseek/deepseek-v4-flash": (0.09, 0.18), "qwen/qwen3.6-35b-a3b": (0.05, 0.70),
        "openai/gpt-5": (1.25, 10.0), "openai/gpt-5-mini": (0.25, 2.0),
    },
}

LEDGER = Path(os.environ.get("APPEALIO_BUDGET_LEDGER", ROOT / "logs" / "budget_ledger.json"))
_tlock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _caps() -> dict:
    """Caps can only be LOWERED from the environment (APPEALIO_CAP_OPENAI / APPEALIO_CAP_OPENROUTER)."""
    out = {}
    for p, c in CAPS.items():
        env = os.environ.get(f"APPEALIO_CAP_{p.upper()}")
        out[p] = min(c, float(env)) if env else c
    return out


@contextmanager
def _locked():
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with _tlock, open(LEDGER.with_suffix(".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            st = json.loads(LEDGER.read_text()) if LEDGER.exists() and LEDGER.stat().st_size else None
            if st is None:
                st = {"created": time.time(), "spent": {p: 0.0 for p in CAPS}, "reserved": {}, "calls": 0,
                      "refused": 0}
            yield st
            tmp = LEDGER.with_suffix(".tmp")
            tmp.write_text(json.dumps(st, indent=1))
            os.replace(tmp, LEDGER)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _reserved(st: dict, provider: str) -> float:
    return sum(r["usd"] for r in st["reserved"].values() if r["provider"] == provider)


def price(provider: str, model: str) -> tuple[float, float]:
    table = PRICES[provider]
    key = "ft:gpt-4.1-mini" if model.startswith("ft:gpt-4.1-mini") else model
    if key not in table:
        raise BudgetExceeded(f"no price on file for {provider} model {model!r}; refusing (fail closed). "
                             f"Add its list price to appealio/budget.py PRICES first.")
    return table[key]


def reserve(provider: str, usd: float, what: str = "") -> str:
    caps = _caps()
    refusal = None
    with _locked() as st:
        committed = st["spent"][provider] + _reserved(st, provider)
        if committed + usd > caps[provider] - MARGIN:
            st["refused"] += 1                    # saved to the ledger; the call is refused below
            refusal = (f"{provider} budget guard: spent ${st['spent'][provider]:.2f} + reserved "
                       f"${_reserved(st, provider):.2f} + this call's worst case ${usd:.4f} would pass the "
                       f"${caps[provider]:.2f} cap (minus ${MARGIN:.2f} margin). Call refused, nothing sent. "
                       f"{what}")
        else:
            rid = uuid.uuid4().hex
            st["reserved"][rid] = {"provider": provider, "usd": usd, "pid": os.getpid(), "ts": time.time(),
                                   "what": what}
    if refusal:
        raise BudgetExceeded(refusal)
    return rid


def settle(rid: str, actual_usd: float) -> None:
    with _locked() as st:
        r = st["reserved"].pop(rid, None)
        if r is None:
            return
        st["spent"][r["provider"]] += max(0.0, actual_usd)
        st["calls"] += 1


def status() -> dict:
    caps = _caps()
    with _locked() as st:
        return {p: {"cap": caps[p], "spent": round(st["spent"][p], 4), "reserved": round(_reserved(st, p), 4),
                    "remaining": round(caps[p] - st["spent"][p] - _reserved(st, p), 4)} for p in CAPS} | {
            "calls": st["calls"], "refused": st["refused"]}


def release_stale() -> int:
    """Reservations whose process has died are CHARGED at their full worst case (never refunded)."""
    n = 0
    with _locked() as st:
        for rid, r in list(st["reserved"].items()):
            try:
                os.kill(r["pid"], 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            if not alive:
                st["spent"][r["provider"]] += r["usd"]
                del st["reserved"][rid]
                n += 1
    return n


# ---------------------------------------------------------------- transport

_FREE_POST = ("/files",)            # uploads are free; what would spend them (batches, fine-tuning) is blocked
_PAID_POST = ("/chat/completions", "/embeddings")


def _provider(host: str) -> str | None:
    if host.endswith("openrouter.ai"):
        return "openrouter"
    if host.endswith("api.openai.com"):
        return "openai"
    return None


def _out_key(provider: str, model: str, body: dict) -> str:
    for k in ("max_completion_tokens", "max_tokens"):
        if k in body:
            return k
    return "max_completion_tokens" if provider == "openai" and model.startswith(("gpt-5", "o")) else "max_tokens"


def worst_case(provider: str, path: str, body: dict, nbytes: int) -> float:
    model = body.get("model", "")
    pin, pout = price(provider, model)
    n = int(body.get("n") or 1)
    if path.endswith("/embeddings"):
        return SAFETY * nbytes * pin / 1e6
    out = int(body.get(_out_key(provider, model, body)) or DEFAULT_MAX_OUT)
    return SAFETY * (nbytes * pin + n * out * pout) / 1e6


def actual_cost(provider: str, path: str, body: dict, data: dict) -> float | None:
    u = data.get("usage") or {}
    if provider == "openrouter" and u.get("cost") is not None:
        return float(u["cost"])
    if "prompt_tokens" not in u:
        return None
    pin, pout = price(provider, body.get("model", ""))
    return (u.get("prompt_tokens", 0) * pin + u.get("completion_tokens", 0) * pout) / 1e6


class GuardedTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport | None = None):
        self.inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        provider = _provider(request.url.host)
        path = request.url.path
        if request.method != "POST" or (provider and any(path.endswith(p) for p in _FREE_POST)):
            return self.inner.handle_request(request)
        if provider is None:
            raise BudgetExceeded(f"budget guard: POST to unknown host {request.url.host} refused")
        if not any(path.endswith(p) for p in _PAID_POST):
            raise BudgetExceeded(f"budget guard: {provider} endpoint {path} (batch/fine-tune/other) is blocked")
        raw = request.read()
        body = json.loads(raw or b"{}")
        if body.get("stream"):
            raise BudgetExceeded("budget guard: streaming requests are not supported; refused")
        if not path.endswith("/embeddings"):
            k = _out_key(provider, body.get("model", ""), body)
            if not body.get(k):
                body[k] = DEFAULT_MAX_OUT
                raw = json.dumps(body).encode()
                headers = {k2: v for k2, v in request.headers.items() if k2.lower() != "content-length"}
                request = httpx.Request(request.method, request.url, headers=headers, content=raw,
                                        extensions=request.extensions)
        wc = worst_case(provider, path, body, len(raw))
        rid = reserve(provider, wc, f"{body.get('model')} {path}")
        try:
            resp = self.inner.handle_request(request)
            resp.read()
        except BaseException:
            settle(rid, wc)                       # unknown outcome: charge the full worst case
            raise
        if resp.status_code in (401, 403, 404, 429):
            settle(rid, 0.0)                      # refused before any generation; not billed
            return resp
        cost = None
        if resp.status_code < 300:
            try:
                cost = actual_cost(provider, path, body, resp.json())
            except Exception:
                cost = None
        settle(rid, wc if cost is None else cost)
        return resp

    def close(self) -> None:
        self.inner.close()


def http_client(timeout: float | None = None) -> httpx.Client:
    kw = {"timeout": timeout} if timeout else {}
    return httpx.Client(transport=GuardedTransport(), **kw)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1))
    elif cmd == "release-stale":
        print(f"charged {release_stale()} stale reservation(s)")
        print(json.dumps(status(), indent=1))
    else:
        sys.exit(__doc__)
