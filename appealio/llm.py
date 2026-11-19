"""Single entry point for every OpenAI call in Appealio.

Every model call goes through this module, so (1) the OpenAI API is the only
hosted model provider, and (2) each call is logged (step, model, tokens,
latency, cost) to logs/calls.jsonl for the cost analysis in the report.
"""
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Type, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CHEAP_MODEL = "gpt-5-mini"      # drafting / tool use on easy cases
STRONG_MODEL = "gpt-5"          # drafting on hard cases, critic, judge
DECISION_MODEL = "gpt-4.1-mini"  # logprob decision model (supports logprobs + fine-tuning)
DECISION_STRONG = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-small"

# USD per 1M tokens (input, output), OpenAI list prices used for the cost tables.
PRICES = {
    "gpt-5": (1.25, 10.0), "gpt-5-mini": (0.25, 2.0), "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1": (2.0, 8.0), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
    "ft:gpt-4.1-mini": (0.80, 3.20), "text-embedding-3-small": (0.02, 0.0),
}

_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=6)
_LOG = Path(os.environ.get("APPEALIO_LOG", ROOT / "logs" / "calls.jsonl"))
_lock = threading.Lock()

T = TypeVar("T", bound=BaseModel)


def client() -> OpenAI:
    return _client


def price(model: str, tin: int, tout: int) -> float:
    key = "ft:gpt-4.1-mini" if model.startswith("ft:gpt-4.1-mini") else model
    pin, pout = PRICES.get(key, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1e6


def log(step: str, model: str, tin: int, tout: int, t0: float) -> None:
    rec = {"ts": round(t0, 3), "step": step, "model": model, "in": tin, "out": tout,
           "secs": round(time.time() - t0, 2), "usd": round(price(model, tin, tout), 6)}
    with _lock:
        _LOG.parent.mkdir(exist_ok=True)
        with _LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def _reasoning(model: str, effort: str | None) -> dict:
    return {"reasoning_effort": effort} if effort and model.startswith("gpt-5") else {}


def parse(step: str, system: str, user, schema: Type[T],
          model: str = CHEAP_MODEL, effort: str | None = "low") -> T:
    """Structured-output call. `user` may be a string or a list of content parts (vision)."""
    t0 = time.time()
    resp = _client.chat.completions.parse(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema, **_reasoning(model, effort))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0)
    return resp.choices[0].message.parsed


def decision_messages(state: str, question: str, options: dict[str, str],
                      system: str | None = None) -> list[dict]:
    labels = [chr(65 + i) for i in range(len(options))]
    opts = "\n".join(f"{l}. {d}" for l, d in zip(labels, options.values()))
    sys_msg = system or ("You are a decision model. Read the state, then answer the question "
                         "with the single letter of the best option. Output only the letter.")
    return [{"role": "system", "content": sys_msg},
            {"role": "user", "content": f"STATE:\n{state}\n\nQUESTION: {question}\n\nOPTIONS:\n{opts}\n\nAnswer:"}]


def decide(step: str, state: str, question: str, options: dict[str, str],
           model: str = DECISION_MODEL, system: str | None = None,
           bound_missing: bool = False) -> dict[str, float]:
    """Decision model: one forward pass, returns a probability per option.

    Options are labelled A, B, C...; the model emits one token and we read the
    top-20 log-probabilities of those labels (the Jev/SemIf idea, on OpenAI).
    An option outside the top 20 gets log-prob -1e9 (probability ~0), which saturates
    the estimate. bound_missing=True instead uses the smallest top-20 log-prob, an upper
    bound on the missing option's true log-prob, so the margin stays finite and rankable.
    """
    labels = [chr(65 + i) for i in range(len(options))]
    t0 = time.time()
    resp = _client.chat.completions.create(
        model=model, max_tokens=1, logprobs=True, top_logprobs=20, temperature=0,
        messages=decision_messages(state, question, options, system))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0)
    top = resp.choices[0].logprobs.content[0].top_logprobs
    floor = min(t.logprob for t in top) if bound_missing and top else -1e9
    lp = {l: floor for l in labels}
    for t in top:
        k = t.token.strip().rstrip(".")
        if k in lp:
            lp[k] = max(lp[k], t.logprob)
    m = max(lp.values())
    ex = {k: math.exp(v - m) for k, v in lp.items()}
    z = sum(ex.values())
    return {name: ex[l] / z for l, name in zip(labels, options)}


def embed(texts: list[str], step: str = "embed") -> list[list[float]]:
    t0 = time.time()
    resp = _client.embeddings.create(model=EMBED_MODEL, input=texts)
    log(step, EMBED_MODEL, resp.usage.prompt_tokens, 0, t0)
    return [d.embedding for d in resp.data]


def chat(step: str, messages: list, model: str = CHEAP_MODEL, tools=None,
         effort: str | None = "low"):
    """Raw chat call (used by the tool-calling research agent). Returns the message."""
    t0 = time.time()
    kw = {"tools": tools} if tools else {}
    resp = _client.chat.completions.create(model=model, messages=messages,
                                           **kw, **_reasoning(model, effort))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0)
    return resp.choices[0].message
