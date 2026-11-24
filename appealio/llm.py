"""Single entry point for every hosted model call in Appealio.

Every model call goes through this module, so each call is logged (step, model,
tokens, latency, cost) to logs/calls.jsonl for the cost analysis in the report.
OpenAI is the provider for the product. Model ids containing "/" (e.g.
"anthropic/claude-sonnet-5.5") are routed to OpenRouter (Lecture 7), which is used
for the cross-family judge and cross-model triage experiments; their cost is
taken from the usage accounting OpenRouter returns.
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

from appealio import budget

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

# Every request from both clients passes through the hard spending guard (appealio/budget.py):
# OpenAI is capped at $33 and OpenRouter at $20; a request that could pass its cap is never sent.
_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=6, http_client=budget.http_client())
_or_client = (OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1",
                     max_retries=6, timeout=180, http_client=budget.http_client())
              if os.environ.get("OPENROUTER_API_KEY") else None)
# OpenRouter: always return the billed cost. Logprob requests also require a provider that honours
# every parameter sent, so a logprobs call never silently lands on a provider without logprobs.
_OR_EXTRA = {"usage": {"include": True}}
_OR_LOGPROBS = {"usage": {"include": True}, "provider": {"require_parameters": True}}
_LOG = Path(os.environ.get("APPEALIO_LOG", ROOT / "logs" / "calls.jsonl"))
_lock = threading.Lock()

T = TypeVar("T", bound=BaseModel)


def client() -> OpenAI:
    return _client


def is_openrouter(model: str) -> bool:
    return "/" in model


def _cli(model: str) -> OpenAI:
    if is_openrouter(model):
        if _or_client is None:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        return _or_client
    return _client


def _extra(model: str, logprobs: bool = False) -> dict:
    return {"extra_body": _OR_LOGPROBS if logprobs else _OR_EXTRA} if is_openrouter(model) else {}


def _usd(u) -> float | None:
    """OpenRouter's billed cost for the call, if it returned one."""
    c = getattr(u, "cost", None)
    if c is None and getattr(u, "model_extra", None):
        c = u.model_extra.get("cost")
    return float(c) if c is not None else None


def price(model: str, tin: int, tout: int) -> float:
    key = "ft:gpt-4.1-mini" if model.startswith("ft:gpt-4.1-mini") else model
    pin, pout = PRICES.get(key, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1e6


def log(step: str, model: str, tin: int, tout: int, t0: float, usd: float | None = None) -> None:
    rec = {"ts": round(t0, 3), "step": step, "model": model, "in": tin, "out": tout,
           "secs": round(time.time() - t0, 2),
           "usd": round(usd if usd is not None else price(model, tin, tout), 8)}
    if is_openrouter(model):
        rec["provider"] = "openrouter"
    with _lock:
        _LOG.parent.mkdir(exist_ok=True)
        with _LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def _reasoning(model: str, effort: str | None) -> dict:
    return {"reasoning_effort": effort} if effort and model.split("/")[-1].startswith("gpt-5") else {}


def parse(step: str, system: str, user, schema: Type[T],
          model: str = CHEAP_MODEL, effort: str | None = "low") -> T:
    """Structured-output call. `user` may be a string or a list of content parts (vision)."""
    t0 = time.time()
    resp = _cli(model).chat.completions.parse(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema, **_reasoning(model, effort), **_extra(model))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0, _usd(u))
    msg = resp.choices[0].message
    if msg.parsed is None and msg.content:  # some providers return JSON text without parsing
        txt = msg.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        return schema.model_validate_json(txt)
    return msg.parsed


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
           bound_missing: bool = False, constrain: bool = False) -> dict[str, float]:
    """Decision model: one forward pass, returns a probability per option.

    Options are labelled A, B, C...; the model emits one token and we read the
    top-20 log-probabilities of those labels (the Jev/SemIf idea, on OpenAI).
    An option outside the top 20 gets log-prob -1e9 (probability ~0), which saturates
    the estimate. bound_missing=True instead uses the smallest top-20 log-prob, an upper
    bound on the missing option's true log-prob, so the margin stays finite and rankable.
    constrain=True is constrained decoding by logit masking (Lecture 8): logit_bias +100 on every option
    label token, so the next-token distribution collapses onto the labels while their ratios are kept;
    every option then appears in the top-20 and none is floored (OpenAI models only).
    """
    labels = [chr(65 + i) for i in range(len(options))]
    kw = {}
    if constrain and not is_openrouter(model):
        import tiktoken
        enc = tiktoken.encoding_for_model(model.removeprefix("ft:").split(":")[0])
        kw["logit_bias"] = {str(enc.encode(l)[0]): 100 for l in labels}
    t0 = time.time()
    resp = _cli(model).chat.completions.create(
        model=model, max_tokens=1, logprobs=True, top_logprobs=20, temperature=0,
        messages=decision_messages(state, question, options, system), **kw, **_extra(model, logprobs=True))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0, _usd(u))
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
    resp = _cli(model).chat.completions.create(model=model, messages=messages,
                                               **kw, **_reasoning(model, effort), **_extra(model))
    u = resp.usage
    log(step, model, u.prompt_tokens, u.completion_tokens, t0, _usd(u))
    return resp.choices[0].message


class _Prob(BaseModel):
    probability_A: float


def prob(step: str, state: str, question: str, options: dict[str, str], model: str,
         system: str | None = None) -> tuple[dict[str, float], str]:
    """Decision for models without log-probabilities (e.g. Claude, Gemini, the OpenRouter auto
    router): the model states P(option A) as a number. Returns (probabilities, model actually used)."""
    msgs = decision_messages(state, question, options, system)
    msgs[-1]["content"] = msgs[-1]["content"].replace(
        "Answer:", "Give the probability (0 to 1) that option A is correct, as JSON "
        '{"probability_A": <number>}. Output only the JSON.')
    t0 = time.time()
    kw = {} if model == "openrouter/auto" else {"response_format": {"type": "json_schema", "json_schema": {
        "name": "prob", "strict": True, "schema": _Prob.model_json_schema() | {"additionalProperties": False}}}}
    resp = _cli(model).chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=400,
                                               **kw, **_extra(model))
    u = resp.usage
    used = (resp.model or model) if is_openrouter(model) else model  # OpenAI returns dated ids not in PRICES
    log(step, used, u.prompt_tokens, u.completion_tokens, t0, _usd(u))
    import re
    txt = resp.choices[0].message.content or ""
    m = re.search(r"([01](?:\.\d+)?|\.\d+)", txt.split("probability_A")[-1])
    pa = min(1.0, max(0.0, float(m.group(1)))) if m else 0.5
    names = list(options)
    return {names[0]: pa, names[1]: 1 - pa}, used
