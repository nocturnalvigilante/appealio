"""OpenAI Batch API path for bulk structured extraction (50% of list price).

appealio/llm.py makes synchronous calls only. This module is the bulk counterpart used by the
Wrongful-Denial Atlas (scripts/atlas_build.py): it writes one JSONL request file per chunk, uploads
it, creates a /v1/chat/completions batch, polls until done, downloads results, and logs every
completed request to the same cost log as llm.py (logs/calls.jsonl) at the batch price.

Cost accounting is conservative: every input token is billed at half the list input price even if
OpenAI reports some of it as cached (cached tokens are recorded separately as `cached`).
"""
import json
import time
from pathlib import Path
from typing import Type

from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import BaseModel

from appealio import llm

BATCH_DISCOUNT = 0.5


def request_line(custom_id: str, system: str, user: str, schema: Type[BaseModel], model: str,
                 effort: str | None = None, max_tokens: int | None = None) -> dict:
    body = {"model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": type_to_response_format_param(schema)}
    if effort and model.startswith("gpt-5"):
        body["reasoning_effort"] = effort
    elif not model.startswith("gpt-5"):
        body["temperature"] = 0
    if max_tokens:
        body["max_completion_tokens" if model.startswith("gpt-5") else "max_tokens"] = max_tokens
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}


def submit(lines: list[dict], path: Path, meta: dict | None = None) -> str:
    """Write the request file, upload it and create the batch. Returns the batch id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    cli = llm.client()
    fobj = cli.files.create(file=path.open("rb"), purpose="batch")
    b = cli.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions",
                           completion_window="24h", metadata=meta or {})
    return b.id


def status(batch_id: str):
    return llm.client().batches.retrieve(batch_id)


def wait(batch_id: str, poll: int = 60, verbose: bool = True):
    while True:
        b = status(batch_id)
        if verbose:
            rc = b.request_counts
            print(f"[batch {batch_id}] {b.status} {rc.completed}/{rc.total} failed={rc.failed}", flush=True)
        if b.status in ("completed", "failed", "expired", "cancelled"):
            return b
        time.sleep(poll)


def download(b, out: Path, step: str) -> tuple[int, float]:
    """Save the output JSONL (and errors, if any) and log each request's cost. Returns (n, usd)."""
    cli = llm.client()
    n, usd = 0, 0.0
    if b.output_file_id:
        txt = cli.files.content(b.output_file_id).text
        out.write_text(txt)
        t0 = time.time()
        for line in txt.splitlines():
            r = json.loads(line)
            body = (r.get("response") or {}).get("body") or {}
            u = body.get("usage")
            if not u:
                continue
            model = body.get("model", "")
            base = next((k for k in sorted(llm.PRICES, key=len, reverse=True) if model.startswith(k)), model)
            cost = llm.price(base, u["prompt_tokens"], u["completion_tokens"]) * BATCH_DISCOUNT
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            rec = {"ts": round(t0, 3), "step": step, "model": base, "in": u["prompt_tokens"],
                   "out": u["completion_tokens"], "cached": cached, "secs": 0, "usd": round(cost, 6),
                   "batch": b.id}
            with llm._lock:
                llm._LOG.parent.mkdir(exist_ok=True)
                with llm._LOG.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            n += 1
            usd += cost
    if b.error_file_id:
        out.with_suffix(".errors.jsonl").write_text(cli.files.content(b.error_file_id).text)
    return n, usd


def parse_output(path: Path, schema: Type[BaseModel]) -> dict[str, BaseModel | None]:
    """custom_id -> parsed schema instance (None when the request failed or did not validate)."""
    res = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        try:
            content = r["response"]["body"]["choices"][0]["message"]["content"]
            res[r["custom_id"]] = schema.model_validate_json(content)
        except Exception:
            res[r["custom_id"]] = None
    return res
