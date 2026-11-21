"""Build the Wrongful-Denial Atlas: LLM extraction over every IMR decision's Findings.

  pilot    synchronous extraction on a random sample (taxonomy design / cost estimate)
  submit   write + submit OpenAI Batch API jobs for all rows not yet extracted (chunked)
  collect  poll / download finished batches, parse, retry failures synchronously
  merge    join extractions with the CSV metadata -> data/atlas/atlas.parquet
  cross    second model family (OpenRouter) on a random sample -> data/atlas/cross_<model>.jsonl
  handsheet  print Findings for blind hand-labelling (no extractor output shown)

Usage
  python scripts/atlas_build.py pilot --n 200 --model gpt-4.1-mini --out data/atlas/pilot_v0.jsonl
  python scripts/atlas_build.py submit --model gpt-4.1-mini --chunk 4000
  python scripts/atlas_build.py collect --wait
  python scripts/atlas_build.py merge
  python scripts/atlas_build.py cross --model google/gemini-3.8-flash --n 300
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "atlas.jsonl"))  # separate cost log for the atlas
sys.path.insert(0, str(ROOT))
from appealio import atlas, batch, llm  # noqa: E402

RAW = ROOT / "data" / "raw" / "imr.csv"
OUT = ROOT / "data" / "atlas"
EXTRACT = OUT / "extractions.jsonl"      # one line per row key: {"key", "model", "rec"}
JOBS = OUT / "batch_jobs.json"
SEED = 57200


def load() -> pd.DataFrame:
    d = pd.read_csv(RAW)
    # ReferenceID is not unique (39 exact duplicate rows); the row index is the key
    d["key"] = d.index.map(lambda i: f"r{i:05d}")
    return d


def done_keys() -> set:
    if not EXTRACT.exists():
        return set()
    return {json.loads(l)["key"] for l in EXTRACT.open()}


def append(recs: list[dict]):
    OUT.mkdir(parents=True, exist_ok=True)
    with EXTRACT.open("a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def extract_sync(row, model: str, step: str = "atlas_extract") -> dict | None:
    eff = "minimal" if model.split("/")[-1].startswith("gpt-5") else None
    try:
        rec = llm.parse(step, atlas.SYSTEM, atlas.user_msg(row), atlas.AtlasRecord, model=model, effort=eff)
        return rec.model_dump()
    except Exception as e:  # noqa: BLE001
        print("fail", row["key"], type(e).__name__, str(e)[:200], file=sys.stderr)
        return None


def cmd_pilot(a):
    d = load()
    s = d.sample(a.n, random_state=a.seed)
    rows = [r for _, r in s.iterrows()]
    with ThreadPoolExecutor(a.workers) as ex:
        recs = list(ex.map(lambda r: extract_sync(r, a.model, "atlas_pilot"), rows))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r, rec in zip(rows, recs):
            f.write(json.dumps({"key": r["key"], "ReferenceID": r["ReferenceID"], "model": a.model, "rec": rec}) + "\n")
    print("wrote", out, sum(x is not None for x in recs), "/", len(recs))


def _jobs() -> list[dict]:
    return json.loads(JOBS.read_text()) if JOBS.exists() else []


def cmd_submit(a):
    d = load()
    have = done_keys() | {k for j in _jobs() if j["state"] in ("submitted",) for k in j["keys"]}
    todo = d[~d.key.isin(have)]
    if a.limit:
        todo = todo.head(a.limit)
    print("rows to submit:", len(todo))
    jobs = _jobs()
    for start in range(0, len(todo), a.chunk):
        part = todo.iloc[start:start + a.chunk]
        lines = [batch.request_line(r["key"], atlas.SYSTEM, atlas.user_msg(r), atlas.AtlasRecord, a.model,
                                    effort="minimal" if a.model.startswith("gpt-5") else None, max_tokens=1200)
                 for _, r in part.iterrows()]
        n = len(jobs)
        bid = batch.submit(lines, OUT / "batches" / f"req_{n:03d}.jsonl", {"project": "atlas", "chunk": str(n)})
        jobs.append({"id": bid, "n": len(lines), "model": a.model, "state": "submitted",
                     "keys": part.key.tolist(), "idx": n})
        JOBS.write_text(json.dumps(jobs))
        print("submitted", bid, len(lines), flush=True)
        if a.one:
            break


def cmd_collect(a):
    import time
    d = load().set_index("key")
    while True:
        jobs = _jobs()
        pending = [j for j in jobs if j["state"] == "submitted"]
        if not pending:
            break
        for j in pending:
            b = batch.status(j["id"])
            rc = b.request_counts
            print(f"{j['id']} {b.status} {rc.completed}/{rc.total} failed={rc.failed}", flush=True)
            if b.status in ("completed", "failed", "expired", "cancelled"):
                outp = OUT / "batches" / f"out_{j['idx']:03d}.jsonl"
                n, usd = batch.download(b, outp, "atlas_extract_batch") if (b.output_file_id or b.error_file_id) else (0, 0.0)
                parsed = batch.parse_output(outp, atlas.AtlasRecord) if outp.exists() else {}
                recs = [{"key": k, "model": j["model"], "rec": v.model_dump()} for k, v in parsed.items() if v is not None]
                append(recs)
                j["state"] = b.status
                j["n_ok"], j["usd"] = len(recs), round(usd, 4)
                if b.status == "failed" and b.errors:
                    j["error"] = str(b.errors)[:500]
                print(f"  -> saved {len(recs)} records, ${usd:.3f}", flush=True)
                JOBS.write_text(json.dumps(jobs))
                if a.chain and b.status == "completed":   # keep the queue full
                    ns = argparse.Namespace(model=j["model"], chunk=a.chunk, limit=0, one=True)
                    cmd_submit(ns)
                elif a.chain and b.status == "failed":
                    print("  batch failed:", j.get("error"), flush=True)
        if not a.wait:
            break
        time.sleep(a.poll)
    if a.retry:
        missing = [k for k in d.index if k not in done_keys()]
        print("retrying synchronously:", len(missing))
        model = a.retry_model

        def one(k):
            r = d.loc[k].copy()
            r["key"] = k
            rec = extract_sync(r, model, "atlas_extract_retry")
            return {"key": k, "model": model, "rec": rec} if rec else None
        with ThreadPoolExecutor(8) as ex:
            recs = [x for x in ex.map(one, missing) if x]
        append(recs)
        print("retried ok:", len(recs))


def cmd_merge(a):
    d = load()
    ex = {}
    for l in EXTRACT.open():
        r = json.loads(l)
        ex[r["key"]] = r
    rows = []
    for _, r in d.iterrows():
        e = ex.get(r["key"])
        base = {c: r[c] for c in ["key", "ReferenceID", "ReportYear", "DiagnosisCategory", "DiagnosisSubCategory",
                                  "TreatmentCategory", "TreatmentSubCategory", "Determination", "Type", "AgeRange",
                                  "PatientGender", "IMRType", "DaysToReview", "DaysToAdopt"]}
        base["overturned"] = r["Determination"].startswith("Overturned")
        base["findings_chars"] = len(str(r["Findings"]))
        if e and e["rec"]:
            rec = dict(e["rec"])
            rec["other_reasons"] = [x for x in rec["other_reasons"] if x != rec["decisive_reason"]]
            base.update(rec)
            base["extractor"] = e["model"]
        rows.append(base)
    df = pd.DataFrame(rows)
    df["guideline_bodies"] = df["guideline_bodies"].apply(lambda x: list(x) if isinstance(x, list) else [])
    df["other_reasons"] = df["other_reasons"].apply(lambda x: list(x) if isinstance(x, list) else [])
    df.to_parquet(OUT / "atlas.parquet", index=False)
    print("atlas rows", len(df), "extracted", df["verdict"].notna().sum())


def hand_sample(d: pd.DataFrame, n: int = 100, seed: int = SEED) -> pd.DataFrame:
    """The blind hand-label sample: n random rows outside every pilot file."""
    pilot = set()
    for p in OUT.glob("pilot_*.jsonl"):
        pilot |= {json.loads(l)["key"] for l in p.open()}
    return d[~d.key.isin(pilot)].sample(n, random_state=seed + 2)


def cmd_cross(a):
    d = load()
    hs = hand_sample(d)   # the hand-labelled 100 are included, so all three raters overlap on them
    rest = d[~d.key.isin(hs.key)].sample(a.n - len(hs), random_state=a.seed + 1)
    s = pd.concat([hs, rest]).head(a.limit or a.n)
    outp = OUT / f"cross_{a.model.replace('/', '_')}.jsonl"
    have = {json.loads(l)["key"] for l in outp.open()} if outp.exists() else set()
    rows = [r for _, r in s.iterrows() if r["key"] not in have]
    with ThreadPoolExecutor(a.workers) as ex:
        recs = list(ex.map(lambda r: extract_sync(r, a.model, "atlas_cross"), rows))
    with outp.open("a") as f:
        for r, rec in zip(rows, recs):
            if rec:
                f.write(json.dumps({"key": r["key"], "model": a.model, "rec": rec}) + "\n")
    print("cross wrote", sum(x is not None for x in recs), "to", outp)


def cmd_handsheet(a):
    s = hand_sample(load(), a.n, a.seed)
    s = s.iloc[a.offset:a.offset + a.batch]
    for _, r in s.iterrows():
        print(f"=== {r['key']} | {r['ReportYear']} | {r['Type']} | {r['TreatmentCategory']} / {r['TreatmentSubCategory']}"
              f" | Det: {r['Determination'][:10]}")
        print(str(r["Findings"])[:4000])
        print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("pilot"); x.add_argument("--n", type=int, default=200); x.add_argument("--model", default="gpt-4.1-mini")
    x.add_argument("--out", required=True); x.add_argument("--seed", type=int, default=SEED); x.add_argument("--workers", type=int, default=8)
    x = sp.add_parser("submit"); x.add_argument("--model", default="gpt-4.1-mini"); x.add_argument("--chunk", type=int, default=4000)
    x.add_argument("--limit", type=int, default=0); x.add_argument("--one", action="store_true")
    x = sp.add_parser("collect"); x.add_argument("--wait", action="store_true"); x.add_argument("--poll", type=int, default=120)
    x.add_argument("--chain", action="store_true"); x.add_argument("--chunk", type=int, default=4000)
    x.add_argument("--retry", action="store_true"); x.add_argument("--retry-model", default="gpt-4.1-mini")
    sp.add_parser("merge")
    x = sp.add_parser("cross"); x.add_argument("--model", default="google/gemini-3.8-flash"); x.add_argument("--n", type=int, default=300)
    x.add_argument("--seed", type=int, default=SEED); x.add_argument("--workers", type=int, default=6)
    x.add_argument("--limit", type=int, default=0)
    x = sp.add_parser("handsheet"); x.add_argument("--n", type=int, default=100); x.add_argument("--offset", type=int, default=0)
    x.add_argument("--batch", type=int, default=10); x.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    {"pilot": cmd_pilot, "submit": cmd_submit, "collect": cmd_collect, "merge": cmd_merge,
     "cross": cmd_cross, "handsheet": cmd_handsheet}[a.cmd](a)
