"""Fresh held-out set from the 546 unused 2026 IMR rows (data/raw/imr.csv; the file covers Jan-May 2026).

Both earlier held-out sets (test, extra55) have been used for frozen systems, so this is the only clean
confirmatory set. It is built with the SAME steps and prompts as IMR-Appeal (scripts/neutralize.py and
scripts/benchmark_build.py), imported rather than copied:
  1. overturned 2026 decisions with Findings, de-duplicated by ReferenceID, shuffled with seed 7. HTML character
     references in Findings are decoded first (27% of 2026 rows contain them, e.g. "C5&#8209;6", against under 3%
     of 2024-25 rows); otherwise the verbatim-quote check fails on every hyphen;
  2. outcome-blind case file + leak check (neutralize.build, gpt-5-mini); leak-flagged files are dropped;
  3. identity/text overlap with retrieval memory (2001-2023) and the train pool;
  4. second outcome-blindness audit (reviewer-language regex OR gpt-5-mini audit) -> excluded if flagged;
  5. reference decisive reasons with verbatim quotes (gpt-5).
The first 120 eligible cases are split "test"; the rest "extra". No method is tuned on this set.
Output: data/benchmark_2026/{imr_appeal.jsonl, imr_appeal_reference.jsonl, build_report.json, neutralized.jsonl}.
Every paid step is cached in those files, so a re-run never pays twice.

Usage: python scripts/fresh2026_build.py [--n_neutralize 150] [--out data/benchmark_2026]
Then point the existing scripts at it with APPEALIO_BENCH=data/benchmark_2026.
"""
import argparse
import csv
import html
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "fresh2026.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_build as bb  # noqa: E402  (same audit / reason prompts and helpers)
import neutralize as nz  # noqa: E402       (same outcome-blind rewrite and leak check)

from appealio import llm  # noqa: E402

N_TEST = 120


def load(p: Path) -> dict:
    return {json.loads(l)["id"]: json.loads(l) for l in p.open()} if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_neutralize", type=int, default=150)
    ap.add_argument("--out", default=str(ROOT / "data" / "benchmark_2026"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    seen, rows = set(), []
    for r in csv.DictReader(nz.RAW.open(encoding="utf-8-sig")):
        if (int(r["ReportYear"]) == 2026 and r["Findings"].strip() and r["Determination"].startswith("Overturned")
                and r["ReferenceID"] not in seen):
            seen.add(r["ReferenceID"])
            rows.append({**r, "Findings": html.unescape(r["Findings"])})
    n_pool = len(rows)
    random.Random(7).shuffle(rows)
    rows = rows[:a.n_neutralize]

    # 2. neutralize (cached)
    cache_p = out / "neutralized.jsonl"
    cache = load(cache_p)

    def neut(r):
        if r["ReferenceID"] in cache:
            return cache[r["ReferenceID"]]
        try:
            return nz.build(r)
        except Exception as e:
            print("skip", r["ReferenceID"], type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(8) as ex:
        recs = [x for x in ex.map(neut, rows) if x]
    with cache_p.open("w") as f:
        for x in recs:
            f.write(json.dumps(x) + "\n")
    pool = [t for t in recs if not t["leak"]]
    report = {"pool_2026_overturned_unique": n_pool, "neutralized": len(recs),
              "excluded_neutralizer_flag": sum(t["leak"] for t in recs)}

    # 3. identity / exact-text overlap with memory and train (2026 cannot be in memory, checked anyway)
    train = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    mem = [json.loads(l) for l in open(ROOT / "data/memory/meta.jsonl")]
    mem_ids, train_ids = {m["id"] for m in mem}, {t["id"] for t in train}
    mem_text = {bb.norm(m["findings"]) for m in mem} | {bb.norm(t.get("findings", "")) for t in train}
    by_cat = {}
    for m in mem:
        by_cat.setdefault(m["treatment"], []).append(m)
    overlap = {}
    for t in pool:
        sh = bb.shingles(t["findings"])
        best, bid = max(((bb.jacc(sh, bb.shingles(m["findings"])), m["id"]) for m in by_cat.get(t["treatment"], [])),
                        default=(0.0, None))
        overlap[t["id"]] = {"id_in_memory": t["id"] in mem_ids, "id_in_train": t["id"] in train_ids,
                            "exact_text_dup": bb.norm(t["findings"]) in mem_text,
                            "max_jaccard5_memory": round(best, 3), "nearest_memory_id": bid}

    # 4. second audit + 5. reasons (cached in the output files)
    prev_ref = load(out / "imr_appeal_reference.jsonl")
    prev_aud = {k: {kk: v["leak_checks"][kk] for kk in ("regex_hits", "llm_flag", "llm_evidence")}
                for k, v in prev_ref.items()}
    if (out / "build_report.json").exists():
        prev_aud |= {k: v["audit"] for k, v in json.loads((out / "build_report.json").read_text())
                     .get("excluded_ids", {}).items()}

    def audit(t):
        if t["id"] in prev_aud:
            return prev_aud[t["id"]]
        rx = [m.group(0) for m in bb.REVIEWER_RX.finditer(t["case_file"])]
        r = llm.parse("bench_audit", bb.AUDIT_SYS, t["case_file"], bb.Audit, model=llm.CHEAP_MODEL, effort="low")
        return {"regex_hits": rx, "llm_flag": r.reviewer_reasoning, "llm_evidence": r.evidence}

    with ThreadPoolExecutor(8) as ex:
        audits = dict(zip([t["id"] for t in pool], ex.map(audit, pool)))

    def eligible(t):
        o, au = overlap[t["id"]], audits[t["id"]]
        return not (o["id_in_memory"] or o["id_in_train"] or o["exact_text_dup"] or au["llm_flag"] or au["regex_hits"])

    elig = [t for t in pool if eligible(t)]

    def reasons(t):
        if t["id"] in prev_ref:
            return prev_ref[t["id"]]["reasons"]
        r = llm.parse("bench_reasons", bb.REASON_SYS, t["findings"], bb.Reasons, model=llm.STRONG_MODEL, effort="low")
        nf = bb.norm(t["findings"])
        return [{**x.model_dump(), "quote_ok": bb.norm(x.quote) in nf} for x in r.reasons]

    with ThreadPoolExecutor(8) as ex:
        refs = dict(zip([t["id"] for t in elig], ex.map(reasons, elig)))

    split = {t["id"]: ("test" if i < N_TEST else "extra") for i, t in enumerate(elig)}
    with (out / "imr_appeal.jsonl").open("w") as f, (out / "imr_appeal_reference.jsonl").open("w") as g:
        for t in elig:
            f.write(json.dumps({"id": t["id"], "split": split[t["id"]], "year": t["year"], "type": t["type"],
                                "diagnosis": t["diagnosis"], "treatment": t["treatment"], "age": t["age"],
                                "gender": t["gender"], "case_file": t["case_file"], "case_file_strict": ""}) + "\n")
            g.write(json.dumps({"id": t["id"], "split": split[t["id"]], "reasons": refs[t["id"]],
                                "findings": t["findings"], "leak_checks": {**overlap[t["id"]], **audits[t["id"]]}}) + "\n")
    allr = [r for v in refs.values() for r in v]
    report |= {
        "excluded_overlap": sum(any(overlap[t["id"]][k] for k in ("id_in_memory", "id_in_train", "exact_text_dup"))
                                for t in pool),
        "excluded_audit": sum(bool(audits[t["id"]]["llm_flag"] or audits[t["id"]]["regex_hits"]) for t in pool),
        "eligible": len(elig),
        "splits": {s: sum(v == s for v in split.values()) for s in ("test", "extra")},
        "reasons": {"total": len(allr), "per_case_mean": round(len(allr) / max(1, len(refs)), 2),
                    "quote_verbatim_rate": round(sum(r["quote_ok"] for r in allr) / max(1, len(allr)), 3)},
        "excluded_ids": {t["id"]: {"overlap": overlap[t["id"]], "audit": audits[t["id"]]}
                         for t in pool if not eligible(t)},
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_ids"}, indent=1))


if __name__ == "__main__":
    main()
