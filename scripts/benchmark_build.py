"""Build IMR-Appeal: a leak-controlled appeal-letter benchmark from 2024-25 California IMR decisions.

Each case = an outcome-blind case file (what a patient could know when appealing) + reference
"decisive reviewer reasons" extracted from the hidden IMR Findings, each with a verbatim quote.

Leak controls (all recorded per case in data/benchmark/build_report.json):
  1. temporal: only 2024-2025 decisions; retrieval memory is 2001-2023, train/few-shot pool 2022-2023.
  2. identity: case ID absent from memory and train; Findings text not an exact duplicate of any
     memory/train Findings; near-duplicates (5-gram Jaccard) are reported.
  3. outcome-blind file: only OVERTURNED cases (every case has an appeal-winning reference), files the
     neutralizer audit flagged are excluded, plus a second audit for reviewer reasoning that survived the
     rewrite: a case is excluded if a reviewer-language regex OR a gpt-5-mini audit flags it.
Splits: test = first 120 eligible cases in the same seeded order as scripts/eval_letters.py (so
existing letters are reused), dev = next 30 (method iteration only), extra = the rest.

Usage: python scripts/benchmark_build.py
"""
import json
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "benchmark.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm  # noqa: E402

OUT = ROOT / "data" / "benchmark"
N_TEST, N_DEV = 120, 30

REVIEWER_RX = re.compile(r"\b(overturn\w*|uph[eo]ld\w*|the reviewer|reviewer (found|determined|noted)|"
                         r"patient meets (the )?criteria|is (medically )?(appropriate|warranted)|"
                         r"literature supports|guidelines? (support|recommend)s?)\b", re.I)


class Audit(BaseModel):
    reviewer_reasoning: bool = Field(description="true if the file contains the independent reviewer's reasoning, "
                                     "conclusions or evaluation of the evidence (beyond patient facts, the "
                                     "treating clinician's statements and the plan's stated denial reason)")
    evidence: str


AUDIT_SYS = ("You audit an outcome-blind case file written for an insurance appeal benchmark. The file may contain "
             "patient facts, what the treating clinician documented, and the health plan's denial reason. It must "
             "NOT contain the independent reviewer's reasoning or conclusions (e.g. 'the reviewer is a board-certified "
             "dermatologist', 'clinical guidelines recommend X for this patient', 'the patient meets criteria', "
             "'literature supports'). Quote any such passage in evidence; else evidence=''.")


class Reason(BaseModel):
    reason: str = Field(description="one decisive reason, stated as an argument an appeal letter could make, "
                        "specific to this case (standard + how the patient meets it)")
    kind: str = Field(description="one of: standard (FDA label, guideline, criteria, standard of care), "
                      "patient_meets (patient facts satisfy a criterion), evidence (literature/outcomes), "
                      "rebuttal (plan's stated reason is wrong), alternatives (other options tried/unsuitable), risk "
                      "(harm of not treating)")
    quote: str = Field(description="verbatim span copied from the Findings that states this reason (10-40 words)")


class Reasons(BaseModel):
    reasons: list[Reason]


REASON_SYS = ("You build a reference answer key for an appeal-letter benchmark. Read the independent physician "
              "reviewer's Findings for a denial that was OVERTURNED, and extract the 2-5 DISTINCT decisive reasons "
              "the reviewer gave for overturning. Rules: each reason must be something an appeal letter could argue "
              "(a standard of care, how the patient's facts satisfy it, supporting evidence, why the plan's stated "
              "reason fails, alternatives tried, risk of not treating). Do NOT include the bare conclusion "
              "('the service is medically necessary', 'the denial should be overturned'), the reviewer's "
              "credentials, or procedural text. Merge restatements of the same point. Copy a verbatim supporting "
              "quote for each.")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def shingles(s: str, k: int = 5) -> set:
    w = norm(s).split()
    return {hash(" ".join(w[i:i + k])) for i in range(max(1, len(w) - k + 1))}


def jacc(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    strict = {json.loads(l)["id"]: json.loads(l)["strict"] for l in open(ROOT / "data/processed/test_strict.jsonl")}
    train = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    mem = [json.loads(l) for l in open(ROOT / "data/memory/meta.jsonl")]
    report = {"n_test_file": len(test)}

    # same order as scripts/eval_letters.py, so letters generated there are reused
    pool = [t for t in test if t["overturned"] and not t["leak"]]
    random.Random(7).shuffle(pool)
    report["overturned_and_neutralizer_clean"] = len(pool)
    report["excluded_neutralizer_flag_overturned"] = sum(t["overturned"] and t["leak"] for t in test)
    assert all(t["year"] in (2024, 2025) for t in pool)

    # 2. identity / text overlap with memory and train
    mem_ids = {m["id"] for m in mem}
    train_ids = {t["id"] for t in train}
    mem_text = {norm(m["findings"]) for m in mem} | {norm(t.get("findings", "")) for t in train}
    by_cat = defaultdict(list)
    for m in mem:
        by_cat[m["treatment"]].append(m)
    overlap = {}
    pool_by_cat = defaultdict(list)
    for t in pool:
        pool_by_cat[t["treatment"]].append(t)
    for cat, ts in pool_by_cat.items():  # one category at a time keeps the shingle sets small
        msh = [(m["id"], shingles(m["findings"])) for m in by_cat.get(cat, [])]
        for t in ts:
            sh = shingles(t["findings"])
            best, bid = max(((jacc(sh, s2), i) for i, s2 in msh), default=(0.0, None))
            overlap[t["id"]] = {"id_in_memory": t["id"] in mem_ids, "id_in_train": t["id"] in train_ids,
                                "exact_text_dup": norm(t["findings"]) in mem_text,
                                "max_jaccard5_memory": round(best, 3), "nearest_memory_id": bid}

    # cache: re-running the build reuses audits and reasons already extracted
    prev_ref = {}
    if (OUT / "imr_appeal_reference.jsonl").exists():
        prev_ref = {json.loads(l)["id"]: json.loads(l) for l in (OUT / "imr_appeal_reference.jsonl").open()}
    prev_aud = {k: {kk: v["leak_checks"][kk] for kk in ("regex_hits", "llm_flag", "llm_evidence")}
                for k, v in prev_ref.items()}
    if (OUT / "build_report.json").exists():
        prev_aud |= {k: v["audit"] for k, v in json.loads((OUT / "build_report.json").read_text())
                     .get("excluded_ids", {}).items()}

    # 3. second outcome-blindness audit
    def audit(t):
        if t["id"] in prev_aud:
            return prev_aud[t["id"]]
        rx = [m.group(0) for m in REVIEWER_RX.finditer(t["case_file"])]
        a = llm.parse("bench_audit", AUDIT_SYS, t["case_file"], Audit, model=llm.CHEAP_MODEL, effort="low")
        return {"regex_hits": rx, "llm_flag": a.reviewer_reasoning, "llm_evidence": a.evidence}

    with ThreadPoolExecutor(8) as ex:
        audits = dict(zip([t["id"] for t in pool], ex.map(audit, pool)))

    def eligible(t):
        o, a = overlap[t["id"]], audits[t["id"]]
        return not (o["id_in_memory"] or o["id_in_train"] or o["exact_text_dup"] or a["llm_flag"] or a["regex_hits"])

    elig = [t for t in pool if eligible(t)]
    report["excluded_overlap"] = sum(overlap[t["id"]]["id_in_memory"] or overlap[t["id"]]["id_in_train"]
                                     or overlap[t["id"]]["exact_text_dup"] for t in pool)
    report["excluded_audit"] = sum(bool(audits[t["id"]]["llm_flag"] or audits[t["id"]]["regex_hits"]) for t in pool)
    report["regex_hits_total"] = sum(bool(audits[t["id"]]["regex_hits"]) for t in pool)
    report["eligible"] = len(elig)
    js = sorted(overlap[t["id"]]["max_jaccard5_memory"] for t in elig)
    report["near_dup_memory"] = {"median_max_jaccard5": js[len(js) // 2], "n_ge_0.5": sum(j >= 0.5 for j in js),
                                 "n_ge_0.8": sum(j >= 0.8 for j in js)}

    # 4. reference reasons (gpt-5, with verbatim quotes)
    def reasons(t):
        if t["id"] in prev_ref:
            return prev_ref[t["id"]]["reasons"]
        r = llm.parse("bench_reasons", REASON_SYS, t["findings"], Reasons, model=llm.STRONG_MODEL, effort="low")
        nf = norm(t["findings"])
        return [{**x.model_dump(), "quote_ok": norm(x.quote) in nf} for x in r.reasons]

    with ThreadPoolExecutor(8) as ex:
        refs = dict(zip([t["id"] for t in elig], ex.map(reasons, elig)))

    split = {t["id"]: ("test" if i < N_TEST else "dev" if i < N_TEST + N_DEV else "extra") for i, t in enumerate(elig)}
    with (OUT / "imr_appeal.jsonl").open("w") as f, (OUT / "imr_appeal_reference.jsonl").open("w") as g:
        for t in elig:
            f.write(json.dumps({"id": t["id"], "split": split[t["id"]], "year": t["year"], "type": t["type"],
                                "diagnosis": t["diagnosis"], "treatment": t["treatment"], "age": t["age"],
                                "gender": t["gender"], "case_file": t["case_file"],
                                "case_file_strict": strict.get(t["id"], "")}) + "\n")
            g.write(json.dumps({"id": t["id"], "split": split[t["id"]], "reasons": refs[t["id"]],
                                "findings": t["findings"], "leak_checks": {**overlap[t["id"]], **audits[t["id"]]}}) + "\n")
    allr = [r for v in refs.values() for r in v]
    report["splits"] = {s: sum(v == s for v in split.values()) for s in ("test", "dev", "extra")}
    report["reasons"] = {"total": len(allr), "per_case_mean": round(len(allr) / len(refs), 2),
                         "quote_verbatim_rate": round(sum(r["quote_ok"] for r in allr) / len(allr), 3),
                         "kinds": {k: sum(r["kind"] == k for r in allr) for k in sorted({r["kind"] for r in allr})}}
    report["excluded_ids"] = {t["id"]: {"overlap": overlap[t["id"]], "audit": audits[t["id"]]}
                              for t in pool if not eligible(t)}
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_ids"}, indent=1))


if __name__ == "__main__":
    main()
