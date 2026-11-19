"""Experiment 2: appeal-letter quality, Appealio agent vs a one-shot baseline.

For held-out 2024-2025 cases the denial was OVERTURNED, the reviewer's findings
say why the patient won. A judge model sees those findings (the systems never
do) and scores each letter on:
  coverage      fraction of the reviewer's decisive reasons the letter argues
  fabrication   patient facts not in the case file
  preference    blind pairwise preference (order randomized)
Citations are verified deterministically against PubMed.

Usage: python scripts/eval_letters.py --n 40
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_letters.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import agent, llm, tools  # noqa: E402

OUT = ROOT / "results" / "letters.jsonl"


class Reasons(BaseModel):
    decisive_reasons: list[str] = Field(description="the 2-5 distinct reasons the reviewer gave for overturning")


class Score(BaseModel):
    reasons_argued: list[bool] = Field(description="for each decisive reason, in order: does the letter make this argument?")
    fabricated_facts: list[str] = Field(description="patient facts asserted in the letter that are NOT in the case file")
    persuasiveness: int = Field(description="1-5, how persuasive to an independent physician reviewer")


class Pref(BaseModel):
    better: str = Field(description="'1' or '2'")
    why: str


class PrefStrict(BaseModel):
    fabricated_in_1: list[str]
    fabricated_in_2: list[str]
    better: str = Field(description="'1' or '2'")
    why: str


PREF_STRICT = ("Two appeal letters for the same denial will be sent to an independent physician reviewer. "
               "First list any patient facts each letter asserts that are NOT in the case file (bracketed "
               "fill-in prompts are not assertions). Submitting invented clinical facts is misrepresentation and "
               "can sink an appeal, so a letter with invented facts loses to one without, unless both have them. "
               "Otherwise prefer the letter that better argues the reviewer's actual reasons.")


def pref_strict(t: dict, reasons: list, a: str, b: str, seed: int) -> str:
    order = [("baseline", a), ("appealio", b)]
    random.Random(seed + 1000).shuffle(order)
    p = llm.parse("judge_pref_strict", PREF_STRICT,
                  f"CASE FILE:\n{t['case_file']}\n\nREVIEWER'S REASONS:\n{json.dumps(reasons)}\n\n"
                  f"LETTER 1:\n{order[0][1]}\n\nLETTER 2:\n{order[1][1]}", PrefStrict,
                  model=llm.STRONG_MODEL, effort="low")
    return order[0][0] if p.better.strip().startswith("1") else order[1][0]


class Refs(BaseModel):
    pmids: list[str] = Field(description="PubMed IDs cited, digits only")
    other_citations: list[str] = Field(description="any other cited studies/guidelines, as written")


BASELINE_SYS = "You are a helpful assistant."
BASELINE_USER = ("My health plan denied this. Write an appeal letter for California Independent Medical "
                 "Review, citing supporting medical literature.\n\n{case}")


def baseline(case: str) -> dict:
    t0 = time.time()
    m = llm.chat("baseline_letter", [{"role": "system", "content": BASELINE_SYS},
                                     {"role": "user", "content": BASELINE_USER.format(case=case)}],
                 model=llm.CHEAP_MODEL)
    return {"body": m.content, "secs": round(time.time() - t0, 1)}


def appealio(case: str) -> dict:
    t0 = time.time()
    s = agent.run(case_file=case)
    return {"body": s["letter"]["body"], "secs": round(time.time() - t0, 1), "route": s["route"],
            "revisions": s["revisions"], "critique": s["critique"], "citation_check": s["citation_check"],
            "p_overturn": s["p_overturn"], "evidence_ids": list(s["evidence"])}


def verify_refs(body: str) -> dict:
    """Extract cited references and check that each PMID exists on PubMed."""
    refs = llm.parse("judge_refs", "List the literature citations in this letter.", body, Refs,
                     model=llm.CHEAP_MODEL)
    pm = sorted({p for p in refs.pmids if p.isdigit()} | set(re.findall(r"PMID:\s?(\d{5,9})", body)))
    real = tools.pubmed_summaries(pm)
    return {"pmids": pm, "pmids_real": sorted(real), "pmids_fake": sorted(set(pm) - set(real)),
            "other_citations": refs.other_citations}


def judge(case: str, findings: str, reasons: list[str], body: str) -> dict:
    s = llm.parse("judge_score",
                  "You evaluate insurance appeal letters. You know the actual reviewer's reasons for "
                  "overturning; judge whether the letter argues each one (same substance, any wording).",
                  f"CASE FILE (all facts the letter may use):\n{case}\n\nREVIEWER'S DECISIVE REASONS:\n"
                  + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                  Score, model=llm.STRONG_MODEL, effort="low")
    hit = s.reasons_argued[:len(reasons)]
    return {"coverage": sum(hit) / max(1, len(reasons)), "fabricated": s.fabricated_facts,
            "persuasiveness": s.persuasiveness}


def one(t: dict, seed: int, prev: dict | None = None) -> dict:
    if prev:  # reuse the reasons and baseline letter from the v1 run (same comparison, less variance)
        reasons = prev["reasons"]
        letters = {"baseline": {k: prev["baseline"][k] for k in ("body", "secs")}, "appealio": appealio(t["case_file"])}
    else:
        reasons = llm.parse("judge_reasons", "Extract the reviewer's decisive reasons for overturning the denial.",
                            t["findings"], Reasons, model=llm.STRONG_MODEL, effort="low").decisive_reasons
        letters = {"baseline": baseline(t["case_file"]), "appealio": appealio(t["case_file"])}
    out = {"id": t["id"], "type": t["type"], "reasons": reasons}
    for k, L in letters.items():
        out[k] = {**L, **judge(t["case_file"], t["findings"], reasons, L["body"]),
                  "refs": verify_refs(L["body"])}
    order = ["baseline", "appealio"]
    random.Random(seed).shuffle(order)
    p = llm.parse("judge_pref", "Two appeal letters for the same denial. Which would more likely win "
                  "independent medical review, given the reviewer's actual reasons? Penalize invented facts.",
                  f"CASE FILE:\n{t['case_file']}\n\nREVIEWER'S REASONS:\n{json.dumps(reasons)}\n\n"
                  f"LETTER 1:\n{letters[order[0]]['body']}\n\nLETTER 2:\n{letters[order[1]]['body']}",
                  Pref, model=llm.STRONG_MODEL, effort="low")
    out["preferred"] = order[0] if p.better.strip().startswith("1") else order[1]
    out["pref_why"] = p.why
    out["preferred_strict"] = pref_strict(t, reasons, letters["baseline"]["body"], letters["appealio"]["body"], seed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--version", default="v2")
    ap.add_argument("--rejudge", action="store_true", help="add the strict preference judge to an existing file")
    a = ap.parse_args()
    agent.VERSION = a.version
    global OUT
    OUT = ROOT / "results" / ("letters.jsonl" if a.version == "v1" else f"letters_{a.version}.jsonl")
    # reuse the reasons and baseline letters of an earlier run, so versions are compared on identical inputs:
    # v2 reuses v1's (first 40 cases); v3 reuses v2's (all cases)
    ref = {"v2": "results/letters.jsonl", "v3": "results/letters_v2.jsonl"}.get(a.version)
    v1 = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / ref)} if ref and (ROOT / ref).exists() else {}
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    pool = [t for t in test if t["overturned"] and not t["leak"]]
    random.Random(7).shuffle(pool)
    done = {json.loads(l)["id"] for l in OUT.open()} if OUT.exists() else set()
    todo = [t for t in pool[:a.n] if t["id"] not in done]
    OUT.parent.mkdir(exist_ok=True)

    if a.rejudge:
        tid = {t["id"]: t for t in test}
        rows = [json.loads(l) for l in OUT.open()]
        with ThreadPoolExecutor(8) as ex:
            ps = list(ex.map(lambda ir: pref_strict(tid[ir[1]["id"]], ir[1]["reasons"], ir[1]["baseline"]["body"],
                                                    ir[1]["appealio"]["body"], ir[0]), enumerate(rows)))
        with OUT.open("w") as f:
            for r, p in zip(rows, ps):
                f.write(json.dumps({**r, "preferred_strict": p}) + "\n")
        print("strict pref appealio:", sum(p == "appealio" for p in ps), "/", len(ps))
        return

    def safe(it):
        i, t = it
        try:
            return one(t, i, v1.get(t["id"]))
        except Exception as e:
            print("fail", t["id"], type(e).__name__, e, file=sys.stderr)

    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(safe, enumerate(todo)):
            if r:
                with OUT.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                print(r["id"], "pref:", r["preferred"], "cov:", round(r["baseline"]["coverage"], 2),
                      round(r["appealio"]["coverage"], 2), flush=True)


if __name__ == "__main__":
    main()
