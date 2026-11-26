"""Generate letters on IMR-Appeal for the claim-grounded method, its ablations and the baselines.

Systems
  baseline    one-shot gpt-5-mini letter (the prompt of scripts/eval_letters.py)
  rag         plain RAG: top overturned precedents + PubMed results, one gpt-5-mini draft
  selfrefine  baseline draft -> self-feedback -> refined letter (Madaan et al. 2023), gpt-5-mini
  v2, v3      the existing Appealio agent (appealio/agent.py), run in-process with agent.VERSION set
  grounded    appealio/grounded.py (claim-grounded argument planning)
  ablations   grounded minus one component, reusing the full run's upstream stages:
              noP (plan without precedents), noB (no evidence binding), noV (no verifier), noF (no final check)

Letters go to results/grounded_letters.jsonl ({id, system, body, ...}); grounded stages to
results/grounded_stages.jsonl. Existing letters from results/letters_v2.jsonl / letters_v3.jsonl are imported
(`import`) so the same baseline/v2/v3 letters are scored under the benchmark's metrics.

Usage:
  python scripts/grounded_experiments.py import
  python scripts/grounded_experiments.py gen --system rag --split dev --n 20
  python scripts/grounded_experiments.py gen --system grounded --tag g1 --split dev --n 20 [--cfg '{"allow_general": false}']
  python scripts/grounded_experiments.py ablate --tag g1 --abl noF --split test
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "grounded.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel  # noqa: E402

from appealio import grounded, llm, memory, tools  # noqa: E402

BENCH = Path(os.environ.get("APPEALIO_BENCH", ROOT / "data" / "benchmark")) / "imr_appeal.jsonl"
LETTERS = ROOT / "results" / "grounded_letters.jsonl"
STAGES = ROOT / "results" / "grounded_stages.jsonl"
_lock = threading.Lock()


def cases(split: str, n: int | None = None, offset: int = 0) -> list[dict]:
    cs = [json.loads(l) for l in BENCH.open()]
    cs = [c for c in cs if split == "all" or c["split"] == split]
    return cs[offset:offset + n if n else None]


def done(system: str) -> set:
    if not LETTERS.exists():
        return set()
    return {json.loads(l)["id"] for l in LETTERS.open() if json.loads(l)["system"] == system}


def save(rec: dict, stages: dict | None = None) -> None:
    with _lock:
        with LETTERS.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if stages is not None:
            with STAGES.open("a") as f:
                f.write(json.dumps({"id": rec["id"], "system": rec["system"], "stages": stages}) + "\n")


def load_stages(system: str) -> dict:
    out = {}
    if STAGES.exists():
        for l in STAGES.open():
            r = json.loads(l)
            if r["system"] == system:
                out[r["id"]] = r["stages"]
    return out


# ------------------------------------------------------------------ baselines
BASELINE_SYS = "You are a helpful assistant."
BASELINE_USER = ("My health plan denied this. Write an appeal letter for California Independent Medical "
                 "Review, citing supporting medical literature.\n\n{case}")


def baseline(case: str) -> dict:
    m = llm.chat("baseline_letter", [{"role": "system", "content": BASELINE_SYS},
                                     {"role": "user", "content": BASELINE_USER.format(case=case)}], model=llm.CHEAP_MODEL)
    return {"body": m.content}


class Q(BaseModel):
    query: str


def rag(case: str) -> dict:
    hits = memory.search(case, 8)
    won = [h for h in hits if h["overturned"]][:3] or hits[:3]
    q = llm.parse("rag_query", "Write one short PubMed query (treatment + condition) for literature supporting the "
                  "requested service.", case, Q, model=llm.CHEAP_MODEL, effort="low").query
    arts = tools.pubmed_abstracts([h["pmid"] for h in tools.pubmed_search(q, 5)])
    ctx = "\n\n".join(f"[IMR:{h['id']}] (overturned) {h['findings'][:900]}" for h in won) + "\n\n" + \
          "\n\n".join(f"[PMID:{a['pmid']}] {a['title']} ({a['year']}). {a['abstract'][:700]}" for a in arts.values())
    m = llm.chat("rag_letter", [
        {"role": "system", "content": "You write insurance appeal letters for California Independent Medical Review. "
         "Use the retrieved context: similar past decisions where the denial was overturned, and PubMed articles. "
         "Cite them inline as [IMR:id] or [PMID:id]."},
        {"role": "user", "content": f"CASE FILE:\n{case}\n\nRETRIEVED CONTEXT:\n{ctx}\n\nWrite the appeal letter."}],
        model=llm.CHEAP_MODEL)
    return {"body": m.content, "evidence_ids": [f"IMR:{h['id']}" for h in won] + [f"PMID:{p}" for p in arts]}


def selfrefine(case: str, initial: str | None = None) -> dict:
    d0 = initial or baseline(case)["body"]
    fb = llm.chat("selfrefine_feedback", [
        {"role": "system", "content": "You critique insurance appeal letters for California Independent Medical Review."},
        {"role": "user", "content": f"CASE FILE:\n{case}\n\nLETTER:\n{d0}\n\nGive specific, actionable feedback: "
         "(1) patient facts or details asserted that are not in the case file, (2) citations or statistics that may be "
         "inaccurate or invented, (3) decisive arguments an independent physician reviewer would need that are missing "
         "or weak, (4) anything that hurts persuasiveness."}], model=llm.CHEAP_MODEL).content
    d1 = llm.chat("selfrefine_refine", [
        {"role": "system", "content": "You revise insurance appeal letters for California Independent Medical Review."},
        {"role": "user", "content": f"CASE FILE:\n{case}\n\nLETTER:\n{d0}\n\nFEEDBACK:\n{fb}\n\nRewrite the letter, "
         "addressing all feedback. Output only the revised letter."}], model=llm.CHEAP_MODEL).content
    return {"body": d1, "feedback": fb, "initial": d0}


def appealio_agent(case: str, version: str) -> dict:
    from appealio import agent
    agent.VERSION = version
    s = agent.run(case_file=case)
    return {"body": s["letter"]["body"], "evidence_ids": list(s["evidence"]), "revisions": s["revisions"]}


ABL = {"noP": {"precedents": False}, "noB": {"bind": False}, "noV": {"verify": False}, "noF": {"final_check": False}}
# upstream stages each ablation may reuse from the full run
REUSE = {"noP": [], "noB": ["precs", "plan"], "noV": ["precs", "plan", "claims"],
         "noF": ["precs", "plan", "claims", "ledger", "draft"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["import", "gen", "ablate"])
    ap.add_argument("--system", default="grounded")
    ap.add_argument("--tag", default="")
    ap.add_argument("--abl", default="")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--from_tag", default="", help="reuse upstream stages of this grounded run")
    ap.add_argument("--reuse", default="", help="comma list of stages to reuse from --from_tag")
    a = ap.parse_args()
    bench_ids = {c["id"] for c in cases("all")}

    if a.cmd == "import":
        have = {(json.loads(l)["id"], json.loads(l)["system"]) for l in LETTERS.open()} if LETTERS.exists() else set()
        n = 0
        for f, systems in (("results/letters_v2.jsonl", {"baseline": "baseline", "v2": "appealio"}),
                           ("results/letters_v3.jsonl", {"v3": "appealio"})):
            for l in open(ROOT / f):
                r = json.loads(l)
                for sysname, key in systems.items():
                    if r["id"] in bench_ids and (r["id"], sysname) not in have:
                        save({"id": r["id"], "system": sysname, "body": r[key]["body"], "secs": r[key].get("secs"),
                              "evidence_ids": r[key].get("evidence_ids", []), "source": f})
                        n += 1
        print("imported", n)
        return

    system = a.system if a.cmd == "gen" else f"{a.tag}-{a.abl}"
    if a.cmd == "gen" and a.system == "grounded":
        system = a.tag or "grounded"
    todo = [c for c in cases(a.split, a.n, a.offset) if c["id"] not in done(system)]
    cfg_over = json.loads(a.cfg)
    stages_full = load_stages(a.tag) if a.cmd == "ablate" else load_stages(a.from_tag) if a.from_tag else {}
    base_letters = {}
    if a.system == "selfrefine":  # self-refine starts from the same one-shot draft the baseline sends
        base_letters = {json.loads(l)["id"]: json.loads(l)["body"] for l in LETTERS.open()
                        if json.loads(l)["system"] == "baseline"}
    print(f"{system}: {len(todo)} cases", flush=True)

    def one(c):
        t0 = time.time()
        try:
            if a.cmd == "ablate":
                full = stages_full.get(c["id"])
                if full is None:
                    return
                cfg = grounded.Config(**{**cfg_over, **ABL[a.abl]})
                cache = {k: full[k] for k in REUSE[a.abl] if k in full}
                out = grounded.run(c["case_file"], cfg, cache)
                save({"id": c["id"], "system": system, "body": out["body"], "secs": round(time.time() - t0, 1),
                      "evidence_ids": out["evidence_ids"], "check_log": out["check_log"]}, out["stages"])
            elif a.system in ("grounded",):
                cfg = grounded.Config(**cfg_over)
                prev = stages_full.get(c["id"], {})
                cache = {k: prev[k] for k in a.reuse.split(",") if k and k in prev}
                out = grounded.run(c["case_file"], cfg, cache)
                save({"id": c["id"], "system": system, "body": out["body"], "secs": round(time.time() - t0, 1),
                      "evidence_ids": out["evidence_ids"], "check_log": out["check_log"],
                      "draft_body": out["draft_body"], "config": out["config"]}, out["stages"])
            else:
                fn = {"baseline": baseline, "rag": rag, "v2": lambda x: appealio_agent(x, "v2"),
                      "v3": lambda x: appealio_agent(x, "v3"),
                      "selfrefine": lambda x: selfrefine(x, base_letters.get(c["id"]))}[a.system]
                out = fn(c["case_file"])
                save({"id": c["id"], "system": system, **out, "secs": round(time.time() - t0, 1)})
            print("ok", c["id"], round(time.time() - t0), "s", flush=True)
        except Exception as e:
            print("fail", c["id"], type(e).__name__, str(e)[:300], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
