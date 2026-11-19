"""Triage arm: SemIf, the local 4B decision model from class (no data leaves the device).

Same question and options as the OpenAI decision model, zero-shot, on the first
N leak-free test cases. Adds the arm "semif_local" to results/triage_preds.jsonl
(scored on its subset).  Usage: python scripts/semif_triage.py --n 100
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from appealio import semif, triage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]][:a.n]
    t0 = time.time()
    probs = semif.score([{"id": t["id"], "state": t["case_file"], "question": triage.QUESTION,
                          "options": triage.OPTIONS} for t in test])
    P = {json.loads(l)["arm"]: json.loads(l) for l in open(ROOT / "results/triage_preds.jsonl")}
    P["semif_local"] = {"arm": "semif_local", "ids": [t["id"] for t in test],
                        "p": [p["overturned"] for p in probs], "secs": round(time.time() - t0, 1)}
    with open(ROOT / "results/triage_preds.jsonl", "w") as f:
        for r in P.values():
            f.write(json.dumps(r) + "\n")
    print("done", len(test), "cases in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
