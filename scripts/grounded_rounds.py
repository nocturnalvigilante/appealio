"""Append one iteration round of the claim-grounded method to results/grounded_rounds.json.

Usage: python scripts/grounded_rounds.py --round 1 --system g1 --refs baseline rag selfrefine v2 v3 --split dev --n 20 \
         --change "..." --diagnosis "..."
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_eval as be  # noqa: E402

OUT = ROOT / "results" / "grounded_rounds.json"


def spend() -> dict:
    out = {}
    for f in ("benchmark", "grounded"):
        p = ROOT / "logs" / f"{f}.jsonl"
        o = r = 0.0
        if p.exists():
            for l in p.open():
                d = json.loads(l)
                if "/" in d["model"] or d.get("provider") == "openrouter":
                    r += d["usd"]
                else:
                    o += d["usd"]
        out[f] = {"openai": round(o, 2), "openrouter": round(r, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--refs", nargs="*", default=[])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--change", default="")
    ap.add_argument("--diagnosis", default="")
    a = ap.parse_args()
    systems = [a.system] + a.refs
    t = be.table(systems, a.split, a.n)
    ids, rows = t["ids"], t["rows"]
    res = {}
    for s in systems:
        res[s] = {m: round(float(np.nanmean([rows[(i, s)][m] for i in ids])), 4)
                  for m in ("coverage", "unsupported_rate", "ungrounded_rate", "patient_fabrications", "n_pmid_valid", "words")}
    rounds = json.loads(OUT.read_text()) if OUT.exists() else []
    rounds = [r for r in rounds if r["round"] != a.round]
    rounds.append({"round": a.round, "system": a.system, "split": a.split, "n_cases": len(ids),
                   "change": a.change, "diagnosis_after": a.diagnosis, "metrics": res, "spend_so_far": spend()})
    OUT.write_text(json.dumps(sorted(rounds, key=lambda r: r["round"]), indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
