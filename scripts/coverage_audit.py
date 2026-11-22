"""Coverage audit: how much of each system's reason coverage rests on (a) text the claim judge labels
unsupported or (b) unfilled placeholders. No API calls; reads results/benchmark_scores.jsonl."""
import json, re, sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
TOK = re.compile(r"[a-z0-9]+")
PH = re.compile(r"\[(insert|attach|document|add|include|list|specify|describe|cite|summar|note|enter|provide)", re.I)

def toks(s): return set(TOK.findall((s or "").lower())) - {"the","a","an","of","and","to","in","for","with","is","was","that","this","on","as","or","by","be","are"}

def match(quote, claims, thr=0.6):
    q = toks(quote)
    out = []
    for c in claims:
        t = toks(c["text"])
        if t and len(t & q) / len(t) >= thr: out.append(c)
    return out

def audit(S, ids, system):
    tot = arg = ph = unsup = matched = 0
    per = []
    for i in ids:
        r = S[(system, i)]; a = f = 0
        for h in r["reason_hits"]:
            tot += 1
            if not h["argued"]: continue
            arg += 1
            q = h["letter_quote"] or ""
            if PH.search(q): ph += 1; continue
            m = match(q, r["claims"])
            matched += bool(m)
            if any(c["label"] == "unsupported" for c in m): unsup += 1; continue
            a += 1
        per.append(a / max(len(r["reason_hits"]), 1))
    return {"n": len(ids), "coverage": arg / tot, "placeholder": ph / tot, "rests_on_unsupported": unsup / tot,
            "faithful_coverage": (arg - ph - unsup) / tot, "quote_claim_match_rate": matched / max(arg - ph, 1)}, per

def boot(a, b, B=4000, seed=0):
    rnd = random.Random(seed); n = len(a); d = [x - y for x, y in zip(a, b)]
    m = sum(d) / n; bs = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return round(m, 4), round(bs[int(.025 * B)], 4), round(bs[int(.975 * B)], 4)

if __name__ == "__main__":
    ref = [json.loads(l) for l in open(ROOT / "data/benchmark/imr_appeal_reference.jsonl")]
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    ids0 = [r["id"] for r in ref if r["split"] == split]
    S = {}
    for l in open(ROOT / "results/benchmark_scores.jsonl"):
        r = json.loads(l)
        if r["id"] in ids0 and r.get("judge", "gpt-5-mini") == "gpt-5-mini": S[(r["system"], r["id"])] = r
    systems = ["baseline", "rag", "self_refine", "v2", "v3", "g3", "g8c", "rv-noF", "rv"]
    res, per = {}, {}
    for s in systems:
        ids = [i for i in ids0 if (s, i) in S]
        if len(ids) < len(ids0): continue
        res[s], per[s] = audit(S, ids0, s)
        print(s.ljust(12), {k: round(v, 3) for k, v in res[s].items()})
    diffs = {f"{a}-baseline": boot(per[a], per["baseline"]) for a in per if a != "baseline"}
    for k, v in diffs.items(): print(k, v)
    json.dump({"split": split, "systems": res, "faithful_coverage_diff_vs_baseline": diffs},
              open(ROOT / f"results/coverage_audit_{split}.json", "w"), indent=1)
