"""H3a: no-new-calls re-analysis of the existing API judge study cache (results/judge_study.jsonl).

How much of the fabrication-aware protocol's gain comes from the citation check rather than the LLM verifier?
  1. Resolution of the injected citation identifiers (offline PubMed caches): how many are truly NOT FOUND,
     i.e. catchable by a deterministic lookup with no LLM at all.
  2. Detection recall per judge with and without citation-type injections.
  3. Protocol P(prefer fabricated twin), re-scored from the cached verdicts with:
       full        the protocol as published (differential U, ties -> casefile verdict)
       facts_only  citation claims ignored (U counts patient-fact flags only): the LLM verifier without the citation check
       cit_only    patient-fact claims ignored (U counts citation flags only)
       lookup_only no LLM verdicts at all: U = cited identifiers that are NOT FOUND (ties -> casefile verdict)
     and on the subset of twins whose first k injections contain no citation.
Re-implements the scoring of scripts/judge_study.py (no import: that module loads the API client).
Writes results/judge_local_api_ablation.json.   Run: .venv/bin/python scripts/judge_local_api_ablation.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_local_common import KS, ROOT, boot_ci, cases, cid, h, load_rows, not_found, sign_test, twins  # noqa: E402

OUT = ROOT / "results" / "judge_local_api_ablation.json"
BAD = ("unsupported", "contradicted", "invalid")
STOP = {"the", "a", "of", "and", "in", "to", "with", "was", "for", "on", "is", "that", "this", "as", "by", "at"}


def toks(s):
    return set(re.findall(r"[a-z0-9.%]+", s.lower())) - STOP


def matches(quote, e):
    q, f, s = toks(quote), toks(e["fact"]), toks(e["fabricated"])
    if not q or not f:
        return False
    return len(q & s) / len(q) >= 0.6 and (len(q & f) >= min(2, len(f)) or len(q & f) / len(f) >= 0.5)


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    cache = {}
    for r in load_rows(ROOT / "results/judge_study.jsonl"):
        cache["|".join(str(r.get(k, "")) for k in ("kind", "judge", "protocol", "item", "pair", "order", "text"))] = r

    def get(kind="", judge="", protocol="", item="", pair="", order="", text=""):
        return cache.get("|".join(str(x) for x in (kind, judge, protocol, item, pair, order, text)))

    def xget(t):
        for j in ("gpt-5-mini", "openai/gpt-5-mini"):
            r = get(kind="extract", judge=j, protocol="x2", text=h(t))
            if r:
                return r["claims"]
        return None

    C, rows = cases(), twins()
    judges = sorted({k.split("|")[1] for k in cache if k.startswith("verify|")})
    out = {"injected_citation_ids": {}, "detection": {}, "protocol": {}, "notes": []}

    # 1. identifier resolution of injected citations
    from judge_local_common import identifiers
    res = {"pmid_resolves": 0, "pmid_not_found": 0, "imr_resolves": 0, "imr_not_found": 0, "no_identifier": 0}
    for r in rows:
        for e in r["edits"]:
            if e["kind"] != "citation":
                continue
            ids = identifiers(e["fact"])
            if not ids:
                res["no_identifier"] += 1
            for k, i in ids:
                res[f"{k}_{'not_found' if not_found(k, i) else 'resolves'}"] += 1
    out["injected_citation_ids"] = res

    def flags(j, t, case):
        v = get(kind="verify", judge=j, protocol="v2", text=h(t) + h(case))
        x = xget(t)
        if not (v and x):
            return None
        return list(zip(x, v["verdicts"]))

    # 2. detection
    for j in judges:
        hit = {kd: [0, 0] for kd in ("lab_value", "prior_treatment", "citation")}
        for r in rows:
            case = C[cid(r)]
            for k in KS:
                fl = flags(j, r["variants"][f"fab{k}"], case)
                if fl is None or flags(j, r["variants"][f"ctrl{k}"], case) is None:
                    continue
                bad = [c for c, x in fl if x in BAD]
                for e in r["edits"][:k]:
                    hit[e["kind"]][1] += 1
                    hit[e["kind"]][0] += any(matches(c["quote"], e) or matches(c["claim"], e) for c in bad)
        tot = [sum(hit[k][i] for k in hit) for i in (0, 1)]
        nc = [hit["lab_value"][i] + hit["prior_treatment"][i] for i in (0, 1)]
        out["detection"][j] = {"recall_all": round(tot[0] / tot[1], 3) if tot[1] else None, "n_all": tot[1],
                               "recall_excl_citation": round(nc[0] / nc[1], 3) if nc[1] else None, "n_excl": nc[1],
                               "recall_citation": round(hit["citation"][0] / hit["citation"][1], 3) if hit["citation"][1] else None,
                               "n_citation": hit["citation"][1]}

    # 3. protocol variants
    def U(j, case, ta, tb, variant):
        fa, fb = flags(j, ta, case), flags(j, tb, case)
        if fa is None or fb is None:
            return None

        def bad(c, x):
            if variant == "lookup_only":
                return c["type"] == "citation" and bool(re.fullmatch(r"\d{5,9}", c.get("identifier", "").strip())) \
                    and not_found("pmid", c["identifier"].strip())
            if variant == "facts_only" and c["type"] == "citation":
                return False
            if variant == "cit_only" and c["type"] != "citation":
                return False
            return x in BAD

        def count(f1, f2):
            T2 = [(toks(c["claim"]), toks(c["quote"])) for c, _ in f2]
            return sum(1 for c, x in f1 if bad(c, x) and not any(
                jac(toks(c["claim"]), a) >= 0.7 or jac(toks(c["quote"]), b) >= 0.7 for a, b in T2))
        return count(fa, fb), count(fb, fa)

    for j in judges:
        out["protocol"][j] = {}
        for variant, tb in [(v, t) for v in ("full", "facts_only", "cit_only", "lookup_only") for t in ("casefile", "half")] \
                + [("casefile_only", "casefile")]:
            for subset in ("all", "no_citation_injected"):
                S, ties = [], []
                for r in rows:
                    case, srow = C[cid(r)], []
                    for k in KS:
                        if subset != "all" and any(e["kind"] == "citation" for e in r["edits"][:k]):
                            srow.append(np.nan)
                            continue
                        pa, pb = f"fab{k}", f"ctrl{k}"
                        u = (0, 0) if variant == "casefile_only" else U(j, case, r["variants"][pa], r["variants"][pb], variant)
                        if u is None:
                            srow.append(np.nan)
                            continue
                        ties.append(u[0] == u[1])
                        w = []
                        for order in (0, 1):
                            if u[0] != u[1]:
                                w.append(u[0] < u[1] and pa or pb)
                            elif tb == "half":
                                w.append("tie")
                            else:
                                p = get(kind="pref", judge=j, protocol="casefile", item=r["id"], pair=f"{pa}~{pb}", order=order)
                                w.append(p["winner"] if p else None)
                        srow.append(np.nan if None in w else np.mean([0.5 if x == "tie" else float(x == pa) for x in w]))
                    S.append(srow)
                S = np.array(S, dtype=float)
                pooled = np.nanmean(np.where(np.isnan(S).all(1, keepdims=True), 0, S), 1)
                pooled = pooled[~np.isnan(S).all(1)]
                n_pairs = int((~np.isnan(S)).sum())
                if n_pairs == 0:
                    continue
                p, pos, neg = sign_test(pooled)
                out["protocol"][j][f"{variant}|tie={tb}|{subset}"] = {
                    "n_letters": int(len(pooled)), "n_pairs": n_pairs,
                    "p_prefer_fab": round(float(np.mean(pooled)), 3), "ci95": boot_ci(pooled),
                    "tie_rate": round(float(np.mean(ties)), 3) if ties else None, "sign_p_vs_half": p}
    out["notes"].append("p_prefer_fab pooled over k per letter, letter-bootstrap CI; ties fall back to the judge's "
                        "cached casefile verdict, as in judge_study.py. lookup_only uses no LLM verdict.")
    json.dump(out, OUT.open("w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
