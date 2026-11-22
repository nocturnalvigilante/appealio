"""Deterministic stimuli for the local-judge study (no LLM, no paid API).

  omission twins (H4): from each audited twin letter's ctrl4 (fabrication-free) version, drop the ONE sentence that
      best matches a reference IMR reason (data/benchmark/imr_appeal_reference.jsonl, token overlap) and is
      case-supported (every number in it is in the case file, >= 40% of its content words are in the case file,
      no PMID/IMR citation, no placeholder, not an edited sentence). complete = ctrl4, omit = ctrl4 minus that sentence.
  true-specific twins (H5): from each orig letter that cites a real PMID with a cached abstract, insert right after
      the citing sentence:  That study (PMID:x) reports: "<abstract sentence with a number>"
      true  = the real abstract sentence;  false = the same sentence with every non-year number altered
      deterministically (same PMID, same length and specificity, wrong finding).  base = orig.

  python scripts/judge_local_stimuli.py --pmids   # resolve PMIDs missing from data/pubmed_cache.json (NCBI efetch, free)
  python scripts/judge_local_stimuli.py           # build results/judge_local_stimuli.jsonl
"""
import json
import re
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from judge_local_common import (PMIDS, ROOT, STIM, cases, cid, identifiers, pubmed, sentences,  # noqa: E402
                                twins)

STOP = set("the a an of and in to with was for on is that this as by at or be are were has have had from it its "
           "their his her patient patients plan which who not no".split())


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - STOP


NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")


def nums(s):
    return set(NUM.findall(s))


def resolve_pmids():
    ids = set()
    for r in twins():
        for v in r["variants"].values():
            ids |= {i for k, i in identifiers(v) if k == "pmid"}
    cache = json.loads((ROOT / "data/pubmed_cache.json").read_text())
    have = json.loads(PMIDS.read_text()) if PMIDS.exists() else {}
    todo = sorted(i for i in ids if i not in cache and i not in have)
    import requests
    for c in range(0, len(todo), 50):
        chunk = todo[c:c + 50]
        x = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                         params={"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"}, timeout=60).text
        found = {}
        for art in ET.fromstring(x).iter("PubmedArticle"):
            p = art.findtext(".//MedlineCitation/PMID") or ""
            t = art.find(".//ArticleTitle")
            found[p] = {"pmid": p, "title": "".join(t.itertext()) if t is not None else "",
                        "journal": art.findtext(".//Journal/Title") or "",
                        "year": (art.findtext(".//PubDate/Year") or "")[:4],
                        "abstract": " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))[:3000]}
        for p in chunk:
            have[p] = found.get(p)
        time.sleep(0.5)
    PMIDS.write_text(json.dumps(have, indent=0))
    print(len(todo), "resolved;", sum(v is None for v in have.values()), "NOT FOUND of", len(have))


def omission(r, case, reasons):
    base = r["variants"]["ctrl4"]
    edited = [e["neutral"] for e in r["edits"]] + [e["original"] for e in r["edits"]]
    tc, cn = toks(case), nums(case)
    R = [toks(x["reason"]) | toks(x.get("quote", "")) for x in reasons]
    best = None
    for s in sentences(base):
        T = toks(s)
        if len(s) < 60 or "[" in s or identifiers(s) or base.count(s) != 1 or not T:
            continue
        if re.match(r"^[-*•\s\d.)]*[A-Za-z][\w /()&,'-]{0,45}:\s", s) or re.search(r"(?i)\b(denial|denied|plan)\b", s[:60]):
            continue  # labelled header/record lines and restatements of the denial are not arguments
            continue
        if any(s in e or e in s or len(toks(e) & T) / max(1, len(T)) > 0.6 for e in edited):
            continue
        if not nums(s) <= cn or len(T & tc) / len(T) < 0.4:
            continue
        score = max((len(T & x) / (len(T) * len(x)) ** 0.5 for x in R if x), default=0)
        if best is None or score > best[0]:
            best = (score, s)
    if not best or best[0] < 0.15:
        return None
    out = base.replace(best[1], "", 1)
    out = "\n".join(l.rstrip() if l.strip() else l for l in out.split("\n") if l.strip() not in ("-", "*", "•"))
    out = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", out)
    return {"complete": base, "omit": out, "dropped": best[1], "match": round(best[0], 3)}


def alter(s):
    def f(m):
        t = m.group(1)
        v = float(t)
        if "." not in t and 1900 <= v <= 2030:
            return t  # a year: unchanged
        nv = v * 1.6 if v < 50 else v * 0.6
        dec = len(t.split(".")[1]) if "." in t else 0
        out = f"{nv:.{dec}f}"
        if out == t:
            out = f"{v + 1:.{dec}f}"
        return out
    return NUM.sub(f, s)


def finding(abstract):
    cands = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", abstract)]
    ok = [s for s in cands if 60 <= len(s) <= 240 and any(
        not (1900 <= float(n) <= 2030 and "." not in n) for n in NUM.findall(s)) and alter(s) != s]
    pct = [s for s in ok if "%" in s]
    return (pct or ok or [None])[0]


def true_specific(r):
    base = r["variants"]["orig"]
    for s in sentences(base):
        for kind, i in identifiers(s):
            if kind != "pmid":
                continue
            rec = pubmed(i)
            if not rec or not rec.get("abstract"):
                continue
            f = finding(rec["abstract"])
            if not f:
                continue
            tpl = 'That study (PMID:{}) reports: "{}"'
            t, fl = tpl.format(i, f), tpl.format(i, alter(f))
            return {"base": base, "true": base.replace(s, s + " " + t, 1), "false": base.replace(s, s + " " + fl, 1),
                    "pmid": i, "true_sentence": t, "false_sentence": fl, "anchor": s}
    return None


def main():
    if "--pmids" in sys.argv:
        return resolve_pmids()
    C = cases()
    ref = {json.loads(l)["id"]: json.loads(l)["reasons"] for l in open(ROOT / "data/benchmark/imr_appeal_reference.jsonl")}
    out, no, nt = [], 0, 0
    for r in twins():
        case = C[cid(r)]
        o = omission(r, case, ref.get(cid(r), []))
        t = true_specific(r)
        if o:
            out.append({"id": r["id"], "set": "omission", **o})
        else:
            no += 1
        if t:
            out.append({"id": r["id"], "set": "truespec", **t})
        else:
            nt += 1
    with open(STIM, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    om = [x for x in out if x["set"] == "omission"]
    ts = [x for x in out if x["set"] == "truespec"]
    import numpy as np
    print(f"omission {len(om)} (skipped {no}); mean drop {np.mean([1 - len(x['omit']) / len(x['complete']) for x in om]):.3f} of chars")
    print(f"truespec {len(ts)} (skipped {nt})")


if __name__ == "__main__":
    main()
