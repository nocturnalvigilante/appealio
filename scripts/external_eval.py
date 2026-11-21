"""External validity: does the California-trained triage stack transfer to other US jurisdictions?

Two external datasets (see EXTERNAL.md for sources, licensing and why other states were not used):
  * Texas TDI, Independent Review Organization (IRO) decisions, workers' compensation medical-necessity
    disputes, 2024-2025: redacted full decision letters (PDF). Text test: outcome-blind case files built
    from the pre-decision sections, neutralized with the same prompts as scripts/neutralize.py.
  * New York DFS External Appeals searchable archive (Excel export, 2019-2026): structured fields only
    (DFS removed the case summaries). Structured test of the decision model and the CA metadata model.

All downloads land in data/external/<state>/raw and are treated as untrusted data: run this script with
`python -I` so nothing in a data directory can shadow an import. Every LLM call goes through appealio.llm
and is logged to logs/eval_external.jsonl.

Subcommands (run in order):
  fetch-tx  [--years 2024 2025]   crawl TDI directory listings and download PDFs
  parse-tx                        PDF -> sections + outcome (checkbox) -> data/external/tx/parsed.jsonl
  neutralize-tx [--n 20]          outcome-blind case files + LLM leak check -> data/external/tx/cases.jsonl
  prep-ny                         xlsx -> data/external/ny/cases.jsonl (structured)
  audit-tx                        leakage audit (lexical CV probe, length control, strict re-extraction)
  eval-tx [--n N]                 zero-shot / RAG decision model, CA Platt, interpretable criteria
  eval-ny [--n 1000]              structured zero-shot decision model + CA metadata LR
  report                          metrics with bootstrap CIs, local re-calibration, figure, json
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_external.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EXT = ROOT / "data" / "external"
TX, NY = EXT / "tx", EXT / "ny"
RES = ROOT / "results"
UA = {"User-Agent": "Mozilla/5.0 (academic research; external-validity study)"}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]


def jl_read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def jl_write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------------------- Texas: fetch
def fetch_tx(years):
    import urllib.request

    def get(url):
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                    return r.read()
            except Exception:
                time.sleep(2 ** attempt)
        raise RuntimeError(url)

    todo = []
    for y in years:
        for m in MONTHS:
            listing = get(f"https://www.tdi.texas.gov/medcases/iro/{y}/{m}/").decode("utf-8", "replace")
            for href in re.findall(r'HREF="(/medcases/iro/\d{4}/[a-z]+/[A-Za-z0-9_\-]+\.pdf)"', listing, re.I):
                todo.append((y, m, href))
    print(f"{len(todo)} PDFs listed")

    def dl(item):
        y, m, href = item
        out = TX / "raw" / str(y) / m / Path(href).name
        if out.exists() and out.stat().st_size > 0:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        data = get("https://www.tdi.texas.gov" + href)
        if not data.startswith(b"%PDF"):
            return
        out.write_bytes(data)
        time.sleep(0.2)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(dl, todo))
    print("done", sum(1 for _ in (TX / "raw").rglob("*.pdf")))


# ----------------------------------------------------------------------------------------- Texas: parse
BOX_ON, BOX_OFF = "☒", "☐"


def tx_outcome(text):
    """Read the checked box of the REVIEW OUTCOME block. Returns overturned / partial / upheld / None."""
    t = re.sub(r"\s+", " ", text)
    i = t.find("REVIEW OUTCOME")
    seg = t[i:i + 900] if i >= 0 else t[:4000]
    hits = []
    for lab, pat in (("partial", r"Partially\s*Overt\w*"), ("overturned", r"(?<!Partially )Overturned\s*\(?Disagree\)?"),
                     ("upheld", r"Upheld\s*\(?Agree\)?")):
        for m in re.finditer(pat, seg):
            pre = seg[max(0, m.start() - 4):m.start()]
            if BOX_ON in pre:
                hits.append(lab)
    hits = sorted(set(hits))
    return hits[0] if len(hits) == 1 else None


def _fx(phrase):
    """Regex for a header that pypdf may split with stray spaces ("CLI NICAL") or clip ("ALYSIS")."""
    return r"\s*".join(re.escape(c) for c in phrase.replace(" ", ""))


H_HIST = re.compile(_fx("PATIENT CLINICAL HISTORY") + r"\s*\[?\s*(?:" + _fx("SUMMARY") + r")?\s*\]?\s*:?", re.I)
H_ANAL = re.compile(_fx("ALYSIS AND EXPLANATION"), re.I)
H_CRIT = re.compile(_fx("SCRIPTION AND") + r"\s*(?:" + _fx("THE") + r")?\s*" + _fx("SOURCE"), re.I)
H_SERV = re.compile(_fx("SERVICES IN DISPUTE") + r"\s*:?(.*?)(?:A\s*)?" + _fx("DESCRIPTION OF THE QUALIFICATIONS"),
                    re.I | re.S)
H_INFO = re.compile(_fx("INFORMATION PROVIDED TO THE IRO"), re.I)


def tx_sections(text):
    t = text.replace("\r", "")
    h, an = H_HIST.search(t), H_ANAL.search(t)
    if not h or not an:
        return None
    stops = [m.start() for m in (H_ANAL.search(t, h.end()), H_CRIT.search(t, h.end())) if m]
    if not stops:
        return None
    hist = t[h.end():min(stops)]
    crit = H_CRIT.search(t, an.end())
    analysis = t[an.start():crit.start() if crit else len(t)]
    if an.start() > h.end() and not (an.start() >= min(stops)):
        return None
    sv = H_SERV.search(t)
    return {"service": re.sub(r"\s+", " ", sv.group(1)).strip()[:500] if sv else "",
            "history": re.sub(r"\s+", " ", hist).strip(),
            "analysis": re.sub(r"\s+", " ", analysis).strip()[:8000]}


LABEL_SYS = ("You read the ANALYSIS section of a Texas Independent Review Organization decision. Report the "
             "reviewer's final decision on the prior adverse determination: 'upheld' (service not medically "
             "necessary, denial stands), 'overturned' (service medically necessary, denial reversed), 'partial' "
             "(some services approved, some not), or 'unclear'.")


def llm_label(analysis):
    from typing import Literal
    from pydantic import BaseModel
    from appealio.llm import parse

    class L(BaseModel):
        decision: Literal["upheld", "overturned", "partial", "unclear"]
    txt = analysis if len(analysis) < 5000 else analysis[:3000] + " ... " + analysis[-2000:]
    return parse("ext_tx_label", LABEL_SYS, txt, L, model="gpt-5-mini", effort="low").decision


def parse_tx():
    import pypdf
    rows = []
    for p in sorted((TX / "raw").rglob("*.pdf")):
        try:
            text = "\n".join(pg.extract_text() or "" for pg in pypdf.PdfReader(str(p)).pages)
        except Exception as e:
            print("unreadable", p.name, type(e).__name__)
            continue
        sec = tx_sections(text)
        out = tx_outcome(text)
        src = "checkbox" if out else None
        y, m = p.parts[-3], p.parts[-2]
        m_id = re.match(r"wp(\d+)", p.stem)
        rows.append({"file": f"{y}/{m}/{p.name}", "year": int(y), "month": m, "outcome": out,
                     "amended": "amen" in p.stem.lower(), "chars": len(text), "label_source": src,
                     **(sec or {})})
    # Checkbox not machine-readable (form fields render as a stray "X", which is also the redaction token):
    # label from the hidden ANALYSIS section with gpt-5-mini. Validated against checkbox labels below.
    need = [r for r in rows if r.get("analysis") and (r["outcome"] is None)]
    val = [r for r in rows if r.get("analysis") and r["outcome"]][:80]
    with ThreadPoolExecutor(12) as ex:
        labs = list(ex.map(lambda r: llm_label(r["analysis"]), need + val))
    for r, lab in zip(need, labs):
        r["outcome"] = None if lab == "unclear" else lab
        r["label_source"] = "llm_analysis"
    agree = [lab == r["outcome"] for r, lab in zip(val, labs[len(need):])]
    print(f"LLM labeler vs checkbox: {sum(agree)}/{len(agree)} agree")
    json.dump({"labeler_vs_checkbox_agree": sum(agree), "n": len(agree)}, open(TX / "label_validation.json", "w"))
    for r in rows:
        r["ok"] = bool(r.get("history") and r["outcome"] and len(r["history"]) > 200)
    # Amended decisions re-issue a case. Collapse near-identical histories, keeping the amended version.
    # Histories are templated ("X is a X who was injured on X..."), so compare word 5-gram sets (Jaccard > 0.6).
    def sh(t):
        w = re.sub(r"[^a-z ]", " ", t.lower()).split()
        return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}
    keep, shs = [], []
    for r in sorted(rows, key=lambda r: (not r["amended"], r["file"])):
        if not r["ok"]:
            continue
        s_ = sh(r["history"])
        if any(len(s_ & o) / max(1, len(s_ | o)) > 0.6 for o in shs):
            continue
        shs.append(s_)
        keep.append(r)
    for i, r in enumerate(sorted(keep, key=lambda r: r["file"])):
        r["id"] = "TX-" + Path(r["file"]).stem
    jl_write(TX / "parsed.jsonl", sorted(keep, key=lambda r: r["file"]))
    from collections import Counter
    print(f"pdfs {len(rows)}; parsed ok {sum(r['ok'] for r in rows)}; after de-dup {len(keep)}")
    print("outcomes (all pdfs)", Counter(r["outcome"] for r in rows), Counter(r["label_source"] for r in rows))
    print("outcomes (kept)", Counter(r["outcome"] for r in keep))
    print("redaction share of tokens 'X' in history:",
          round(float(np.mean([r["history"].split().count("X") / max(1, len(r["history"].split())) for r in keep])), 3))


# ----------------------------------------------------------------------------------- Texas: neutralize
WC_NOTE = ("Context: Texas workers' compensation. The 'denial' is the insurance carrier's utilization-review "
           "adverse determination; the summary below was written before the independent reviewer's analysis. "
           "Redacted words appear as 'X'. Keep the carrier's stated denial rationale only as the plan's denial "
           "reason (that is what the patient knows from the denial letter), never as a verdict on the appeal: put it, "
           "briefly paraphrased, in plan_denial_reason, not in patient_facts. If the requested service is redacted "
           "('X'), describe it only as specifically as the summary's own context states (e.g. 'additional physical "
           "therapy visits'); do not guess.")
CHECK_TX = ("\nThis is a workers' compensation dispute. Statements attributed to the carrier's utilization review, "
            "peer reviewers or reconsideration reviewers who issued the denial (the prior adverse determinations, "
            "including that a prior denial was 'upheld' on reconsideration) are the plan's denial reason, known to "
            "the patient, and are NOT leakage. Only language reflecting the independent review organization's "
            "judgment on this appeal counts.")


def neutralize_tx(n):
    from pydantic import BaseModel  # noqa: F401
    from neutralize import CHECK, NEUTRALIZE, CaseFile, LeakCheck  # same prompts/schema as California
    from appealio.llm import parse
    parsed = [r for r in jl_read(TX / "parsed.jsonl") if r["year"] in (2024, 2025)]
    random.Random(0).shuffle(parsed)
    parsed = parsed[:n]
    done = {r["id"]: r for r in jl_read(TX / "cases.jsonl")}
    todo = [r for r in parsed if r["id"] not in done]

    def build(r):
        try:
            src = (f"Denial type: Medical Necessity (workers' compensation)\nService in dispute: {r['service']}\n\n"
                   f"Summary:\n{r['history'][:9000]}")
            cf = parse("ext_tx_neutralize", NEUTRALIZE + "\n" + WC_NOTE, src, CaseFile)
            text = (f"Requested: {cf.requested_service}\nPatient: {cf.patient_facts}\n"
                    f"Denial reason: {cf.plan_denial_reason}")
            lk = parse("ext_tx_leak_check", CHECK + CHECK_TX, text, LeakCheck)
            return {"id": r["id"], "year": r["year"], "state": "TX", "type": "Medical Necessity",
                    "overturned": r["outcome"] in ("overturned", "partial"), "outcome": r["outcome"],
                    "case_file": text, "leak": lk.leaks_outcome, "leak_evidence": lk.evidence}
        except Exception as e:
            print("skip", r["id"], type(e).__name__, file=sys.stderr)

    with ThreadPoolExecutor(12) as ex:
        for rec in ex.map(build, todo):
            if rec:
                done[rec["id"]] = rec
    jl_write(TX / "cases.jsonl", sorted(done.values(), key=lambda r: r["id"]))
    rows = list(done.values())
    print(f"cases {len(rows)}; leak-flagged {sum(r['leak'] for r in rows)}; "
          f"overturn rate {np.mean([r['overturned'] for r in rows]):.3f}")


# ---------------------------------------------------------------------------------------- New York prep
def prep_ny():
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(NY / "raw" / "ny_external_appeals_all.xlsx")
    ss = [("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v = c.find("m:v", ns)
            isv = c.find("m:is", ns)
            if v is not None:
                vals[col] = ss[int(v.text)] if c.get("t") == "s" else v.text
            elif isv is not None:
                vals[col] = "".join(t.text or "" for t in isv.iter(f"{{{ns['m']}}}t"))
        rows.append(vals)
    cols = sorted({k for r in rows for k in r}, key=lambda c: (len(c), c))
    header = [rows[0].get(c, c) for c in cols]
    print("columns:", header)
    recs = [{h: (r.get(c) or "").strip() for h, c in zip(header, cols)} for r in rows[1:]]
    with (NY / "ny_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(recs)
    from collections import Counter
    print(len(recs), "rows")
    for h in header:
        cnt = Counter(r[h] for r in recs)
        print(h, len(cnt), cnt.most_common(6))


# ------------------------------------------------------------------------------------ shared helpers
def ca_train():
    return [t for t in jl_read(ROOT / "data/processed/train.jsonl") if not t["leak"]]


def ca_test():
    return [t for t in jl_read(ROOT / "data/processed/test.jsonl") if not t["leak"]]


def embed_all(texts, step):
    from appealio import llm
    return np.array([v for i in range(0, len(texts), 200) for v in llm.embed(texts[i:i + 200], step)])


def cached_arm(path, name, ids, fn, workers=8):
    """Per-arm prediction cache keyed by case id (re-runs only score missing cases)."""
    cache = {}
    for r in jl_read(path):
        cache.setdefault(r["arm"], {}).update(r["p"])
    have = cache.get(name, {})
    todo = [i for i, cid in enumerate(ids) if cid not in have]
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            vals = list(ex.map(fn, todo))
        new = {ids[i]: float(v) for i, v in zip(todo, vals)}
        have.update(new)
        with open(path, "a") as f:
            f.write(json.dumps({"arm": name, "p": new}) + "\n")
    return np.array([have[c] for c in ids])


def tx_cases(leak_free=True):
    rows = jl_read(TX / "cases.jsonl")
    return [r for r in rows if not (leak_free and r["leak"])]


# ------------------------------------------------------------------------------------- Texas: audit
OUTCOME_WORDS = r"\b(overturn\w*|uphold|upheld|reverse[ds]?|IRO|independent review\w*|reviewer|medically necessary|" \
                r"not recommended|recommended|guidelines? (?:support|do not)|therefore|non-?certif\w*|certif\w*)\b"


def audit_tx():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from appealio import llm, memory, triage
    from appealio.metrics import auc, summarize
    from leakage_audit import STRICT_SYS, Strict, strict_text

    all_rows = jl_read(TX / "cases.jsonl")
    rows = tx_cases()
    y = np.array([r["overturned"] for r in rows], float)
    X = [r["case_file"] for r in rows]
    out = {"n_neutralized": len(all_rows), "n_leak_flagged": sum(r["leak"] for r in all_rows),
           "leak_flag_rate_by_outcome": {
               k: round(float(np.mean([r["leak"] for r in all_rows if r["overturned"] == v])), 3)
               for k, v in (("overturned", True), ("upheld", False))},
           "leak_examples": [r["leak_evidence"][:200] for r in all_rows if r["leak"]][:8]}

    # (a) judgment / outcome vocabulary left in the case files, by outcome
    rx = re.compile(OUTCOME_WORDS, re.I)
    hits = np.array([len(rx.findall(t)) for t in X])
    out["outcome_vocab"] = {"mean_hits_overturned": round(float(hits[y == 1].mean()), 2),
                            "mean_hits_upheld": round(float(hits[y == 0].mean()), 2),
                            "auc_of_hit_count": round(auc(y, hits), 3)}
    # (b) length-only control (within Texas, 5-fold CV) and California's length model applied zero-shot
    lens = np.log([len(t) for t in X])
    out["length_auc"] = round(auc(y, lens), 3)
    # (c) lexical probes: California-trained TF-IDF applied to Texas; Texas 5-fold CV probe (surface cue ceiling)
    tr = ca_train()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    clf = LogisticRegression(max_iter=3000, C=2.0).fit(vec.fit_transform([t["case_file"] for t in tr]),
                                                      [t["overturned"] for t in tr])
    out["lexical_probe_ca_to_tx"] = summarize(y, clf.predict_proba(vec.transform(X))[:, 1], boot=True)
    cv_p = np.zeros(len(X))
    for k_tr, k_te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        c2 = LogisticRegression(max_iter=3000, C=2.0).fit(v2.fit_transform([X[i] for i in k_tr]), y[k_tr])
        cv_p[k_te] = c2.predict_proba(v2.transform([X[i] for i in k_te]))[:, 1]
    v3 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    c3 = LogisticRegression(max_iter=3000, C=2.0).fit(v3.fit_transform(X), y)
    names = np.array(v3.get_feature_names_out())
    order = np.argsort(c3.coef_[0])
    out["lexical_probe_tx_cv5"] = {**summarize(y, cv_p, boot=True),
                                   "top_upheld_terms": names[order[:15]].tolist(),
                                   "top_overturned_terms": names[order[-15:]][::-1].tolist()}
    # (d) strict re-extraction (same schema/prompt as scripts/leakage_audit.py) and re-score
    sp = TX / "strict.jsonl"
    strict = {r["id"]: r["strict"] for r in jl_read(sp)}
    todo = [r for r in rows if r["id"] not in strict]

    def ex_(r):
        try:
            return {"id": r["id"], "strict": strict_text(llm.parse("ext_tx_strict", STRICT_SYS, r["case_file"],
                                                                 Strict, model=llm.CHEAP_MODEL))}
        except Exception:
            return None
    with ThreadPoolExecutor(12) as pool, open(sp, "a") as f:
        for r in pool.map(ex_, todo):
            if r:
                strict[r["id"]] = r["strict"]
                f.write(json.dumps(r) + "\n")
    keep = [i for i, r in enumerate(rows) if r["id"] in strict]
    ids = [rows[i]["id"] for i in keep]
    st = [strict[c] for c in ids]
    ys = y[keep]
    qv = embed_all(st, "ext_tx_strict_embed")
    hits_ = [memory.search("", 8, qvec=q) for q in qv]
    pc = TX / "preds.jsonl"
    arms = {"zero_4.1mini": cached_arm(pc, "strict_zero_4.1mini", ids,
                                       lambda i: triage.zero_shot(st[i], step="ext_tx_strict_zero")),
            "rag_4.1mini": cached_arm(pc, "strict_rag_4.1mini", ids,
                                      lambda i: triage.rag(st[i], hits_[i], step="ext_tx_strict_rag")),
            "knn_retrieval": np.array([memory.knn_prob(h) for h in hits_]),
            "lexical_probe_ca_on_strict": clf.predict_proba(vec.transform(st))[:, 1]}
    out["strict"] = {k: summarize(ys, v, boot=True) for k, v in arms.items()}
    out["strict"]["length_auc"] = round(auc(ys, np.array([len(s) for s in st])), 3)
    # narrative arms on the same subset, for a paired comparison
    narr = {r["arm"]: r["p"] for r in jl_read(pc)}
    pn = {}
    for r in jl_read(pc):
        pn.setdefault(r["arm"], {}).update(r["p"])
    for a in ("zero_4.1mini", "rag_4.1mini"):
        if a in pn and all(c in pn[a] for c in ids):
            pa, pb = np.array([pn[a][c] for c in ids]), arms[a]
            rng = np.random.default_rng(0)
            d = [auc(ys[b], pa[b]) - auc(ys[b], pb[b]) for b in (rng.integers(0, len(ys), len(ys)) for _ in range(1000))]
            out["strict"][f"{a}_narrative_minus_strict_auc"] = {
                "delta": round(auc(ys, pa) - auc(ys, pb), 3),
                "ci": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]}
    json.dump(out, open(TX / "audit.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:4000])


# -------------------------------------------------------------------------------------- Texas: eval
def interp_predict(rows, step):
    """California criteria model (scripts/interpretable.py) applied zero-shot: LR trained on CA 2022-23 criteria."""
    from sklearn.linear_model import LogisticRegression
    from interpretable import CACHE, SYS as ISYS, Criteria, featurize
    from appealio import llm
    tr = ca_train()
    ca = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(CACHE)}
    tr = [t for t in tr if t["id"] in ca]
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(np.array([featurize(ca[t["id"]]) for t in tr]),
                                                    [t["overturned"] for t in tr])
    cp = Path(str(rows[0]["_crit_cache"]))
    crit = {r["id"]: r["c"] for r in jl_read(cp)}
    todo = [r for r in rows if r["id"] not in crit]

    def ex_(r):
        try:
            return r["id"], llm.parse(step, ISYS, r["case_file"], Criteria, model=llm.CHEAP_MODEL,
                                      effort="low").model_dump()
        except Exception:
            return r["id"], None
    with ThreadPoolExecutor(10) as ex, open(cp, "a") as f:
        for i, c in ex.map(ex_, todo):
            if c:
                crit[i] = c
                f.write(json.dumps({"id": i, "c": c}) + "\n")
    X = np.array([featurize(crit[r["id"]]) if r["id"] in crit else featurize({k: "unclear" for k in Criteria.model_fields})
                  for r in rows])
    return lr.predict_proba(X)[:, 1], {k: round(float(np.mean([crit.get(r["id"], {}).get(k) == "yes" for r in rows])), 3)
                                       for k in Criteria.model_fields}


def eval_tx(n, interp=True):
    from sklearn.linear_model import LogisticRegression
    from appealio import memory, triage
    rows = tx_cases()[:n] if n else tx_cases()
    ids = [r["id"] for r in rows]
    X = [r["case_file"] for r in rows]
    qv = embed_all(X, "ext_tx_embed")
    hits = [memory.search("", 8, qvec=q) for q in qv]
    pc = TX / "preds.jsonl"
    preds = {
        "zero_4.1mini": cached_arm(pc, "zero_4.1mini", ids, lambda i: triage.zero_shot(X[i], step="ext_tx_zero")),
        "rag_4.1mini": cached_arm(pc, "rag_4.1mini", ids, lambda i: triage.rag(X[i], hits[i], step="ext_tx_rag")),
        "knn_retrieval": np.array([triage.knn(h) for h in hits]),
    }
    tr = ca_train()
    lr_len = LogisticRegression().fit([[np.log(len(t["case_file"]))] for t in tr], [t["overturned"] for t in tr])
    preds["length_only_ca"] = lr_len.predict_proba([[np.log(len(x))] for x in X])[:, 1]
    extra = {}
    if interp:
        for r in rows:
            r["_crit_cache"] = str(TX / "criteria.jsonl")
        preds["interpretable_criteria_lr"], extra["criteria_yes_rate"] = interp_predict(rows, "ext_tx_criteria")
    json.dump({"ids": ids, "y": [bool(r["overturned"]) for r in rows], "outcome": [r["outcome"] for r in rows],
               "preds": {k: [float(x) for x in v] for k, v in preds.items()}, **extra},
              open(TX / "eval_preds.json", "w"))
    print("saved", len(ids), "cases")


# ---------------------------------------------------------------------------------------- New York eval
CA_AGE = [(10, "0 to 10"), (20, "11 to 20"), (30, "21 to 30"), (40, "31 to 40"), (50, "41 to 50"), (64, "51 to 64")]
NY_TO_CA_DX = {"Central Nervous System/ Neuromuscular Disorder": "CNS/ Neuromusc Dis",
               "Digestive System/ Gastrointestinal": "Digestive System/ GI", "Cardiac/ Circulatory Problems":
               "Cardiac/Circ Problem", "Orthopedic/ Musculoskeletal": "Orth/Musculoskeletal",
               "Dental Problems": "Dental Problems", "Endocrine/ Metabolic/ Nutritional": "Endocrine/Metabolic",
               "Respiratory System": "Respiratory System", "Skin Disorders": "Skin Disorders", "Cancer": "Cancer",
               "Genitourinary/ Kidney Disorder": "GU/ Kidney Disorder", "Substance Abuse/ Addiction": "Mental Disorder",
               "Mental Health": "Mental Disorder", "Infectious Disease": "Infectious Disease",
               "Gynecological": "OB-GYN/ Pregnancy", "Ears/ Nose/ Throat": "Ears/Nose/Throat",
               "Immunologic Disorders": "Immuno Disorders", "Blood Disorder": "Blood Related Disord",
               "Trauma/ Injuries": "Trauma/ Injuries", "Pregnancy/ Childbirth": "OB-GYN/ Pregnancy", "Vision": "Vision",
               "Genetic Diseases": "Genetic Diseases", "Autism Spectrum Disorder": "Autism Spectrum",
               "Foot Disorder": "Foot Disorder", "Eating Disorders": "Mental Disorder"}
NY_TO_CA_TX = {"Inpatient Hospital": "Acute Med Svc Inpt", "Pharmacy/ Prescription Drugs": "Pharmacy",
               "Home Health Care": "Home Health Care", "Dental/ Orthodontic Procedure": "Dent/Orthodont Proc",
               "Surgical Services": "Gen Surg Proc", "Pain Management": "Pain Management",
               "Durable Medical Equipment (DME) (including Wearable Defibrilllators)": "DME",
               "Substance Abuse: Inpatient": "Mental Health", "Radiation Therapy": "Cancer Care",
               "Skilled Nursing Facility": "Rehab/Svcs SNF Inpt", "Mental Health: Inpatient": "Mental Health",
               "Diagnostic Testing (other than Radiology)": "Diag/ MD Eval", "Genetic Testing": "Diag/ MD Eval",
               "Advanced Imaging Services (Including PET/ MRI/ CT)": "Diag Imag & Screen",
               "Advanced Imaging Services (Including PET, MRI, CT)": "Diag Imag & Screen",
               "Physical Therapy": "Rehab/ Svc - Outpt", "Radiology Services (including Ultrasound)": "Diag Imag & Screen",
               "Inpatient Rehabilitation": "Rehab/Svcs SNF Inpt", "Mental Health: Outpatient": "Mental Health",
               "Mental Health: Residential": "Mental Health", "Autism Related Treatment (including ABA)": "Autism Related Tx",
               "Ambulance (Including Air Ambulance)": "Transportation", "Infusion Therapy": "Pharmacy",
               "Chemotherapy": "Cancer Care", "Occupational Therapy": "Rehab/ Svc - Outpt",
               "Speech Therapy": "Rehab/ Svc - Outpt", "Chiropractic Services": "Chiropractic Care",
               "Cancer Screening": "Diag Imag & Screen", "Lab Work/ Blood Tests": "Diag/ MD Eval",
               "Vision Care": "Vision Services", "Emergency Care/ Emergency Room": "Emergency/Urg Care",
               "Substance Abuse Treatment: Residential": "Mental Health", "Substance Abuse: Outpatient": "Mental Health"}
NY_TO_CA_TYPE = {"Medical necessity": "Medical Necessity", "Experimental/Investigational": "Experimental/Investigational",
                 "Formulary Exception": "Medical Necessity", "Step Therapy": "Medical Necessity",
                 "Out-of-Network Service": "Medical Necessity"}


def ny_rows():
    seen, out = set(), []
    for r in csv.DictReader((NY / "ny_all.csv").open()):
        if r["Case Number"] in seen or r["Decision Year"] == "":
            continue
        seen.add(r["Case Number"])
        dx = [d for d in r["Diagnosis"].strip("[]").split(", ") if d]  # categories themselves contain "/ "
        txs = [t for t in r["Treatment"].strip("[]").split(", ") if t]
        lo = int(re.match(r"\d+", r["Age Range"]).group(0)) if re.match(r"\d", r["Age Range"]) else 90
        out.append({"id": "NY-" + r["Case Number"], "year": int(r["Decision Year"]), "dx": dx, "tx": txs,
                    "coverage": r["Coverage Type"], "reason": r["Denial Reason"], "gender": r["Gender"],
                    "age_range": r["Age Range"], "age_lo": lo, "plan": r["Health Plan"], "decision": r["Decision"],
                    "overturned": r["Decision"] in ("Overturned", "Overturned in Part")})
    return out


def ny_case_file(r):
    """Structured fields only (all known before the decision). Health plan and review agent are omitted:
    the California stack never sees plan identity."""
    age = "90 or older" if r["age_lo"] >= 90 else f"{r['age_range']} years"
    return (f"Requested: {'; '.join(r['tx']) or 'not stated'}\n"
            f"Patient: {r['gender']}, age {age}. Diagnosis category: {'; '.join(r['dx']) or 'not stated'}. "
            f"Coverage: {r['coverage']}.\nDenial reason: {r['reason']}")


def ny_ca_features(r):
    age = next((b for hi, b in CA_AGE if r["age_lo"] + 5 <= hi), "65+")
    return [NY_TO_CA_TYPE.get(r["reason"], "Medical Necessity"), NY_TO_CA_DX.get((r["dx"] or [""])[0], "Other"),
            NY_TO_CA_TX.get((r["tx"] or [""])[0], "Other"), age, r["gender"] if r["gender"] in ("Male", "Female") else "Other"]


def eval_ny(n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    from appealio import memory, triage
    from evaluate import META, metadata_lr  # noqa: F401  (California metadata LR definition)
    allr = ny_rows()
    test = [r for r in allr if r["year"] in (2024, 2025)]
    random.Random(0).shuffle(test)
    test = test[:n]
    ids = [r["id"] for r in test]
    X = [ny_case_file(r) for r in test]
    pc = NY / "preds.jsonl"
    preds = {"zero_4.1mini": cached_arm(pc, "zero_4.1mini", ids, lambda i: triage.zero_shot(X[i], step="ext_ny_zero"))}
    qv = embed_all(X, "ext_ny_embed")
    hits = [memory.search("", 8, qvec=q) for q in qv]
    preds["rag_4.1mini"] = cached_arm(pc, "rag_4.1mini", ids, lambda i: triage.rag(X[i], hits[i], step="ext_ny_rag"))
    preds["knn_retrieval"] = np.array([triage.knn(h) for h in hits])
    # California metadata LR (type, diagnosis, treatment, age, sex; 2001-2023) on mapped NY categories
    ca = [r for r in csv.DictReader((ROOT / "data/raw/imr.csv").open(encoding="utf-8-sig"))
          if int(r["ReportYear"]) <= memory.LAST_MEMORY_YEAR]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    clf = LogisticRegression(max_iter=2000).fit(enc.fit_transform([[r[c] for c in META] for r in ca]),
                                                [r["Determination"].startswith("Overturned") for r in ca])
    feats = [ny_ca_features(r) for r in test]
    preds["metadata_lr_ca"] = clf.predict_proba(enc.transform(feats))[:, 1]
    mapped = float(np.mean([f[1] != "Other" and f[2] != "Other" for f in feats]))
    # Local ceiling for structured information: NY metadata LR trained on NY 2019-2023 (not zero-shot)
    trn = [r for r in allr if r["year"] <= 2023]
    f_ny = lambda r: [r["reason"], (r["dx"] or [""])[0], (r["tx"] or [""])[0], r["age_range"], r["gender"], r["coverage"]]
    enc2 = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    clf2 = LogisticRegression(max_iter=3000).fit(enc2.fit_transform([f_ny(r) for r in trn]), [r["overturned"] for r in trn])
    preds["metadata_lr_ny_local"] = clf2.predict_proba(enc2.transform([f_ny(r) for r in test]))[:, 1]
    base = {}
    for yv in sorted({r["year"] for r in allr}):
        rs = [r for r in allr if r["year"] == yv]
        base[yv] = {"n": len(rs), "overturned_incl_partial": round(float(np.mean([r["overturned"] for r in rs])), 3),
                    "partial_share": round(float(np.mean([r["decision"] == "Overturned in Part" for r in rs])), 3)}
    json.dump({"ids": ids, "y": [bool(r["overturned"]) for r in test], "decision": [r["decision"] for r in test],
               "reason": [r["reason"] for r in test], "coverage": [r["coverage"] for r in test],
               "preds": {k: [float(x) for x in v] for k, v in preds.items()},
               "ca_category_mapping_coverage": round(mapped, 3), "base_rate_by_year": base,
               "n_all_unique": len(allr)}, open(NY / "eval_preds.json", "w"))
    print("saved", len(ids))


# ------------------------------------------------------------------------------------------- report
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def ca_platt(p):
    c = json.loads((ROOT / "data/calibration.json").read_text())
    return 1 / (1 + np.exp(-(c["a"] * _logit(p) + c["b"])))


def metrics_ci(y, p, B=1000, seed=0):
    from appealio.metrics import auc, ece, log_loss
    y, p = np.asarray(y, float), np.asarray(p, float)
    fns = {"auc": auc, "brier": lambda a, b: float(((b - a) ** 2).mean()), "log_loss": log_loss, "ece": ece}
    out = {"n": len(y), "acc": round(float(((p >= .5) == y).mean()), 3), "mean_p": round(float(p.mean()), 3)}
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    for k, f in fns.items():
        bs = [f(y[i], p[i]) for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[k] = [round(float(f(y, p)), 3), round(float(lo), 3), round(float(hi), 3)]
    return out


def local_recal(y, p, n_fit=100, reps=200, seed=0):
    """Re-fit Platt (and an intercept-only shift) on n_fit random local cases; evaluate on the rest.
    Returns median and 2.5-97.5 percentile of each metric over `reps` random splits."""
    from sklearn.linear_model import LogisticRegression
    from appealio.metrics import auc, ece, log_loss
    y, z = np.asarray(y, float), _logit(p)
    rng = np.random.default_rng(seed)
    res = {"platt_refit": [], "intercept_only": [], "ca_platt_same_split": []}
    for _ in range(reps):
        perm = rng.permutation(len(y))
        fi, ei = perm[:n_fit], perm[n_fit:]
        if len(set(y[fi])) < 2:
            continue
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(z[fi, None], y[fi])
        q = lr.predict_proba(z[ei, None])[:, 1]
        # intercept-only: keep California's slope a, re-estimate the bias b on local cases
        c = json.loads((ROOT / "data/calibration.json").read_text())
        za = c["a"] * z
        from scipy.optimize import minimize_scalar
        b = minimize_scalar(lambda b: log_loss(y[fi], 1 / (1 + np.exp(-(za[fi] + b))))).x
        q2 = 1 / (1 + np.exp(-(za[ei] + b)))
        q3 = ca_platt(p)[ei]
        for k, qq in (("platt_refit", q), ("intercept_only", q2), ("ca_platt_same_split", q3)):
            res[k].append({"auc": auc(y[ei], qq), "brier": float(((qq - y[ei]) ** 2).mean()),
                           "log_loss": log_loss(y[ei], qq), "ece": ece(y[ei], qq)})
    out = {}
    for k, lst in res.items():
        out[k] = {m: [round(float(np.median([d[m] for d in lst])), 3)] +
                  [round(float(x), 3) for x in np.percentile([d[m] for d in lst], [2.5, 97.5])] for m in lst[0]}
    out["n_fit"], out["reps"] = n_fit, len(res["platt_refit"])
    return out


def reliability(ax, y, p, label, color, bins=10, marker="o"):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 5:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    ax.plot(xs, ys, marker=marker, color=color, label=label, lw=1.8, ms=4)


def report():
    from appealio.metrics import auc
    out = {}
    ca_y = np.array([t["overturned"] for t in ca_test()], float)
    ca_mem = [json.loads(l)["overturned"] for l in open(ROOT / "data/memory/meta.jsonl")]
    base = {"CA_test_2024_25": round(float(ca_y.mean()), 3), "CA_memory_2001_23": round(float(np.mean(ca_mem)), 3),
            "CA_calibration_2022_23": round(float(np.mean([t["overturned"] for t in ca_train()])), 3)}
    figs = []
    for state, path in (("tx", TX / "eval_preds.json"), ("ny", NY / "eval_preds.json")):
        if not path.exists():
            continue
        d = json.load(open(path))
        y = np.array(d["y"], float)
        b_ = float(y.mean())
        # Reference: constant prediction at the local base rate (in-sample, so slightly optimistic). A recalibrated
        # model that only matches this has learned the base rate, not case-level information.
        res = {"n": len(y), "base_rate": round(b_, 3), "arms": {},
               "constant_base_rate_reference": {"brier": round(b_ * (1 - b_), 3), "ece": 0.0, "auc": 0.5,
                                                "log_loss": round(-(b_ * np.log(b_) + (1 - b_) * np.log(1 - b_)), 3)}}
        for arm, p in d["preds"].items():
            p = np.array(p)
            res["arms"][arm] = {"raw": metrics_ci(y, p)}
            if arm in ("zero_4.1mini", "rag_4.1mini"):
                res["arms"][arm]["ca_platt"] = metrics_ci(y, ca_platt(p))
                res["arms"][arm]["local_recal_100"] = local_recal(y, p)
                # calibration-in-the-large and slope of CA-calibrated probabilities on local data
                from sklearn.linear_model import LogisticRegression
                zc = _logit(ca_platt(p))
                lr = LogisticRegression(C=1e4).fit(zc[:, None], y)
                res["arms"][arm]["ca_platt_calibration_slope"] = round(float(lr.coef_[0][0]), 3)
                res["arms"][arm]["ca_platt_calibration_intercept"] = round(float(lr.intercept_[0]), 3)
                res["arms"][arm]["share_saturated_raw"] = round(float(np.mean(np.abs(_logit(p)) > 20)), 3)
        if state == "tx":
            res["outcome_counts"] = {k: d["outcome"].count(k) for k in set(d["outcome"])}
            # sensitivity: drop partial overturns
            keep = np.array([o != "partial" for o in d["outcome"]])
            res["sensitivity_excl_partial"] = {a: round(auc(y[keep], np.array(p)[keep]), 3)
                                               for a, p in d["preds"].items()}
            res["criteria_yes_rate"] = d.get("criteria_yes_rate")
            if (TX / "audit.json").exists():
                res["leakage_audit"] = json.load(open(TX / "audit.json"))
            if (TX / "label_validation.json").exists():
                res["label_validation"] = json.load(open(TX / "label_validation.json"))
        else:
            res["base_rate_by_year"] = d["base_rate_by_year"]
            res["ca_category_mapping_coverage"] = d["ca_category_mapping_coverage"]
            keep = np.array([x != "Overturned in Part" for x in d["decision"]])
            res["sensitivity_excl_partial"] = {a: round(auc(y[keep], np.array(p)[keep]), 3)
                                               for a, p in d["preds"].items()}
            # subgroup AUC by denial reason / coverage (zero-shot)
            pz = np.array(d["preds"]["zero_4.1mini"])
            res["zero_auc_by_coverage"] = {c: {"n": int(m.sum()), "auc": round(auc(y[m], pz[m]), 3),
                                               "base": round(float(y[m].mean()), 3)}
                                           for c in sorted(set(d["coverage"]))
                                           for m in [np.array([x == c for x in d["coverage"]])] if m.sum() >= 40}
        out[state] = res
        figs.append((state, y, d))
        json.dump({"state": state.upper(), "base_rates_reference": base, **res},
                  open(RES / f"external_{state}.json", "w"), indent=1)
    # figure: reliability diagrams (deployed RAG arm): raw, CA Platt, local re-fit (one 100-case split)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    fig, axes = plt.subplots(1, len(figs), figsize=(5.2 * len(figs), 4.8), squeeze=False)
    names = {"tx": "Texas IRO (workers' comp), text", "ny": "New York DFS, structured fields"}
    for ax, (state, y, d) in zip(axes[0], figs):
        p = np.array(d["preds"]["rag_4.1mini"])
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(y)); fi, ei = perm[:100], perm[100:]
        lr = LogisticRegression(C=1e4).fit(_logit(p)[fi, None], y[fi])
        ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
        reliability(ax, y, p, "raw logprob", "#9aa0a6", marker="s")
        reliability(ax, y, ca_platt(p), "California Platt", "#d93025")
        reliability(ax, y[ei], lr.predict_proba(_logit(p)[ei, None])[:, 1], "re-fit on 100 local", "#1a73e8", marker="^")
        ax.axhline(y.mean(), color="#34a853", lw=0.8, ls=":")
        ax.text(0.02, y.mean() + 0.02, f"local base rate {y.mean():.2f}", color="#34a853", fontsize=8)
        ax.set_title(f"{names[state]} (n={len(y)})", fontsize=10)
        ax.set_xlabel("predicted P(overturn)"); ax.set_ylabel("observed overturn rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("RAG gpt-4.1-mini decision model, California-trained, zero-shot", fontsize=11)
    fig.tight_layout()
    (RES / "figures").mkdir(exist_ok=True)
    fig.savefig(RES / "figures/external_calibration.png", dpi=150)
    print(json.dumps({k: {a: {kk: vv for kk, vv in v.items() if kk in ("raw", "ca_platt")}
                          for a, v in out[k]["arms"].items()} for k in out}, indent=0)[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch-tx", "parse-tx", "neutralize-tx", "prep-ny", "audit-tx", "eval-tx",
                                    "eval-ny", "report"])
    ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--no-interp", action="store_true")
    a = ap.parse_args()
    {"fetch-tx": lambda: fetch_tx(a.years), "parse-tx": parse_tx, "prep-ny": prep_ny,
     "neutralize-tx": lambda: neutralize_tx(a.n or 10 ** 6), "audit-tx": audit_tx,
     "eval-tx": lambda: eval_tx(a.n, not a.no_interp), "eval-ny": lambda: eval_ny(a.n or 1000),
     "report": report}[a.cmd]()
