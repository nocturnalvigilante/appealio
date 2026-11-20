"""Tools the research agent can call (also exposed over MCP in mcp_server.py)."""
import threading
import time

import requests

from . import memory

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_lock = threading.Lock()
_last = [0.0]


def _get(endpoint: str, **params) -> dict:
    """NCBI allows ~3 requests/s without an API key; space calls out and retry."""
    params = {"db": "pubmed", "retmode": "json", "tool": "appealio", **params}
    for attempt in range(5):
        with _lock:
            wait = 0.4 - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = requests.get(f"{EUTILS}/{endpoint}", params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    return {}


def pubmed_summaries(pmids: list[str]) -> dict[str, dict]:
    if not pmids:
        return {}
    res = _get("esummary.fcgi", id=",".join(pmids)).get("result", {})
    out = {}
    for p in pmids:
        d = res.get(p)
        if d and "title" in d and not d.get("error"):
            out[p] = {"pmid": p, "title": d["title"], "journal": d.get("source", ""),
                      "year": d.get("pubdate", "")[:4]}
    return out


def pubmed_search(query: str, n: int = 5) -> list[dict]:
    """Search PubMed; return PMID, title, journal, year of the top results."""
    ids = _get("esearch.fcgi", term=query, retmax=n, sort="relevance") \
        .get("esearchresult", {}).get("idlist", [])
    s = pubmed_summaries(ids)
    return [s[i] for i in ids if i in s]


def search_past_cases(query: str, k: int = 5) -> list[dict]:
    """Most similar past IMR decisions (2001-2023) with outcome and a findings excerpt."""
    return [{"case_id": h["id"], "year": h["year"], "treatment": h["treatment_sub"],
             "outcome": "OVERTURNED (patient won)" if h["overturned"] else "UPHELD (insurer won)",
             "similarity": round(h["sim"], 3), "findings_excerpt": h["findings"][:1200]}
            for h in memory.search(query, k)]


# OpenAI tool-calling schemas
SCHEMAS = [
    {"type": "function", "function": {
        "name": "pubmed_search",
        "description": "Search PubMed for clinical evidence (trials, guidelines, reviews). "
                       "Returns PMID, title, journal, year.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "PubMed query, e.g. 'dupilumab atopic dermatitis children'"},
            "n": {"type": "integer", "description": "number of results (max 8)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_past_cases",
        "description": "Find similar past California Independent Medical Review decisions, "
                       "with outcomes and the reviewer's reasoning.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
]

FUNCS = {"pubmed_search": lambda query, n=5: pubmed_search(query, min(int(n), 8)),
         "search_past_cases": lambda query, k=5: search_past_cases(query, min(int(k), 8))}


# --- Abstracts (used by the claim-grounded planner and the IMR-Appeal benchmark) -------------------
import json as _json  # noqa: E402
import xml.etree.ElementTree as _ET  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_ABS_CACHE = _Path(__file__).resolve().parent.parent / "data" / "pubmed_cache.json"
_abs_lock = threading.Lock()
_abs: dict | None = None


def _abs_load() -> dict:
    global _abs
    if _abs is None:
        _abs = _json.loads(_ABS_CACHE.read_text()) if _ABS_CACHE.exists() else {}
    return _abs


def pubmed_abstracts(pmids: list[str]) -> dict[str, dict]:
    """PMID -> {pmid, title, journal, year, abstract}. Only PMIDs that resolve are returned.
    Cached on disk (data/pubmed_cache.json); a PMID that does not resolve is cached as null."""
    pmids = [p for p in dict.fromkeys(str(p).strip() for p in pmids) if p.isdigit()]
    with _abs_lock:
        cache = _abs_load()
        todo = [p for p in pmids if p not in cache]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        xml = None
        for attempt in range(5):
            with _lock:
                wait = 0.4 - (time.time() - _last[0])
                if wait > 0:
                    time.sleep(wait)
                _last[0] = time.time()
            try:
                r = requests.get(f"{EUTILS}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(chunk),
                                 "retmode": "xml", "tool": "appealio"}, timeout=30)
                if r.status_code == 200:
                    xml = r.text
                    break
            except requests.RequestException:
                pass
            time.sleep(1 + attempt)
        if xml is None:
            continue  # network failure: do not cache, so it is retried later
        found = {}
        try:
            root = _ET.fromstring(xml)
        except _ET.ParseError:
            continue
        for art in root.iter("PubmedArticle"):
            p = art.findtext(".//MedlineCitation/PMID") or ""
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            ab = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
            found[p] = {"pmid": p, "title": title, "journal": art.findtext(".//Journal/Title") or "",
                        "year": (art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "")[:4],
                        "abstract": ab[:3000]}
        for art in root.iter("PubmedBookArticle"):
            p = art.findtext(".//PMID") or ""
            t = art.find(".//BookTitle")
            found[p] = {"pmid": p, "title": "".join(t.itertext()) if t is not None else "", "journal": "book",
                        "year": "", "abstract": " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))[:3000]}
        with _abs_lock:
            for p in chunk:
                cache[p] = found.get(p)
            _ABS_CACHE.write_text(_json.dumps(cache))
    with _abs_lock:
        return {p: cache[p] for p in pmids if cache.get(p)}
