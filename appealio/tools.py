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
