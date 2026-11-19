"""GraphRAG over past IMR decisions (Microsoft GraphRAG idea, Lecture 5).

Build (memory years <= 2023 only, never test years):
  1. extract   gpt-5-mini reads a stratified sample of past findings (batched) and returns
               canonical entities per decision: treatment, condition, guideline/criterion,
               evidence type, plan denial reason. The outcome is NOT extracted; it comes from
               the decision's metadata and is attached to the graph afterwards.
  2. graph     one node per entity ("type:name"); every pair of entities in a decision is an
               edge. Nodes and edges carry decision counts and overturn counts/rates.
  3. global    Louvain communities (resolution 5: at 1.0 the generic hub nodes merge everything
               into 6 giant communities) on the weighted graph; one short LLM summary per large
               community, with its overturn rate ("community reports").
Query (a test case file, outcome-blind):
  extract its entities with the same extractor -> link them to graph nodes by embedding
  similarity -> local context (matched nodes, edges among them, strongest neighbours, all with
  overturn statistics) + global context (most relevant community reports) -> rendered as text
  for the decision model.
"""
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from . import llm, memory

DIR = llm.ROOT / "data" / "graphrag"
TYPES = ["treatment", "condition", "criterion", "evidence", "denial"]

EXTRACT_SYSTEM = (
    "You build a knowledge graph of California Independent Medical Review (IMR) cases. For each "
    "case text, extract canonical entities. Use short, lowercase, generic names so the same concept "
    "gets the same string across cases (generic drug names, no doses or dates; e.g. 'adalimumab', "
    "'residential treatment center', 'lumbar spinal fusion', 'applied behavior analysis').\n"
    "- treatment: the single requested service/drug/device.\n"
    "- condition: the main diagnosis (generic, e.g. 'type 2 diabetes', 'anorexia nervosa').\n"
    "- criteria: up to 4 guideline/coverage criteria or clinical requirements the decision turns on, "
    "phrased NEUTRALLY as the requirement itself, never whether it was met (e.g. 'bmi >= 30 with "
    "comorbidity', 'failure of conservative therapy', 'step therapy with formulary alternatives', "
    "'fda-approved indication', 'nccn guideline recommendation', 'medically unstable for lower "
    "level of care').\n"
    "- evidence: up to 3 evidence types relied on (e.g. 'randomized controlled trials', 'clinical "
    "practice guidelines', 'fda labeling', 'medical records', 'peer-reviewed literature').\n"
    "- denial_reason: the plan's denial reason in canonical form (e.g. 'not medically necessary', "
    "'experimental/investigational', 'lower level of care appropriate', 'non-formulary drug', "
    "'out-of-network provider', 'cosmetic').\n"
    "Keep every entity short (criteria and evidence at most 6 words, no parentheses) and generic, "
    "so it is reusable across many cases; prefer a common concept over case-specific detail. "
    "Never encode the outcome (overturned/upheld, met/not met, lacking/insufficient) in any entity.")


class Entities(BaseModel):
    case: int = Field(description="the case number given in the input")
    treatment: str
    condition: str
    criteria: list[str]
    evidence: list[str]
    denial_reason: str


class Batch(BaseModel):
    cases: list[Entities]


def _norm(s: str) -> str:
    return " ".join(s.lower().strip().strip(".").split())[:80]


def entity_keys(e: dict) -> list[str]:
    keys = [f"treatment:{_norm(e['treatment'])}", f"condition:{_norm(e['condition'])}",
            f"denial:{_norm(e['denial_reason'])}"]
    keys += [f"criterion:{_norm(c)}" for c in e["criteria"][:4]]
    keys += [f"evidence:{_norm(c)}" for c in e["evidence"][:3]]
    return list(dict.fromkeys(k for k in keys if k.split(":", 1)[1]))


def extract(texts: list[str], step: str) -> list[dict]:
    """One gpt-5-mini structured-output call for a batch of case texts."""
    user = "\n\n".join(f"### CASE {i}\n{t}" for i, t in enumerate(texts))
    for _ in range(3):
        r = llm.parse(step, EXTRACT_SYSTEM, user, Batch, model=llm.CHEAP_MODEL, effort="low")
        by = {c.case: c.model_dump() for c in r.cases}
        if all(i in by for i in range(len(texts))):
            return [by[i] for i in range(len(texts))]
    return [by.get(i, {"case": i, "treatment": "", "condition": "", "criteria": [], "evidence": [],
                       "denial_reason": ""}) for i in range(len(texts))]


# ---------------------------------------------------------------- build
def sample_memory(n: int = 3000, first_year: int = 2013, seed: int = 0) -> list[dict]:
    """Stratified by treatment_sub (proportional, >= 2 per stratum), recent memory years only."""
    _, meta = memory._load()
    pool = [r for r in meta if first_year <= r["year"] <= memory.LAST_MEMORY_YEAR]
    by = defaultdict(list)
    for r in pool:
        by[r["treatment_sub"]].append(r)
    rng = random.Random(seed)
    out = []
    for sub, rows in sorted(by.items()):
        k = min(len(rows), max(2, round(n * len(rows) / len(pool))))
        out += rng.sample(rows, k)
    rng.shuffle(out)
    return out


def extract_memory(rows: list[dict], batch: int = 8, workers: int = 8) -> dict[str, dict]:
    """Cached: data/graphrag/extract_memory.jsonl (id -> entities)."""
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / "extract_memory.jsonl"
    done = {json.loads(l)["id"]: json.loads(l) for l in f.open()} if f.exists() else {}
    todo = [r for r in rows if r["id"] not in done]
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def one(ch):
        texts = [f"{r['treatment']} / {r['treatment_sub']} | {r['diagnosis']}\n"
                 f"{r['findings'][:2000]}" for r in ch]
        try:
            ents = extract(texts, "graphrag_extract")
        except Exception as e:  # keep going; a rerun retries missing ids
            print("extract failed:", e)
            return []
        return [{"id": r["id"], **e} for r, e in zip(ch, ents)]

    with ThreadPoolExecutor(workers) as ex, f.open("a") as out:
        for i, recs in enumerate(ex.map(one, chunks)):
            for rec in recs:
                done[rec["id"]] = rec
                out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"extract batches {i}/{len(chunks)}")
    return done


def build_graph(ext: dict[str, dict]) -> nx.Graph:
    _, meta = memory._load()
    y = {r["id"]: r["overturned"] for r in meta}
    yr = {r["id"]: r["year"] for r in meta}
    G = nx.Graph()
    for did, e in ext.items():
        assert yr[did] <= memory.LAST_MEMORY_YEAR  # temporal split: never test years
        keys = entity_keys(e)
        o = int(y[did])
        for k in keys:
            if k not in G:
                G.add_node(k, type=k.split(":", 1)[0], n=0, over=0)
            G.nodes[k]["n"] += 1
            G.nodes[k]["over"] += o
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if G.has_edge(a, b):
                    G[a][b]["n"] += 1
                    G[a][b]["over"] += o
                else:
                    G.add_edge(a, b, n=1, over=o)
    return G


class Report(BaseModel):
    title: str = Field(description="short title naming the theme of this community")
    summary: str = Field(description="2-4 sentences: what kinds of cases, which criteria/evidence "
                                     "drive outcomes, and the overturn pattern with numbers")


def communities(G: nx.Graph, ext: dict[str, dict], min_nodes: int = 6, max_reports: int = 80,
                resolution: float = 5.0,
                seed: int = 0) -> list[dict]:
    H = G.subgraph([k for k, d in G.nodes(data=True) if d["n"] >= 2]).copy()
    comms = nx.community.louvain_communities(H, weight="n", resolution=resolution, seed=seed)
    _, meta = memory._load()
    y = {r["id"]: r["overturned"] for r in meta}
    out = []
    for c in comms:
        c = set(c)
        # decisions belonging to the community: their treatment node is in it
        ds = [d for d, e in ext.items() if f"treatment:{_norm(e['treatment'])}" in c]
        out.append({"nodes": sorted(c, key=lambda k: -G.nodes[k]["n"]), "n_dec": len(ds),
                    "over_rate": round(float(np.mean([y[d] for d in ds])), 3) if ds else None})
    out.sort(key=lambda c: -c["n_dec"])
    for i, c in enumerate(out):
        c["id"] = i
    big = [c for c in out if len(c["nodes"]) >= min_nodes and c["n_dec"] >= 15][:max_reports]

    def report(c):
        nodes = c["nodes"][:40]
        lines = [f"{k} | n={G.nodes[k]['n']} | overturned {G.nodes[k]['over'] / G.nodes[k]['n']:.0%}"
                 for k in nodes]
        S = G.subgraph(nodes)
        es = sorted(S.edges(data=True), key=lambda e: -e[2]["n"])[:25]
        lines += [f"{a} -- {b} | n={d['n']} | overturned {d['over'] / d['n']:.0%}" for a, b, d in es]
        r = llm.parse("graphrag_community",
                      "Summarize this community of a knowledge graph of past California IMR decisions "
                      "for a reviewer predicting outcomes. Be factual; use the statistics given.",
                      f"Community: {c['n_dec']} decisions, overall overturn rate {c['over_rate']:.0%}.\n"
                      "Nodes and edges (n = decisions, % overturned):\n" + "\n".join(lines),
                      Report, model=llm.CHEAP_MODEL, effort="low")
        return {**c, "title": r.title, "summary": r.summary}

    with ThreadPoolExecutor(8) as ex:
        reps = list(ex.map(report, big))
    by = {r["id"]: r for r in reps}
    return [by.get(c["id"], c) for c in out]


def build(n: int = 3000) -> None:
    rows = sample_memory(n)
    ext = extract_memory(rows)
    ext = {r["id"]: ext[r["id"]] for r in rows if r["id"] in ext}
    G = build_graph(ext)
    (DIR / "graph.json").write_text(json.dumps(nx.node_link_data(G, edges="edges")))
    names = list(G.nodes)
    E = np.array([v for i in range(0, len(names), 1000)
                  for v in llm.embed([k.replace(":", ": ", 1) for k in names[i:i + 1000]],
                                     "graphrag_node_embed")], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(DIR / "node_emb.npy", E.astype(np.float16))
    (DIR / "nodes.json").write_text(json.dumps(names))
    comms = communities(G, ext)
    reps = [c for c in comms if "summary" in c]
    R = np.array(llm.embed([f"{c['title']}. {c['summary']}" for c in reps], "graphrag_report_embed"),
                 dtype=np.float32)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    np.save(DIR / "report_emb.npy", R)
    (DIR / "communities.json").write_text(json.dumps(comms))
    print(f"graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"{len(comms)} communities, {len(reps)} reports, from {len(ext)} decisions")


# ---------------------------------------------------------------- query
@lru_cache(1)
def load():
    G = nx.node_link_graph(json.loads((DIR / "graph.json").read_text()), edges="edges")
    names = json.loads((DIR / "nodes.json").read_text())
    E = np.load(DIR / "node_emb.npy").astype(np.float32)
    comms = json.loads((DIR / "communities.json").read_text())
    reps = [c for c in comms if "summary" in c]
    R = np.load(DIR / "report_emb.npy")
    node2comm = {k: c["id"] for c in comms for k in c["nodes"]}
    return G, names, E, reps, R, node2comm


def link(ents: dict, thresh: float = 0.6) -> list[tuple[str, str, float]]:
    """Map extracted query entities to graph nodes of the same type by embedding similarity.
    Returns (query key, node key, similarity)."""
    G, names, E, *_ = load()
    keys = entity_keys(ents)
    if not keys:
        return []
    Q = np.array(llm.embed([k.replace(":", ": ", 1) for k in keys], "graphrag_test_link"),
                 dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    types = np.array([n.split(":", 1)[0] for n in names])
    out = []
    for k, q in zip(keys, Q):
        s = E @ q
        s[types != k.split(":", 1)[0]] = -1
        # prefer well-supported nodes among near-ties
        j = int(np.argmax(s + 0.02 * np.log1p([G.nodes[n]["n"] for n in names]) * (s > s.max() - 0.03)))
        if s[j] >= thresh:
            out.append((k, names[j], float(s[j])))
    return out


def _rate(d: dict) -> str:
    return f"n={d['n']}, overturned {d['over'] / d['n']:.0%}"


def context(ents: dict, case_vec=None, n_reports: int = 3) -> str:
    """Local (matched subgraph) + global (community reports) context, as text."""
    G, names, E, reps, R, node2comm = load()
    links = link(ents)
    matched = list(dict.fromkeys(n for _, n, _ in links))
    tot = sum(d["n"] for k, d in G.nodes(data=True) if d["type"] == "treatment")
    over = sum(d["over"] for k, d in G.nodes(data=True) if d["type"] == "treatment")
    lines = [f"Graph base rate: {over / tot:.0%} of {tot} past decisions overturned.",
             "Matched entities (query -> graph node: past decisions, overturn rate):"]
    lines += [f"- {q.split(':', 1)[1]} -> {n} ({_rate(G.nodes[n])}, sim {s:.2f})" for q, n, s in links]
    pairs = [(a, b, G[a][b]) for i, a in enumerate(matched) for b in matched[i + 1:] if G.has_edge(a, b)]
    pairs.sort(key=lambda e: -e[2]["n"])
    if pairs:
        lines.append("Co-occurrence of matched entities in past decisions:")
        lines += [f"- {a} + {b}: {_rate(d)}" for a, b, d in pairs[:8]]
    tr = [n for n in matched if n.startswith("treatment:")]
    if tr:
        nb = sorted(((m, G[tr[0]][m]) for m in G[tr[0]] if m not in matched and G[tr[0]][m]["n"] >= 2),
                    key=lambda e: -e[1]["n"])[:8]
        if nb:
            lines.append(f"Strongest neighbours of {tr[0]}:")
            lines += [f"- {m}: {_rate(d)}" for m, d in nb]
    # global: reports of communities holding matched nodes, then by similarity to the case
    cids = [node2comm[n] for n in matched if n in node2comm]
    rid = {c["id"]: i for i, c in enumerate(reps)}
    order = list(dict.fromkeys(rid[c] for c in cids if c in rid))
    if case_vec is not None and len(reps):
        q = np.asarray(case_vec, dtype=np.float32)
        order += [int(i) for i in np.argsort(-(R @ (q / np.linalg.norm(q)))) if int(i) not in order]
    if order:
        lines.append("Relevant community reports (global):")
        for i in order[:n_reports]:
            c = reps[i]
            lines.append(f"- [{c['title']}; {c['n_dec']} decisions, {c['over_rate']:.0%} overturned] "
                         f"{c['summary']}")
    return "\n".join(lines)


def stats() -> dict:
    G, names, E, reps, R, node2comm = load()
    comms = json.loads((DIR / "communities.json").read_text())
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "nodes_by_type": dict(Counter(d["type"] for _, d in G.nodes(data=True))),
            "communities": len(comms), "community_reports": len(reps),
            "decisions": sum(d["n"] for _, d in G.nodes(data=True) if d["type"] == "treatment")}
