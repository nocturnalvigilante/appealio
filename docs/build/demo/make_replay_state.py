"""Build the replay state for the demo video from a STORED run of the production agent (agent v2) on benchmark
case MN24-41053 (results/letters_v2.jsonl; triage from results/triage_preds.jsonl). No API calls."""
import ast, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CID = "MN24-41053"
rec = next(json.loads(l) for l in open(ROOT / "results/letters_v2.jsonl") if json.loads(l)["id"] == CID)
a = rec["appealio"]
L = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
case = next(json.loads(l) for l in open(ROOT / "data/processed/test.jsonl") if json.loads(l)["id"] == CID)
pm = json.load(open(ROOT / "data/pubmed_cache.json"))
# not in the local cache; fetched once from PubMed esummary (free NCBI API) on 2026-11-21
pm.setdefault("40556751", {"title": "Effects of dupilumab on quality of life in patients with atopic dermatitis: a systematic "
               "review and meta-analysis of randomized controlled trials.", "journal": "Frontiers in pharmacology", "year": "2025"})
ids = L(a["evidence_ids"])
need = {i.split(":", 1)[1] for i in ids if i.startswith("IMR:")}
imr = {}
csv.field_size_limit(sys.maxsize)
for r in csv.DictReader(open(ROOT / "data/raw/imr.csv", encoding="utf-8-sig")):
    if r["ReferenceID"] in need:
        imr[r["ReferenceID"]] = r
ev = {}
for i in ids:
    t, x = i.split(":", 1)
    if t == "PMID":
        p = pm.get(x, {})
        ev[i] = {"type": "article", "pmid": x, "title": p.get("title", "(title not cached)"), "journal": p.get("journal", ""),
                 "year": p.get("year", "")}
    elif x in imr:
        ev[i] = {"type": "past_case", "outcome": "overturned" if imr[x]["Determination"].startswith("Overturned") else "upheld",
                 "treatment": imr[x]["TreatmentSubCategory"]}
# hits[:4] were added to the evidence first, in rank order (appealio/agent.py research); similarity was not stored
hits = []
for i in ids[:4]:
    x = i.split(":", 1)[1]
    if x in imr:
        hits.append({"id": x, "year": int(imr[x]["ReportYear"]), "treatment_sub": imr[x]["TreatmentSubCategory"],
                     "overturned": imr[x]["Determination"].startswith("Overturned"), "sim": float("nan")})
tp = {}
for l in open(ROOT / "results/triage_preds.jsonl"):
    r = json.loads(l)
    if CID in r["ids"]:
        tp[r["arm"]] = r["p"][r["ids"].index(CID)]
req = case["case_file"].split("\n")[0].replace("Requested:", "").strip()
state = {
    "case_file": case["case_file"], "p_overturn": a["p_overturn"], "p_raw": tp.get("router"), "p_knn": tp["knn_retrieval"],
    "triage_model": "gpt-4.1-mini", "route": a["route"], "revisions": a["revisions"],
    "intake": {"denial_type": "Medical Necessity", "injection_detected": False}, "phi_removed": {},
    "letter": {"subject": f"Request for Independent Medical Review: {req}", "body": a["body"], "arguments": []},
    "critique": L(a["critique"]), "citation_check": L(a["citation_check"]), "evidence": ev, "hits": hits,
    "_replay_note": "Stored agent v2 output (results/letters_v2.jsonl, case MN24-41053). The subject line is "
                    "reconstructed from the case file because the stored record keeps only the body.",
}
out = Path(__file__).with_name("replay_state.json")
json.dump(state, open(out, "w"), indent=1)
open(Path(__file__).with_name("case_input.txt"), "w").write(case["case_file"])
print("wrote", out, "p", round(a["p_overturn"], 3), "knn", tp["knn_retrieval"], "ev", len(ev), "hits", len(hits))
