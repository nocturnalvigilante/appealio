"""MCP integration test: a real MCP client drives appealio/mcp_server.py end to end.

  1. launch the server over stdio (python -m appealio.mcp_server) from an MCP ClientSession
  2. list tools; check the 4 expected tools and their input/output JSON schemas
  3. call every tool (pubmed_search, search_past_cases, estimate_win_probability,
     draft_appeal on examples/denial_dupixent.txt); validate outputs against the declared
     output schema (jsonschema) plus content checks; record latency
  4. parity: estimate_win_probability over MCP vs the same computation called directly in
     Python, on 10 held-out test cases (exact match at the 3 decimals the tool returns)
  5. error handling: a call with a missing required argument must come back as an error result

Usage: python scripts/mcp_eval.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_mcp.jsonl"))
sys.path.insert(0, str(ROOT))

import jsonschema  # noqa: E402
from mcp.client.session import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from appealio import agent, memory, privacy, tools, triage  # noqa: E402

EXPECTED = {"pubmed_search", "search_past_cases", "estimate_win_probability", "draft_appeal"}


def direct_estimate(case: str) -> dict:
    """Same computation as the MCP tool, called in-process (no MCP transport)."""
    text, _ = privacy.scrub(case)
    hits = memory.search(text, 8)
    p, model = triage.routed(text, hits)
    return {"p_overturn": round(triage.calibrate(p), 3), "model": model,
            "similar_ids": [h["id"] for h in hits[:5]]}


def payload(res):
    """Structured content if present (MCPServer wraps non-dict returns as {'result': ...}), else text."""
    sc = res.structured_content
    if sc is not None:
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    texts = [getattr(c, "text", "") for c in res.content]
    try:  # dict/list returns without an output schema arrive as JSON text
        return json.loads(texts[0]) if len(texts) == 1 else [json.loads(t) for t in texts]
    except (json.JSONDecodeError, IndexError):
        return "\n".join(texts)


async def timed_call(session, name, args, timeout=900):
    t0 = time.time()
    res = await session.call_tool(name, args, read_timeout_seconds=timeout)
    return res, round(time.time() - t0, 2)


async def main():
    out = {"tools": {}, "calls": {}, "parity": {}, "errors": {}}
    log = Path(os.environ["APPEALIO_LOG"])
    n0 = sum(1 for _ in log.open()) if log.exists() else 0   # cost of this run only
    params = StdioServerParameters(command=sys.executable, args=["-m", "appealio.mcp_server"], cwd=str(ROOT),
                                   env={"APPEALIO_LOG": os.environ["APPEALIO_LOG"]})
    t_start = time.time()
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            init = await session.initialize()
            out["server"] = {"name": init.server_info.name, "protocol_version": init.protocol_version,
                             "startup_plus_init_secs": round(time.time() - t_start, 2)}
            t0 = time.time()
            tl = await session.list_tools()
            out["list_tools_secs"] = round(time.time() - t0, 3)
            schemas = {}
            for t in tl.tools:
                schemas[t.name] = t.output_schema
                jsonschema.Draft202012Validator.check_schema(t.input_schema)
                out["tools"][t.name] = {"description": t.description, "input_schema": t.input_schema,
                                        "output_schema": t.output_schema,
                                        "required": t.input_schema.get("required", [])}
            out["tools_match_expected"] = set(out["tools"]) == EXPECTED
            print("tools:", sorted(out["tools"]), "match:", out["tools_match_expected"])

            def check(name, res, content_ok):
                p = payload(res)
                sc_valid = None
                if schemas.get(name) is not None and res.structured_content is not None:
                    try:
                        jsonschema.validate(res.structured_content, schemas[name])
                        sc_valid = True
                    except jsonschema.ValidationError as e:
                        sc_valid = f"invalid: {e.message}"
                return p, {"is_error": bool(res.is_error), "schema_valid": sc_valid, "content_ok": bool(content_ok(p))}

            # --- pubmed_search
            res, secs = await timed_call(session, "pubmed_search",
                                         {"query": "dupilumab atopic dermatitis children", "n": 5})
            p, v = check("pubmed_search", res, lambda p: isinstance(p, list) and len(p) > 0 and all(
                set(x) >= {"pmid", "title", "journal", "year"} and str(x["pmid"]).isdigit() for x in p))
            out["calls"]["pubmed_search"] = {"secs": secs, **v, "n_results": len(p) if isinstance(p, list) else 0,
                                             "sample": p[:2] if isinstance(p, list) else p}
            print("pubmed_search", out["calls"]["pubmed_search"]["secs"], v)

            # --- search_past_cases
            res, secs = await timed_call(session, "search_past_cases",
                                         {"query": "Dupixent atopic dermatitis child denied medical necessity", "k": 5})
            p, v = check("search_past_cases", res, lambda p: isinstance(p, list) and len(p) == 5 and all(
                set(x) >= {"case_id", "year", "outcome", "findings_excerpt"} and int(x["year"]) <= 2023 for x in p))
            out["calls"]["search_past_cases"] = {"secs": secs, **v,
                                                 "sample": [{k: x[k] for k in ("case_id", "year", "treatment", "outcome",
                                                                               "similarity")} for x in p[:3]]
                                                 if isinstance(p, list) else p}
            print("search_past_cases", secs, v)

            # --- estimate_win_probability on the example letter
            letter = (ROOT / "examples/denial_dupixent.txt").read_text()
            res, secs = await timed_call(session, "estimate_win_probability", {"case_description": letter})
            p, v = check("estimate_win_probability", res, lambda p: isinstance(p, dict) and 0 <= p["p_overturn"] <= 1
                         and len(p["similar_cases"]) == 5)
            out["calls"]["estimate_win_probability"] = {"secs": secs, **v, "result": p}
            print("estimate_win_probability", secs, v, p.get("p_overturn") if isinstance(p, dict) else p)

            # --- draft_appeal (full agent)
            res, secs = await timed_call(session, "draft_appeal", {"denial_letter_text": letter})
            p, v = check("draft_appeal", res, lambda p: isinstance(p, str) and "Estimated chance" in p and "---" in p)
            phi = ["Maria", "Gonzalez", "BHX-88412093", "CLM-2025-554120", "04/12/2014", "Alan Pierce"]
            body = p.split("---", 1)[-1] if isinstance(p, str) else ""
            cites = sorted({c.replace(" ", "") for c in agent.CITE.findall(body)})  # the agent's own citation regex
            pmids = [c.split(":")[1] for c in cites if c.startswith("PMID:")]
            real = tools.pubmed_summaries(pmids)  # does each cited PMID exist on PubMed?
            out["calls"]["draft_appeal"] = {"secs": secs, **v, "chars": len(p) if isinstance(p, str) else 0,
                                            "n_unique_citations": len(cites), "citations": cites,
                                            "pmids_cited": len(pmids), "pmids_resolve_on_pubmed": len(real),
                                            "phi_in_output": [x for x in phi if isinstance(p, str) and x in p],
                                            "final": p}
            print("draft_appeal", secs, v, "cites", len(cites))

            # --- error handling: missing required argument
            try:
                res = await session.call_tool("estimate_win_probability", {})
                out["errors"]["missing_arg"] = {"is_error": bool(res.is_error),
                                                "message": payload(res)[:300] if isinstance(payload(res), str) else str(payload(res))[:300]}
            except Exception as e:  # protocol-level error is also an acceptable rejection
                out["errors"]["missing_arg"] = {"raised": type(e).__name__, "message": str(e)[:300]}
            try:
                res = await session.call_tool("no_such_tool", {})
                out["errors"]["unknown_tool"] = {"is_error": bool(res.is_error), "message": str(payload(res))[:300]}
            except Exception as e:
                out["errors"]["unknown_tool"] = {"raised": type(e).__name__, "message": str(e)[:300]}
            print("errors", out["errors"])

            # --- parity on 10 held-out test cases: MCP vs direct, plus a direct rerun (noise floor)
            test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
            cases = [t for t in test if not t["leak"]][:10]
            rows = []
            for t in cases:
                res, secs = await timed_call(session, "estimate_win_probability", {"case_description": t["case_file"]})
                m = payload(res)
                d1, d2 = direct_estimate(t["case_file"]), direct_estimate(t["case_file"])
                rows.append({"id": t["id"], "mcp_p": m["p_overturn"], "direct_p": d1["p_overturn"],
                             "direct_rerun_p": d2["p_overturn"], "mcp_secs": secs,
                             "same_similar_cases": [c["id"] for c in m["similar_cases"]] == d1["similar_ids"],
                             "mcp_model": m["model"], "direct_model": d1["model"]})
            diffs = [abs(r["mcp_p"] - r["direct_p"]) for r in rows]
            noise = [abs(r["direct_rerun_p"] - r["direct_p"]) for r in rows]
            out["parity"] = {"n": len(rows), "exact_match": sum(d == 0 for d in diffs),
                             "max_abs_diff": round(max(diffs), 4), "mean_abs_diff": round(sum(diffs) / len(diffs), 4),
                             "direct_rerun_exact_match": sum(d == 0 for d in noise),
                             "direct_rerun_max_abs_diff": round(max(noise), 4),
                             "same_similar_cases": sum(r["same_similar_cases"] for r in rows),
                             "mean_mcp_secs": round(sum(r["mcp_secs"] for r in rows) / len(rows), 2), "rows": rows}
            print("parity", {k: v for k, v in out["parity"].items() if k != "rows"})

    lat = {k: v["secs"] for k, v in out["calls"].items()}
    out["summary"] = {"tools_listed": len(out["tools"]), "tools_match_expected": out["tools_match_expected"],
                      "calls_ok": sum(not v["is_error"] and v["content_ok"] and v["schema_valid"] in (True, None)
                                      for v in out["calls"].values()),
                      "calls_total": len(out["calls"]), "latency_secs": lat,
                      "parity_exact": f"{out['parity']['exact_match']}/{out['parity']['n']}",
                      "parity_max_abs_diff": out["parity"]["max_abs_diff"]}
    if log.exists():
        recs = [json.loads(l) for l in log.open()][n0:]
        out["summary"]["logged_calls"] = len(recs)
        out["summary"]["logged_usd"] = round(sum(r["usd"] for r in recs), 4)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, (ROOT / "results/mcp_eval.json").open("w"), indent=1, default=str)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    asyncio.run(main())
