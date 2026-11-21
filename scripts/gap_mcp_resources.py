"""Gap 11 (Lecture 4a, MCP primitives): the server exposes resources and prompts, not only tools.

A real MCP client launches `python -m appealio.mcp_server` over stdio and checks:
  1. list_resources has appealio://model-card and appealio://datasheet; read_resource returns the exact
     text of MODEL_CARD.md / DATASHEET.md
  2. list_prompts has strict_review with arguments letter, case_file (required) and evidence (optional);
     get_prompt renders the rubric with the arguments filled in
  3. the 4 tools are still listed (no regression)
$0 (no tool is called). Writes results/gap_mcp_resources.json.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from mcp.client.session import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402


async def run():
    out = {"checks": {}}
    params = StdioServerParameters(command=sys.executable, args=["-m", "appealio.mcp_server"], cwd=str(ROOT))
    t0 = time.time()
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        out["startup_secs"] = round(time.time() - t0, 2)
        res = (await s.list_resources()).resources
        out["resources"] = [{"uri": str(x.uri), "name": x.name, "mime_type": x.mime_type} for x in res]
        for uri, f in [("appealio://model-card", "MODEL_CARD.md"), ("appealio://datasheet", "DATASHEET.md")]:
            rr = await s.read_resource(uri)
            text = rr.contents[0].text
            out["checks"][f"read {uri} == {f}"] = text == (ROOT / f).read_text()
        pr = (await s.list_prompts()).prompts
        out["prompts"] = [{"name": p.name, "arguments": [{"name": a.name, "required": a.required} for a in (p.arguments or [])]}
                          for p in pr]
        g = await s.get_prompt("strict_review", {"letter": "Dear reviewer, the patient failed 3 biologics [PMID:1].",
                                                 "case_file": "Requested: Dupixent. Patient: atopic dermatitis."})
        txt = g.messages[0].content.text
        out["checks"]["strict_review renders rubric + args"] = ("NOT in the case file" in txt and "failed 3 biologics" in txt
                                                               and "Dupixent" in txt)
        out["strict_review_rendered_chars"] = len(txt)
        tools = {t.name for t in (await s.list_tools()).tools}
        out["checks"]["4 tools still listed"] = tools >= {"pubmed_search", "search_past_cases",
                                                          "estimate_win_probability", "draft_appeal"}
        try:
            await s.get_prompt("strict_review", {"letter": "x"})
            out["checks"]["missing required prompt arg rejected"] = False
        except Exception as e:  # McpError
            out["checks"]["missing required prompt arg rejected"] = True
            out["missing_arg_error"] = str(e)[:200]
    out["all_pass"] = all(out["checks"].values())
    json.dump(out, open(ROOT / "results/gap_mcp_resources.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(run())
