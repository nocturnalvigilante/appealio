"""MCP server (appealio/mcp_server.py): tool schemas, resources and prompt, through a real MCP client
over stdio. No tool is called, so no API cost."""
import asyncio
import os
import sys
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


def _session(fn):
    async def run():
        p = StdioServerParameters(command=sys.executable, args=["-m", "appealio.mcp_server"], cwd=str(ROOT),
                                  env=dict(os.environ))  # pass the dummy key from conftest to the server
        async with stdio_client(p) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            return await fn(s)
    return asyncio.run(run())


def test_tool_schemas():
    async def f(s):
        return {t.name: t for t in (await s.list_tools()).tools}
    tools = _session(f)
    assert set(tools) == {"pubmed_search", "search_past_cases", "estimate_win_probability", "draft_appeal"}
    sch = {n: t.input_schema for n, t in tools.items()}
    assert sch["pubmed_search"]["required"] == ["query"]
    assert sch["pubmed_search"]["properties"]["n"]["type"] == "integer"
    assert sch["estimate_win_probability"]["required"] == ["case_description"]
    assert sch["draft_appeal"]["required"] == ["denial_letter_text"]
    out = tools["estimate_win_probability"].output_schema  # typed return -> structured output schema
    assert set(out["required"]) >= {"p_overturn", "model", "similar_cases"}
    assert out["properties"]["p_overturn"]["type"] == "number"


def test_resources_and_prompt():
    async def f(s):
        res = {str(r.uri) for r in (await s.list_resources()).resources}
        card = (await s.read_resource("appealio://model-card")).contents[0].text
        pr = {p.name: p for p in (await s.list_prompts()).prompts}
        msg = await s.get_prompt("strict_review", {"letter": "L", "case_file": "C"})
        return res, card, pr, msg
    res, card, pr, msg = _session(f)
    assert res == {"appealio://model-card", "appealio://datasheet"}
    assert card == (ROOT / "MODEL_CARD.md").read_text()
    assert {a.name: a.required for a in pr["strict_review"].arguments} == {"letter": True, "case_file": True,
                                                                            "evidence": False}
    assert "NOT in the case file" in msg.messages[0].content.text
