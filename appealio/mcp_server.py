"""Appealio as an MCP server, so any MCP client (Claude Desktop, Claude Code,
Cursor...) can use its tools.

Run:  python -m appealio.mcp_server
"""
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from . import agent, memory, privacy, tools, triage

mcp = MCPServer("appealio")


class SimilarCase(BaseModel):
    id: str
    overturned: bool
    treatment: str


class WinEstimate(BaseModel):
    p_overturn: float
    model: str
    similar_cases: list[SimilarCase]


@mcp.tool()
def pubmed_search(query: str, n: int = 5) -> list[dict]:
    """Search PubMed; returns PMID, title, journal and year."""
    return tools.pubmed_search(query, min(n, 8))


@mcp.tool()
def search_past_cases(query: str, k: int = 5) -> list[dict]:
    """Similar past California Independent Medical Review decisions (2001-2023) with outcomes."""
    return tools.search_past_cases(query, min(k, 8))


@mcp.tool()
def estimate_win_probability(case_description: str) -> WinEstimate:
    """Probability that an independent reviewer overturns a denial, with the similar cases used."""
    text, _ = privacy.scrub(case_description)
    hits = memory.search(text, 8)
    p, model = triage.routed(text, hits)
    # typed return -> MCP clients get an outputSchema and structuredContent (a bare dict gave neither)
    return WinEstimate(p_overturn=round(triage.calibrate(p), 3), model=model,
                       similar_cases=[SimilarCase(id=h["id"], overturned=bool(h["overturned"]),
                                                  treatment=str(h["treatment_sub"])) for h in hits[:5]])


@mcp.tool()
def draft_appeal(denial_letter_text: str) -> str:
    """Run the full Appealio agent on a denial letter and return the cited appeal letter."""
    return agent.run(denial_letter_text)["final"]


if __name__ == "__main__":
    mcp.run()
