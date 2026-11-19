"""Triage: probability that an independent reviewer overturns the denial.

Each function is one "arm" compared in scripts/evaluate.py. The agent uses
`routed()`: a cheap decision model first, escalating to a stronger one only
when the cheap model is uncertain (model routing for cost).
"""
from pydantic import BaseModel, Field

from . import llm, memory

QUESTION = ("An independent physician reviewer will decide this appeal of a health plan's denial. "
            "Will the reviewer overturn the denial (the patient wins)?")
OPTIONS = {"overturned": "Yes: the denial will be overturned and the care approved.",
           "upheld": "No: the denial will be upheld."}
SYSTEM = ("You are a decision model for California Independent Medical Review outcomes. Weigh the "
          "clinical facts against evidence-based guidelines and the plan's stated reason. Output only "
          "the letter of the best option.")


def similar_block(hits: list[dict], n: int = 5, chars: int = 700) -> str:
    out = []
    for h in hits[:n]:
        o = "OVERTURNED" if h["overturned"] else "UPHELD"
        out.append(f"[{h['id']}, {h['year']}, {o}] {h['treatment_sub']}: {h['findings'][:chars]}")
    return "\n\n".join(out)


def zero_shot(case: str, model: str = llm.DECISION_MODEL, step: str = "triage_zero") -> float:
    return llm.decide(step, case, QUESTION, OPTIONS, model=model, system=SYSTEM)["overturned"]


def rag(case: str, hits: list[dict], model: str = llm.DECISION_MODEL, step: str = "triage_rag") -> float:
    state = f"{case}\n\nSIMILAR PAST DECISIONS (for reference):\n{similar_block(hits)}"
    return llm.decide(step, state, QUESTION, OPTIONS, model=model, system=SYSTEM)["overturned"]


def few_shot(case: str, examples: list[dict], model: str = llm.DECISION_MODEL) -> float:
    shots = "\n\n".join(f"EXAMPLE CASE:\n{e['case_file']}\nOUTCOME: "
                        f"{'overturned' if e['overturned'] else 'upheld'}" for e in examples)
    state = f"{shots}\n\nNEW CASE:\n{case}"
    return llm.decide("triage_fewshot", state, QUESTION, OPTIONS, model=model, system=SYSTEM)["overturned"]


class CoT(BaseModel):
    reasoning: str = Field(description="step-by-step clinical reasoning, under 150 words")
    p_overturn: float = Field(description="probability 0-1 that the denial is overturned")


def chain_of_thought(case: str, hits: list[dict] | None = None, model: str = llm.CHEAP_MODEL) -> float:
    ctx = f"\n\nSIMILAR PAST DECISIONS:\n{similar_block(hits)}" if hits else ""
    r = llm.parse("triage_cot", SYSTEM.replace(" Output only the letter of the best option.", "")
                  + " Think step by step, then give a calibrated probability.",
                  f"{case}{ctx}\n\n{QUESTION}", CoT, model=model, effort="low")
    return min(1.0, max(0.0, r.p_overturn))


_ROUTER = llm.ROOT / "data" / "router.json"


def routed(case: str, hits: list[dict], cheap: str = llm.DECISION_MODEL,
           strong: str = llm.DECISION_STRONG) -> tuple[float, str]:
    """Cheap decision model; escalate to the strong model when its confidence margin |logit p|
    is below tau. tau is learned on 2022-2023 cases (scripts/router_analysis.py); the learned
    value is 0 (never escalate) because the strong model added no AUC on training data."""
    import json
    import math
    tau = json.loads(_ROUTER.read_text())["tau"] if _ROUTER.exists() else 0.0
    p = rag(case, hits, model=cheap, step="triage_router_cheap")
    q = min(max(p, 1e-12), 1 - 1e-12)
    if abs(math.log(q / (1 - q))) < tau:
        return rag(case, hits, model=strong, step="triage_router_strong"), strong
    return p, cheap


_CAL = llm.ROOT / "data" / "calibration.json"


def calibrate(p: float) -> float:
    """Platt scaling fitted on 2022-2023 cases (scripts/calibrate.py); identity if not fitted."""
    import json
    import math
    if not _CAL.exists():
        return p
    c = json.loads(_CAL.read_text())
    p = min(max(p, 1e-12), 1 - 1e-12)
    return 1 / (1 + math.exp(-(c["a"] * math.log(p / (1 - p)) + c["b"])))


def knn(hits: list[dict]) -> float:
    return memory.knn_prob(hits)


_OP = llm.ROOT / "data" / "operating_point.json"


def worth_appealing(p_calibrated: float) -> bool:
    """Harm-weighted operating point (REPORT §5.8): threshold chosen on 2022-23 cases with a false
    negative (telling a winnable patient the case is weak) costed at 2x a false positive."""
    import json
    t = json.loads(_OP.read_text())["harm_threshold"] if _OP.exists() else 0.5
    return p_calibrated >= t
