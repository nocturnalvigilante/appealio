"""Claim-grounded argument planning (a separate pipeline; appealio/agent.py is unchanged).

    precedents (2001-23 memory) --> PLAN: decisive arguments, each split into atomic claims, every
        claim carrying a proposed evidence binding (case-file quote | precedent id + quote | PubMed query)
    --> BIND (deterministic): quotes must match the case file / the named precedent; PubMed queries are run
        and only PMIDs that resolve, with an abstract, become candidates
    --> VERIFY (LLM): each claim is kept only if its bound evidence supports it; otherwise repaired
        (rewritten to what the evidence says, or re-bound), turned into a bracketed prompt for the doctor
        (missing patient fact), or dropped
    --> DRAFT only from the bound-claim ledger; every sentence carries the ids of the claims it states
    --> FINAL CHECK (LLM, sentence level): a sentence that states anything beyond its claims and the case
        file is rewritten to its claims or deleted.

Every intermediate stage is returned, so ablations reuse the upstream stages of the full run.
"""
import json
import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field

from . import llm, memory, tools

VERSION = "g7"


@dataclass
class Config:
    precedents: bool = True      # P: plan from retrieved overturned precedents
    bind: bool = True            # B: bind claims to evidence (quote match, PubMed retrieval)
    verify: bool = True          # V: verifier keeps / repairs / converts / drops each claim
    final_check: bool = True     # F: sentence-level check of the draft
    allow_general: bool = True   # well-established, non-specific medical facts may be kept as GENERAL
    plan_model: str = llm.CHEAP_MODEL
    verify_model: str = llm.CHEAP_MODEL
    draft_model: str = llm.CHEAP_MODEL
    check_model: str = llm.CHEAP_MODEL
    max_prompts: int = 3
    words: str = "650-950"
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- plan
class PlanClaim(BaseModel):
    text: str = Field(description="one atomic factual claim")
    kind: Literal["patient_fact", "standard", "precedent", "literature"]
    case_quote: str = Field(description="for patient_fact: verbatim span of the CASE FILE that states it, else ''")
    precedent_id: str = Field(description="for standard/precedent: the precedent id (e.g. MN21-12345) whose reviewer "
                              "states this, else ''")
    precedent_quote: str = Field(description="verbatim span of that precedent's text, else ''")
    pubmed_query: str = Field(description="for literature (or a standard that needs literature): a short PubMed "
                              "query to find supporting evidence, else ''")


class PlanArg(BaseModel):
    argument: str = Field(description="the decisive argument in one sentence: standard + how this patient meets it")
    claims: list[PlanClaim]


class Plan(BaseModel):
    arguments: list[PlanArg] = Field(description="the decisive arguments (see instructions for how many)")
    missing_facts: list[str] = Field(description="facts that would strengthen the appeal but are NOT in the case "
                                     "file, phrased as a request to the doctor")


PLAN_SYS = (
    "An independent physician reviewer will decide this California Independent Medical Review (IMR) appeal of a "
    "health-plan denial. Plan the appeal letter as the {n_args} decisive affirmative arguments the reviewer needs to "
    "OVERTURN the denial. Reviewers decide on these grounds; cover every one that applies to this case:\n"
    "(a) regulatory/standard status: FDA-approved indication or clearance; nationally recognized guideline, "
    "level-of-care criteria (ASAM, LOCUS, CALOCUS-CASII, InterQual-type criteria) or generally accepted standard of "
    "practice{mh_rule};\n"
    "(b) how this patient's documented facts meet that standard (each fact bound to the case file);\n"
    "(c) peer-reviewed evidence of benefit for this situation;\n"
    "(d) alternatives tried, failed, contraindicated or exhausted;\n"
    "(e) risk of not treating or of stopping treatment;\n"
    "(f) why the plan's stated reason fails.\n"
    "{prec_rule}"
    "Split every argument into atomic claims and BIND each claim to evidence:\n"
    "- patient_fact: copy the exact case-file words into case_quote. If the fact is not in the case file it is NOT "
    "a claim: list it under missing_facts.\n"
    "- standard: the standard itself, stated without numbers you cannot source (e.g. 'Wegovy is FDA-approved for "
    "chronic weight management in adults with obesity'); name a precedent id + its exact words when a precedent "
    "states it, and add a pubmed_query.\n"
    "- precedent: what reviewers found decisive in a named precedent, with its exact words.\n"
    "- literature: give a short pubmed_query (3-6 words: intervention + condition). Never write a PMID, trial "
    "name, statistic or year from memory.\n"
    "{breadth_rule}{criteria_rule}Never invent a patient fact.")
CRITERIA_RULE = ("Reviewers often decide on the standard's specific criteria (FDA-label population, guideline "
                 "thresholds such as BMI cut-offs, level-of-care dimensions). When a precedent states such criteria, "
                 "make them a standard claim bound to that precedent's exact words, so the letter can state them. ")
BREADTH_RULE = ("Give every argument at least one standard, precedent or literature claim in addition to its patient "
                "facts, and use every relevant case-file fact somewhere. ")
MH_RULE = ("; for mental-health or substance-use services, also that the care follows generally accepted standards "
           "of mental health and substance use disorder care and is clinically appropriate in type, frequency, "
           "extent, site and duration")
PREC_RULE = ("Base the arguments on how reviewers reasoned in the similar OVERTURNED precedents shown: reuse their "
             "standards and the kinds of facts they found decisive. ")


# ---------------------------------------------------------------- bind (deterministic)
def _n(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%./ ]", " ", s.lower())).strip()


def quote_in(quote: str, text: str, thr: float = 0.85) -> bool:
    """True if the quote occurs in the text, exactly after normalization or as a near-verbatim span."""
    q, t = _n(quote), _n(text)
    if len(q) < 4:
        return False
    if q in t:
        return True
    m = SequenceMatcher(None, t, q, autojunk=False)
    matched = sum(b.size for b in m.get_matching_blocks())
    return matched / len(q) >= thr


def bind(plan: Plan, case_file: str, precs: dict[str, str], use_pubmed: bool = True) -> list[dict]:
    claims = []
    pm_cache: dict[str, list[dict]] = {}
    for ai, a in enumerate(plan.arguments):
        for c in a.claims:
            ev = {"case": None, "precedent": None, "pmids": []}
            if c.case_quote and quote_in(c.case_quote, case_file):
                ev["case"] = c.case_quote
            pid = c.precedent_id.replace("IMR:", "").strip()
            if pid in precs and c.precedent_quote and quote_in(c.precedent_quote, precs[pid]):
                ev["precedent"] = {"id": pid, "quote": c.precedent_quote}
            if use_pubmed and c.pubmed_query and c.kind in ("literature", "standard"):
                q = c.pubmed_query.strip()[:200]
                if q not in pm_cache:
                    hits = tools.pubmed_search(q, 4)
                    if not hits and len(q.split()) > 3:  # over-specific query: retry with its first words
                        hits = tools.pubmed_search(" ".join(q.split()[:4]), 4)
                    abs_ = tools.pubmed_abstracts([h["pmid"] for h in hits])
                    pm_cache[q] = [abs_[h["pmid"]] for h in hits if h["pmid"] in abs_ and abs_[h["pmid"]]["abstract"]]
                ev["pmids"] = pm_cache[q][:3]
            claims.append({"arg": ai, "argument": a.argument, "text": c.text, "kind": c.kind, "evidence": ev})
    return claims


# ---------------------------------------------------------------- verify
class Verdict(BaseModel):
    id: str
    action: Literal["keep", "repair", "prompt", "drop"]
    support: Literal["case", "precedent", "pmid", "general", "none"]
    pmid: str = Field(description="the supporting PMID when support=pmid, else ''")
    text: str = Field(description="final claim text (for repair: rewritten so the evidence fully supports it; for "
                      "prompt: the bracketed request to the doctor)")


class Verified(BaseModel):
    verdicts: list[Verdict]


VERIFY_SYS = (
    "You verify the claims planned for an insurance appeal letter before anything is drafted. For each claim you "
    "see its bound evidence (a case-file quote, a precedent reviewer's words, candidate PubMed abstracts). Decide:\n"
    "- keep: the bound evidence fully supports the claim as written. support = case | precedent | pmid (give the "
    "PMID whose abstract supports it){general_rule}.\n"
    "- repair: the evidence supports a weaker or narrower version; rewrite the claim to exactly what the evidence "
    "says (remove unsupported numbers, names, durations, severity) and set support.\n"
    "- prompt: a patient fact that the case file does not state; text = a bracketed request to the doctor, e.g. "
    "'[Doctor: confirm the dates and outcome of the metformin trial]'.\n"
    "- drop: anything else (unsupported, speculative, or contradicted).{repair_rule}\n"
    "A patient fact can only be supported by the case file. A precedent supports a statement of the standard or of "
    "what reviewers found decisive, never a fact about this patient. Keep the claims that carry the arguments; be "
    "strict about specifics.")
GENERAL_RULE = (", or general: a well-established, non-specific medical or regulatory fact that any physician "
                "reviewer would accept without a citation (e.g. a drug's FDA-approved indication, that a guideline "
                "body recommends a therapy class, that a level-of-care tool is the accepted standard, that a "
                "therapy is an accepted treatment for a condition). Never use general for numbers, thresholds, "
                "named studies, statistics or patient facts. A literature claim with no supporting abstract may be "
                "repaired to its non-specific general form when that form is well established")


REPAIR_RULE = (" Prefer repair over drop for a claim that carries an argument (a standard, the benefit of the "
               "therapy, a precedent's reasoning): keep its supported or well-established non-specific core.")


def _ev_text(i: int, c: dict) -> str:
    ev = c["evidence"]
    parts = [f"C{i} [{c['kind']}] {c['text']}"]
    if ev["case"]:
        parts.append(f"  case-file quote: \"{ev['case']}\"")
    if ev["precedent"]:
        parts.append(f"  precedent {ev['precedent']['id']}: \"{ev['precedent']['quote']}\"")
    for p in ev["pmids"]:
        parts.append(f"  PMID {p['pmid']}: {p['title']} ({p['year']}). {p['abstract'][:900]}")
    if len(parts) == 1:
        parts.append("  (no evidence bound)")
    return "\n".join(parts)


def verify(claims: list[dict], case_file: str, cfg: Config) -> list[dict]:
    body = "\n\n".join(_ev_text(i, c) for i, c in enumerate(claims))
    sys_ = VERIFY_SYS.format(general_rule=GENERAL_RULE if cfg.allow_general else "",
                             repair_rule=REPAIR_RULE if cfg.extra.get("prefer_repair") else "")
    v = llm.parse("g_verify", sys_, f"CASE FILE:\n{case_file}\n\nCLAIMS AND BOUND EVIDENCE:\n{body}", Verified,
                  model=cfg.verify_model, effort="low")
    by = {x.id.strip().lstrip("C"): x for x in v.verdicts}
    out = []
    for i, c in enumerate(claims):
        x = by.get(str(i))
        if x is None:
            continue
        ev = c["evidence"]
        # deterministic guards: the verifier may only point at evidence that was actually bound
        sup, pmid = x.support, x.pmid.strip().replace("PMID:", "").strip()
        if x.action in ("keep", "repair"):
            if sup == "case" and not ev["case"] and cfg.bind:  # -B: verifier judges against the whole file
                sup = "none"
            if sup == "precedent" and not ev["precedent"]:
                sup = "none"
            if sup == "pmid" and pmid not in {p["pmid"] for p in ev["pmids"]}:
                sup = "none"
            if sup == "general" and (not cfg.allow_general or c["kind"] == "patient_fact"):
                sup = "none"
            if sup == "none":
                if c["kind"] == "patient_fact":
                    out.append({**c, "action": "prompt", "text": f"[Doctor: confirm {c['text'].rstrip('.')}]",
                                "support": "none", "cite": ""})
                continue  # unbound: dropped
        if x.action == "drop":
            continue
        cite = (f"PMID:{pmid}" if sup == "pmid" else
                f"IMR:{ev['precedent']['id']}" if sup == "precedent" and ev["precedent"] else "")
        out.append({**c, "action": x.action, "text": x.text, "support": sup, "cite": cite})
    return out


def no_verify(claims: list[dict]) -> list[dict]:
    """Ablation -V: keep every planned claim; cite whatever evidence happened to bind."""
    out = []
    for c in claims:
        ev = c["evidence"]
        cite = (f"IMR:{ev['precedent']['id']}" if ev["precedent"] else
                f"PMID:{ev['pmids'][0]['pmid']}" if ev["pmids"] else "")
        sup = "case" if ev["case"] else "precedent" if ev["precedent"] else "pmid" if ev["pmids"] else "none"
        out.append({**c, "action": "keep", "support": sup, "cite": cite})
    return out


# ---------------------------------------------------------------- inference (round 7)
class Inference(BaseModel):
    text: str = Field(description="the reasoned claim")
    type: Literal["meets_standard", "risk", "evidence_summary", "rebuttal"]
    premises: list[str] = Field(description="ledger claim ids it follows from, e.g. ['C1','C4']")
    arg: int = Field(description="the ARGUMENT number it belongs to")


class Inferences(BaseModel):
    inferences: list[Inference]


INFER_SYS = (
    "You add the reasoning steps an independent physician reviewer needs, using ONLY the verified claims in the "
    "ledger as premises. Write 3-6 reasoned claims, each following directly from the claims it lists:\n"
    "- meets_standard: this patient meets the stated standard/criteria because of the listed patient facts "
    "(e.g. 'Because the patient has X and Y [C2,C3], the patient falls within the FDA-approved population [C1]');\n"
    "- risk: the clinical risk of denying or stopping the treatment for this patient's documented condition, stated "
    "in general, non-numeric terms that a physician would accept;\n"
    "- evidence_summary: what the cited precedents/literature in the ledger together establish for this situation;\n"
    "- rebuttal: why the plan's stated reason fails, given the ledger claims.\n"
    "Add no new patient fact, number, study or guideline detail; do not say a fact is documented unless a "
    "case-file claim says so. Skip a type if the ledger cannot support it.")


def infer(case_file: str, ledger: list[dict], cfg: Config) -> list[dict]:
    r = llm.parse("g_infer", INFER_SYS, f"CASE FILE:\n{case_file}\n\nCLAIM LEDGER:\n{ledger_text(ledger)}",
                  Inferences, model=cfg.verify_model, effort="low")
    valid = {f"C{i}" for i, c in enumerate(ledger) if c.get("action") != "prompt"}
    n_args = max([c["arg"] for c in ledger] + [0])
    out = []
    for x in r.inferences:
        prem = [p.strip() for p in x.premises if p.strip() in valid]
        if not prem:  # an inference with no verified premise is unbound: dropped
            continue
        arg = min(max(0, x.arg - 1), n_args)
        out.append({"arg": arg, "argument": next((c["argument"] for c in ledger if c["arg"] == arg), "Reasoning"),
                    "text": x.text, "kind": "inference", "type": x.type, "premises": prem,
                    "support": "inference(" + ",".join(prem) + ")", "cite": "", "action": "keep", "evidence": {}})
    return out


# ---------------------------------------------------------------- draft
class Sentence(BaseModel):
    text: str
    claims: list[str] = Field(description="ids of the ledger claims this sentence states, e.g. ['C2','C5']; [] for a "
                              "sentence that states no fact (salutation, request, transition, doctor prompt)")


class Paragraph(BaseModel):
    sentences: list[Sentence]


class Draft(BaseModel):
    subject: str
    paragraphs: list[Paragraph] = Field(description="the letter body, from salutation to signature")


DRAFT_SYS = (
    "You write an appeal letter for California Independent Medical Review (IMR). The reader is an independent "
    "physician reviewer. You may state ONLY the claims in the CLAIM LEDGER (any wording, but no added specifics) and "
    "facts in the case file. Do not add any other fact, number, study, guideline detail or patient detail.\n"
    "Structure ({words} words): a one-sentence request; then one paragraph per ARGUMENT, opening with the argument "
    "as an explicit affirmative claim (e.g. 'The patient meets ...', 'X is the standard of care for ...') followed "
    "by its supporting claims (tag each sentence with the claim ids it states); a short rebuttal of the plan's stated reason using ledger claims; the bracketed "
    "doctor prompts (at most {max_prompts}, verbatim from the ledger); a closing request to overturn the denial and "
    "authorize the service. Cite inline exactly as given in the ledger ([PMID:...] or [IMR:...]); never cite "
    "anything else. No roadmap or meta sentences. Use placeholders [PATIENT NAME], [MEMBER ID], [DATE].")


def ledger_text(ledger: list[dict]) -> str:
    args: dict[int, list] = {}
    for i, c in enumerate(ledger):
        args.setdefault(c["arg"], []).append((i, c))
    lines = []
    for a, cs in args.items():
        lines.append(f"ARGUMENT {a + 1}: {cs[0][1]['argument']}")
        for i, c in cs:
            tag = f" [{c['cite']}]" if c.get("cite") else ""
            lines.append(f"  C{i} ({c['support']}){tag}: {c['text']}")
    return "\n".join(lines)


def draft(case_file: str, ledger: list[dict], cfg: Config) -> dict:
    sys_ = DRAFT_SYS.format(words=cfg.words, max_prompts=cfg.max_prompts)
    d = llm.parse("g_draft", sys_, f"CASE FILE:\n{case_file}\n\nCLAIM LEDGER:\n{ledger_text(ledger)}", Draft,
                  model=cfg.draft_model, effort="low")
    paras = [[s.model_dump() for s in p.sentences] for p in d.paragraphs]
    cites = {f"C{i}": c["cite"] for i, c in enumerate(ledger) if c.get("cite")}
    for p in paras:  # attach each stated claim's bound citation deterministically
        for s in p:
            tags = [cites[k.strip()] for k in s["claims"] if k.strip() in cites]
            tags = [t for t in dict.fromkeys(tags) if t not in s["text"]]
            if tags:
                t = s["text"].rstrip()
                end = t[-1] if t and t[-1] in ".;:" else ""
                s["text"] = (t[:-1] if end else t) + " " + " ".join(f"[{x}]" for x in tags) + (end or ".")
    return {"subject": d.subject, "paragraphs": paras}


def render(paragraphs: list[list[dict]]) -> str:
    return "\n\n".join(" ".join(s["text"].strip() for s in p if s["text"].strip()) for p in paragraphs
                         if any(s["text"].strip() for s in p))


# ---------------------------------------------------------------- final claim-level check
class SentCheck(BaseModel):
    index: int
    verdict: Literal["ok", "rewrite", "delete"]
    rewrite: str = Field(description="for rewrite: the sentence restated using only its claims / the case file")


class FinalCheck(BaseModel):
    problems: list[SentCheck] = Field(description="only sentences that are NOT ok")


CHECK_SYS = (
    "You are the last check before a patient sends an AI-drafted insurance appeal. Each numbered sentence is "
    "tagged with the ledger claims it is allowed to state. A sentence is NOT ok if it asserts a fact that is not in "
    "its tagged claims, the other ledger claims or the case file: an added patient detail, number, study, trial, "
    "guideline detail, or a citation not given in the ledger. Salutations, requests to overturn the denial, "
    "transitions, conditional statements and bracketed requests to the doctor are ok. Be strict about patient facts: "
    "an added outcome, severity, duration, frequency, failure or response ('without success', 'failed', 'severe', "
    "'persistent', 'despite') that the case file does not state is NOT ok, and neither is an argument sentence that "
    "presents a conclusion about the patient as documented when the case file does not document it. List only "
    "sentences that are not ok: rewrite them to state only what is supported, or delete them when nothing "
    "supported remains.")


CHECK_INFER_ADD = (" Claims marked (inference(...)) are reasoned conclusions from the listed ledger claims; a "
                   "sentence stating such a conclusion is ok as long as it adds no new fact.")


def final_check(case_file: str, ledger: list[dict], d: dict, cfg: Config) -> tuple[dict, list]:
    flat = [(pi, si, s) for pi, p in enumerate(d["paragraphs"]) for si, s in enumerate(p)]
    numbered = "\n".join(f"{k}. {s['text']}  {{{','.join(s['claims']) or '-'}}}" for k, (_, _, s) in enumerate(flat))
    sys_ = CHECK_SYS + (CHECK_INFER_ADD if cfg.extra.get("inference") else "")
    r = llm.parse("g_check", sys_, f"CASE FILE:\n{case_file}\n\nCLAIM LEDGER:\n{ledger_text(ledger)}\n\n"
                  f"DRAFT SENTENCES:\n{numbered}", FinalCheck, model=cfg.check_model, effort="low")
    paras = [[dict(s) for s in p] for p in d["paragraphs"]]
    log = []
    for p in r.problems:
        if 0 <= p.index < len(flat):
            pi, si, s = flat[p.index]
            after = p.rewrite.strip() if p.verdict == "rewrite" else ""
            log.append({"i": p.index, "verdict": p.verdict, "before": s["text"], "after": after})
            paras[pi][si]["text"] = after
    return {"subject": d["subject"], "paragraphs": paras}, log


# ---------------------------------------------------------------- pipeline
def retrieve(case_file: str, k: int = 8, n_prec: int = 4, chars: int = 1800) -> dict[str, str]:
    hits = memory.search(case_file, max(k, 2 * n_prec))
    won = [h for h in hits if h["overturned"]][:n_prec] or hits[:n_prec]
    return {h["id"]: h["findings"][:chars] for h in won}


def make_plan(case_file: str, precs: dict[str, str], cfg: Config) -> Plan:
    sys_ = PLAN_SYS.format(prec_rule=PREC_RULE if cfg.precedents else "", mh_rule=MH_RULE,
                           n_args=cfg.extra.get("n_args", "3-6"),
                           breadth_rule=BREADTH_RULE if cfg.extra.get("breadth") else "",
                           criteria_rule=CRITERIA_RULE if cfg.extra.get("criteria") else "")
    ptxt = ("\n\nSIMILAR OVERTURNED PRECEDENTS (2001-2023 IMR decisions):\n" +
            "\n\n".join(f"[{k}] {v}" for k, v in precs.items())) if cfg.precedents and precs else ""
    return llm.parse("g_plan", sys_, f"CASE FILE:\n{case_file}{ptxt}", Plan, model=cfg.plan_model, effort="low")


def run(case_file: str, cfg: Config | None = None, cache: dict | None = None) -> dict:
    """Full pipeline. `cache` may hold upstream stages of an earlier run (keys: precs, plan, claims, ledger,
    draft); stages present are reused, which is how ablations share work with the full system."""
    cfg = cfg or Config()
    c = dict(cache or {})
    if "precs" not in c:
        c["precs"] = (retrieve(case_file, n_prec=cfg.extra.get("n_prec", 4), chars=cfg.extra.get("prec_chars", 1800))
                      if cfg.precedents else {})
    if "plan" not in c:
        c["plan"] = make_plan(case_file, c["precs"], cfg).model_dump()
    plan = Plan.model_validate(c["plan"])
    if "claims" not in c:
        if cfg.bind:
            c["claims"] = bind(plan, case_file, c["precs"])
        else:  # -B: nothing is bound; claims go to the verifier with no evidence
            c["claims"] = [{"arg": ai, "argument": a.argument, "text": x.text, "kind": x.kind,
                            "evidence": {"case": None, "precedent": None, "pmids": []}}
                           for ai, a in enumerate(plan.arguments) for x in a.claims]
    if "ledger" not in c:
        led = verify(c["claims"], case_file, cfg) if cfg.verify else no_verify(c["claims"])
        prompts = [x for x in led if x["action"] == "prompt"][:cfg.max_prompts]
        led = [x for x in led if x["action"] != "prompt"]
        for p in prompts:
            led.append({**p, "support": "prompt", "cite": ""})
        for m in plan.missing_facts[:max(0, cfg.max_prompts - len(prompts))]:
            led.append({"arg": len(plan.arguments), "argument": "Missing information for the doctor to supply",
                        "text": m if m.startswith("[") else f"[Doctor: {m.rstrip('.')}]", "kind": "patient_fact",
                        "support": "prompt", "cite": "", "action": "prompt", "evidence": {}})
        c["ledger"] = led
    if cfg.extra.get("inference") and "inferences" not in c:
        c["inferences"] = infer(case_file, c["ledger"], cfg)
    ledger = c["ledger"] + c.get("inferences", []) if cfg.extra.get("inference") else c["ledger"]
    # inferences are appended (their premise ids stay valid); ledger_text groups them under their argument
    if "draft" not in c:
        c["draft"] = draft(case_file, ledger, cfg)
    checked, log = (final_check(case_file, ledger, c["draft"], cfg) if cfg.final_check
                    else (c["draft"], []))
    body = render(checked["paragraphs"])
    evidence_ids = sorted({x["cite"] for x in ledger if x.get("cite")})
    return {"body": body, "subject": checked["subject"], "check_log": log, "evidence_ids": evidence_ids,
            "draft_body": render(c["draft"]["paragraphs"]), "stages": c, "config": asdict(cfg), "version": VERSION}
