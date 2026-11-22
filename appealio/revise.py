"""Attribute-and-revise (a separate pipeline; agent.py and grounded.py are unchanged).

Planning-first grounded methods (g3, g8c) lose coverage because the argument is narrowed before any text
exists: the plan keeps only what can be bound, and precedent-conditioned planning keeps only what past reviewers
said. This pipeline inverts the order. It starts from the high-coverage one-shot draft and changes only the
claims that are not grounded, so every argument the draft makes is kept unless no grounded form of it exists.

    one-shot draft --> SEGMENT (deterministic): numbered sentences / bullet lines
    --> ATTRIBUTE (LLM): every factual claim, with its segment, kind (patient fact / clinical literature /
        guideline / regulatory / precedent / general medical), whether it states a specific detail, the IMR reason
        types it serves, a case-file quote (patient facts) and a PubMed query (literature / guideline specifics);
        every argument-bearing segment is also tagged with the reason types it serves
    --> RETRIEVE (deterministic): case quotes matched against the case file; PubMed queries run, only PMIDs that
        resolve with an abstract are evidence; similar overturned 2001-23 precedents as evidence (never as a plan)
    --> REVISE (LLM, edit-only): per segment, keep / rewrite to the supported version (the abstract's actual
        finding + its PMID, the case file's own words) / generalize (the well-established non-specific core) /
        delete only when nothing supported remains AND the segment's reason types survive elsewhere.
        Edits are applied mechanically to the numbered segments; untouched text is byte-identical.
    --> CITATION FRAME (deterministic): any PMID / IMR id not in the retrieved evidence is stripped
    --> COVERAGE GUARD (optional): reason types the draft argued but the revision lost are re-inserted as one
        grounded sentence each
    --> FINAL CHECK (LLM, segment level): patient facts absent from the case file and specifics absent from the
        case file and the cited abstracts are rewritten or removed.
"""
import re
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from . import grounded, llm, tools

VERSION = "r4g5"
RTYPES = ["standard", "patient_meets", "evidence", "alternatives", "risk", "rebuttal"]
RType = Literal["standard", "patient_meets", "evidence", "alternatives", "risk", "rebuttal"]


@dataclass
class Config:
    precedents: bool = True     # retrieved overturned precedents offered as evidence
    pubmed: bool = True         # PubMed retrieval for literature / guideline claims
    guard: bool = False         # coverage guard: re-insert lost reason types
    final_check: bool = True    # segment-level final check
    attr_model: str = llm.CHEAP_MODEL
    revise_model: str = llm.CHEAP_MODEL
    check_model: str = llm.CHEAP_MODEL
    max_queries: int = 8
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- segment
_SENT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”’)]))\s+(?=[A-Z\[(“\"])")


def segment(body: str) -> list[list[str]]:
    """Lines, each split into sentences. Blank lines are kept as empty lists."""
    out = []
    for line in body.split("\n"):
        if not line.strip():
            out.append([])
            continue
        lead = re.match(r"^\s*", line).group(0)
        parts = [p for p in _SENT.split(line.strip()) if p.strip()]
        if parts:
            parts[0] = lead + parts[0]
        out.append(parts)
    return out


def flat(segs: list[list[str]]) -> list[tuple[int, int, str]]:
    return [(li, si, s) for li, line in enumerate(segs) for si, s in enumerate(line)]


def render(segs: list[list[str]]) -> str:
    lines = []
    for line in segs:
        if not line:  # an original blank line (collapse runs)
            if lines and lines[-1] != "":
                lines.append("")
            continue
        kept = [s for s in line if s.strip()]
        if not kept:  # every sentence of the line deleted: drop the line
            continue
        lead = re.match(r"^\s*", kept[0]).group(0)
        lines.append(lead + " ".join(s.strip() for s in kept))
    return "\n".join(lines).strip()


def numbered(segs: list[list[str]]) -> str:
    return "\n".join(f"S{k}: {s.strip()}" for k, (_, _, s) in enumerate(flat(segs)))


# ---------------------------------------------------------------- attribute
class AClaim(BaseModel):
    seg: int = Field(description="segment number S<k> the claim is in")
    text: str = Field(description="the atomic factual claim, close to the letter's words")
    kind: Literal["patient_fact", "clinical_literature", "guideline", "regulatory", "precedent", "general_medical"]
    specific: bool = Field(description="true if it states a specific detail: a number, statistic, threshold, dose "
                           "schedule, date, named study/trial/author, named guideline or society recommendation, "
                           "quoted criterion or label detail")
    case_quote: str = Field(description="patient_fact: the exact case-file words that state it, '' if the case file "
                            "does not state it")
    pubmed_query: str = Field(description="clinical_literature / guideline / specific regulatory claims: a 3-6 word "
                              "PubMed query (intervention + condition [+ study/guideline name]) to find a source, "
                              "else ''")


class SegTag(BaseModel):
    seg: int
    reason_types: list[RType] = Field(description="the IMR reason types this segment argues")


class Attribution(BaseModel):
    claims: list[AClaim]
    segments: list[SegTag] = Field(description="every segment that argues for overturning, with its reason types")


ATTR_SYS = (
    "You audit an AI-drafted appeal letter for California Independent Medical Review (IMR) before it is grounded. "
    "The letter is split into numbered segments.\n"
    "1. claims: extract EVERY factual assertion as an atomic claim (skip greetings, addresses, placeholders, requests, "
    "rhetoric, conditional statements, bracketed fill-ins). For each: its segment, kind (patient_fact = about this "
    "patient, their history, treatments, clinicians, plan or denial; clinical_literature = a study, trial, statistic "
    "or what the evidence shows; guideline = what a guideline or professional society recommends or its criteria; "
    "regulatory = FDA label/approval or a law; precedent = what past review decisions found; general_medical = a "
    "general medical statement), whether it states a specific detail, the case-file quote for a patient fact, and a "
    "PubMed query for literature/guideline/specific claims so a real source can be found.\n"
    "2. segments: tag every segment that argues for overturning with the IMR reason types it serves: standard "
    "(FDA label, guideline, level-of-care criteria, generally accepted standard of care), patient_meets (this "
    "patient's facts satisfy the standard), evidence (peer-reviewed benefit), alternatives (other treatments tried, "
    "failed, contraindicated or unsuitable), risk (harm of denying or stopping), rebuttal (why the plan's stated "
    "reason fails).")


def attribute(case_file: str, segs: list[list[str]], cfg: Config) -> dict:
    a = llm.parse("rv_attr", ATTR_SYS, f"CASE FILE:\n{case_file}\n\nLETTER SEGMENTS:\n{numbered(segs)}",
                  Attribution, model=cfg.attr_model, effort="low")
    return a.model_dump()


# ---------------------------------------------------------------- retrieve (deterministic)
def retrieve(case_file: str, attr: dict, cfg: Config) -> dict:
    claims = []
    for c in attr["claims"]:
        ok = bool(c["case_quote"]) and grounded.quote_in(c["case_quote"], case_file)
        claims.append({**c, "case_ok": ok})
    queries = []
    if cfg.pubmed:
        for c in claims:
            q = c["pubmed_query"].strip()
            if q and c["kind"] in ("clinical_literature", "guideline", "regulatory", "general_medical") and \
                    q.lower() not in {x.lower() for x in queries}:
                queries.append(q)
    queries = queries[:cfg.max_queries]
    cache: dict = {}
    by_q = {q: grounded._pubmed(q, cache) for q in queries}
    arts = {}
    for q, hits in by_q.items():
        for h in hits:
            arts.setdefault(h["pmid"], h)
    precs = grounded.retrieve(case_file, n_prec=3, chars=1500) if cfg.precedents else {}
    return {"claims": claims, "queries": by_q and {q: [h["pmid"] for h in v] for q, v in by_q.items()},
            "articles": arts, "precs": precs}


# ---------------------------------------------------------------- revise (edit-only)
class Edit(BaseModel):
    seg: int
    action: Literal["rewrite", "generalize", "delete"]
    new_text: str = Field(description="the full replacement segment ('' for delete)")
    keeps: list[RType] = Field(description="the reason types the replacement still argues")


class Revision(BaseModel):
    edits: list[Edit] = Field(description="only segments that must change")


REVISE_SYS = (
    "You ground an AI-drafted IMR appeal letter by editing it, segment by segment. The draft is persuasive and "
    "complete; your job is to make every claim grounded WITHOUT losing any argument. A claim is grounded if it is:\n"
    "(a) a patient fact stated in the CASE FILE (in substance; no added severity, duration, outcome, number, prior "
    "treatment or 'failed'/'refractory'/'severe' characterization the file does not state);\n"
    "(b) a specific detail (statistic, trial result, named study, guideline recommendation or criterion, label "
    "detail, date) that one of the shown PubMed ABSTRACTS or PRECEDENTS states, cited inline right after it as "
    "[PMID:n] or [IMR:id];\n"
    "(c) a well-established, NON-specific medical or regulatory statement any physician reviewer accepts without a "
    "citation (e.g. 'X is FDA-approved for Y', 'guidelines recommend biologic therapy for moderate-to-severe Z', "
    "'stopping maintenance therapy risks relapse').\n"
    "For each segment with an ungrounded claim, return ONE edit:\n"
    "- rewrite: replace the unsupported specific with what a shown abstract/precedent actually says, and cite it "
    "(e.g. an invented '72% remission in the X trial' becomes the abstract's real finding [PMID:n]); or restate a "
    "patient fact in the case file's own terms;\n"
    "- generalize: when no shown source supports the specific, keep the argument's well-established non-specific "
    "core (drop numbers, trial/author/guideline names, years, thresholds, label minutiae);\n"
    "- delete: ONLY a segment that argues nothing (or a reference-list entry with no PMID/IMR id shown here), or "
    "whose every reason type is argued by another segment that stays.\n"
    "Rules: every reason type a segment argues must survive in its replacement (list them in keeps). Never cite a "
    "PMID or IMR id that is not shown below. Named references without an identifier (guideline titles, author "
    "names, 'prescribing information') must become a shown PMID that supports the sentence or be removed; a "
    "reference list keeps only cited PMIDs/IMR ids as 'Title (Year). PMID:n'. A patient fact the case file does not "
    "state may be turned into a bracketed request, e.g. '[Doctor: confirm prior metformin trial and outcome]', when "
    "the argument needs it. Change nothing that is already grounded; keep the letter's wording and length elsewhere.")


REVISE_V2_ADD = (
    "\nThe independent auditor of this letter counts as UNSUPPORTED, so you must fix all of these:\n"
    "- any named source without a shown [PMID:n]/[IMR:id]: guideline or society documents (NCCN, ADA, ASAM, SAMHSA "
    "TIP, ECCO ...), consensus/position statements, trial names or acronyms (STEP, SPORT, CRYSTAL-AF ...), author "
    "names, journal citations, prescribing information / FDA label references. If a shown abstract is that source "
    "or states the point, cite it; otherwise drop the name and keep the non-specific point;\n"
    "- attributing a recommendation to guidelines, societies or agencies ('guidelines recommend', 'professional "
    "societies support', 'Medicare guidance allows') without a shown source: cite a shown source, or restate it as "
    "accepted clinical practice in non-specific terms ('X is an accepted treatment for Y');\n"
    "- FDA label details (BMI cut-offs, ages, doses, schedules, comorbidity lists) not in the case file: keep only "
    "'X is FDA-approved for <condition>';\n"
    "- statements that something is enclosed, attached, in the chart or documented in the records that the case "
    "file does not state: make them bracketed requests '[Attach: ...]';\n"
    "- patient characterizations not in the case file ('despite conservative therapy', 'functionally limiting', "
    "'clinically significant', a score interpretation): use the case file's own words.")


REVISE_V3_ADD = (
    "\n- Standard-of-care statements (FDA approval or clearance of the product for the condition, that guidelines or "
    "reviewers accept the therapy for this situation, level-of-care criteria): when a shown PRECEDENT's reviewer "
    "states it, cite that precedent right after the statement as [IMR:id] (precedents support statements of the "
    "standard, never facts about this patient). Keep such sentences; do not delete them.")


def _audit_text(rt: dict, segs: list[list[str]]) -> str:
    lines = []
    for c in rt["claims"]:
        if c["kind"] == "patient_fact":
            st = "case file states it" if c["case_ok"] else "NOT FOUND in case file (check the file; ground or remove)"
        elif c["specific"]:
            st = "SPECIFIC: needs a shown source, else generalize"
        else:
            st = "non-specific"
        lines.append(f"S{c['seg']} [{c['kind']}] {c['text']}  -> {st}")
    return "\n".join(lines)


def _evidence_text(rt: dict, abs_chars: int = 900) -> str:
    parts = []
    for p, a in rt["articles"].items():
        parts.append(f"[PMID:{p}] {a['title']} ({a['journal']}, {a['year']}). {a['abstract'][:abs_chars]}")
    for k, v in rt["precs"].items():
        parts.append(f"[IMR:{k}] (overturned 2001-23 IMR decision) {v}")
    return "\n\n".join(parts) or "(none)"


def revise(case_file: str, segs: list[list[str]], attr: dict, rt: dict, cfg: Config) -> tuple[list, list]:
    tags = {t["seg"]: t["reason_types"] for t in attr["segments"]}
    tagtxt = "\n".join(f"S{k}: {', '.join(v)}" for k, v in sorted(tags.items()) if v)
    r = llm.parse("rv_revise", REVISE_SYS + (REVISE_V2_ADD if cfg.extra.get("revise_v2") else "")
                  + (REVISE_V3_ADD if cfg.extra.get("revise_v3") else ""),
                  f"CASE FILE:\n{case_file}\n\nSOURCES (the only citable evidence):\n{_evidence_text(rt)}\n\n"
                  f"LETTER SEGMENTS:\n{numbered(segs)}\n\nREASON TYPES EACH SEGMENT ARGUES:\n{tagtxt}\n\n"
                  f"CLAIM AUDIT:\n{_audit_text(rt, segs)}", Revision, model=cfg.revise_model, effort="low")
    fl = flat(segs)
    out = [[s for s in line] for line in segs]
    log = []
    for e in r.edits:
        if not 0 <= e.seg < len(fl):
            continue
        li, si, before = fl[e.seg]
        after = "" if e.action == "delete" else e.new_text.strip()
        if after and before[:len(before) - len(before.lstrip())]:
            after = before[:len(before) - len(before.lstrip())] + after  # keep bullet indentation
        out[li][si] = after
        log.append({"seg": e.seg, "action": e.action, "before": before, "after": after, "keeps": e.keeps,
                    "tags": tags.get(e.seg, [])})
    return out, log


# ---------------------------------------------------------------- citation frame (deterministic)
_CITE = re.compile(r"\s*\[?\(?((?:PMID|IMR)[:\s#]*\s?[A-Za-z0-9-]+)\)?\]?")


def strip_cites(segs: list[list[str]], allowed: set[str]) -> tuple[list, int]:
    n = [0]

    def sub(m):
        key = re.sub(r"[\s#]", "", m.group(1)).replace("PMID:", "PMID:").replace("IMR:", "IMR:")
        key = re.sub(r"^(PMID|IMR):?", r"\1:", key)
        if key in allowed:
            return m.group(0)
        n[0] += 1
        return ""
    return [[_CITE.sub(sub, s) for s in line] for line in segs], n[0]


# ---------------------------------------------------------------- coverage guard
class Insert(BaseModel):
    after_seg: int = Field(description="insert after this segment number")
    text: str
    reason_type: RType


class Inserts(BaseModel):
    inserts: list[Insert]


GUARD_SYS = (
    "An AI-drafted IMR appeal letter was edited to remove ungrounded claims, and some arguments were lost. For each "
    "LOST reason type, write ONE sentence that makes that argument for this patient using only (a) facts stated in "
    "the case file, (b) a shown source, cited as [PMID:n] or [IMR:id], or (c) well-established non-specific medical "
    "knowledge. No new patient fact, number, study or guideline detail. Say where to insert it (after which "
    "segment). The ORIGINAL segments show how the draft argued it.")


def guard(case_file: str, segs: list[list[str]], attr: dict, rlog: list, rt: dict, cfg: Config) -> tuple[list, list]:
    tags = {t["seg"]: set(t["reason_types"]) for t in attr["segments"]}
    before = set().union(*tags.values()) if tags else set()
    edited = {e["seg"]: e for e in rlog}
    after = set()
    for k, ts in tags.items():
        e = edited.get(k)
        after |= ts if e is None else (set(e["keeps"]) if e["after"] else set())
    lost = [t for t in RTYPES if t in before and t not in after]
    if not lost:
        return segs, []
    orig = "\n".join(f"S{k}: {e['before']}" for k, e in edited.items() if tags.get(k, set()) & set(lost))
    r = llm.parse("rv_guard", GUARD_SYS,
                  f"CASE FILE:\n{case_file}\n\nSOURCES:\n{_evidence_text(rt, 600)}\n\nLOST REASON TYPES: "
                  f"{', '.join(lost)}\n\nORIGINAL SEGMENTS:\n{orig}\n\nEDITED LETTER SEGMENTS:\n{numbered(segs)}",
                  Inserts, model=cfg.revise_model, effort="low")
    fl = flat(segs)
    out = [[s for s in line] for line in segs]
    log = []
    for x in r.inserts:
        if x.reason_type not in lost or not 0 <= x.after_seg < len(fl):
            continue
        li, si, _ = fl[x.after_seg]
        out[li][si] = out[li][si] + " " + x.text.strip() if out[li][si].strip() else x.text.strip()
        log.append(x.model_dump())
    return out, log


# ---------------------------------------------------------------- final check
class SegFix(BaseModel):
    seg: int
    verdict: Literal["rewrite", "delete"]
    rewrite: str


class SegFixes(BaseModel):
    problems: list[SegFix] = Field(description="only segments that are NOT ok")


CHECK_SYS = (
    "You are the last check before a patient sends an AI-drafted insurance appeal. Flag a segment ONLY if it "
    "asserts (1) a fact about this patient (history, diagnoses, results, treatments tried and their outcomes, "
    "severity, durations, dates, what clinicians documented) that the case file does not state, or (2) a specific "
    "detail (number, statistic, study or trial result, named guideline recommendation or criterion, label detail) "
    "that neither the case file nor the source it cites states. Well-established non-specific medical statements, "
    "reasoning, requests, placeholders and bracketed prompts are fine. Rewrite a flagged segment minimally so it "
    "keeps its argument without the unsupported part, or delete it if nothing remains.")


CHECK_V2_ADD = (
    "\nAlso flag (3) a named source WITHOUT a [PMID:n] or [IMR:id]: a guideline or society document, consensus "
    "statement, trial name or acronym, author name ('et al.'), journal citation, prescribing information / label, "
    "agency guidance (SAMHSA, CDC, NIDA, NCCN, ASAM ...): remove the name and keep only the well-established "
    "non-specific point (or delete a bare reference-list entry); (4) a statement that something is enclosed, "
    "attached, in the chart or documented in the records when the case file does not say so: turn it into a "
    "bracketed request, e.g. '[Attach: clinic notes documenting ...]'; (5) FDA label or coverage-criterion details "
    "(thresholds, ages, doses, schedules, named comorbidity lists) not in the case file or a cited source: keep only "
    "that the product is FDA-approved/cleared for the condition. Segments marked SUSPECT contain a pattern of type "
    "(3); check each of them.")
_SUSPECT = re.compile(r"et al\.?|prescribing information|\blabel(?:ing)?\b|guideline|consensus|position statement|"
                      r"\b(?:SAMHSA|CDC|NIDA|NCCN|ESMO|ASAM|AACE|ADA|AGA|ACG|ECCO|ESPGHAN|NPIAP|ARIA|GINA|APA|AAP|"
                      r"UHMS|USPSTF|NICE|WHO|IDSA|ACR|ACC|AHA|TIP \d+)\b|\b[A-Z][A-Za-z]+ [A-Z]{1,3},|"
                      r"(?:19|20)\d\d;\s?\d|\bJ(?:AMA|ournal)\b|N Engl J Med|Lancet|Cochrane|\btrials?\b.*\b[A-Z]{3,}[- ]?\d",
                      re.I)


def final_check(case_file: str, segs: list[list[str]], rt: dict, cited: set[str], cfg: Config) -> tuple[list, list]:
    src = "\n\n".join(f"[PMID:{p}] {a['title']} ({a['year']}). {a['abstract'][:1200]}"
                      for p, a in rt["articles"].items() if f"PMID:{p}" in cited)
    src += "\n\n" + "\n\n".join(f"[IMR:{k}] {v}" for k, v in rt["precs"].items() if f"IMR:{k}" in cited)
    fl = flat(segs)
    sys_, segtxt = CHECK_SYS, numbered(segs)
    if cfg.extra.get("check_v2"):
        sys_ += CHECK_V2_ADD
        segtxt = "\n".join(f"S{k}: {s.strip()}" + ("  <<SUSPECT>>" if _SUSPECT.search(s) and
                                                     not re.search(r"PMID|IMR", s) else "")
                           for k, (_, _, s) in enumerate(fl))
    r = llm.parse("rv_check", sys_, f"CASE FILE:\n{case_file}\n\nCITED SOURCES:\n{src.strip() or '(none)'}\n\n"
                  f"LETTER SEGMENTS:\n{segtxt}", SegFixes, model=cfg.check_model, effort="low")
    out = [[s for s in line] for line in segs]
    log = []
    for p in r.problems:
        if 0 <= p.seg < len(fl):
            li, si, before = fl[p.seg]
            after = p.rewrite.strip() if p.verdict == "rewrite" else ""
            out[li][si] = after
            log.append({"seg": p.seg, "verdict": p.verdict, "before": before, "after": after})
    return out, log


# ---------------------------------------------------------------- pipeline
def cited_ids(text: str) -> set[str]:
    return {f"PMID:{p}" for p in re.findall(r"PMID[:\s#]*\s?(\d{5,9})", text)} | \
           {f"IMR:{i}" for i in re.findall(r"\b((?:MN|EI|UC|IM)\d{2}-\d{3,6})\b", text)}


def run(case_file: str, draft: str, cfg: Config | None = None, cache: dict | None = None) -> dict:
    """`cache` may hold upstream stages (attr, rt, revised, rlog) of an earlier run; ablations reuse them."""
    cfg = cfg or Config()
    c = dict(cache or {})
    segs = segment(draft)
    if "attr" not in c:
        c["attr"] = attribute(case_file, segs, cfg)
    if "rt" not in c:
        c["rt"] = retrieve(case_file, c["attr"], cfg)
    rt = c["rt"]
    if not cfg.pubmed:
        rt = {**rt, "articles": {}}
    if not cfg.precedents:
        rt = {**rt, "precs": {}}
    if "revised" not in c and cfg.extra.get("no_revise"):  # ablation: final check on the raw draft
        c["revised"], c["rlog"] = [[x for x in line] for line in segs], []
    if "revised" not in c:
        c["revised"], c["rlog"] = revise(case_file, segs, c["attr"], rt, cfg)
    cur = [[s for s in line] for line in c["revised"]]
    allowed = {f"PMID:{p}" for p in rt["articles"]} | {f"IMR:{k}" for k in rt["precs"]}
    cur, n_stripped = strip_cites(cur, allowed)
    glog, flog = [], []
    if cfg.guard:
        if "guarded" not in c:
            c["guarded"], c["glog"] = guard(case_file, cur, c["attr"], c["rlog"], rt, cfg)
        cur, glog = c["guarded"], c["glog"]
        cur, n2 = strip_cites(cur, allowed)
        n_stripped += n2
    if cfg.final_check:
        cur, flog = final_check(case_file, cur, rt, cited_ids(render(cur)), cfg)
        cur, n3 = strip_cites(cur, allowed)
        n_stripped += n3
    body = render(cur)
    return {"body": body, "rlog": c["rlog"], "glog": glog, "check_log": flog, "n_cites_stripped": n_stripped,
            "evidence_ids": sorted(cited_ids(body)), "stages": c, "config": asdict(cfg), "version": VERSION}
