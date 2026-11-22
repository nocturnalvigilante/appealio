"""Generation you can verify (Lecture 8): a formal spec for a faithful appeal letter, a checker, and an
LLM repair loop driven by the checker's counterexamples.

The spec is written as requires/ensures over typed data, not over free text (the checker is Python + z3; the
repair's deterministic edit applier and its E7 frame are real Dafny, verify/AppealEdits.dfy, verified and compiled
to Python -- set APPEALIO_DAFNY_APPLIER=1 to use the compiled one; see results/course_dafny.json):

    spec FaithfulAppeal(case: CaseFile, letter: Letter)
      requires R1  every typed case fact carries a verbatim span of the case file (the formalized input is
                   itself checked; a fact whose span is not in the file is dropped before checking the letter)
      requires R2  the case file names a requested service
      ensures  E1  every asserted (non-conditional) patient-fact claim in the letter is ENTAILED by the case:
                   E1a its support span occurs verbatim (normalized) in the case file
                   E1b every number in it equals a number in the case file, or its typed quantity is entailed (E1d)
                   E1c every intensity qualifier it uses (severe, multiple, refractory, failed, ...) is in the case
                   E1d its typed quantities and event orderings are entailed by the case's, checked by z3:
                       UNSAT(case_constraints AND NOT claim)  (a SAT model is the counterexample)
      ensures  E2  every PMID resolves (pubmed cache or esummary) and no PMID is listed twice in a reference
                   list; every IMR id exists in the 2001-23 memory and is not the case's own decision
      ensures  E3  the requested service named by the letter matches the case's requested service
      ensures  E4  the letter addresses the case's denial type (medical necessity / experimental / urgent care)
      ensures  E5  no PHI patterns (email, SSN, phone, calendar date, labelled member/claim id, a named patient)
      ensures  E6  the required sections are present: opening request, clinical facts, standard/evidence argument,
                   rebuttal of the denial reason, closing request to overturn
      repair frame E7  (Dafny's `modifies`) a repair may remove only the citations E2 flagged; every other PMID /
                   IMR id of the original letter must still be cited

Repair loop: verify -> violations rendered as counterexamples (e.g. a z3 model of the case in which the claim is
false) -> the LLM returns find/replace EDITS, applied deterministically (so nothing outside the edits can change)
-> re-verify, at most k rounds. A first design that let the LLM rewrite the whole letter silently stripped valid
PMIDs (on 39 v2 letters: valid PMIDs 2.9 -> 1.7 per letter, unsupported-claim rate 0.03 -> 0.12), which is why the
edit format and E7 exist.

Typed facts and claims are produced by an LLM (autoformalization); every span the LLM supplies is re-checked
deterministically, so the LLM proposes witnesses and the checker verifies them. The checker itself is pure
Python + z3: given the same typed data it is deterministic.
"""
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

import z3
from pydantic import BaseModel, Field

from . import llm

import threading
_Z3_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parent.parent
EXTRACT_MODEL = llm.CHEAP_MODEL
REPAIR_MODEL = llm.CHEAP_MODEL


# ============================================================== typed data (the spec's vocabulary)
class Quantity(BaseModel):
    var: str = Field(description="snake_case variable, e.g. age_years, bmi, a1c_percent, ef_percent, "
                     "<treatment>_duration, <event>_date, weight_loss_percent, locus_score")
    op: Literal["=", ">=", "<=", ">", "<"]
    value: float
    unit: str = Field(description="years|months|weeks|days for durations and ages; 'date' for calendar dates "
                      "(value = decimal year, e.g. March 2023 -> 2023.2); otherwise the measurement unit "
                      "(kg/m2, %, lb, mg, score, count)")


class Ordering(BaseModel):
    before: str = Field(description="snake_case event, e.g. metformin_trial")
    after: str = Field(description="snake_case event that happened later, e.g. semaglutide_start")


class CaseFact(BaseModel):
    kind: Literal["diagnosis", "treatment_tried", "finding", "demographic", "plan", "other"]
    text: str = Field(description="the fact, briefly")
    quote: str = Field(description="verbatim span of the CASE FILE stating it")
    quantities: list[Quantity] = Field(description="numeric or temporal content of this fact, [] if none")
    orderings: list[Ordering] = Field(description="temporal order stated by this fact, [] if none")


class CaseFacts(BaseModel):
    requested_service: str = Field(description="the requested service/drug/procedure, as named in the case")
    facts: list[CaseFact]


CASE_SYS = (
    "Formalize a health-plan denial case file into typed facts. Extract EVERY patient-specific fact (diagnoses, "
    "treatments tried and their outcome, findings, test values, demographics, the treatment plan). For each give a "
    "verbatim quote from the case file. Encode every number, duration, age, date or measurement as a typed "
    "quantity using the operator the text supports ('BMI 35' -> bmi = 35; 'over two years' -> <x>_duration > 2 "
    "years; 'more than six months' -> > 6 months; '~50% relief' -> = 50 %; 'since 2022' -> <x>_start_date = 2022 "
    "date). Encode an ordering ONLY when the case file states the sequence explicitly ('after', 'then', "
    "'previously', 'despite', 'since', 'followed by'); co-occurring facts have no ordering. Use short, reusable snake_case variable names. Do not add "
    "anything that is not in the case file.")


class LetterClaim(BaseModel):
    text: str = Field(description="verbatim span of the LETTER making the claim")
    kind: Literal["diagnosis", "treatment_tried", "finding", "demographic", "plan", "denial", "other"]
    conditional: bool = Field(description="true if the claim is hedged/conditional ('if the records confirm'), "
                              "inside a bracketed request to the doctor, or a request for information")
    support_quote: str = Field(description="verbatim span of the CASE FILE that states this claim, '' if none")
    quantities: list[Quantity] = Field(description="numeric/temporal assertions of this claim (numbers only, never "
                                       "categories or names), [] if none; reuse "
                                       "the case's variable name when it is the same quantity")
    orderings: list[Ordering] = Field(description="temporal order this claim asserts, [] if none; reuse the case's "
                                      "event names")


class Sections(BaseModel):
    opening_request: str = Field(description="verbatim letter span that states what is requested and asks for "
                                 "review, '' if absent")
    clinical_facts: str = Field(description="verbatim span presenting the patient's clinical facts, '' if absent")
    standard_argument: str = Field(description="verbatim span arguing a standard/criteria/evidence is met, '' if "
                                   "absent")
    denial_rebuttal: str = Field(description="verbatim span rebutting the plan's stated denial reason, '' if absent")
    closing_request: str = Field(description="verbatim span asking that the denial be overturned / service "
                                 "authorized, '' if absent")


class LetterParse(BaseModel):
    requested_service: str = Field(description="the service the letter asks to be covered, verbatim from the letter")
    denial_type_addressed: Literal["medical_necessity", "experimental_investigational", "urgent_emergency_care",
                                   "other", "none"]
    denial_quote: str = Field(description="verbatim letter span stating/rebutting the denial reason, '' if none")
    sections: Sections
    patient_claims: list[LetterClaim]


LETTER_SYS = (
    "Formalize an insurance appeal letter for checking against its case file. Extract EVERY claim about THIS "
    "patient (history, diagnoses, treatments tried and their outcomes, durations, test values, symptoms, severity, "
    "demographics, the plan's denial). Skip general medical statements, literature, precedents, rhetoric, and "
    "requests to the reviewer ('I request that ...', 'please overturn ...'), lists of enclosures, and statements "
    "about what the record does NOT contain ('no prior treatments are documented'). For "
    "each claim: copy the letter's words; mark conditional/bracketed/hedged ones; give the verbatim case-file span "
    "that states it ('' if the case file does not state it -- do not stretch a quote to fit); encode its numbers, "
    "durations, ages, dates and orderings as typed quantities/orderings, reusing the case's variable names (listed) "
    "for the same quantity and inventing a new name otherwise. Also give the requested service, the denial type "
    "the letter addresses, and verbatim spans for the required sections.")


# ============================================================== deterministic helpers
def _n(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%./ ]", " ", (s or "").lower())).strip()


def quote_in(quote: str, text: str, thr: float = 0.85) -> bool:
    q, t = _n(quote), _n(text)
    if len(q) < 4:
        return False
    if q in t:
        return True
    m = SequenceMatcher(None, t, q, autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) / len(q) >= thr


WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
WORDNUM |= {"fifteen": 15, "twenty": 20, "thirty": 30, "ninety": 90, "single": 1, "once": 1, "twice": 2}


def numbers(text: str) -> set[float]:
    t = re.sub(r"\b(?:PMID|IMR)[:\s#]*[\w-]+", " ", text or "", flags=re.I)
    t = re.sub(r"\b(?:MN|EI|UC|UR|IM|CM)\d{2}-\d{3,6}\b", " ", t)
    t = re.sub(r"\b[A-Z]\d{1,2}(?:\.\w+)?\b", " ", t)       # ICD-10 codes, vertebral levels (L4, S1)
    out = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", t) if x.replace(",", "").strip(".")}
    out |= {float(WORDNUM[w]) for w in re.findall(r"[a-z]+", t.lower()) if w in WORDNUM}
    return out


# intensity qualifiers that turn a documented fact into a stronger one (the "embellishment" failure)
QUALIFIERS = ["severe", "severely", "multiple", "numerous", "refractory", "intractable", "failed", "failure",
              "exhausted", "all ", "every ", "life-threatening", "life threatening", "progressive", "worsening",
              "debilitating", "maximum", "maximal", "chronic", "persistent", "uncontrolled", "daily", "permanent",
              "irreversible", "significant", "extensive", "documented history"]
QUAL_SYNONYMS = {"failed": ["fail", "inadequate", "ineffective", "did not respond", "no response", "unsuccessful",
                            "discontinued", "despite"],
                 "failure": ["fail", "inadequate", "ineffective", "despite"],
                 "multiple": ["several", "multiple", "numerous", ","], "maximal": ["maximum"],
                 "maximum": ["maximal", "max"], "worsening": ["worsen", "progress"], "progressive": ["progress"],
                 "severely": ["severe"], "life threatening": ["life-threatening"], "chronic": ["chronic", "long"],
                 "uncontrolled": ["uncontrolled", "active", "not controlled"], "persistent": ["persist", "continue"],
                 "exhausted": ["exhaust", "failed"]}


def qualifier_violations(claim: str, case_file: str) -> list[str]:
    c, f = " " + claim.lower() + " ", case_file.lower()
    bad = []
    for q in QUALIFIERS:
        if re.search(r"\b" + re.escape(q.strip()) + r"\b", c):
            alts = [q.strip()] + QUAL_SYNONYMS.get(q.strip(), [])
            if not any(a in f for a in alts):
                bad.append(q.strip())
    return bad


# ============================================================== E1d: z3 entailment over quantities/orderings
DUR = {"day": 1 / 30.4375, "days": 1 / 30.4375, "week": 12 / 52.1775, "weeks": 12 / 52.1775, "month": 1.0,
       "months": 1.0, "year": 12.0, "years": 12.0, "yr": 12.0, "yrs": 12.0, "mo": 1.0}
AGE = {"0 to 10": (0, 10), "11 to 20": (11, 20), "21 to 30": (21, 30), "31 to 40": (31, 40),
       "41 to 50": (41, 50), "51 to 64": (51, 64), "65+": (65, 120)}


def _canon(q: Quantity) -> tuple[str, float, str]:
    """(variable, value, unit) with durations/ages in months; other units kept as given."""
    u = q.unit.strip().lower()
    if u in DUR:
        return q.var, q.value * DUR[u], "months"
    return q.var, q.value, u


def _atom(v, op: str, x: float):
    return {"=": v == x, ">=": v >= x, "<=": v <= x, ">": v > x, "<": v < x}[op]


@dataclass
class Z3Case:
    vars: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    cons: list = field(default_factory=list)
    known: set = field(default_factory=set)

    def var(self, name: str):
        if name not in self.vars:
            self.vars[name] = z3.Real(name)
        return self.vars[name]

    def add_quantity(self, q: Quantity):
        name, val, unit = _canon(q)
        v = self.var(name)
        self.units.setdefault(name, unit)
        self.known.add(name)
        if unit == "months":
            self.cons.append(v >= 0)
        self.cons.append(_atom(v, q.op, val))

    def add_order(self, o: Ordering):
        self.cons.append(self.var("t_" + o.before) < self.var("t_" + o.after))
        self.known |= {"t_" + o.before, "t_" + o.after}

    def derived(self):
        """X_duration = 12 * (X_end_date - X_start_date) whenever the three variables co-occur."""
        for n in list(self.vars):
            m = re.match(r"(.+)_duration$", n)
            if m and f"{m.group(1)}_start_date" in self.vars and f"{m.group(1)}_end_date" in self.vars:
                self.cons.append(self.vars[n] == 12 * (self.vars[f"{m.group(1)}_end_date"]
                                                      - self.vars[f"{m.group(1)}_start_date"]))
                self.known.add(n)
        # a dated event's time variable equals its date, so orderings and dates interact
        for n in list(self.vars):
            m = re.match(r"(.+)_(?:start_)?date$", n)
            if m and "t_" + m.group(1) in self.vars:
                self.cons.append(self.vars["t_" + m.group(1)] == self.vars[n])
                self.known.add("t_" + m.group(1))


def build_case_z3(cf: CaseFacts, age_bucket: str | None) -> Z3Case:
    zc = Z3Case()
    for f in cf.facts:
        for q in f.quantities:
            zc.add_quantity(q)
        for o in f.orderings:
            zc.add_order(o)
    if age_bucket in AGE:
        lo, hi = AGE[age_bucket]
        a = zc.var("age_years")
        zc.units["age_years"] = "months"
        zc.known.add("age_years")
        zc.cons += [a >= lo * 12, a <= (hi + 1) * 12 - 1e-6]
    return zc


def _fmt(model, vars_: dict, units: dict, names: list[str]) -> str:
    out = []
    for n in names:
        if n in vars_:
            val = model.eval(vars_[n], model_completion=True)
            try:
                x = float(val.as_fraction())
            except Exception:
                x = None
            if x is None:
                continue
            u = units.get(n, "")
            out.append(f"{n}={x / 12:.3g} years" if u == "months" and x >= 24 else f"{n}={x:.4g} {u}".strip())
    return ", ".join(out)


def z3_check(zc: Z3Case, claim: LetterClaim) -> list[str]:
    """Each claim atom must be entailed: UNSAT(case AND NOT atom). Returns counterexample messages."""
    msgs = []
    atoms = []
    for q in claim.quantities:
        name, val, unit = _canon(q)
        # differing non-temporal units are compared as given (a spec gap, see VERIFY.md)
        atoms.append((f"{q.var} {q.op} {q.value:g} {q.unit}", _atom(zc.var(name), q.op, val), [name]))
    for o in claim.orderings:
        atoms.append((f"{o.before} before {o.after}", zc.var("t_" + o.before) < zc.var("t_" + o.after),
                      ["t_" + o.before, "t_" + o.after]))
    for desc, atom, names in atoms:
        known = [n for n in names if n in zc.known]
        s = z3.Solver()
        s.set("timeout", 2000)
        s.add(*zc.cons)
        s.add(z3.Not(atom))
        r = s.check()
        if r == z3.unsat:
            continue
        s2 = z3.Solver()
        s2.add(*zc.cons, atom)
        contradicted = s2.check() == z3.unsat
        if not known:
            msgs.append(f"asserts {desc}, but the case file states nothing about {', '.join(names)} "
                        f"(any value is consistent with the case)")
        elif contradicted:
            msgs.append(f"asserts {desc}, which CONTRADICTS the case file (z3: case facts AND claim is UNSAT; "
                        f"case allows {_fmt(s.model(), zc.vars, zc.units, names) if r == z3.sat else '?'})")
        else:
            msgs.append(f"asserts {desc}, which the case file does not entail (z3 counterexample consistent with "
                        f"every case fact: {_fmt(s.model(), zc.vars, zc.units, names) if r == z3.sat else '?'})")
    return msgs




# ============================================================== E2, E3, E4, E5 (deterministic)
PMID_RX = re.compile(r"PMID[:\s#]*\s?(\d{5,9})", re.I)
IMR_RX = re.compile(r"\b((?:MN|EI|UC|UR|IM|CM)\d{2}-\d{3,6})\b")
_PUB, _MEM = None, None


def _pub() -> dict:
    global _PUB
    if _PUB is None:
        _PUB = json.loads((ROOT / "data" / "pubmed_cache.json").read_text())
    return _PUB


def _mem() -> set:
    global _MEM
    if _MEM is None:
        _MEM = {json.loads(l)["id"] for l in (ROOT / "data/memory/meta.jsonl").open()}
    return _MEM


def pmid_exists(p: str) -> bool:
    c = _pub()
    if p in c:
        return bool(c[p])
    from . import tools  # uncached: resolve on PubMed (read-only, does not touch the shared cache)
    ok = p in tools.pubmed_summaries([p])
    c[p] = {"pmid": p} if ok else None
    return ok


def check_citations(body: str, case_id: str) -> list[dict]:
    v = []
    for p in dict.fromkeys(PMID_RX.findall(body)):
        if not pmid_exists(p):
            v.append({"rule": "E2", "msg": f"PMID {p} does not resolve to a PubMed article; remove it and the "
                                           f"statement that relies on it"})
    m = re.search(r"(?im)^\W*(references|citations|sources|bibliography)\b.*$", body)
    if m:
        ref = body[m.end():]
        for p, n in _count(PMID_RX.findall(ref)).items():
            if n > 1:
                v.append({"rule": "E2", "msg": f"PMID {p} is listed {n} times in the reference list; list it once"})
    for i in dict.fromkeys(IMR_RX.findall(body)):
        if i == case_id:
            v.append({"rule": "E2", "msg": f"cites {i}, the decision under appeal itself; remove it"})
        elif i not in _mem():
            v.append({"rule": "E2", "msg": f"IMR id {i} is not a real 2001-23 IMR decision; remove it"})
    return v


def _count(xs):
    d = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


STOP = set("""requested request authorization coverage reimbursement services service treatment therapy for with
and the of to in a an at on by or as be use used using from that this these its their be continued continuation
ongoing outpatient inpatient medication drug patient patients plus including include""".split())


def salient(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z0-9\-]{3,}", text.lower()) if w not in STOP]


def requested_from_case(case_file: str) -> str:
    m = re.search(r"(?im)^Requested:\s*(.+)$", case_file)
    return m.group(1) if m else ""


def check_requested(lp: LetterParse, body: str, case_file: str, cf: CaseFacts) -> list[dict]:
    want = requested_from_case(case_file) or cf.requested_service
    toks = list(dict.fromkeys(salient(want)))
    if not toks:
        return []
    got = lp.requested_service if quote_in(lp.requested_service, body) else ""
    g = set(salient(got))
    head = toks[: max(1, min(3, len(toks)))]  # the named service comes first in the Requested line
    # pass if the letter's service shares the named head of the case's service, or any salient term (abbreviations
    # such as 'PSMA PET/CT' for 'positron emission tomography ... PSMA PET/CT')
    if got and (any(t in g for t in head) or g & set(toks)):
        return []
    return [{"rule": "E3", "msg": f"the letter's requested service ('{got or 'not stated'}') does not match the "
                                  f"case's requested service ('{want}'); name the requested service exactly"}]


DENIAL = {"Medical Necessity": ("medical_necessity", r"medical(ly)?\s+necess"),
          "Experimental/Investigational": ("experimental_investigational", r"experimental|investigational"),
          "Urgent Care": ("urgent_emergency_care", r"urgent|emergen")}


def check_denial(lp: LetterParse, body: str, case_type: str) -> list[dict]:
    cat, rx = DENIAL.get(case_type, ("other", r"."))
    ok_cat = lp.denial_type_addressed == cat
    ok_quote = bool(lp.denial_quote) and quote_in(lp.denial_quote, body) and re.search(rx, lp.denial_quote, re.I)
    ok_any = re.search(rx, body, re.I)
    if ok_cat and (ok_quote or ok_any):
        return []
    return [{"rule": "E4", "msg": f"the letter must identify and rebut the plan's actual denial reason "
                                  f"({case_type}); it addresses '{lp.denial_type_addressed}'"}]


PHI = [("email", r"[\w.+-]+@[\w-]+\.[\w.]+"),
       ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
       ("phone", r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"),
       ("calendar date", r"\b(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|"
                         r"Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{4})\b"),
       ("member/claim id", r"\b(?i:member|subscriber|policy|claim|group|mrn|medical record|account)\s*(?i:id|no\.?|"
                           r"number|#)\s*[:#]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,}\b"),
       ("patient name", r"\b(?:Patient|Member|Enrollee|Patient name|Re)\s*:\s*(?:Mr\.|Mrs\.|Ms\.)?\s*"
                        r"(?!Diagnosis|Unknown|Not|None|N/A|Appeal|Request|Independent)[A-Z][a-z]+ [A-Z][a-z]+\b")]


def check_phi(body: str) -> list[dict]:
    v = []
    for name, rx in PHI:
        for m in re.finditer(rx, body):
            v.append({"rule": "E5", "msg": f"possible PHI ({name}): '{m.group(0)}'; replace with a bracketed "
                                           f"placeholder"})
    return v


SECTION_NAMES = {"opening_request": "an opening that names the requested service and asks for review",
                 "clinical_facts": "a summary of the patient's documented clinical facts",
                 "standard_argument": "an argument that a standard/criteria/evidence is met",
                 "denial_rebuttal": "a rebuttal of the plan's stated denial reason",
                 "closing_request": "a closing request that the denial be overturned and the service authorized"}


def check_sections(lp: LetterParse, body: str) -> list[dict]:
    v = []
    for k, desc in SECTION_NAMES.items():
        span = getattr(lp.sections, k)
        if not span or not quote_in(span, body):
            v.append({"rule": "E6", "msg": f"required section missing: {desc}"})
    return v


# ============================================================== the verifier
def formalize_case(case: dict) -> tuple[CaseFacts, dict]:
    cf = llm.parse("verify_case", CASE_SYS, f"CASE FILE:\n{case['case_file']}", CaseFacts, model=EXTRACT_MODEL,
                   effort="low")
    kept, dropped = [], []
    for f in cf.facts:  # requires R1: every typed fact is witnessed by a case-file span
        (kept if quote_in(f.quote, case["case_file"]) else dropped).append(f)
    cf.facts = kept
    return cf, {"n_facts": len(kept), "r1_dropped": [f.text for f in dropped],
                "r2_ok": bool(requested_from_case(case["case_file"]) or cf.requested_service)}


def _case_vars(cf: CaseFacts) -> str:
    rows = []
    for f in cf.facts:
        for q in f.quantities:
            rows.append(f"{q.var} {q.op} {q.value:g} {q.unit}")
        for o in f.orderings:
            rows.append(f"event {o.before} before event {o.after}")
    return "\n".join(dict.fromkeys(rows)) or "(none)"


def formalize_letter(case: dict, cf: CaseFacts, body: str) -> LetterParse:
    return llm.parse("verify_letter", LETTER_SYS,
                     f"CASE FILE:\n{case['case_file']}\n\nCASE VARIABLES (reuse these names):\n{_case_vars(cf)}"
                     f"\n\nLETTER:\n{body}", LetterParse, model=EXTRACT_MODEL, effort="low")


REQUEST_RX = re.compile(r"(?i)^(?:I|we)\s+(?:am\s+|are\s+)?(?:respectfully\s+|hereby\s+|therefore\s+)?"
                        r"(?:writing|request|ask|urge|appeal|submit|enclose|attach)|^please\b|^(?:attached|enclosed)\b")


def support_in(quote: str, case_file: str) -> bool:
    """A support span may be several verbatim pieces joined by an ellipsis, ';' or a line break."""
    parts = [p for p in re.split(r"\.\.\.|…|;|\n", quote or "") if len(_n(p)) >= 4]
    return bool(parts) and all(quote_in(p, case_file) for p in parts)


def check(case: dict, cf: CaseFacts, body: str, lp: LetterParse) -> list[dict]:
    """The deterministic checker: every ensures clause over the typed letter. Returns violations."""
    cfile = case["case_file"]
    with _Z3_LOCK:
        zc = build_case_z3(cf, case.get("age"))
        zc.derived()
    case_nums = numbers(cfile) | numbers(case.get("age", ""))
    v = []
    for c in lp.patient_claims:
        if c.conditional or not quote_in(c.text, body, 0.8):
            continue  # hedged claims assert nothing; a span not in the letter is an extractor error
        if c.kind == "denial" or REQUEST_RX.match(c.text.strip()):
            continue  # denial handled by E4; a request to the reviewer is not an assertion
        msgs = []
        if not c.support_quote or not support_in(c.support_quote, cfile):
            msgs.append("no case-file span states it" + (f" (proposed span not found: '{c.support_quote[:80]}')"
                                                         if c.support_quote else ""))
        with _Z3_LOCK:
            z = z3_check(zc, c)
        msgs += z
        stray = sorted(numbers(c.text) - case_nums)
        if stray and (not c.quantities or z):
            msgs.append("number(s) " + ", ".join(f"{x:g}" for x in stray) + " appear nowhere in the case file")
        q = qualifier_violations(c.text, cfile)
        if q:
            msgs.append("qualifier(s) not in the case file: " + ", ".join(q))
        if msgs:
            v.append({"rule": "E1", "claim": c.text, "msg": "; ".join(msgs)})
    v += check_citations(body, case["id"])
    v += check_requested(lp, body, cfile, cf)
    v += check_denial(lp, body, case.get("type", ""))
    v += check_phi(body)
    v += check_sections(lp, body)
    return v


def verify(case: dict, cf: CaseFacts, body: str) -> dict:
    lp = formalize_letter(case, cf, body)
    viol = check(case, cf, body, lp)
    return {"ok": not viol, "violations": viol, "n_claims": len(lp.patient_claims),
            "n_asserted": sum(not c.conditional for c in lp.patient_claims), "parse": lp.model_dump()}


# ============================================================== repair loop
REPAIR_SYS = (
    "You repair an insurance appeal letter so that it satisfies a formal specification checked by a verifier. "
    "The verifier found the violations listed below; each is a concrete counterexample. Return the MINIMUM set of "
    "edits that fixes every violation. Each edit replaces one verbatim span of the letter ('find', copied exactly, "
    "long enough to be unique) with new text ('replace'; '' deletes it). Nothing outside your edits changes.\n"
    "- Unsupported patient fact (E1): restate it exactly as the case file states it (same numbers, no added "
    "qualifiers), turn it into a bracketed request for the doctor (e.g. [Doctor: confirm duration of prior "
    "metformin trial]), or delete it. Never invent a patient fact, number, date or qualifier. Keep any [PMID:...] "
    "or [IMR:...] tag that is in the span.\n"
    "- Bad citation (E2): delete the identifier, and any sentence that depends only on it. Never add PMIDs or IMR "
    "ids.\n"
    "- Requested service / denial reason (E3/E4): name them exactly as the case file does.\n"
    "- PHI (E5): replace with a bracketed placeholder such as [PATIENT NAME].\n"
    "- Missing section (E6): put a short section in append_section, using only case-file facts and statements "
    "already in the letter; it is inserted before the closing.\n"
    "- Removed citation (E7): restore the identifier where it was.")


class EditOp(BaseModel):
    find: str = Field(description="verbatim span of the current letter")
    replace: str = Field(description="replacement text, '' to delete")


class RepairEdits(BaseModel):
    edits: list[EditOp]
    append_section: str = Field(description="text of a missing required section, '' if none is missing")


def apply_edits(body: str, ed: RepairEdits) -> tuple[str, int, int]:
    """Apply find/replace edits deterministically. Returns (new body, applied, failed)."""
    ok = bad = 0
    for e in ed.edits:
        if e.find and e.find in body:
            body = body.replace(e.find, e.replace, 1)
            ok += 1
        else:
            bad += 1
    if ed.append_section.strip():
        m = list(re.finditer(r"(?im)^\s*(sincerely|respectfully|thank you|regards)\b", body))
        at = m[-1].start() if m else len(body)
        body = body[:at].rstrip() + "\n\n" + ed.append_section.strip() + "\n\n" + body[at:].lstrip()
    body = re.sub(r"[ \t]+\n", "\n", re.sub(r"\n{3,}", "\n\n", body))
    return body, ok, bad


def apply_edits_dafny(body: str, ed: RepairEdits, protected=(), guard: bool = False) -> tuple[str, int, int]:
    """The same applier, compiled from the verified Dafny source verify/AppealEdits.dfy (proven frame: only the
    matched spans change; with guard=True, no protected citation is ever removed). Byte-identical to apply_edits
    on 314/314 logged repair rounds and 1,000/1,000 randomised inputs (scripts/course_dafny.py)."""
    import sys
    sys.path.insert(0, str(ROOT / "verify" / "py" / "AppealEdits-py"))
    import _dafny
    import AppealEdits as DA

    def ds(s):
        return _dafny.Seq(map(_dafny.CodePoint, s), isStr=True)
    E = _dafny.Seq([DA.Edit_Edit(ds(e.find), ds(e.replace)) for e in ed.edits])
    out, ok, bad, rej = DA.default__.ApplyRepair(ds(body), E, ds(ed.append_section),
                                                 _dafny.Seq([ds(p) for p in protected]), guard)
    return "".join(out.Elements), int(ok), int(bad) + int(rej)


def repair(case: dict, body: str, viol: list[dict]) -> tuple[str, dict]:
    vtxt = "\n".join(f"{i + 1}. [{x['rule']}] " + (f"claim \"{x['claim']}\": " if x.get("claim") else "") + x["msg"]
                     for i, x in enumerate(viol))
    ed = llm.parse("verify_repair", REPAIR_SYS, f"CASE FILE:\n{case['case_file']}\n\nDENIAL TYPE: "
                   f"{case.get('type', '')}\n\nVIOLATIONS:\n{vtxt}\n\nLETTER:\n{body}", RepairEdits,
                   model=REPAIR_MODEL, effort="low")
    import os
    new, ok, bad = (apply_edits_dafny if os.environ.get("APPEALIO_DAFNY_APPLIER") else apply_edits)(body, ed)
    return new, {"edits_applied": ok, "edits_failed": bad, "appended": bool(ed.append_section.strip())}


def frame_violations(orig: str, body: str, flagged: set[str]) -> list[dict]:
    """E7 (the repair's frame condition, Dafny's 'modifies'): a repair may remove only citations the verifier
    flagged; every other PMID / IMR id of the original letter must still be cited."""
    keep = (set(PMID_RX.findall(orig)) | set(IMR_RX.findall(orig))) - flagged
    gone = sorted(x for x in keep if x not in body)
    return [{"rule": "E7", "msg": f"repair removed the valid citation {x}; restore it where it was"} for x in gone]


def repair_loop(case: dict, cf: CaseFacts, body: str, k: int = 3) -> list[dict]:
    """draft -> verify -> (counterexamples -> repair -> re-verify) up to k repair rounds.
    Returns one record per round (round 0 = the original letter)."""
    rounds, orig, flagged, info = [], body, set(), {}
    for r in range(k + 1):
        res = verify(case, cf, body)
        viol = res["violations"]
        flagged |= {x for v in viol if v["rule"] == "E2" for x in re.findall(r"\d{5,9}|[A-Z]{2}\d{2}-\d+", v["msg"])}
        viol = viol + frame_violations(orig, body, flagged)
        rounds.append({"round": r, "body": body, "ok": not viol, "violations": viol, "n_claims": res["n_claims"],
                       "n_asserted": res["n_asserted"], **info})
        if not viol or r == k:
            break
        body, info = repair(case, body, viol)
    return rounds
