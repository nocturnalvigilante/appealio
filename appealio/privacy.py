"""Local PHI scrubbing, run BEFORE any text is sent to the OpenAI API.

Denial letters contain names, member IDs, dates of birth and addresses that
the appeal does not need. This layer runs on the user's machine:
  1. regex rules for structured identifiers (email, SSN incl. masked, phone,
     dates, labelled and unlabelled IDs, street and PO box addresses, ZIP);
  2. name detection in letter positions (salutation, "Patient:", "Dr.", titles),
     allowing middle initials and suffixes;
  3. a local NER model (spaCy en_core_web_sm, PERSON entities) for names in free text;
  4. propagation: every token of a detected name is removed everywhere else.
Age and sex are kept because they are clinically relevant.
(v1, the first version, lacked middle initials, propagation, masked SSNs, ISO
dates and unlabelled IDs. v3 fixes three v2 bugs found by the photo-intake evaluation:
field labels matched case-sensitively ("Patient name:"), a following label captured as a
name ("Patient: Diagnosis:" -> "Patient: [NAME]:"), and single-token NER "persons" that are
brand drug names ("Ozempic (semaglutide)"). See REPORT.md, privacy experiment.)
"""
import re

RULES = [
    ("EMAIL", r"[\w.+-]+@[\w-]+\.[\w.]+"),
    ("SSN", r"\b(?:\d{3}|[X*]{3})-(?:\d{2}|[X*]{2})-\d{4}\b"),
    ("PHONE", r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    ("DATE", r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{4})\b"),
    ("ID", r"\b(?i:member|subscriber|policy|claim|group|case|reference|ref|mrn|medical record|account|authorization|auth)\s*(?i:id|no\.?|number|#)?\s*[:#]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,}\b"),
    ("ID", r"\b(?=[A-Z0-9-]*\d{4})(?=[A-Z0-9-]*[A-Z])[A-Z0-9]{1,6}-[A-Z0-9-]{4,}\b"),  # unlabelled e.g. CLM-2026-04567
    ("ID", r"\b[A-Z]{1,4}\d{6,}\b"),                                                  # e.g. W123456789
    ("ADDRESS", r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-z]+\s){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Way|Ct|Court|Pl|Place|Pkwy|Parkway|Ter|Terrace|Cir|Circle)\b\.?(?:,?\s*(?:Apt|Suite|Unit|#)\s*\w+)?"),
    ("ADDRESS", r"\bP\.?\s?O\.?\s+Box\s+\d+\b"),
    ("ZIP", r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"),
]
_W = r"[A-Z][a-zA-Z'\-]+"
_NAME = rf"{_W}(?:\s+[A-Z]\.)?(?:\s+{_W}){{0,2}}(?:,?\s+(?:MD|DO|NP|PA-C|Jr\.|Sr\.|III|II))?"
FIELDS = (r"Dear|Patient|Member|Name|Patient Name|Member Name|Enrollee|Subscriber|Insured|Beneficiary|"
          r"Mr\.|Mrs\.|Ms\.|Miss|Dr\.|Doctor|Physician|Provider|Prescriber|Requesting provider|Treating physician|"
          r"Sincerely,?|Regards,?|cc:?|To:|Attn:?|Decision for|Appeal for|on behalf of")
# Words that follow a field label but are themselves labels or clinical headings, never names.
LABELS = (r"Diagnosis|Age|Sex|Gender|DOB|Date|Birth|Requested|Request|Service|Services|Treatment|Denial|Reason|"
          r"Information|Details|Summary|History|Name|Plan|Member|Patient|Address|Phone|Email|ID|Number|Claim|"
          r"Policy|Group|Condition|Medication|Drug|Procedure|Status|Type|Category|Code|Note|Notes|Unknown|None|N/A")
NAME = re.compile(rf"(\b(?i:{FIELDS})\s*:?\s+(?:(?:Mr|Mrs|Ms|Miss|Dr)\.\s+)?)(?!(?i:{LABELS})\b)({_NAME})")
TITLE_SUFFIX = re.compile(rf"\b({_NAME}),\s+(?:MD|DO|NP|PA-C)\b")
STOP = {"The", "This", "Your", "Our", "We", "Health", "Plan", "Medical", "Review", "Department", "Care",
        "Member", "Services", "Patient", "Dear", "Doctor", "Provider", "Independent", "California", "Managed",
        "MD", "DO", "NP", "Jr", "Sr", "II", "III", "Insurance", "Company", "Group", "Appeals", "Unit"}


_nlp = None


def _persons(text: str) -> list[str]:
    global _nlp
    try:
        if _nlp is None:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        out = []
        for e in _nlp(text).ents:
            if e.label_ != "PERSON" or re.search(r"\d|\[", e.text):
                continue
            after = text[e.end_char:e.end_char + 40]
            # a single capitalized token followed by a parenthesised lower-case word is a brand drug
            # name with its generic ("Ozempic (semaglutide)"), not a person
            if len(e.text.split()) == 1 and re.match(r"\s*\([a-z][a-z\- ]+\)", after):
                continue
            out.append(e.text)
        return out
    except Exception:  # spaCy not installed: regex layers still run
        return []


_GENERIC = re.compile(r"(?i)\b\w+(?:mab|nib|tide|tinib|zumab|ximab|umab|vir|pril|sartan|statin|olol|azole|"
                      r"mycin|cillin|parin|semide|gliptin|gliflozin|prazole|oxetine|azepam|apine|idone|"
                      r"triptan|lukast|tropin|glutide|patide)\b")


def _drug_names(text: str) -> set[str]:
    """Words used as drug names: 'Brand (generic)' or 'generic (Brand)' pairs, and generic-suffix words.
    Never treated as person names (v2 deleted 'Wegovy (semaglutide)' -> '[NAME] (semaglutide)')."""
    out = {m.group(0).lower() for m in _GENERIC.finditer(text)}
    for a, b in re.findall(r"\b([A-Za-z][\w\-]+)\s*\(([A-Za-z][\w\- ]+)\)", text):
        if _GENERIC.search(a) or _GENERIC.search(b) or b.islower():
            out |= {a.lower(), b.lower()}
    return out


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Return (scrubbed text, count of each identifier type removed)."""
    counts: dict[str, int] = {}

    def bump(tag, n):
        if n:
            counts[tag] = counts.get(tag, 0) + n
    for tag, pat in RULES:
        text, n = re.subn(pat, f"[{tag}]", text)
        bump(tag, n)
    drugs = _drug_names(text)
    names = ([m.group(2) for m in NAME.finditer(text)] + [m.group(1) for m in TITLE_SUFFIX.finditer(text)]
             + [p for p in _persons(text) if p.lower() not in drugs])
    tokens = {t.strip(".,") for nm in names for t in nm.split()
              if len(t.strip(".,")) >= 2 and t.strip(".,") not in STOP and t.strip(".,").lower() not in drugs
              and not re.fullmatch(r"[A-Z]\.?", t)}
    text, n = NAME.subn(lambda m: m.group(1) + "[NAME]", text)
    bump("NAME", n)
    for tok in sorted(tokens, key=len, reverse=True):  # propagate: remove the name's tokens everywhere
        text, n = re.subn(rf"\b{re.escape(tok)}\b", "[NAME]", text)
        bump("NAME", n)
    text = re.sub(r"\[NAME\](?:\s+[A-Z]\.)?(?:\s*\[NAME\])+", "[NAME]", text)
    return text, counts
