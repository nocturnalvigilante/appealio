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
dates and unlabelled IDs; see REPORT.md, privacy experiment.)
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
NAME = re.compile(rf"(\b(?:{FIELDS})\s*:?\s+(?:(?:Mr|Mrs|Ms|Miss|Dr)\.\s+)?)({_NAME})")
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
        return [e.text for e in _nlp(text).ents if e.label_ == "PERSON" and not re.search(r"\d|\[", e.text)]
    except Exception:  # spaCy not installed: regex layers still run
        return []


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Return (scrubbed text, count of each identifier type removed)."""
    counts: dict[str, int] = {}

    def bump(tag, n):
        if n:
            counts[tag] = counts.get(tag, 0) + n
    for tag, pat in RULES:
        text, n = re.subn(pat, f"[{tag}]", text)
        bump(tag, n)
    names = ([m.group(2) for m in NAME.finditer(text)] + [m.group(1) for m in TITLE_SUFFIX.finditer(text)]
             + _persons(text))
    tokens = {t.strip(".,") for nm in names for t in nm.split()
              if len(t.strip(".,")) >= 2 and t.strip(".,") not in STOP and not re.fullmatch(r"[A-Z]\.?", t)}
    text, n = NAME.subn(lambda m: m.group(1) + "[NAME]", text)
    bump("NAME", n)
    for tok in sorted(tokens, key=len, reverse=True):  # propagate: remove the name's tokens everywhere
        text, n = re.subn(rf"\b{re.escape(tok)}\b", "[NAME]", text)
        bump("NAME", n)
    text = re.sub(r"\[NAME\](?:\s+[A-Z]\.)?(?:\s*\[NAME\])+", "[NAME]", text)
    return text, counts
