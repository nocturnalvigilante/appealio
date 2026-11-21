"""Language-aware local PHI scrubbing (mitigation from LANGUAGE_EQUITY.md; privacy.py is unchanged).

The production scrubber (privacy.py) was built for English. On Spanish, Chinese, Vietnamese and Tagalog
text it fails in both directions:
  * over-scrubbing: the English spaCy NER tags ordinary words as PERSON ("rodilla derecha", Vietnamese
    "phải" = right, "không" = not), and propagation then deletes them everywhere, destroying clinical
    facts (including negations) before the text reaches intake and triage;
  * under-scrubbing: names written in Chinese characters, dates written as "18 de abril de 1952",
    "1952年4月18日" or "ngày 18 tháng 4 năm 1952", Chinese addresses, and IDs behind non-English labels
    ("ID de miembro: BH-447-991-02") pass through.

scrub(text) routes English text to privacy.scrub unchanged. For other languages it runs the language-
independent regex rules of privacy.py, adds localized date / label / address / name rules, and does NOT
run the English NER. It runs locally, before any text is sent to an API.
v1 was tested on synthetic letters 3-22; v2 (marked below) was revised after that test and is scored on unseen
letters 23-39 (LANGUAGE_EQUITY.md).
"""
import re

from . import privacy
from .language import detect

_MONTHS = (r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre|"
           r"Enero|Pebrero|Marso|Abril|Mayo|Hunyo|Hulyo|Agosto|Setyembre|Oktubre|Nobyembre|Disyembre|"
           r"January|February|March|April|May|June|July|August|September|October|November|December")
_HYPHEN_ID = r"(?<![A-Za-z0-9-])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+(?![A-Za-z0-9-])"
LOCAL_RULES = [
    ("DATE", rf"\b\d{{1,2}}\s+(?:de\s+)?(?i:{_MONTHS})(?:\s+(?:de|del)?\s*|,?\s*)\d{{4}}\b"),   # 18 de abril de 1952
    ("DATE", rf"\b(?i:{_MONTHS})\s+\d{{1,2}},?\s+\d{{4}}\b"),                                      # Abril 18, 1952
    ("DATE", r"(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}(?:\s*(?:năm|,)\s*\d{4})?"),                 # ngày 18 tháng 4 năm 1952
    ("DATE", r"\d{4}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?"),                                  # 1952年4月18日
    ("ID", _HYPHEN_ID),
    ("ID", r"(?<![A-Za-z0-9])[A-Z]{1,4}\d{6,}(?![A-Za-z0-9])"),             # CLM00074281 next to CJK text
    ("ID", r"\b(?i:n[úu]mero|n\.?º|id|c[óo]digo|reclamo|reclamaci[óo]n|miembro|afiliado|p[óo]liza|"
           r"mã số|số|hội viên|thành viên|hồ sơ|yêu cầu bồi thường|numero|miyembro|claim)\s*(?:de\s+\w+\s*)?[:#：]?\s*"
           r"(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{4,}"),
    ("ID", r"(?:会员|成员|保单|理赔|索赔|申请|病历|参考|案件)[^\s：:]{0,4}[：:]\s*[A-Za-z0-9-]{5,}"),
    ("ADDRESS", r"[一-鿿]{0,10}(?:州|市)[一-鿿0-9A-Za-z·]{0,25}?(?:街|路|大道|巷|道)[一-鿿0-9A-Za-z]{0,6}?\d+\s*号"
                r"(?:[，,\s]*[0-9A-Za-z]+\s*(?:室|单元|号房|公寓))?(?:[，,\s]*邮编[：:]?\s*\d{5})?"),
    ("ZIP", r"邮编[：:]?\s*\d{5}"),
    ("ADDRESS", r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-z]+\s){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Ln|Way|Ct|Pl)\b\.?"),
]
# Latin-script titles and field labels (Spanish, Vietnamese, Tagalog) after which a capitalized name follows
_TITLES = (r"Sr\.|Sra\.|Srta\.|Dr\.|Dra\.|Don|Doña|Estimad[oa]|Paciente|Nombre|Miembro|Afiliad[oa]|Atentamente,?|"
           r"Ông|Bà|Anh|Chị|Bác sĩ|BS\.|Kính gửi|Họ tên|Họ và tên|Bệnh nhân|Thành viên|Người bệnh|"
           r"G\.|Gng\.|Bb\.|Ginoong|Ginang|Mahal na|Pangalan|Pasyente|Miyembro|Doktor|Dr|Patient|Member|Name|Dear")
_LATIN_NAME = re.compile(rf"(?<!\w)(?i:{_TITLES})\s*[:：]?\s+((?:\S+\s+){{0,4}}\S+)")
# any field label followed by "First [M.] Last" (e.g. "para: Harold T. Emerson", "Hội viên: Margaret L. Haines")
_COLON_NAME = re.compile(r"[:：]\s*([A-ZÀ-Ỹ][a-zà-ỹ'\-]+(?:\s+[A-Z]\.)?(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ'\-]+){1,2})(?=\s|,|$)")
# v2 (after the first held-out test): "Last, First M." after a label, and a name alone on its own line
_COLON_LASTFIRST = re.compile(r"[:：]\s*([A-ZÀ-Ỹ][a-zà-ỹ'\-]+,\s+[A-ZÀ-Ỹ][a-zà-ỹ'\-]+(?:\s+[A-Z]\.)?)")
_LINE_NAME = re.compile(r"(?m)^\s*([A-ZÀ-Ỹ][a-zà-ỹ'\-]+(?:\s+[A-Z]\.)?\s+[A-ZÀ-Ỹ][a-zà-ỹ'\-]+)(?:,\s*(?:MD|DO|NP))?\s*$")
_TITLE_WORDS = {"bác", "sĩ", "bs", "ông", "bà", "anh", "chị", "ginang", "ginoong", "gng", "g", "bb", "dr", "dra", "sr",
                "sra", "srta", "don", "doña", "doktor", "na", "mahal", "kay", "si"}
# Chinese: transliterated names use a middle dot; labelled names; names before an honorific
_ZH_DOT = re.compile(r"[一-鿿]{1,6}(?:\s*[·•・]\s*[A-Z一-鿿]{1,6}\.?){1,3}")
_ZH_LABEL = re.compile(r"(?:姓名|患者姓名|会员姓名|患者|会员|病人|医生|主治医生|主治医师|医师|致|亲爱的)[：:\s]\s*([一-鿿·]{2,4})")
_ZH_DEAR = re.compile(r"(?:尊敬的|亲爱的|致)([一-鿿]{2,4}?)(?=先生|女士|小姐|医生|[：:，,])")  # v2
_ZH_HON = re.compile(r"(?:^|[，,。：:\s（(])([一-鿿]{2,4})(?=(?:医生|医师|先生|女士|小姐|大夫))")
_ZH_NOT_NAME = re.compile(r"[的了是在有和与或及为这那我你他她它们不没就都也要会能请您]")


def _latin_tokens(cap: str) -> list[str]:
    out = []
    for t in cap.split():
        t2 = t.strip(".,;:()")
        if t2.lower() in _TITLE_WORDS:  # v2: chained titles ("Bác sĩ: Bác sĩ Henry", "Mahal na Ginang Warren")
            continue
        if re.fullmatch(r"[A-ZÀ-Ỹ]\.?", t2):  # middle initial
            continue
        if not t2 or not t2[0].isupper() or any(ch.isdigit() for ch in t2):
            break
        if t2 in privacy.STOP or len(t2) < 2:
            break
        out.append(t2)
        if t.endswith((",", ".", ";", ":")) and not re.fullmatch(r"[A-Z]\.", t):
            break
    return out


def _names(text: str) -> set[str]:
    names: set[str] = set()
    for rx in (_LATIN_NAME, _COLON_NAME, _COLON_LASTFIRST, _LINE_NAME):
        for m in rx.finditer(text):
            names |= set(_latin_tokens(m.group(1)))
    for m in _ZH_DOT.finditer(text):
        names.add(m.group(0))
        names |= {p.strip(" .") for p in re.split(r"[·•・]", m.group(0)) if len(p.strip(" .")) >= 2}
    for rx in (_ZH_LABEL, _ZH_HON, _ZH_DEAR):
        for m in rx.finditer(text):
            if not _ZH_NOT_NAME.search(m.group(1)):
                names.add(m.group(1))
    return names


def _local_pass(text: str, names: set[str], bump, rules) -> str:
    for tag, pat in rules:
        if pat == _HYPHEN_ID:  # unlabelled hyphenated IDs: need 5+ digits (not COVID-19)
            hits = [m for m in re.finditer(pat, text) if len(re.findall(r"\d", m.group(0))) >= 5]
            for m in reversed(hits):
                text = text[:m.start()] + "[ID]" + text[m.end():]
            n = len(hits)
        else:
            text, n = re.subn(pat, f"[{tag}]", text)
        bump(tag, n)
    for nm in sorted(names, key=len, reverse=True):
        if re.search(r"[\u4e00-\u9fff]", nm):
            text, n = re.subn(re.escape(nm), "[NAME]", text)
        else:
            text, n = re.subn(rf"(?<!\w){re.escape(nm)}(?!\w)", "[NAME]", text)
        bump("NAME", n)
    return re.sub(r"\[NAME\](?:\s*[·•・]?\s*[A-Z]\.?)?(?:\s*[·•・]?\s*\[NAME\])+", "[NAME]", text)


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """English text: privacy.scrub unchanged, then the localized rules as an extra pass (mixed-language
    letters). Other languages: language-independent regex rules + localized rules, no English NER."""
    en = detect(text) == "en"
    names = set() if en else _names(text)  # found by context, before the ID/date rules consume it
    if en:
        text, counts = privacy.scrub(text)
        rules = LOCAL_RULES
    else:
        counts, rules = {}, privacy.RULES + LOCAL_RULES

    def bump(tag, n):
        if n:
            counts[tag] = counts.get(tag, 0) + n
    return _local_pass(text, names, bump, rules), counts
