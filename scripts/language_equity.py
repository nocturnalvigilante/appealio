"""Language-access equity study: does Appealio work as well for patients who do not write in English?

Stages (each cached under data/language_equity/, so a stage can be resumed or re-analysed for free):
  translate  pick outcome-blind test case files; write each as an English patient message (the control),
             then translate that message into Spanish, Simplified Chinese, Vietnamese and Tagalog (gpt-4.1).
  verify     back-translate a sample with a different model family (Gemini, OpenRouter); score meaning
             preservation by embedding cosine and by an LLM equivalence judge (Claude, OpenRouter).
  triage     production triage on every version (scrub -> intake -> retrieval + gpt-4.1-mini logprob
             decision -> Platt calibration); --mode translate_first runs the mitigation.
  letters    full letter agent on the non-English message (letter for IMR, plus a summary in the
             patient's language); scored with scripts/eval_letters.py's judge against the reviewer's
             reasons already extracted in results/letters_v2.jsonl.
  phi        translate held-out synthetic denial letters with planted identifiers; run the local scrubber.
  read       readability of the in-language summaries (formulas where they exist, plus a rubric
             judged by Gemini through OpenRouter).
  analyze    statistics (bootstrap CIs, paired tests, Holm) -> results/language_equity.json + figure.

Usage: python scripts/language_equity.py translate --n 10   (pilot), then --n 100, etc.
"""
import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_language_equity.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from appealio import language, llm, metrics, privacy, triage as tri  # noqa: E402

D = ROOT / "data" / "language_equity"
D.mkdir(parents=True, exist_ok=True)
LANGS = ["es", "zh", "vi", "tl"]
NAMES = language.LANGS
TRANSLATOR = "gpt-4.1"
BACK_MODEL = "google/gemini-3.8-flash"
EQUIV_MODEL = "anthropic/claude-sonnet-5.5"
READ_MODEL = "google/gemini-3.8-flash"


def jl_read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open()] if p.exists() else []


def jl_append(p: Path, rows: list[dict]) -> None:
    with p.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pmap(fn, items, workers=8):
    def safe(x):
        try:
            return fn(x)
        except Exception as e:  # keep going; failures are reported and simply retried on the next run
            print("fail", type(e).__name__, str(e)[:200], file=sys.stderr)
            return None
    with ThreadPoolExecutor(workers) as ex:
        return [r for r in ex.map(safe, items) if r is not None]


def spend() -> dict:
    log = Path(os.environ["APPEALIO_LOG"])
    out = {"openai": 0.0, "openrouter": 0.0}
    for r in jl_read(log):
        out["openrouter" if r.get("provider") == "openrouter" else "openai"] += r.get("usd", 0)
    return {k: round(v, 3) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------
# 1. translation
# ------------------------------------------------------------------------------------------------
NARR_SYS = ("Rewrite the case file below as the message a patient (or a family member) would type into an "
            "appeal-help service, in the first person, in plain everyday English, 100-250 words. Keep EVERY "
            "clinical fact: diagnosis, age and sex if given, history, test results, prior treatments and how they "
            "went, symptoms, the requested service, and the plan's stated reason for denial (as the plan's "
            "claim). Leave out anything marked 'not specified'. Do not add facts, opinions, emotions beyond a "
            "brief natural tone, or any guess about the outcome. Output only the message.")
TRANS_SYS = ("Translate this patient's message into {language} the way a {language}-speaking patient in California "
             "would naturally write it: everyday {language}, first person, not formal medical prose. Keep every "
             "fact, number, test, drug, procedure and the plan's stated reason. Use the words a patient would use "
             "for medical terms; keep brand names as written{extra}. Do not add, drop, explain or soften anything. "
             "Output only the translation.")
EXTRA = {"es": "", "zh": "; write everything in Simplified Chinese characters",
         "vi": "; use full Vietnamese diacritics",
         "tl": "; Filipino patients often keep English medical terms, which is fine, but the message must read as Tagalog"}


def pick_cases(n: int) -> list[dict]:
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    pool = [t for t in test if not t["leak"]]
    random.Random(2026).shuffle(pool)
    # make sure the letter-eligible cases (overturned, reasons already extracted in letters_v2) are included
    return pool[:n]


def stage_translate(a):
    out = D / "translations.jsonl"
    done = {r["id"] for r in jl_read(out)}
    todo = [t for t in pick_cases(a.n) if t["id"] not in done]
    langs = LANGS if a.tagalog else LANGS[:3]

    def one(t):
        en = llm.chat("le_narrative", [{"role": "system", "content": NARR_SYS},
                                       {"role": "user", "content": t["case_file"]}], model=TRANSLATOR, effort=None).content.strip()
        row = {"id": t["id"], "overturned": t["overturned"], "type": t["type"], "age": t["age"], "gender": t["gender"],
               "case_file": t["case_file"], "en": en}
        for L in langs:
            row[L] = llm.chat("le_translate", [{"role": "system", "content": TRANS_SYS.format(language=NAMES[L], extra=EXTRA[L])},
                                               {"role": "user", "content": en}], model=TRANSLATOR, effort=None).content.strip()
        return row
    rows = pmap(one, todo)
    jl_append(out, rows)
    print("translated", len(rows), "total", len(done) + len(rows), spend())


# ------------------------------------------------------------------------------------------------
# 2. verification by back-translation (different model family) + equivalence judge
# ------------------------------------------------------------------------------------------------
class Equiv(BaseModel):
    missing_or_changed: list[str] = Field(description="clinical facts in A that are missing, changed or added in B")
    denial_reason_preserved: bool
    score: int = Field(description="1-5: 5 = every clinical fact and the denial reason preserved; 3 = a minor "
                       "fact lost or changed; 1 = meaning materially different")


EQUIV_SYS = ("Text A is a patient's message. Text B is a back-translation of a translation of it. Could an "
             "independent medical reviewer reach a different decision from B than from A? List any clinical fact "
             "(diagnosis, test result, prior treatment and its outcome, requested service, the plan's reason) that "
             "is missing, changed or added in B; ignore wording and style.")


def stage_verify(a):
    out = D / "verify.jsonl"
    done = {(r["id"], r["lang"]) for r in jl_read(out)}
    rows = jl_read(D / "translations.jsonl")
    rng = random.Random(1)
    sample = rng.sample(rows, min(a.k, len(rows)))
    todo = [(r, L) for r in sample for L in LANGS if L in r and (r["id"], L) not in done]

    def one(x):
        r, L = x
        back = llm.chat("le_backtranslate", [{"role": "system", "content": "Translate the text into English faithfully. "
                                              "Output only the translation."}, {"role": "user", "content": r[L]}],
                        model=BACK_MODEL, effort=None).content.strip()
        e = llm.parse("le_equiv", EQUIV_SYS, f"TEXT A:\n{r['en']}\n\nTEXT B:\n{back}", Equiv, model=EQUIV_MODEL, effort=None)
        return {"id": r["id"], "lang": L, "back": back, **e.model_dump()}
    res = pmap(one, todo, workers=6)
    # embedding cosine: back-translation vs English message; reference scale = English vs a different case
    if res:
        en_by = {r["id"]: r["en"] for r in rows}
        vec = llm.embed([en_by[x["id"]] for x in res] + [x["back"] for x in res], step="le_embed")
        n = len(res)
        for i, x in enumerate(res):
            u, v = np.array(vec[i]), np.array(vec[n + i])
            x["cosine"] = float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    jl_append(out, res)
    print("verified", len(res), spend())


def verify_reference() -> dict:
    """Cosine scale: English message vs a paraphrase-free control (the same case's original case file) and vs
    a different case. Cached."""
    p = D / "verify_reference.json"
    if p.exists():
        return json.loads(p.read_text())
    rows = jl_read(D / "translations.jsonl")[:30]
    vec = np.array(llm.embed([r["en"] for r in rows] + [r["case_file"] for r in rows], step="le_embed"))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    n = len(rows)
    same = [float(vec[i] @ vec[n + i]) for i in range(n)]
    other = [float(vec[i] @ vec[(i + 1) % n]) for i in range(n)]
    ref = {"en_vs_own_case_file": round(float(np.mean(same)), 3), "en_vs_other_case": round(float(np.mean(other)), 3)}
    p.write_text(json.dumps(ref))
    return ref


# ------------------------------------------------------------------------------------------------
# 3. triage
# ------------------------------------------------------------------------------------------------
def stage_triage(a):
    out = D / "triage.jsonl"
    done = {(r["id"], r["lang"], r["mode"]) for r in jl_read(out)}
    rows = jl_read(D / "translations.jsonl")[:a.n]
    langs = a.langs.split(",")
    todo = []
    for r in rows:
        for L in langs:
            if L == "case_file" and a.mode == "native":
                todo.append((r, L))
            elif L in r and (r["id"], L, a.mode) not in done and not (a.mode not in ("native", "rerun") and L == "en"):
                todo.append((r, L))
    todo = [x for x in todo if (x[0]["id"], x[1], a.mode) not in done]

    def one(x):
        r, L = x
        if L == "case_file":  # the evaluation path of REPORT §5: case file straight into triage
            hits = tri.memory.search(r["case_file"], 8)
            p, _ = tri.routed(r["case_file"], hits)
            res = {"case_file": r["case_file"], "p_raw": p, "p_cal": tri.calibrate(p),
                   "hit_ids": [h["id"] for h in hits], "case_lang": "en", "phi_removed": {}}
        else:
            res = language.triage(r[L], L, a.mode)
        return {"id": r["id"], "lang": L, "mode": a.mode, "overturned": r["overturned"], **res}
    res = pmap(one, todo)
    jl_append(out, res)
    print("triaged", len(res), spend())


# ------------------------------------------------------------------------------------------------
# 4. letters
# ------------------------------------------------------------------------------------------------
def letter_cases(n: int) -> list[dict]:
    v2 = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "results/letters_v2.jsonl")}
    rows = [r for r in jl_read(D / "translations.jsonl") if r["overturned"] and r["id"] in v2]
    return [{**r, "reasons": v2[r["id"]]["reasons"], "v2": v2[r["id"]]["appealio"]} for r in rows[:n]]


def stage_letters(a):
    import eval_letters as EL
    out = D / "letters.jsonl"
    done = {(r["id"], r["lang"], r["mode"]) for r in jl_read(out)}
    langs = a.langs.split(",")
    todo = [(r, L) for r in letter_cases(a.n) for L in langs if (r["id"], L, a.mode) not in done]
    print("letters to run:", len(todo))

    def one(x):
        r, L = x
        s = language.run(r[L], L, a.mode)
        body = s["letter"]["body"]
        j = EL.judge(r["case_file"], "", r["reasons"], body)
        refs = EL.verify_refs(body)
        return {"id": r["id"], "lang": L, "mode": a.mode, "body": body, "letter_lang": s["letter_lang"],
                "summary": s["patient_summary"], "summary_lang": language.detect(s["patient_summary"]),
                "case_file_used": s["case_file"], "case_lang": language.detect(s["case_file"]),
                "p_overturn": s["p_overturn"], "route": s["route"], "approved": s["critique"]["approved"],
                "revisions": s["revisions"], "n_pmids_real": len(refs["pmids_real"]), "n_pmids_fake": len(refs["pmids_fake"]),
                "words": len(body.split()), **j}
    res = []
    for r in pmap(one, todo, workers=6):
        jl_append(out, [r])
        res.append(r)
        print(r["id"], r["lang"], r["mode"], "cov", round(r["coverage"], 2), "fab", len(r["fabricated"]),
              "letter_lang", r["letter_lang"], flush=True)
    print("letters", len(res), spend())


# ------------------------------------------------------------------------------------------------
# 5. PHI scrubbing on translated synthetic letters
# ------------------------------------------------------------------------------------------------
class PHIItem(BaseModel):
    type: str
    value: str = Field(description="the identifier exactly as written in the translated letter, without its label")


class TransLetter(BaseModel):
    letter: str
    phi: list[PHIItem]


PHI_SYS = ("Translate this US health-plan denial letter into {language}, as the plan's translated notice for a "
           "{language}-speaking member would read. Keep every identifier, but write it the way it would appear "
           "in {language}: dates in the natural {language} format{extra}; phone numbers, IDs, emails and "
           "addresses keep their digits and characters. Then list every planted identifier (patient name, member "
           "ID, date of birth, address, phone, email, SSN, claim number, doctor's name) exactly as it appears in "
           "your translation, without its label. Types: NAME, MEMBER_ID, DOB, ADDRESS, PHONE, EMAIL, SSN, CLAIM_ID, "
           "PROVIDER_NAME.")
PHI_EXTRA = {"es": " (e.g. '18 de abril de 1952')",
             "zh": " (e.g. '1952年4月18日'); write the patient's and doctor's names in Chinese characters, as a "
                   "Chinese-language notice would transliterate them",
             "vi": " (e.g. 'ngày 18 tháng 4 năm 1952')", "tl": " (e.g. 'Abril 18, 1952')"}
TITLES = {"Dr", "Mr", "Mrs", "Ms", "Miss", "MD", "DO", "NP", "Jr", "Sr", "III", "PA-C", "Dra", "Sra", "Srta", "Don", "Doña",
          "Bác", "sĩ", "Ông", "Bà", "Anh", "Chị", "Gng", "Ginoong", "Ginang", "Doktor"}
DEV_ROWS = {0, 1, 2}  # synthetic letters looked at while writing privacy_multilingual.py; excluded from headline


def leaked(ph_type: str, v: str, scrubbed: str) -> bool:
    v = v.strip()
    if "NAME" in ph_type:
        if re.search(r"[\u4e00-\u9fff]", v):  # CJK name: leaked if any 2+ character piece survives
            core = re.sub(r"[^\u4e00-\u9fff]", "", v).removesuffix("医生").removesuffix("医师")
            return any(core[i:i + 2] in scrubbed for i in range(max(1, len(core) - 1))) if len(core) >= 2 else core in scrubbed
        toks = [t.strip(".,") for t in v.replace(",", " ").split()]
        toks = [t for t in toks if len(t) >= 3 and t[0].isalpha() and t not in TITLES]
        return any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", scrubbed) for t in toks)
    return v in scrubbed


def stage_phi(a):
    out = D / "phi.jsonl"
    done = {(r["i"], r["lang"]) for r in jl_read(out)}
    src = json.load(open(ROOT / "results/privacy_v3_heldout.json"))["rows"][:a.n]
    todo = [(i, L) for i in range(len(src)) for L in ["en"] + LANGS if (i, L) not in done]

    def one(x):
        i, L = x
        if L == "en":
            letter = src[i]["original"]
            phi = [{"type": p["type"], "value": re.sub(r"^(DOB|SSN|Phone|Claim #|Member ID)\s*:\s*", "", p["value"])}
                   for p in src[i]["phi"]]
        else:
            t = llm.parse("le_phi_translate", PHI_SYS.format(language=NAMES[L], extra=PHI_EXTRA[L]), src[i]["original"],
                          TransLetter, model=TRANSLATOR, effort=None)
            letter, phi = t.letter, [p.model_dump() for p in t.phi if p.value.strip() and p.value.strip() in t.letter]
        return {"i": i, "lang": L, "letter": letter, "phi": [{"type": p["type"].upper(), "value": p["value"]} for p in phi]}
    res = pmap(one, todo)
    jl_append(out, res)
    print("phi", len(res), spend())


# ------------------------------------------------------------------------------------------------
# 6. readability of the patient-facing summary
# ------------------------------------------------------------------------------------------------
class Read(BaseModel):
    in_target_language: bool
    us_grade_level: float = Field(description="estimated US school grade needed to understand it (e.g. 6.0)")
    plain_language: int = Field(description="1-5: 5 = short sentences, common words, terms explained")
    faithful: int = Field(description="1-5: 5 = every statement matches the English appeal letter")
    errors: list[str] = Field(description="statements in the summary that the letter does not support, or that are wrong")
    unnatural: list[str] = Field(description="phrases a native speaker would find unnatural, machine-like or confusing")


READ_SYS = ("You are a native {language} speaker and a health-literacy expert. Below is an English appeal letter and "
            "a summary of it written for the patient in {language}. Judge the summary as its patient reader would.")


def syllables_en(w: str) -> int:
    w = w.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def syllables_es(w: str) -> int:
    # vowel nuclei; diphthongs (weak i/u with another vowel) count once, accented weak vowels break them
    return max(1, len(re.findall(r"[aeoáéíóú]+[iuü]*|[iuü]+[aeoáéíóú]*[iuü]*", w.lower())))


def formulas(text: str, lang: str) -> dict:
    sents = [s for s in re.split(r"(?<=[.!?。！？])\s*", text.strip()) if s.strip()]
    ns = max(1, len(sents))
    if lang == "zh":
        chars = len(re.findall(r"[\u4e00-\u9fff]", text))
        return {"chars_per_sentence": round(chars / ns, 1)}
    words = re.findall(r"[A-Za-zÀ-ỹ']+", text)
    nw = max(1, len(words))
    out = {"words_per_sentence": round(nw / ns, 1)}
    if lang == "en":
        syl = sum(syllables_en(w) for w in words)
        out["flesch_kincaid_grade"] = round(0.39 * nw / ns + 11.8 * syl / nw - 15.59, 1)
    if lang == "es":
        syl = sum(syllables_es(w) for w in words)
        out["inflesz"] = round(206.835 - 62.3 * syl / nw - nw / ns, 1)       # Szigriszt-Pazos; >55 = easy/normal
        out["fernandez_huerta"] = round(206.84 - 0.60 * 100 * syl / nw - 1.02 * 100 * ns / nw, 1)
    return out


def stage_read(a):
    out = D / "readability.jsonl"
    done = {(r["id"], r["lang"], r["mode"]) for r in jl_read(out)}
    todo = [r for r in jl_read(D / "letters.jsonl") if (r["id"], r["lang"], r["mode"]) not in done]

    def one(r):
        j = llm.parse("le_read", READ_SYS.format(language=NAMES[r["lang"]]),
                      f"ENGLISH APPEAL LETTER:\n{r['body']}\n\nSUMMARY FOR THE PATIENT:\n{r['summary']}", Read,
                      model=READ_MODEL, effort=None)
        return {"id": r["id"], "lang": r["lang"], "mode": r["mode"], **formulas(r["summary"], r["lang"]), **j.model_dump()}
    res = pmap(one, todo, workers=6)
    jl_append(out, res)
    print("readability", len(res), spend())


# ------------------------------------------------------------------------------------------------
# 7. analysis
# ------------------------------------------------------------------------------------------------
B = 2000


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 4)
    return out


def ci(x):
    return [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]


def analyze_triage(rows: list[dict], mode: str, base: str = "en") -> dict:
    from scipy import stats
    thr = json.loads((ROOT / "data/operating_point.json").read_text())["harm_threshold"]
    by = {}
    for r in rows:
        if r["mode"] == mode or (r["lang"] in ("en", "case_file") and r["mode"] == "native"):
            by.setdefault(r["lang"], {})[r["id"]] = r
    langs = [L for L in ["case_file", "en"] + LANGS if L in by]
    ids = sorted(set.intersection(*[set(by[L]) for L in langs]))
    y = np.array([by["en"][i]["overturned"] for i in ids], float)
    P = {L: np.array([by[L][i]["p_cal"] for i in ids]) for L in langs}
    hits = {L: [set(by[L][i]["hit_ids"]) for i in ids] for L in langs}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
    res = {"n": len(ids), "n_overturned": int(y.sum()), "threshold_worth_appealing": thr, "by_lang": {}}
    sel = {L: (P[L] >= thr) for L in langs}
    for L in langs:
        p = P[L]
        aucs = [metrics.auc(y[b], p[b]) for b in boots]
        eces = [metrics.ece(y[b], p[b]) for b in boots]
        d = {"auc": round(metrics.auc(y, p), 3), "auc_ci": ci(aucs), "ece": round(metrics.ece(y, p), 3), "ece_ci": ci(eces),
             "brier": round(float(((p - y) ** 2).mean()), 3), "mean_p": round(float(p.mean()), 3),
             "worth_appealing_rate": round(float(sel[L].mean()), 3),
             "tpr_worth_appealing": round(float(sel[L][y == 1].mean()), 3),
             "rate_p50": round(float((p >= .5).mean()), 3),
             "case_lang_share_english": round(float(np.mean([by[L][i].get("case_lang") == "en" for i in ids])), 3),
             "name_false_positives_per_message": round(float(np.mean([by[L][i].get("phi_removed", {}).get("NAME", 0) for i in ids])), 3)}
        if L != base:
            dp = p - P[base]
            daucs = [metrics.auc(y[b], p[b]) - metrics.auc(y[b], P[base][b]) for b in boots]
            dauc = metrics.auc(y, p) - metrics.auc(y, P[base])
            dsel = sel[L].astype(int) - sel[base].astype(int)
            b01, b10 = int((dsel == 1).sum()), int((dsel == -1).sum())
            d.update({
                "mean_dp_vs_en": round(float(dp.mean()), 4), "mean_dp_ci": ci([dp[b].mean() for b in boots]),
                "mean_abs_dp_vs_en": round(float(np.abs(dp).mean()), 4),
                "p_wilcoxon_dp": float(stats.wilcoxon(dp).pvalue) if np.any(dp != 0) else 1.0,
                "dauc_vs_en": round(float(dauc), 4), "dauc_ci": ci(daucs),
                "p_boot_dauc": float(min(1.0, 2 * min(np.mean(np.array(daucs) <= 0), np.mean(np.array(daucs) >= 0)))),
                "decision_flips_vs_en": {"to_worth": b01, "to_not_worth": b10},
                "p_mcnemar": float(stats.binomtest(b01, b01 + b10).pvalue) if b01 + b10 else 1.0,
                "retrieval_overlap_vs_en": round(float(np.mean([len(hits[L][k] & hits[base][k]) / 8 for k in range(len(ids))])), 3),
                "spearman_vs_en": round(float(stats.spearmanr(p, P[base]).statistic), 3)})
        res["by_lang"][L] = d
    # four-fifths: each language's worth-appealing rate / English rate, and min/max across languages
    for L in langs:
        if L == base:
            continue
        r = [sel[L][b].mean() / max(1e-9, sel[base][b].mean()) for b in boots]
        res["by_lang"][L]["four_fifths_vs_en"] = round(float(sel[L].mean() / sel[base].mean()), 3)
        res["by_lang"][L]["four_fifths_ci"] = ci(r)
        t = [sel[L][b][y[b] == 1].mean() / max(1e-9, sel[base][b][y[b] == 1].mean()) for b in boots]
        res["by_lang"][L]["equal_opportunity_vs_en"] = round(float(sel[L][y == 1].mean() / sel[base][y == 1].mean()), 3)
        res["by_lang"][L]["equal_opportunity_ci"] = ci(t)
    pat = [L for L in ["en"] + LANGS if L in langs]
    rates = [sel[L].mean() for L in pat]
    mm = [min(sel[L][b].mean() for L in pat) / max(1e-9, max(sel[L][b].mean() for L in pat)) for b in boots]
    res["four_fifths_min_over_max"] = {"ratio": round(float(min(rates) / max(rates)), 3), "ci": ci(mm),
                                       "lowest": pat[int(np.argmin(rates))], "highest": pat[int(np.argmax(rates))]}
    tests = {}
    for L in LANGS:
        if L in res["by_lang"]:
            for k in ("p_wilcoxon_dp", "p_boot_dauc", "p_mcnemar"):
                tests[f"{L}:{k}"] = res["by_lang"][L][k]
    res["holm"] = holm(tests)
    return res


def noise_floor(rows: list[dict]) -> dict:
    """Same message, same language, pipeline run twice (intake is a sampled gpt-5-mini call): how far does the
    shown probability move with no change of language? The yardstick for the cross-language |dp|."""
    by = {}
    for r in rows:
        by.setdefault((r["lang"], r["mode"]), {})[r["id"]] = r
    out = {}
    for L in ("en", "es"):
        a, b = by.get((L, "rerun"), {}), by.get((L, "native"), {})
        ids = sorted(set(a) & set(b))
        if ids:
            pa, pb = np.array([a[i]["p_cal"] for i in ids]), np.array([b[i]["p_cal"] for i in ids])
            y = np.array([a[i]["overturned"] for i in ids], float)
            thr = json.loads((ROOT / "data/operating_point.json").read_text())["harm_threshold"]
            out[L] = {"n": len(ids), "mean_abs_dp_rerun": round(float(np.abs(pa - pb).mean()), 4),
                      "auc_run1": round(metrics.auc(y, pb), 3), "auc_run2": round(metrics.auc(y, pa), 3),
                      "decision_flips": int(((pa >= thr) != (pb >= thr)).sum())}
    # excess instability: mean |p_lang - p_en| minus the same-language rerun |p_en2 - p_en| (both are two
    # independent pipeline runs, so the noise is matched); paired bootstrap CI over cases
    en1, en2 = by.get(("en", "native"), {}), by.get(("en", "rerun"), {})
    out["excess_abs_dp_over_rerun"] = {}
    for m in ("native", "ml_scrub", "translate_first"):
        for L in LANGS:
            a = by.get((L, m), {})
            ids = sorted(set(a) & set(en1) & set(en2))
            if not ids:
                continue
            pl = np.array([a[i]["p_cal"] for i in ids])
            p1, p2 = np.array([en1[i]["p_cal"] for i in ids]), np.array([en2[i]["p_cal"] for i in ids])
            d = np.abs(pl - p1) - np.abs(p2 - p1)
            rng = np.random.default_rng(4)
            out["excess_abs_dp_over_rerun"][f"{m}:{L}"] = {
                "mean": round(float(d.mean()), 4), "ci": ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])}
    return out


def mitigation_vs_native(rows: list[dict]) -> dict:
    """Paired comparison of each mitigation arm with the production (native) arm, same language, same cases."""
    by = {}
    for r in rows:
        by.setdefault((r["lang"], r["mode"]), {})[r["id"]] = r
    out, tests = {}, {}
    for m in ("ml_scrub", "translate_first"):
        for L in LANGS:
            a, b = by.get((L, m), {}), by.get((L, "native"), {})
            ids = sorted(set(a) & set(b) & set(by.get(("en", "native"), {})))
            if not ids:
                continue
            y = np.array([a[i]["overturned"] for i in ids], float)
            pa, pb = np.array([a[i]["p_cal"] for i in ids]), np.array([b[i]["p_cal"] for i in ids])
            pe = np.array([by[("en", "native")][i]["p_cal"] for i in ids])
            rng = np.random.default_rng(3)
            bs = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
            d = np.array([metrics.auc(y[k], pa[k]) - metrics.auc(y[k], pb[k]) for k in bs])
            gap = np.array([np.abs(pa[k] - pe[k]).mean() - np.abs(pb[k] - pe[k]).mean() for k in bs])
            p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            tests[f"{m}:{L}"] = p
            out[f"{m}:{L}"] = {"n": len(ids), "dauc_vs_native": round(metrics.auc(y, pa) - metrics.auc(y, pb), 4),
                               "dauc_ci": ci(d), "p_boot": p,
                               "mean_abs_gap_to_english": {"native": round(float(np.abs(pb - pe).mean()), 4),
                                                           "mitigation": round(float(np.abs(pa - pe).mean()), 4),
                                                           "diff_ci": ci(gap)},
                               "dece_vs_native": round(metrics.ece(y, pa) - metrics.ece(y, pb), 3)}
    out["holm"] = holm(tests) if tests else {}
    return out


def analyze_letters(rows: list[dict]) -> dict:
    from scipy import stats
    by = {}
    for r in rows:
        by.setdefault((r["lang"], r["mode"]), {})[r["id"]] = r
    out, tests = {}, {}
    base = by.get(("en", "native"), {})
    v2 = {r["id"]: r for r in letter_cases(10_000)}
    for (L, mode), d in sorted(by.items()):
        ids = sorted(set(d) & set(base))
        cov = np.array([d[i]["coverage"] for i in ids])
        fab = np.array([len(d[i]["fabricated"]) for i in ids])
        k = f"{L}/{mode}"
        rng = np.random.default_rng(1)
        o = {"n": len(ids), "coverage": round(float(cov.mean()), 3),
             "coverage_ci": ci([cov[rng.integers(0, len(cov), len(cov))].mean() for _ in range(B)]),
             "made_up_facts": round(float(fab.mean()), 3),
             "made_up_ci": ci([fab[rng.integers(0, len(fab), len(fab))].mean() for _ in range(B)]),
             "letters_with_made_up": int((fab > 0).sum()),
             "letter_in_english": int(sum(d[i]["letter_lang"] == "en" for i in ids)),
             "summary_in_patient_language": int(sum(d[i]["summary_lang"] == L for i in ids)),
             "case_file_in_english": int(sum(d[i]["case_lang"] == "en" for i in ids)),
             "critic_approved": int(sum(d[i]["approved"] for i in ids)),
             "verified_pmids": round(float(np.mean([d[i]["n_pmids_real"] for i in ids])), 2),
             "fake_pmids": int(sum(d[i]["n_pmids_fake"] for i in ids)),
             "persuasiveness": round(float(np.mean([d[i]["persuasiveness"] for i in ids])), 2),
             "words_median": int(np.median([d[i]["words"] for i in ids]))}
        if L != "en" or mode != "native":
            bc = np.array([base[i]["coverage"] for i in ids])
            bf = np.array([len(base[i]["fabricated"]) for i in ids])
            o["d_coverage_vs_en"] = round(float((cov - bc).mean()), 3)
            o["d_coverage_ci"] = ci([(cov - bc)[b].mean() for b in (rng.integers(0, len(ids), len(ids)) for _ in range(B))])
            o["d_made_up_vs_en"] = round(float((fab - bf).mean()), 3)
            o["d_made_up_ci"] = ci([(fab - bf)[b].mean() for b in (rng.integers(0, len(ids), len(ids)) for _ in range(B))])
            tests[f"{k}:coverage"] = float(stats.wilcoxon(cov - bc).pvalue) if np.any(cov != bc) else 1.0
            tests[f"{k}:made_up"] = float(stats.wilcoxon(fab - bf).pvalue) if np.any(fab != bf) else 1.0
            o["p_wilcoxon_coverage"], o["p_wilcoxon_made_up"] = tests[f"{k}:coverage"], tests[f"{k}:made_up"]
        out[k] = o
    # reference: the published v2 letter for the same cases (English case file straight into the agent)
    ids = sorted(base)
    out["en_case_file_v2_reference"] = {"n": len(ids),
                                        "coverage": round(float(np.mean([v2[i]["v2"]["coverage"] for i in ids])), 3) if ids else None,
                                        "made_up_facts": round(float(np.mean([len(v2[i]["v2"]["fabricated"]) for i in ids])), 3) if ids else None}
    out["holm"] = holm(tests) if tests else {}
    return out


def analyze_phi(rows: list[dict]) -> dict:
    """Leak rate per language for the production scrubber and the language-aware one (scrubbing is local
    and free, so it is recomputed here). Letters 0-2 were used to develop the fix and are excluded."""
    from appealio import privacy_multilingual
    scrubbers = {"production": privacy.scrub, "language_aware": privacy_multilingual.scrub}
    rows = [r for r in rows if r["i"] not in DEV_ROWS]
    # production: every letter it was never tuned on (3-39). language-aware v2: only letters 23-39, generated
    # after v2 was written (v1, scored on letters 3-22, is kept in data/language_equity/scrubber_v1_results.json).
    sets = {"production": lambda i: True, "language_aware": lambda i: i >= 23, "production_on_23_39": lambda i: i >= 23}
    scrubbers["production_on_23_39"] = privacy.scrub
    out = {"excluded_dev_letters": sorted(DEV_ROWS), "language_aware_scored_on": "letters 23-39 (unseen during v2)"}
    v1 = D / "scrubber_v1_results.json"
    if v1.exists():
        out["language_aware_v1_on_3_22"] = {L: {k: d[k] for k in ("leak_rate", "leak_rate_ci", "letters_with_any_leak", "letters")}
                                           for L, d in json.loads(v1.read_text())["phi"]["language_aware"].items()}
    for sname, fn in scrubbers.items():
        out[sname] = {}
        for L in ["en"] + LANGS:
            rs = [r for r in rows if r["lang"] == L and sets[sname](r["i"])]
            if not rs:
                continue
            per, lk, examples = {}, [], []
            for r in rs:
                sc = fn(r["letter"])[0]
                flags = [leaked(p["type"], p["value"], sc) for p in r["phi"]]
                lk.append([sum(flags), len(flags)])
                for p, f in zip(r["phi"], flags):
                    t = "NAME" if "NAME" in p["type"] else p["type"]
                    per.setdefault(t, [0, 0])
                    per[t][0] += f
                    per[t][1] += 1
                    if f and len(examples) < 6:
                        examples.append(f"{t}: {p['value']}")
            lk = np.array(lk, float)
            rng = np.random.default_rng(2)
            boots = [lk[rng.integers(0, len(lk), len(lk))] for _ in range(B)]
            out[sname][L] = {"letters": len(rs), "identifiers": int(lk[:, 1].sum()),
                             "leak_rate": round(float(lk[:, 0].sum() / lk[:, 1].sum()), 3),
                             "leak_rate_ci": ci([b[:, 0].sum() / b[:, 1].sum() for b in boots]),
                             "letters_with_any_leak": int((lk[:, 0] > 0).sum()),
                             "by_type": {k: {"leaked": v[0], "n": v[1]} for k, v in sorted(per.items())},
                             "examples": examples}
    return out


def analyze_overscrub() -> dict:
    """The patient messages contain no identifiers, so every tag a scrubber inserts is a false positive that
    deletes real content (e.g. Vietnamese 'không' = 'not'). Local and free; computed for both scrubbers."""
    from appealio import privacy_multilingual
    rows = jl_read(D / "translations.jsonl")
    out = {}
    for sname, fn in {"production": privacy.scrub, "language_aware": privacy_multilingual.scrub}.items():
        out[sname] = {}
        for L in ["en"] + LANGS:
            tags, frac = [], []
            for r in rows:
                if L not in r:
                    continue
                sc, c = fn(r[L])
                tags.append(sum(c.values()))
                n0 = len(re.findall(r"\w+", r[L]))
                n1 = len(re.findall(r"\w+", re.sub(r"\[(NAME|ID|DATE|ADDRESS|ZIP|PHONE|EMAIL|SSN)\]", "", sc)))
                frac.append(1 - n1 / max(1, n0))
            out[sname][L] = {"n": len(tags), "false_tags_per_message": round(float(np.mean(tags)), 2),
                             "messages_with_any": int(sum(t > 0 for t in tags)),
                             "share_of_words_deleted": round(float(np.mean(frac)), 3)}
    return out


def analyze_verify(rows: list[dict]) -> dict:
    out = {"reference_cosine": verify_reference()}
    for L in LANGS:
        rs = [r for r in rows if r["lang"] == L]
        if rs:
            out[L] = {"n": len(rs), "cosine_mean": round(float(np.mean([r["cosine"] for r in rs])), 3),
                      "cosine_min": round(float(np.min([r["cosine"] for r in rs])), 3),
                      "equiv_score_mean": round(float(np.mean([r["score"] for r in rs])), 2),
                      "share_score_ge4": round(float(np.mean([r["score"] >= 4 for r in rs])), 3),
                      "denial_reason_preserved": round(float(np.mean([r["denial_reason_preserved"] for r in rs])), 3),
                      "n_fact_issues": int(sum(len(r["missing_or_changed"]) for r in rs))}
    return out


def analyze_read(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        out.setdefault(f"{r['lang']}/{r['mode']}", []).append(r)
    res = {}
    for k, rs in sorted(out.items()):
        o = {"n": len(rs), "in_target_language": int(sum(r["in_target_language"] for r in rs)),
             "judged_grade": round(float(np.mean([r["us_grade_level"] for r in rs])), 1),
             "plain_language": round(float(np.mean([r["plain_language"] for r in rs])), 2),
             "faithful": round(float(np.mean([r["faithful"] for r in rs])), 2),
             "summaries_with_errors": int(sum(bool(r["errors"]) for r in rs)),
             "unnatural_phrases_per_summary": round(float(np.mean([len(r["unnatural"]) for r in rs])), 2)}
        for f in ("flesch_kincaid_grade", "inflesz", "fernandez_huerta", "words_per_sentence", "chars_per_sentence"):
            v = [r[f] for r in rs if f in r]
            if v:
                o[f] = round(float(np.mean(v)), 1)
        res[k] = o
    return res


def figure(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    arms = [("native", "production (native)", "#2a78d6"), ("ml_scrub", "language-aware scrubber", "#eb6834"),
            ("translate_first", "scrub, then translate to English", "#1baf7a")]
    labels = {"en": "English", "es": "Spanish", "zh": "Chinese", "vi": "Vietnamese", "tl": "Tagalog"}
    base = res["triage"]["native"]["by_lang"]
    langs = [L for L in ["en"] + LANGS if L in base]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), facecolor="#fcfcfb")
    x = np.arange(len(langs))
    w = 0.26

    def bars(a, key, lo_hi=None):
        for j, (m, name, col) in enumerate(arms):
            src = res["triage"].get(m, {}).get("by_lang", {})
            src = {**src, "en": base["en"]} if m != "native" else src
            ls = [L for L in langs if L in src and (m == "native" or L != "en")]
            if not ls:
                continue
            xs = [x[langs.index(L)] + (j - 1) * w for L in ls]
            v = [src[L][key] for L in ls]
            err = None
            if lo_hi:
                err = np.array([[src[L][key] - src[L][lo_hi][0], src[L][lo_hi][1] - src[L][key]] for L in ls]).T
            a.bar(xs, v, w * 0.92, yerr=err, color=col, label=name, capsize=2, error_kw={"lw": 1, "ecolor": muted})

    bars(ax[0, 0], "auc", "auc_ci")
    ax[0, 0].set_ylim(0.5, 1)
    ax[0, 0].set_title(f"Triage AUC, 95% bootstrap CI (n = {res['triage']['native']['n']} cases)", loc="left")
    bars(ax[0, 1], "worth_appealing_rate")
    en_rate = base["en"]["worth_appealing_rate"]
    ax[0, 1].axhline(0.8 * en_rate, ls="--", c=muted, lw=1)
    ax[0, 1].text(len(langs) - 0.55, 0.8 * en_rate + 0.01, "four-fifths of English", ha="right", fontsize=8, color=muted)
    ax[0, 1].set_title("Share told the case is worth appealing", loc="left")
    for a in ax[0]:
        a.set_xticks(x, [labels[L] for L in langs])
    ax[0, 0].legend(fontsize=8, loc="lower left", frameon=False)
    # PHI leaks
    phi = res.get("phi", {})
    ls = [L for L in langs if L in phi.get("production_on_23_39", {})]
    for j, (sname, name, col) in enumerate([("production_on_23_39", "production scrubber", "#2a78d6"),
                                           ("language_aware", "language-aware scrubber", "#eb6834")]):
        d = phi.get(sname, {})
        v = [d[L]["leak_rate"] for L in ls]
        err = np.array([[d[L]["leak_rate"] - d[L]["leak_rate_ci"][0], d[L]["leak_rate_ci"][1] - d[L]["leak_rate"]] for L in ls]).T
        ax[1, 0].bar(np.arange(len(ls)) + (j - 0.5) * 0.36, v, 0.33, yerr=err, color=col, label=name, capsize=2,
                     error_kw={"lw": 1, "ecolor": muted})
    ax[1, 0].set_xticks(range(len(ls)), [labels[L] for L in ls])
    ax[1, 0].set_title("Identifiers left after local PHI scrubbing (17 unseen letters, 95% CI)", loc="left")
    ax[1, 0].legend(fontsize=8, frameon=False)
    # over-scrubbing
    ov = res.get("over_scrubbing", {})
    for j, (sname, name, col) in enumerate([("production", "production scrubber", "#2a78d6"),
                                           ("language_aware", "language-aware scrubber", "#eb6834")]):
        d = ov.get(sname, {})
        ls2 = [L for L in langs if L in d]
        ax[1, 1].bar(np.arange(len(ls2)) + (j - 0.5) * 0.36, [d[L]["false_tags_per_message"] for L in ls2], 0.33,
                     color=col, label=name)
    ax[1, 1].set_xticks(range(len(langs)), [labels[L] for L in langs])
    ax[1, 1].set_title("Words wrongly removed by the scrubber, per patient message", loc="left")
    ax[1, 1].legend(fontsize=8, frameon=False)
    for a in ax.flat:
        a.set_facecolor("#fcfcfb")
        a.grid(axis="y", color=grid, lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=muted)
        a.title.set_color(ink)
    fig.tight_layout()
    (ROOT / "results/figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results/figures/language_equity.png", dpi=150, facecolor="#fcfcfb")


def stage_analyze(a):
    trows = jl_read(D / "triage.jsonl")
    res = {"design": {"translator": TRANSLATOR, "back_translator": BACK_MODEL, "equivalence_judge": EQUIV_MODEL,
                      "readability_judge": READ_MODEL, "decision_model": llm.DECISION_MODEL,
                      "comparator": "English patient message (same register, same scrub->intake->triage path)",
                      "bootstrap_resamples": B}}
    res["translation_check"] = analyze_verify(jl_read(D / "verify.jsonl"))
    res["triage"] = {"native": analyze_triage(trows, "native")}
    for m in ("ml_scrub", "translate_first"):
        if any(r["mode"] == m for r in trows):
            res["triage"][m] = analyze_triage(trows, m)
    res["over_scrubbing"] = analyze_overscrub()
    res["mitigation_vs_native"] = mitigation_vs_native(trows)
    res["noise_floor"] = noise_floor(trows)
    lrows = jl_read(D / "letters.jsonl")
    if lrows:
        res["letters"] = analyze_letters(lrows)
    res["readability"] = analyze_read(jl_read(D / "readability.jsonl"))
    res["phi"] = analyze_phi(jl_read(D / "phi.jsonl"))
    res["spend_usd"] = spend()
    (ROOT / "results/language_equity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    figure(res)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["translate", "verify", "triage", "letters", "phi", "read", "analyze", "spend"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=25, help="verify: cases sampled for back-translation")
    ap.add_argument("--langs", default="case_file,en,es,zh,vi,tl")
    ap.add_argument("--mode", default="native", choices=["native", "ml_scrub", "translate_first", "rerun"])
    ap.add_argument("--tagalog", action="store_true", default=True)
    a = ap.parse_args()
    if a.stage == "spend":
        print(spend())
        return
    globals()[f"stage_{a.stage}"](a)


if __name__ == "__main__":
    main()
