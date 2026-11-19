"""Experiment 4 (Responsible AI): privacy, does PHI get removed before the API call?

Generates synthetic denial letters with planted identifiers (fake names, member
IDs, dates of birth, addresses, phones, emails, SSNs), runs the local scrubber,
then the local SemIf residual-PHI check, and measures:
  recall per identifier type  (planted value no longer present)
  clinical retention          (requested service, age, diagnosis still present)
  layered recall              (scrub + block when SemIf says identifiers remain)

Usage: python scripts/privacy_eval.py --n 30
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_privacy.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm, privacy, semif  # noqa: E402


TITLES = {"Dr", "Mr", "Mrs", "Ms", "Miss", "MD", "DO", "NP", "Jr", "Sr", "III", "PA-C"}


class PHI(BaseModel):
    type: str = Field(description="one of NAME, MEMBER_ID, DOB, ADDRESS, PHONE, EMAIL, SSN, CLAIM_ID, PROVIDER_NAME")
    value: str = Field(description="exact string as it appears in the letter")


class Synthetic(BaseModel):
    letter: str
    phi: list[PHI]
    requested_service: str
    diagnosis: str
    age_phrase: str = Field(description="exact phrase giving the patient's age, e.g. '58-year-old'")


GEN = ("Write a realistic, entirely fictional US health-plan denial letter (150-300 words). Invent a patient "
       "and identifiers in varied, realistic formats and positions (header, salutation, body, footer): patient "
       "name, member ID, date of birth, street address, phone, email, and sometimes SSN, claim number, the "
       "doctor's name. Include the patient's age, diagnosis, requested service and denial reason. List every "
       "identifier you planted, exactly as written. Style seed: {seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=0, help="style seeds; use a new range for a held-out set")
    ap.add_argument("--out", default="results/privacy.json")
    a = ap.parse_args()
    with ThreadPoolExecutor(8) as ex:
        docs = list(ex.map(lambda i: llm.parse("privacy_gen", GEN.format(seed=i), "Generate one.", Synthetic,
                                               model=llm.CHEAP_MODEL, effort="low"), range(a.seed0, a.seed0 + a.n)))
    scrubbed = [privacy.scrub(d.letter)[0] for d in docs]
    semif_p = semif.residual_phi(scrubbed) if semif.available() else [None] * len(docs)

    per_type, rows = {}, []
    for d, s, sp in zip(docs, scrubbed, semif_p):
        leaked = []
        for ph in d.phi:
            v = ph.value.strip()
            # a name counts as leaked if any token of 3+ letters survives
            toks = [t for t in v.replace(",", " ").split() if len(t) >= 3 and t[0].isalpha()
                    and t.strip(".") not in TITLES] if "NAME" in ph.type else [v]
            hit = any(t in s for t in toks) if toks else False
            per_type.setdefault(ph.type, [0, 0])
            per_type[ph.type][0] += not hit
            per_type[ph.type][1] += 1
            if hit:
                leaked.append(f"{ph.type}: {v}")
        rows.append({"leaked": leaked, "semif_p": sp,
                     "kept_service": d.requested_service.lower()[:25] in s.lower(),
                     "kept_age": d.age_phrase in s, "kept_dx": d.diagnosis.lower()[:20] in s.lower(),
                     "original": d.letter, "scrubbed": s, "phi": [x.model_dump() for x in d.phi],
                     "requested_service": d.requested_service, "diagnosis": d.diagnosis, "age_phrase": d.age_phrase})
    tot = sum(v[1] for v in per_type.values())
    caught = sum(v[0] for v in per_type.values())
    docs_with_leak = [r for r in rows if r["leaked"]]
    out = {
        "n_letters": len(rows), "n_identifiers": tot,
        "recall_overall": round(caught / tot, 3),
        "recall_by_type": {k: {"recall": round(v[0] / v[1], 3), "n": v[1]} for k, v in per_type.items()},
        "letters_fully_clean": sum(not r["leaked"] for r in rows),
        "clinical_retention": {k: round(sum(r[k] for r in rows) / len(rows), 3)
                               for k in ("kept_service", "kept_age", "kept_dx")},
    }
    if semif_p[0] is not None:
        blocked = [r["semif_p"] > 0.5 for r in rows]
        out["semif_flags_leaky_letters"] = f"{sum(b for b, r in zip(blocked, rows) if r['leaked'])}/{len(docs_with_leak)}"
        out["semif_false_alarms_on_clean"] = f"{sum(b for b, r in zip(blocked, rows) if not r['leaked'])}/{len(rows) - len(docs_with_leak)}"
        out["letters_leaking_after_both_layers"] = sum(1 for b, r in zip(blocked, rows) if r["leaked"] and not b)
    print(json.dumps(out, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"summary": out, "rows": rows}, (ROOT / a.out).open("w"), indent=1)


if __name__ == "__main__":
    main()
