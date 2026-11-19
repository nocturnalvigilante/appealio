"""Turn IMR reviewer findings into outcome-blind case files for the test set.

The raw `Findings` text contains the reviewer's reasoning and verdict, so it
can't be shown to the agent. An OpenAI model rewrites each test case into the
facts a patient would know when appealing; a second call checks for leakage.

Usage: python scripts/neutralize.py --years 2024 2025 --n 20
"""
import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from appealio.llm import parse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "imr.csv"
OUT = ROOT / "data" / "processed" / "test_cases.jsonl"


class CaseFile(BaseModel):
    requested_service: str
    patient_facts: str        # age, sex, diagnosis, history, prior treatments, symptoms
    plan_denial_reason: str   # stated reason category only, e.g. "not medically necessary"


class LeakCheck(BaseModel):
    leaks_outcome: bool
    evidence: str


NEUTRALIZE = """You prepare outcome-blind case files from insurance Independent Medical Review summaries.
Keep ONLY facts the patient or their doctor would know when filing an appeal: the requested service,
demographics, diagnosis, clinical history, prior treatments, and symptoms.
REMOVE everything that reveals or hints at the reviewer's judgment: the verdict, the words
"found", "reviewer", "therefore", "not likely", "medically necessary" as a conclusion,
citations the reviewer used to justify the decision, and any assessment of whether the record
supports the request. Do not add facts. If a fact is stated only as the reviewer's opinion
("the record does not show X"), drop it."""

CHECK = """You audit a case file for outcome leakage. Could a reader infer whether the insurer's denial
was upheld or overturned from wording that reflects a reviewer's judgment (not from the clinical facts
themselves)? Every case is a plan denial, so the denial type itself is NOT leakage.
Answer leaks_outcome=true only for reviewer-judgment language, and quote it in evidence; else evidence=""."""


def build(row: dict) -> dict:
    cf = parse("neutralize", NEUTRALIZE,
               f"Denial type: {row['Type']}\n\nSummary:\n{row['Findings']}", CaseFile)
    text = (f"Requested: {cf.requested_service}\nPatient: {cf.patient_facts}\n"
            f"Denial reason: {cf.plan_denial_reason}")
    lk = parse("leak_check", CHECK, text, LeakCheck)
    return {
        "id": row["ReferenceID"], "year": int(row["ReportYear"]),
        "type": row["Type"], "diagnosis": row["DiagnosisCategory"],
        "treatment": row["TreatmentCategory"],
        "overturned": row["Determination"].startswith("Overturned"),
        "age": row["AgeRange"], "gender": row["PatientGender"],
        "case_file": text, "leak": lk.leaks_outcome, "leak_evidence": lk.evidence,
        "findings": row["Findings"],  # evaluation only (letter judge); never shown to the agent
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(RAW.open(encoding="utf-8-sig"))
            if int(r["ReportYear"]) in a.years and r["Findings"].strip()]
    random.Random(a.seed).shuffle(rows)
    rows = rows[:a.n]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def safe(row):
        try:
            return build(row)
        except Exception as e:  # skip the rare failed call rather than abort the run
            print("skip", row["ReferenceID"], type(e).__name__, file=sys.stderr)

    with ThreadPoolExecutor(12) as ex, out.open("w") as f:
        recs = [r for r in ex.map(safe, rows) if r]
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(recs)} cases -> {out}")


if __name__ == "__main__":
    main()
