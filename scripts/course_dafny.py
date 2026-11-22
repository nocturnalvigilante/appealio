"""Course gap 8.7 (Lecture 8): the repair loop's deterministic edit applier, written and VERIFIED in Dafny
(verify/AppealEdits.dfy), compiled to Python (verify/py/AppealEdits-py), and run in place of
appealio.verify.apply_edits.

Three checks:
 1. `dafny verify` result (number of proof obligations, errors), re-run here.
 2. Replay on the real verify runs (results/verify_runs.jsonl, 240 letters, every repair round that changed the
    letter). The LLM's raw edit lists were not logged, so each round's edits are reconstructed from the
    before/after letters with a character diff (find spans extended until they are the first occurrence, as
    verify.apply_edits requires). Both appliers are run on (letter_r, edits) and must give letter_{r+1}
    byte-for-byte; the Dafny one is also run with the proven E7 guard on, protecting every original citation
    the verifier had not flagged, to count how many real repair rounds it would have blocked.
 3. Differential test on 1,000 randomised inputs built from real letters (random spans, absent/empty finds,
    whitespace-heavy replacements, appended sections, closing-line variants): Python vs Dafny outputs and counts.

Run: .venv/bin/python scripts/course_dafny.py
"""
import difflib
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verify" / "py" / "AppealEdits-py"))
OUT = ROOT / "results" / "course_dafny.json"

import _dafny  # noqa: E402
import AppealEdits as DA  # noqa: E402
from appealio.verify import IMR_RX, PMID_RX, EditOp, RepairEdits, apply_edits  # noqa: E402


def ds(s: str):
    return _dafny.Seq(map(_dafny.CodePoint, s), isStr=True)


def dafny_apply(body: str, edits: list[tuple[str, str]], section: str = "", protected=(), guard=False):
    E = _dafny.Seq([DA.Edit_Edit(ds(f), ds(r)) for f, r in edits])
    P = _dafny.Seq([ds(p) for p in protected])
    out, ok, bad, rej = DA.default__.ApplyRepair(ds(body), E, ds(section), P, guard)
    return "".join(out.Elements), int(ok), int(bad), int(rej)


def py_apply(body: str, edits: list[tuple[str, str]], section: str = ""):
    out, ok, bad = apply_edits(body, RepairEdits(edits=[EditOp(find=f, replace=r) for f, r in edits],
                                                 append_section=section))
    return out, ok, bad


def reconstruct(a: str, b: str) -> list[tuple[str, str]]:
    """Find/replace edits (applied in list order with first-occurrence semantics) that turn a into b."""
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    cur, edits = a, []
    for _, i1, i2, j1, j2 in reversed(ops):  # right to left: positions to the left stay valid
        s, e = i1, i2
        if e == s:  # pure insertion: need a non-empty find
            e = min(len(cur), e + 1) if e < len(cur) else e
            s = s if e > s else max(0, s - 1)
        while cur.find(cur[s:e]) != s or e == s:
            s, e = max(0, s - 8), min(len(cur), e + 8)
        new = cur[s:i1] + b[j1:j2] + cur[i2:e]
        edits.append((cur[s:e], new))
        cur = cur[:s] + new + cur[e:]
    return edits


def replay():
    runs = [json.loads(l) for l in open(ROOT / "results/verify_runs.jsonl")]
    rows, t_py, t_da = [], 0.0, 0.0
    for r in runs:
        orig = r["rounds"][0]["body"]
        cites = set(PMID_RX.findall(orig)) | set(IMR_RX.findall(orig))
        flagged = set()
        for k in range(len(r["rounds"]) - 1):
            a, b = r["rounds"][k]["body"], r["rounds"][k + 1]["body"]
            flagged |= {x for v in r["rounds"][k]["violations"] if v["rule"] == "E2"
                        for x in re.findall(r"\d{5,9}|[A-Z]{2}\d{2}-\d+", v["msg"])}
            if a == b:
                continue
            ed = reconstruct(a, b)
            t0 = time.time(); p_out, p_ok, p_bad = py_apply(a, ed); t_py += time.time() - t0
            t0 = time.time(); d_out, d_ok, d_bad, _ = dafny_apply(a, ed); t_da += time.time() - t0
            protected = sorted(c for c in cites - flagged if c in a)
            g_out, _, _, g_rej = dafny_apply(a, ed, protected=protected, guard=True)
            e7_next = any(v["rule"] == "E7" for v in r["rounds"][k + 1]["violations"])
            lost = [c for c in protected if c not in b]
            rows.append({"id": r["id"], "system": r["system"], "round": k, "n_edits": len(ed),
                         "py_reproduces": p_out == b, "dafny_reproduces": d_out == b,
                         "py_eq_dafny": (p_out, p_ok, p_bad) == (d_out, d_ok, d_bad),
                         "lost_protected_citations": lost, "guard_rejected_edits": g_rej,
                         "guard_output_keeps_protected": all(c in g_out for c in protected),
                         "e7_flagged_next_round": e7_next})
    n = len(rows)
    return {"n_letters": len(runs), "n_repair_rounds_that_changed_letter": n,
            "n_edits_total": sum(x["n_edits"] for x in rows),
            "python_applier_reproduces_next_round": sum(x["py_reproduces"] for x in rows),
            "dafny_applier_reproduces_next_round": sum(x["dafny_reproduces"] for x in rows),
            "python_eq_dafny_output_and_counts": sum(x["py_eq_dafny"] for x in rows),
            "rounds_that_removed_a_protected_citation": sum(bool(x["lost_protected_citations"]) for x in rows),
            "of_which_flagged_E7_by_the_python_check": sum(bool(x["lost_protected_citations"]) and
                                                           x["e7_flagged_next_round"] for x in rows),
            "guard_rejected_edits_total": sum(x["guard_rejected_edits"] for x in rows),
            "guard_outputs_keep_all_protected_citations": sum(x["guard_output_keeps_protected"] for x in rows),
            "secs_python": round(t_py, 2), "secs_dafny_compiled_python": round(t_da, 2),
            "rows": rows}


CLOSINGS = ["Sincerely,", "Respectfully,", "Thank you for your review.", "Regards,", "  sincerely", "THANK YOU",
            "Regardsless of the plan", "Best regards,", " Sincerely,", "Respectfully submitted,"]
WS = ["", " ", "  ", "\t", "\n", "\n\n", "\n\n\n", " \n", "\t\n\n\n\n", "  \n \n\n"]


def fuzz(n=1000, seed=0):
    rng = random.Random(seed)
    runs = [json.loads(l) for l in open(ROOT / "results/verify_runs.jsonl")]
    bodies = [x["body"] for r in runs for x in r["rounds"]]
    mism, rej_ok, n_guard = [], 0, 0
    for t in range(n):
        body = rng.choice(bodies)
        if rng.random() < 0.3:  # perturb closing lines and whitespace
            lines = body.split("\n")
            i = rng.randrange(len(lines))
            lines.insert(i, rng.choice(WS) + rng.choice(CLOSINGS) + rng.choice(WS))
            body = "\n".join(lines)
        edits = []
        for _ in range(rng.randint(0, 6)):
            u = rng.random()
            if u < 0.6 and len(body) > 10:
                i = rng.randrange(len(body) - 5); j = min(len(body), i + rng.randint(1, 120))
                f = body[i:j]
            elif u < 0.75:
                f = ""
            else:
                f = "NOT IN THE LETTER " + str(rng.random())
            other = rng.choice(bodies)
            k = rng.randrange(max(1, len(other) - 80))
            r = rng.choice(["", other[k:k + rng.randint(0, 80)], rng.choice(WS) + other[k:k + 30] + rng.choice(WS)])
            edits.append((f, r))
        sec = rng.choice(["", "   \n", "Denial rebuttal: the plan's reason does not apply." + rng.choice(WS),
                          rng.choice(WS) + "Clinical facts: see the case file." + rng.choice(WS)])
        p = py_apply(body, edits, sec)
        d = dafny_apply(body, edits, sec)[:3]
        if p != d:
            mism.append({"t": t, "py": p[0][:200], "dafny": d[0][:200], "counts": [p[1:], d[1:]]})
        # guard property on random inputs: protected citations of the input survive
        if t % 4 == 0:  # the guard is slow in the compiled Python (re-scans the letter per citation)
            prot = sorted(set(PMID_RX.findall(body)))[:5]
            g = dafny_apply(body, edits, sec, protected=prot, guard=True)[0]
            n_guard += 1
            rej_ok += all(c in g for c in prot)
    return {"n": n, "python_eq_dafny": n - len(mism), "mismatches": mism[:10],
            "guard_runs": n_guard, "guard_kept_all_protected_pmids": rej_ok}


def main():
    t0 = time.time()
    v = subprocess.run(["dafny", "verify", str(ROOT / "verify/AppealEdits.dfy")], capture_output=True, text=True)
    m = re.search(r"finished with (\d+) verified, (\d+) error", v.stdout)
    ver = subprocess.run(["dafny", "--version"], capture_output=True, text=True).stdout.strip()
    out = {"dafny_version": ver, "source": "verify/AppealEdits.dfy", "compiled": "verify/py/AppealEdits-py",
           "dafny_verify": {"verified": int(m.group(1)), "errors": int(m.group(2)), "secs": round(time.time() - t0, 1)},
           "proven_properties": [
               "FindFirst returns the first occurrence of the find span or -1 iff absent (Python str.find / in)",
               "ReplaceFirst frame: text before and after the matched span is byte-identical (Python replace(f,r,1))",
               "ApplyEdits whole-sequence frame: each letter in the ghost trace differs from the previous one only "
               "by substituting the first occurrence of that edit's own find span (or not at all)",
               "ApplyEdits E7 guard: every protected citation present in the input is present in the output",
               "applied + failed + rejected == number of edits; rejected == 0 when the guard is off",
               "CloseAt: the cut is the last closing keyword at a line start (regex (?im)^\\s*(...)\\b semantics)",
               "Normalize (\\n{3,} -> \\n\\n, then [ \\t]+\\n -> \\n) deletes only whitespace: non-whitespace content "
               "is unchanged"],
           "not_proven": ["Python's Unicode \\w and IGNORECASE folding are approximated (ASCII + Latin letters) in "
                          "the closing-keyword match; the differential test checks equality on real letters",
                          "the LLM's edits themselves: the guard rejects bad ones, it cannot make good ones"]}
    t1 = time.time()
    out["replay"] = replay()
    out["replay"]["secs_total"] = round(time.time() - t1, 1)
    out["differential_test"] = fuzz()
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "replay" else {a: b for a, b in v.items() if a != "rows"}) for k, v in out.items()},
                     indent=1))


if __name__ == "__main__":
    main()
