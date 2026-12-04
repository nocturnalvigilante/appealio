"""Score the blind human truth check (results/truth_human/truth_answers.json, 50 claims from label.html).

The 50 claims are one-shot letter claims that the benchmark judge called "unsupported" and that BOTH LLM truth
labellers (L1 Claude Sonnet 5.5, L2 Gemini 3.8 Flash; results/coverage_audit_truth.jsonl) labelled true. The rater
saw only the claim and search links, not the LLM labels or the system. This tests the audit's key reading:
"unsupported" one-shot content is mostly true but uncited, not false.
Output: results/truth_human/truth_human_score.json. No API calls.
"""
import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "truth_human"
MAP = {"true": "true", "in_case_file": "true", "overstated": "overstated", "false": "false",
       "fabricated_citation": "false", "unverifiable_patient_fact": "unverifiable", "cannot_judge": "unverifiable",
       "unverifiable": "unverifiable"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    H = json.load(open(D / "truth_answers.json"))
    K = json.load(open(D / "key_map.json"))
    L = {}
    for l in open(ROOT / "results" / "coverage_audit_truth.jsonl"):
        r = json.loads(l)
        for cid, v in r["labels"].items():
            L[(r["key"][0], r["key"][1], r["key"][2], cid)] = v["label"]
    out = {"n": len(H), "human": dict(collections.Counter(v["label"] for v in H.values()))}
    k = sum(v["label"] == "true" for v in H.values())
    out["human_true_share"] = {"k": k, "share": round(k / len(H), 3), "wilson95": wilson(k, len(H))}
    for name, lab in (("L1_claude", "anthropic/claude-sonnet-5.5"), ("L2_gemini", "google/gemini-3.8-flash")):
        pairs = [(MAP[H[t]["label"]], MAP[L[(lab, k_["system"], k_["id"], k_["cid"])]], t) for t, k_ in K.items()]
        out[name] = {"llm_labels": dict(collections.Counter(b for _, b, _ in pairs)),
                     "exact_agreement": round(sum(a == b for a, b, _ in pairs) / len(pairs), 3),
                     "disagreements": [{"item": t, "human": a, "llm": b, "note": H[t].get("note", "")}
                                       for a, b, t in pairs if a != b]}
    (D / "truth_human_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
