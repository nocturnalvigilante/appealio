"""Gap 3 (Lecture 4b): data integrity = feature quality + feature sampling + label quality, with numbers.

  sampling   who is in the data at all (only people who filed an IMR and got a decision), how the
             population and base rate drift by year, demographic coverage, and the random test sample
             vs the 2024-25 population it was drawn from
  features   the case files the models read are themselves outputs of another model (gpt-5-mini
             rewrites of the reviewer's findings): leak-flag rate, "not specified" rate, how much text
             survives, and how much signal is wording from the rewrite (lexical probe, strict re-extraction)
  labels     label noise: three-reviewer panels that split 2-1 (the label is a majority vote that one
             expert disagreed with), duplicate findings with conflicting determinations
$0. Writes results/gap_data_integrity.json.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def router_err(split_ids, tl, cached):
    r = cached["router_calibrated"]
    y = {t["id"]: t["overturned"] for t in tl}
    e = {i: abs(p - y[i]) for i, p in zip(r["ids"], r["p"])}
    a = [v for i, v in e.items() if i in split_ids]
    b = [v for i, v in e.items() if i not in split_ids]
    return {"split_n": len(a), "split_mean_abs_error": round(float(np.mean(a)), 3) if a else None,
            "other_mean_abs_error": round(float(np.mean(b)), 3)}


def main():
    rows = list(csv.DictReader((ROOT / "data/raw/imr.csv").open(encoding="utf-8-sig")))
    ov = lambda r: r["Determination"].startswith("Overturned")  # noqa: E731
    out = {"n_rows": len(rows)}

    # ---------------- sampling
    by_year = defaultdict(list)
    for r in rows:
        by_year[int(r["ReportYear"])].append(ov(r))
    yr = {y: {"n": len(v), "overturn_rate": round(float(np.mean(v)), 3)} for y, v in sorted(by_year.items())}
    full = {y: v for y, v in yr.items() if y <= 2025}
    rates = [v["overturn_rate"] for v in full.values()]
    mem = [ov(r) for r in rows if int(r["ReportYear"]) <= 2023]
    tst = [ov(r) for r in rows if int(r["ReportYear"]) in (2024, 2025)]
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    tl = [t for t in test if not t["leak"]]
    pop = [r for r in rows if int(r["ReportYear"]) in (2024, 2025) and r["Findings"].strip()]
    mix = lambda rs, f: {k: round(v / len(rs), 3) for k, v in Counter(f(r) for r in rs).most_common(4)}  # noqa: E731
    age = Counter(r["AgeRange"] for r in rows)
    out["sampling"] = {
        "selection": "Only members of DMHC-regulated plans who were denied, appealed internally, then filed an IMR "
                     "and received a decision appear. Denials never appealed (the large majority) are unobserved, so "
                     "every rate here is conditional on filing; it is not P(win | denial).",
        "overturn_rate_by_year": yr,
        "overturn_rate_range_2001_2025": [min(rates), max(rates)],
        "base_rate_memory_2001_2023": round(float(np.mean(mem)), 3),
        "base_rate_2024_2025_population": round(float(np.mean(tst)), 3),
        "base_rate_test_sample_leak_free": round(float(np.mean([t["overturned"] for t in tl])), 3),
        "test_sample": f"{len(test)} cases drawn uniformly at random (seed 0) from {len(pop)} 2024-25 decisions; "
                       f"{len(test) - len(tl)} dropped by the leak check -> {len(tl)}",
        "type_mix_population_2024_25": mix(pop, lambda r: r["Type"]),
        "type_mix_test_sample": mix(tl, lambda r: r["type"]),
        "age_share": {k: round(v / len(rows), 3) for k, v in sorted(age.items())},
        "gender_share": {k: round(v / len(rows), 3) for k, v in Counter(r["PatientGender"] for r in rows).items()},
        "share_65plus": round(age.get("65+", 0) / len(rows), 3),
    }

    # ---------------- features (model-generated)
    train = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    allc = test + train
    ns = [len(re.findall(r"not specified|not stated|not provided|not documented", t["case_file"], re.I)) for t in allc]
    ratio = [len(t["case_file"]) / max(1, len(t["findings"])) for t in allc]
    lk = json.load(open(ROOT / "results/leakage.json"))["summary"]
    cached = {r["arm"]: r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl"))}
    import sys
    sys.path.insert(0, str(ROOT))
    from appealio.metrics import auc
    y = np.array([t["overturned"] for t in tl], float)
    out["features"] = {
        "what": "Case files are gpt-5-mini rewrites of the reviewer's findings (scripts/neutralize.py): every "
                "feature a model sees is the output of another model, written from text that already knew the outcome.",
        "leak_flag_rate_test": round((len(test) - len(tl)) / len(test), 3),
        "leak_flag_rate_train": round(float(np.mean([t["leak"] for t in train])), 3),
        "share_case_files_with_a_not_specified_field": round(float(np.mean([n > 0 for n in ns])), 3),
        "mean_not_specified_fields_per_case": round(float(np.mean(ns)), 2),
        "case_file_chars_over_findings_chars_median": round(float(np.median(ratio)), 3),
        "lexical_probe_auc_tfidf_on_case_files": lk["lexical_probe"]["auc"],
        "lexical_probe_auc_on_strict_reextraction": lk["strict"]["lexical_probe_on_strict"]["auc"],
        "rag_4.1mini_auc_default_vs_strict": [round(auc(y, cached["rag_4.1mini"]["p"]), 3), lk["strict"]["rag_4.1mini"]["auc"]],
        "interpretation": "Wording chosen by the rewriting model carries outcome signal (a bag-of-words probe reaches "
                          "AUC 0.87); a stricter extraction prompt lowers the probe and the LLM arm, so part of the "
                          "headline AUC is a property of the generated features, not of the case.",
    }

    # ---------------- labels
    panel = [r for r in rows if re.search(r"\b(two|all three|three) of the three reviewers|all three reviewers|"
                                          r"one of the three reviewers", r["Findings"], re.I)]
    split = [r for r in panel if re.search(r"\b(two|one) of the three reviewers", r["Findings"], re.I)]
    split_ids = {r["ReferenceID"] for r in split}
    unan = [r for r in panel if r["ReferenceID"] not in split_ids]  # exclusive: any 2-1 issue makes it split
    by_find = defaultdict(set)
    for r in rows:
        f = r["Findings"].strip()
        if len(f) > 200:
            by_find[f].add(ov(r))
    cnt = Counter(r["Findings"].strip() for r in rows if len(r["Findings"].strip()) > 200)
    dups = [f for f, c in cnt.items() if c > 1]
    conflict = [f for f in dups if len(by_find[f]) > 1]
    tl_ids = {t["id"] for t in tl}
    split_test = [r for r in split if r["ReferenceID"] in tl_ids]
    ei = [r for r in rows if r["Type"].startswith("Experimental")]
    out["labels"] = {
        "panel_decisions_detected": len(panel),
        "router_abs_error_split_vs_other_test": router_err(split_ids, tl, cached),
        "panel_split_2_1": len(split),
        "panel_unanimous": len(unan),
        "split_share_of_panels": round(len(split) / max(1, len(split) + len(unan)), 3),
        "split_panels_overturn_rate": round(float(np.mean([ov(r) for r in split])), 3) if split else None,
        "experimental_investigational_rows": len(ei),
        "split_panels_in_leak_free_test": len(split_test),
        "duplicate_findings_groups": len(dups),
        "duplicate_groups_with_conflicting_labels": len(conflict),
        "interpretation": "Where three experts review the same file, one panel in N splits 2-1 on at least one issue: the label is a "
                          "majority vote, and an equally qualified reviewer would have flipped it. Single-reviewer "
                          "cases carry the same disagreement invisibly, so no model should be expected to reach AUC 1, "
                          "and part of the residual error is label noise, not model error.",
    }
    s = out["labels"]["split_share_of_panels"]
    out["labels"]["interpretation"] = out["labels"]["interpretation"].replace("one panel in N", f"{s:.0%} of panels")
    json.dump(out, open(ROOT / "results/gap_data_integrity.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
