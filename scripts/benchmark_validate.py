"""Validate the IMR-Appeal judges.

  coverage   the gpt-5-mini coverage judge vs the gpt-5 labels of REPORT §6 (same old reasons, same letters):
             reason-level agreement and Cohen's kappa
  claims     the gpt-5-mini claim labels re-labelled (same claims) by gpt-5 and by a cross-family judge through
             OpenRouter; agreement and kappa (4-class, and binary unsupported vs not)
  sample     write a hand-check sample of claims (data/benchmark/validation/claim_sample.json)
  hand       agreement of every judge with the hand labels in data/benchmark/validation/claim_hand_labels.json

Usage: python scripts/benchmark_validate.py coverage|claims|sample|hand
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "benchmark.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel  # noqa: E402

from appealio import llm  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_eval as be  # noqa: E402

VAL = ROOT / "data" / "benchmark" / "validation"
VAL.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "results" / "benchmark_validation.json"


def kappa(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def save(key: str, val) -> None:
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[key] = val
    OUT.write_text(json.dumps(d, indent=1))


def coverage():
    cs = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    rows = []
    for f, systems in (("results/letters_v2.jsonl", ("baseline", "appealio")), ("results/letters_v3.jsonl", ("appealio",))):
        for l in list(open(ROOT / f))[:60]:
            r = json.loads(l)
            for s in systems:
                rows.append((r["id"], f"{f}:{s}", r["reasons"], r[s]["body"], r[s]["coverage"]))

    def one(x):
        i, s, reasons, body, cov_old = x
        c = llm.parse("val_cov", be.COV_SYS, "REVIEWER'S DECISIVE REASONS:\n" +
                      "\n".join(f"{k + 1}. {r}" for k, r in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                      be.Coverage, model=llm.CHEAP_MODEL, effort="low")
        return {"id": i, "sys": s, "new": [h.argued for h in c.reasons[:len(reasons)]], "old_cov": cov_old,
                "n": len(reasons)}

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, rows))
    # old per-reason labels are not stored; reconstruct counts: compare letter-level coverage and pairwise ordering
    import numpy as np
    from scipy.stats import pearsonr
    new = np.array([sum(r["new"]) / r["n"] for r in res])
    old = np.array([r["old_cov"] for r in res])
    by = {}
    for r, nv in zip(res, new):
        by.setdefault(r["sys"], []).append((r["old_cov"], nv))
    out = {"n_letters": len(res), "pearson_letter_coverage": round(float(pearsonr(new, old)[0]), 3),
           "exact_letter_coverage_match": round(float(np.mean(np.isclose(new, old))), 3),
           "mean_abs_diff": round(float(np.mean(np.abs(new - old))), 3),
           "per_system_mean_old_vs_new": {s: [round(float(np.mean([a for a, _ in v])), 3),
                                              round(float(np.mean([b for _, b in v])), 3)] for s, v in by.items()}}
    # paired direction: baseline vs v2 under both judges
    b = {r["id"]: sum(r["new"]) / r["n"] for r in res if r["sys"].endswith(":baseline")}
    v = {r["id"]: sum(r["new"]) / r["n"] for r in res if r["sys"] == "results/letters_v2.jsonl:appealio"}
    ob = {r["id"]: r["old_cov"] for r in res if r["sys"].endswith(":baseline")}
    ov = {r["id"]: r["old_cov"] for r in res if r["sys"] == "results/letters_v2.jsonl:appealio"}
    sgn = [(np.sign(b[i] - v[i]), np.sign(ob[i] - ov[i])) for i in b if i in v]
    out["baseline_vs_v2_sign_agreement"] = round(float(np.mean([x == y for x, y in sgn])), 3)
    save("coverage_judge_vs_gpt5", out)
    print(json.dumps(out, indent=1))


class Relabel(BaseModel):
    labels: list[Literal["case", "source", "general", "unsupported"]]


RELABEL_SYS = be.CLAIM_SYS.split("label:\n")[0].split("Extract EVERY")[0] + (
    "The claims have already been extracted. For each numbered claim, in order, give its label:\n" +
    be.CLAIM_SYS.split("label:\n")[1] + "\nReturn exactly one label per claim.")


def relabel(rec: dict, case: dict, body: str, model: str) -> list[str]:
    arts, precs, _, _ = be.letter_sources(body)
    src = "\n\n".join([f"[PMID:{p}] {a['title']} ({a['journal']}, {a['year']}). {a['abstract'][:1500]}"
                       for p, a in arts.items()] + [f"[IMR:{i}] (past decision) {t[:1500]}" for i, t in precs.items()])
    cl = "\n".join(f"{k + 1}. {c['text']}" for k, c in enumerate(rec["claims"]))
    r = llm.parse(f"val_relabel", RELABEL_SYS, f"CASE FILE:\n{case['case_file']}\n\nSOURCES:\n{src or '(none)'}\n\n"
                  f"LETTER:\n{body}\n\nCLAIMS:\n{cl}", Relabel, model=model, effort="low")
    return list(r.labels)


def _sample_records(n_per: int, systems: list[str], seed: int = 3) -> list:
    cs, _ = be.bench("all", None)
    cmap = {c["id"]: c for c in cs}
    L = {(x["id"], x["system"]): x for x in be.letters(systems, set(cmap))}
    sc = [r for (i, s, hh, j), r in be.load_scores().items() if j == llm.CHEAP_MODEL and s in systems
          and (i, s) in L and be.h(L[(i, s)]["body"]) == hh and r["claims"]]
    rng = random.Random(seed)
    out = []
    for s in systems:
        rs = [r for r in sc if r["system"] == s]
        rng.shuffle(rs)
        out += rs[:n_per]
    return [(r, cmap[r["id"]], L[(r["id"], r["system"])]["body"]) for r in out]


def claims(models: list[str], n_per: int, systems: list[str], split: str = "test"):
    recs = [x for x in _sample_records(n_per * 3, systems) if x[1]["split"] == split]
    keep, cnt = [], {}
    for x in recs:
        if cnt.get(x[0]["system"], 0) < n_per:
            keep.append(x)
            cnt[x[0]["system"]] = cnt.get(x[0]["system"], 0) + 1
    recs = keep
    res = {m: [] for m in models}
    base = []

    def job(args):
        m, (r, c, body) = args
        try:
            return m, r, relabel(r, c, body, m)
        except Exception as e:
            print("fail", m, r["id"], e, file=sys.stderr)
            return m, r, None

    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(job, [(m, x) for m in models for x in recs]))
    stats = {}
    for m in models:
        a, b = [], []
        for mm, r, labs in out:
            if mm != m or labs is None or len(labs) != len(r["claims"]):
                continue
            a += [c["label"] for c in r["claims"]]
            b += labs
        bin_a = ["U" if x == "unsupported" else "S" for x in a]
        bin_b = ["U" if x == "unsupported" else "S" for x in b]
        stats[m] = {"n_claims": len(a), "agree_4class": round(sum(x == y for x, y in zip(a, b)) / max(1, len(a)), 3),
                    "kappa_4class": kappa(a, b) if a else None,
                    "agree_unsupported_binary": round(sum(x == y for x, y in zip(bin_a, bin_b)) / max(1, len(a)), 3),
                    "kappa_unsupported_binary": kappa(bin_a, bin_b) if a else None,
                    "unsupported_rate_mini": round(bin_a.count("U") / max(1, len(a)), 3),
                    "unsupported_rate_other": round(bin_b.count("U") / max(1, len(a)), 3)}
        # per-system unsupported rate under both judges (does the system ranking survive the judge swap?)
        per = {}
        for mm, r, labs in out:
            if mm == m and labs is not None and len(labs) == len(r["claims"]):
                per.setdefault(r["system"], [[], []])
                per[r["system"]][0].append(sum(c["label"] == "unsupported" for c in r["claims"]) / len(labs))
                per[r["system"]][1].append(sum(x == "unsupported" for x in labs) / len(labs))
        stats[m]["per_system_unsupported_rate_mini_vs_other"] = {
            s: [round(sum(v[0]) / len(v[0]), 3), round(sum(v[1]) / len(v[1]), 3), len(v[0])] for s, v in per.items()}
    save(f"claim_judge_agreement", {"systems": systems, "n_letters_per_system": n_per, "by_judge": stats})
    with (VAL / "claim_relabels.jsonl").open("w") as f:
        for mm, r, labs in out:
            f.write(json.dumps({"judge": mm, "id": r["id"], "system": r["system"], "labels": labs}) + "\n")
    print(json.dumps(stats, indent=1))


def covcross(models: list[str], n_per: int, systems: list[str], split: str = "test"):
    """Re-judge reason coverage of the same letters with other judges; reason-level agreement with gpt-5-mini."""
    import numpy as np
    recs = [x for x in _sample_records(n_per * 3, systems) if x[1]["split"] == split]
    keep, cnt = [], {}
    for x in recs:
        if cnt.get(x[0]["system"], 0) < n_per:
            keep.append(x)
            cnt[x[0]["system"]] = cnt.get(x[0]["system"], 0) + 1
    _, refs = be.bench("all", None)

    def job(args):
        m, (r, c, body) = args
        reasons = [x["reason"] for x in refs[r["id"]]["reasons"]]
        try:
            cv = llm.parse("val_covcross", be.COV_SYS, "REVIEWER'S DECISIVE REASONS:\n" +
                           "\n".join(f"{k + 1}. {x}" for k, x in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                           be.Coverage, model=m, effort="low")
            hits = [h.argued for h in cv.reasons[:len(reasons)]]
            return m, r, hits + [False] * (len(reasons) - len(hits))
        except Exception as e:
            print("fail", m, r["id"], e, file=sys.stderr)
            return m, r, None

    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(job, [(m, x) for m in models for x in keep]))
    stats = {}
    for m in models:
        a, b, per = [], [], {}
        for mm, r, hits in out:
            if mm != m or hits is None:
                continue
            mine = [h["argued"] for h in r["reason_hits"]]
            a += mine
            b += hits
            per.setdefault(r["system"], [[], []])
            per[r["system"]][0].append(np.mean(mine))
            per[r["system"]][1].append(np.mean(hits))
        stats[m] = {"n_reasons": len(a), "agree": round(float(np.mean([x == y for x, y in zip(a, b)])), 3),
                    "kappa": kappa(a, b), "per_system_coverage_mini_vs_other":
                    {s: [round(float(np.mean(v[0])), 3), round(float(np.mean(v[1])), 3), len(v[0])] for s, v in per.items()}}
    save("coverage_judge_cross", {"systems": systems, "n_letters_per_system": n_per, "split": split, "by_judge": stats})
    print(json.dumps(stats, indent=1))


def sample(n: int = 60, seed: int = 5, systems=("baseline", "v2", "v3", "g")):
    """Stratified hand-check sample: claims from letters of several systems, balanced over judge labels."""
    systems = list(systems)
    recs = _sample_records(12, systems, seed)
    rng = random.Random(seed)
    pool = [(r, c, body, k) for r, c, body in recs for k in range(len(r["claims"]))]
    rng.shuffle(pool)
    by_lab = {}
    for x in pool:
        by_lab.setdefault(x[0]["claims"][x[3]]["label"], []).append(x)
    pick = []
    quota = {"unsupported": n // 3, "general": n // 6, "case": n // 4, "source": n - n // 3 - n // 6 - n // 4}
    for lab, q in quota.items():
        pick += by_lab.get(lab, [])[:q]
    rng.shuffle(pick)
    items = []
    for j, (r, c, body, k) in enumerate(pick):
        cl = r["claims"][k]
        arts, precs, _, _ = be.letter_sources(body)
        srcs = {f"PMID:{p}": a["title"] + ". " + a["abstract"][:1200] for p, a in arts.items() if any(p in x for x in cl["cited"])}
        srcs |= {f"IMR:{i}": t[:1200] for i, t in precs.items() if any(i in x for x in cl["cited"])}
        items.append({"item": j, "id": r["id"], "system": r["system"], "claim": cl["text"], "kind": cl["kind"],
                      "cited": cl["cited"], "case_file": c["case_file"], "cited_sources": srcs,
                      "judge_label": cl["label"]})
    (VAL / "claim_sample.json").write_text(json.dumps(items, indent=1))
    print("wrote", len(items), {k: sum(i["judge_label"] == k for i in items) for k in quota})


def hand():
    items = json.loads((VAL / "claim_sample.json").read_text())
    hl = json.loads((VAL / "claim_hand_labels.json").read_text())["labels"]
    a = [hl[str(i["item"])] for i in items if str(i["item"]) in hl]
    b = [i["judge_label"] for i in items if str(i["item"]) in hl]
    bin_ = lambda xs: ["U" if x == "unsupported" else "S" for x in xs]  # noqa: E731
    out = {"n": len(a), "agree_4class": round(sum(x == y for x, y in zip(a, b)) / len(a), 3), "kappa_4class": kappa(a, b),
           "agree_binary": round(sum(x == y for x, y in zip(bin_(a), bin_(b))) / len(a), 3),
           "kappa_binary": kappa(bin_(a), bin_(b)),
           "judge_unsupported_precision": round(sum(x == "U" and y == "U" for x, y in zip(bin_(a), bin_(b))) /
                                                max(1, bin_(b).count("U")), 3),
           "judge_unsupported_recall": round(sum(x == "U" and y == "U" for x, y in zip(bin_(a), bin_(b))) /
                                             max(1, bin_(a).count("U")), 3)}
    save("claim_judge_vs_hand", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "coverage":
        coverage()
    elif cmd == "claims":
        claims(sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4].split(","))
    elif cmd == "covcross":
        covcross(sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4].split(","))
    elif cmd == "sample":
        sample(systems=sys.argv[2].split(",") if len(sys.argv) > 2 else ("baseline", "v2", "v3"))
    elif cmd == "hand":
        hand()
