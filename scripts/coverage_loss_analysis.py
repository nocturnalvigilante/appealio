"""Where do grounded letters lose the reviewer's arguments? (no API calls)

Test split, 120 cases, gpt-5-mini benchmark judge, one stored score per letter.
For each grounded system vs the one-shot baseline: coverage difference by reason kind, treatment
category and denial type, with case-level bootstrap 95% CIs; plus the share of reasons the baseline
argued and the grounded letter did not ("lost") vs the reverse ("gained"); and a case-level sign-flip
permutation test per treatment category (>=10 reasons), Holm-corrected across categories.
Output: results/coverage_loss.json
"""
import ast, collections, hashlib, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYS = ["rag", "v2", "rv", "g8c"]
B = 2000
random.seed(0)


def load():
    cases = {}
    for l in open(ROOT / "data/benchmark/imr_appeal.jsonl"):
        r = json.loads(l)
        if r["split"] == "test":
            cases[r["id"]] = r
    ref = {}
    for l in open(ROOT / "data/benchmark/imr_appeal_reference.jsonl"):
        r = json.loads(l)
        if r["id"] in cases:
            rs = r["reasons"]
            ref[r["id"]] = ast.literal_eval(rs) if isinstance(rs, str) else rs
    letters = {}
    for l in open(ROOT / "results/grounded_letters.jsonl"):
        r = json.loads(l)
        letters[(r["id"], r["system"])] = r["body"]
    sc = {}
    for l in open(ROOT / "results/benchmark_scores.jsonl"):
        r = json.loads(l)
        k = (r["id"], r["system"])
        if r["id"] in cases and r["judge"] == "gpt-5-mini" and k in letters \
                and hashlib.sha1(letters[k].encode()).hexdigest()[:12] == r["hash"]:
            sc[k] = [bool(h["argued"]) for h in r["reason_hits"]]
    return cases, ref, letters, sc


def boot(ids, f):
    pt = f(ids)
    xs = sorted(f([random.choice(ids) for _ in ids]) for _ in range(B))
    return [round(pt, 3), round(xs[int(.025 * B)], 3), round(xs[int(.975 * B)], 3)]


def main():
    cases, ref, letters, sc = load()
    allsys = ["baseline"] + SYS
    ids = sorted(i for i in cases if all((i, s) in sc and len(sc[(i, s)]) == len(ref[i]) for s in allsys))
    out = {"n_cases": len(ids), "n_reasons": sum(len(ref[i]) for i in ids), "by": {}}

    def gap_fn(s, keep):  # reason-level coverage diff (s - baseline) over reasons passing keep(i,k)
        def f(sample):
            num = den = 0
            for i in sample:
                for k in range(len(ref[i])):
                    if keep(i, k):
                        num += sc[(i, s)][k] - sc[(i, "baseline")][k]; den += 1
            return num / den if den else 0.0
        return f

    groupings = {
        "reason_kind": lambda i, k: ref[i][k]["kind"].lower(),
        "treatment": lambda i, k: cases[i]["treatment"],
        "denial_type": lambda i, k: cases[i]["type"],
    }
    for gname, g in groupings.items():
        groups = collections.Counter(g(i, k) for i in ids for k in range(len(ref[i])))
        rows = []
        for grp, n in groups.most_common():
            sub = [i for i in ids if any(g(i, k) == grp for k in range(len(ref[i])))]
            keep = lambda i, k, grp=grp: g(i, k) == grp
            cov = lambda s: round(sum(sc[(i, s)][k] for i in ids for k in range(len(ref[i])) if keep(i, k)) / n, 3)
            rows.append({"group": grp, "n_reasons": n, "n_cases": len(sub),
                         "coverage": {s: cov(s) for s in allsys},
                         "gap_vs_baseline": {s: boot(sub, gap_fn(s, keep)) for s in SYS}})
        out["by"][gname] = rows
    out["overall_gap"] = {s: boot(ids, gap_fn(s, lambda i, k: True)) for s in SYS}

    lost = {}
    for s in SYS:
        won = lostn = both_no = 0; lost_kinds = collections.Counter()
        for i in ids:
            for k in range(len(ref[i])):
                b, x = sc[(i, "baseline")][k], sc[(i, s)][k]
                if b and not x:
                    lostn += 1; lost_kinds[ref[i][k]["kind"].lower()] += 1
                elif x and not b:
                    won += 1
                elif not b and not x:
                    both_no += 1
        lost[s] = {"lost": lostn, "gained": won, "neither": both_no,
                   "lost_by_kind": dict(lost_kinds.most_common())}
    out["lost_vs_gained"] = lost

    tests = {}
    groups = collections.defaultdict(list)
    for i in ids:
        groups[cases[i]["treatment"]].append(i)
    groups = {g: v for g, v in groups.items() if sum(len(ref[i]) for i in v) >= 10}
    for s in SYS:
        res = []
        for g, sub in groups.items():
            d = [sum(sc[(i, s)]) - sum(sc[(i, "baseline")]) for i in sub]
            obs, c = abs(sum(d)), 0
            for _ in range(20000):
                c += abs(sum(x if random.random() < .5 else -x for x in d)) >= obs
            res.append([g, len(sub), round(sum(d) / sum(len(ref[i]) for i in sub), 3), (c + 1) / 20001])
        res.sort(key=lambda r: r[3])
        m, run = len(res), 0
        for j, r in enumerate(res):
            run = max(run, min(1, r[3] * (m - j)))
            r.append(round(run, 3)); r[3] = round(r[3], 4)
        tests[s] = [dict(zip(["treatment", "n_cases", "gap", "p", "p_holm"], r)) for r in res]
    out["treatment_tests"] = tests
    (ROOT / "results/coverage_loss.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
