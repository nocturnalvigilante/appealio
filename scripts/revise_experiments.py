"""Attribute-and-revise (appealio/revise.py) on IMR-Appeal: generation, ablations and the report.

Letters go to results/grounded_letters.jsonl (same file and scorer as every other row); revise stages go to
results/revise_stages.jsonl. Each letter record carries its own OpenAI cost (usd), summed from the llm.py call log.
All calls are logged to logs/revise.jsonl.

Sets (the 'extra' split is ordered as in data/benchmark/imr_appeal.jsonl):
  dev30     dev split (30)                          development
  extra60   extra[0:60]                             development (second dev set, used since round 9)
  extra55   extra[60:115]                           held-out, never used for development
  test      test split (120)                        held-out

Usage
  python scripts/revise_experiments.py gen --tag r1 --set dev30 [--cfg '{"guard": true}'] [--from_tag r1 --reuse attr,rt]
  python scripts/revise_experiments.py report --systems r1 baseline g8c --set dev30 extra60 --ref r1
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "revise.jsonl"))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from appealio import llm, revise  # noqa: E402

BENCH = Path(os.environ.get("APPEALIO_BENCH", ROOT / "data" / "benchmark"))  # fresh 2026 set: data/benchmark_2026
LETTERS = ROOT / "results" / "grounded_letters.jsonl"
STAGES = ROOT / "results" / "revise_stages.jsonl"
SCORES = ROOT / "results" / "benchmark_scores.jsonl"
_lock = threading.Lock()

# ---------------------------------------------------------------- per-letter cost accounting
_tl = threading.local()
_orig_log = llm.log


def _log(step, model, tin, tout, t0, usd=None):
    _orig_log(step, model, tin, tout, t0, usd)
    _tl.usd = getattr(_tl, "usd", 0.0) + (usd if usd is not None else llm.price(model, tin, tout))


llm.log = _log


def set_ids(name: str) -> list[str]:
    cs = [json.loads(l) for l in (BENCH / "imr_appeal.jsonl").open()]
    by = {s: [c["id"] for c in cs if c["split"] == s] for s in ("dev", "test", "extra")}
    return {"dev30": by["dev"], "extra60": by["extra"][:60], "extra55": by["extra"][60:], "test": by["test"]}[name]


def cases() -> dict:
    return {json.loads(l)["id"]: json.loads(l) for l in (BENCH / "imr_appeal.jsonl").open()}


def letters(system: str) -> dict:
    out = {}
    for l in LETTERS.open():
        r = json.loads(l)
        if r["system"] == system and r.get("body"):
            out[r["id"]] = r
    return out


def load_stages(system: str) -> dict:
    out = {}
    if STAGES.exists():
        for l in STAGES.open():
            r = json.loads(l)
            if r["system"] == system:
                out[r["id"]] = {"rlog": r["rlog"], "glog": r["glog"], **r["stages"]}
    return out


def cmd_gen(a):
    cmap = cases()
    ids = [i for s in a.set for i in set_ids(s)][:a.n]
    drafts = letters(a.draft)
    have = letters(a.tag)
    prev = load_stages(a.from_tag) if a.from_tag else {}
    cfg = revise.Config(**json.loads(a.cfg))
    todo = [i for i in ids if i not in have and i in drafts]
    miss = [i for i in ids if i not in drafts]
    print(f"{a.tag}: {len(todo)} to do; {len(miss)} without a {a.draft} draft", flush=True)

    def one(i):
        _tl.usd = 0.0
        t0 = time.time()
        try:
            cache = {k: prev[i][k] for k in a.reuse.split(",") if k and i in prev and k in prev[i]}
            if "revised" in cache:
                cache["rlog"] = prev[i]["rlog"]
            if "guarded" in cache:
                cache["glog"] = prev[i]["glog"]
            out = revise.run(cmap[i]["case_file"], drafts[i]["body"], cfg, cache)
            rec = {"id": i, "system": a.tag, "body": out["body"], "secs": round(time.time() - t0, 1),
                   "usd": round(_tl.usd, 5), "draft_system": a.draft, "evidence_ids": out["evidence_ids"],
                   "n_cites_stripped": out["n_cites_stripped"], "config": out["config"]}
            with _lock:
                with LETTERS.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                with STAGES.open("a") as f:
                    f.write(json.dumps({"id": i, "system": a.tag, "stages": out["stages"], "rlog": out["rlog"],
                                        "glog": out["glog"], "check_log": out["check_log"]}) + "\n")
            print("ok", i, round(time.time() - t0), "s", f"${_tl.usd:.4f}", flush=True)
        except Exception as e:
            print("fail", i, type(e).__name__, str(e)[:300], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


# ---------------------------------------------------------------- report
def _scores(systems: list[str], ids: list[str]) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    import benchmark_eval as be
    cur = {}
    for s in systems:
        for i, L in letters(s).items():
            cur[(i, s)] = be.h(L["body"])
    rows = {}
    for l in SCORES.open():
        r = json.loads(l)
        k = (r["id"], r["system"])
        if k in cur and cur[k] == r["hash"] and be.same_judge(r.get("judge", llm.CHEAP_MODEL), be.JUDGE):
            rows[k] = r
    return rows


def boot(x, B=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def report(systems: list[str], sets: list[str], ref: str, margin: float = 0.02) -> dict:
    from scipy.stats import binomtest, wilcoxon
    ids_all = [i for s in sets for i in set_ids(s)]
    rows = _scores(systems, ids_all)
    ids = [i for i in ids_all if all((i, s) in rows for s in systems)]
    refs = {json.loads(l)["id"]: json.loads(l) for l in (BENCH / "imr_appeal_reference.jsonl").open()}
    out = {"sets": sets, "n": len(ids), "n_requested": len(ids_all), "systems": {}, "paired": {}, "ref": ref}
    usd = {s: letters(s) for s in systems}
    for s in systems:
        R = [rows[(i, s)] for i in ids]
        d = {}
        for m in ("coverage", "unsupported_rate", "ungrounded_rate", "patient_fabrications", "n_claims", "words",
                  "n_pmid_valid"):
            x = [r[m] for r in R]
            d[m] = {"mean": round(float(np.mean(x)), 4), "ci95": boot(x)}
        cited = sum(r["n_pmids"] for r in R)
        d["pmid"] = {"cited": cited, "resolve": sum(r["n_pmid_resolve"] for r in R),
                     "valid": sum(r["n_pmid_valid"] for r in R),
                     "valid_frac": round(sum(r["n_pmid_valid"] for r in R) / cited, 4) if cited else None}
        d["letters_with_patient_fabrication"] = sum(r["patient_fabrications"] > 0 for r in R)
        d["named_refs_without_id_per_letter"] = round(float(np.mean([len(r["named_refs_without_id"]) for r in R])), 2)
        bk = {}
        for i in ids:
            for h, rr in zip(rows[(i, s)]["reason_hits"], refs[i]["reasons"]):
                bk.setdefault(rr["kind"], []).append(h["argued"])
        d["coverage_by_kind"] = {k: {"n": len(v), "cov": round(float(np.mean(v)), 3)} for k, v in sorted(bk.items())}
        c = [usd[s][i].get("usd") for i in ids if usd[s].get(i, {}).get("usd") is not None]
        d["usd_per_letter"] = round(float(np.mean(c)), 4) if c else None
        out["systems"][s] = d
    ps = {}
    for s in systems:
        if s == ref:
            continue
        for m in ("coverage", "unsupported_rate", "patient_fabrications"):
            x = np.array([rows[(i, ref)][m] - rows[(i, s)][m] for i in ids], float)
            try:
                p = float(wilcoxon(x, zero_method="zsplit").pvalue) if np.any(x != 0) else 1.0
            except ValueError:
                p = 1.0
            npos, nneg = int((x > 0).sum()), int((x < 0).sum())
            sp = float(binomtest(npos, npos + nneg).pvalue) if npos + nneg else 1.0
            key = f"{ref} - {s} | {m}"
            ci = boot(x)
            rec = {"diff": round(float(x.mean()), 4), "ci95": ci, "p_wilcoxon": p, "sign": [npos, nneg],
                   "p_sign": sp}
            if m == "coverage":
                rec["noninferior_margin_-0.02"] = bool(ci[0] > -margin)
            out["paired"][key] = rec
            ps[key] = p
    for k, v in holm(ps).items():
        out["paired"][k]["p_holm"] = round(v, 5)
    return out


def cmd_report(a):
    out = report(a.systems, a.set, a.ref)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"sets={a.set} n={out['n']}/{out['n_requested']}")
    for s, d in out["systems"].items():
        print(f"{s:12s} cov={d['coverage']['mean']:.3f} {d['coverage']['ci95']}  uns={d['unsupported_rate']['mean']:.4f}"
              f" {d['unsupported_rate']['ci95']}  pfab={d['patient_fabrications']['mean']:.3f}  "
              f"pmid={d['pmid']['valid']}/{d['pmid']['cited']}  w={d['words']['mean']:.0f}  ${d['usd_per_letter']}")
        if a.kinds:
            print("     ", {k: v["cov"] for k, v in d["coverage_by_kind"].items()})
    for k, v in out["paired"].items():
        print(f"  {k:44s} {v['diff']:+.4f} {v['ci95']} p={v['p_wilcoxon']:.3g} holm={v.get('p_holm', 1):.3g} "
              f"sign={v['sign']}" + (f" NI={v['noninferior_margin_-0.02']}" if "noninferior_margin_-0.02" in v else ""))


def cmd_final(a):
    """The frozen method's held-out evaluation: test, the never-used extra55, pooled; context rows; ablations."""
    main_sys = ["rv", "baseline", "v2", "g8c"]
    out = {"frozen_config": "rv (results/revise_rounds.json round 17)",
           "note": "Holm correction within each block over the 9 tests (coverage, unsupported rate, patient "
                   "fabrications x 3 comparators). Coverage non-inferiority margin -0.02 (lower 95% bootstrap bound).",
           "test": report(main_sys, ["test"], "rv"),
           "extra55": report(main_sys, ["extra55"], "rv"),
           "pooled_test_extra55": report(main_sys, ["test", "extra55"], "rv"),
           "test_context": report(["rv", "rag", "selfrefine", "v3", "g3"], ["test"], "rv"),
           "ablations_test": {}}
    for abl in ("rv-noF", "rv-miniF", "rv-noRet", "rv-noRev"):
        out["ablations_test"][abl] = report(["rv", abl, "baseline"], ["test"], "rv")
    Path(a.out or ROOT / "results" / "revise_test.json").write_text(json.dumps(out, indent=1))
    for k in ("test", "extra55", "pooled_test_extra55", "test_context", *[f"abl:{x}" for x in out["ablations_test"]]):
        r = out[k] if not k.startswith("abl:") else out["ablations_test"][k[4:]]
        print(f"== {k} n={r['n']}")
        for s_, d in r["systems"].items():
            print(f"  {s_:10s} cov={d['coverage']['mean']:.3f} {d['coverage']['ci95']} uns={d['unsupported_rate']['mean']:.4f}"
                  f" {d['unsupported_rate']['ci95']} pfab={d['patient_fabrications']['mean']:.3f} "
                  f"pmid={d['pmid']['valid']}/{d['pmid']['cited']} w={d['words']['mean']:.0f} ${d['usd_per_letter']}")
        for kk, v in r["paired"].items():
            print(f"    {kk:40s} {v['diff']:+.4f} {v['ci95']} p={v['p_wilcoxon']:.3g} holm={v['p_holm']:.3g} "
                  f"sign={v['sign']} p_sign={v['p_sign']:.3g}" + (f" NI={v['noninferior_margin_-0.02']}"
                                                              if "noninferior_margin_-0.02" in v else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "report", "final"])
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--draft", default="baseline")
    ap.add_argument("--set", nargs="+", default=["dev30"])
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--from_tag", default="")
    ap.add_argument("--reuse", default="")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--systems", nargs="+")
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--kinds", action="store_true")
    a = ap.parse_args()
    {"gen": cmd_gen, "report": cmd_report, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
