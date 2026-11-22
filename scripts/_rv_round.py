"""Append one development round to results/revise_rounds.json with metrics recomputed from the scores.
usage: _rv_round.py ROUND SYSTEM 'systems,...' 'change' 'diagnosis' [config-json] [sets]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import revise_experiments as rx
rnd, system, systems, change, diag = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), sys.argv[4], sys.argv[5]
cfg = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
sets = sys.argv[7].split(",") if len(sys.argv) > 7 else ["dev30", "extra60"]
out = {"round": rnd, "system": system, "sets": sets, "config": cfg, "change": change, "diagnosis_after": diag,
       "metrics": {}, "paired_vs_this": {}}
for st in [sets, *[[s] for s in sets]] if len(sets) > 1 else [sets]:
    rep = rx.report(systems, st, system)
    key = "+".join(st)
    out["metrics"][key] = {"n": rep["n"], **{s: {m: d[m]["mean"] for m in ("coverage", "unsupported_rate",
        "patient_fabrications", "words", "n_pmid_valid")} | {"coverage_by_kind": {k: v["cov"] for k, v in
        d["coverage_by_kind"].items()}} for s, d in rep["systems"].items()}}
    if key == "+".join(sets):
        out["paired_vs_this"] = rep["paired"]
spend = sum(json.loads(l)["usd"] for l in open(rx.ROOT / "logs" / "revise.jsonl"))
out["spend_so_far_openai_usd"] = round(spend, 2)
p = rx.ROOT / "results" / "revise_rounds.json"
d = json.loads(p.read_text()) if p.exists() else []
d = [x for x in d if x["round"] != rnd] + [out]
p.write_text(json.dumps(sorted(d, key=lambda x: x["round"]), indent=1))
print("rounds:", [x["round"] for x in d], "spend", out["spend_so_far_openai_usd"])
