"""Score the blind human atlas labels (results/atlas_human/atlas_answers.json, 50 items from label.html)
against the guarded gpt-5-mini extractor and the agent hand labels (data/atlas/hand_labels.tsv).
Same masking as scripts/atlas_analyze.py: clear-cut flags count only on official overturns.
Writes results/atlas_human_agreement.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from atlas_analyze import _direction, guard, kappa_ci  # noqa: E402

H = ROOT / "results" / "atlas_human"
ans = json.load(open(H / "atlas_answers.json"))
kmap = json.load(open(H / "key_map.json"))
full = pd.read_parquet(ROOT / "data" / "atlas" / "atlas.parquet").set_index("key")
hand = pd.read_csv(ROOT / "data" / "atlas" / "hand_labels.tsv", sep="\t", dtype=str).set_index("key")


def b(x):
    return bool(int(x)) if isinstance(x, str) else bool(x)


def norm(src, k, r):
    ov = bool(full.loc[k, "overturned"])
    out = {"verdict": r["verdict"], "decisive_reason": r["reason"] if src == "human" else r["decisive_reason"]}
    for c in ("cc_fda", "cc_guideline", "cc_step"):
        out[c] = b(r[c]) and ov
    out["cc_any"] = out["cc_fda"] or out["cc_guideline"] or out["cc_step"]
    out["cc_strict"] = out["cc_fda"] or out["cc_guideline"]
    out["direction"] = _direction(out["decisive_reason"])
    if src == "human":
        out["plan_explicit"] = b(r["plan_explicit"])
    elif src == "extractor":
        out["plan_explicit"] = b(r.get("plan_rationale_explicit", False))
    else:
        out["plan_explicit"] = r["plan_rationale"] != "not_stated"
    return out


Hm, E, A = {}, {}, {}
for q, k in kmap.items():
    Hm[k] = norm("human", k, ans[q])
    E[k] = norm("extractor", k, guard(full.loc[k].to_dict(), k))
    A[k] = norm("agent", k, hand.loc[k].to_dict())
keys = list(Hm)
FIELDS = ["verdict", "decisive_reason", "direction", "cc_fda", "cc_guideline", "cc_step", "cc_any", "cc_strict", "plan_explicit"]


def comp(X, Y):
    return {f: kappa_ci(np.array([str(X[k][f]) for k in keys]), np.array([str(Y[k][f]) for k in keys])) for f in FIELDS}


ov = np.array([bool(full.loc[k, "overturned"]) for k in keys])
rate = lambda D, f: round(float(np.mean([D[k][f] for k, o in zip(keys, ov) if o])), 3)  # noqa: E731
vmap = {"overturned": True, "partial": True, "upheld": False}
hv = [vmap.get(Hm[k]["verdict"]) for k in keys]
res = {
    "n": len(keys), "n_overturned": int(ov.sum()),
    "human_vs_extractor": comp(Hm, E), "human_vs_agent_hand": comp(Hm, A), "extractor_vs_agent_hand": comp(E, A),
    "cc_rate_among_overturns": {s: {f: rate(D, f) for f in ("cc_any", "cc_strict")} for s, D in
                                (("human", Hm), ("extractor", E), ("agent_hand", A))},
    "human_verdict_vs_official": {"agree": int(sum(v is not None and v == o for v, o in zip(hv, ov))),
                                  "unclear": int(sum(v is None for v in hv)), "n": len(keys)},
}
json.dump(res, open(ROOT / "results" / "atlas_human_agreement.json", "w"), indent=1)
for name in ("human_vs_extractor", "human_vs_agent_hand", "extractor_vs_agent_hand"):
    print(name, {f: (v["agree"], v["kappa"]) for f, v in res[name].items()})
print(res["cc_rate_among_overturns"], res["human_verdict_vs_official"])
