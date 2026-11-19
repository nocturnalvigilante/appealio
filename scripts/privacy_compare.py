"""Privacy iteration: score the v2 scrubber (scripts/privacy_v2_baseline.py, frozen copy) and the
current v3 scrubber (appealio/privacy.py) on the SAME held-out synthetic letters produced by
privacy_eval.py, with the same leak rules. Also checks brand-drug-name retention.
Usage: python scripts/privacy_compare.py results/privacy_v3_heldout.json; then --targeted
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from appealio import privacy as v3  # noqa: E402

spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts/privacy_v2_baseline.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
TITLES = {"Dr", "Mr", "Mrs", "Ms", "Miss", "MD", "DO", "NP", "Jr", "Sr", "III", "PA-C"}


def score(rows, scrub):
    tot = caught = clean = svc = dx = age = brand_tot = brand_kept = 0
    by = {}
    for r in rows:
        s = scrub(r["original"])[0]
        leaked = False
        for ph in r["phi"]:
            v = ph["value"].strip()
            toks = [t for t in v.replace(",", " ").split() if len(t) >= 3 and t[0].isalpha()
                    and t.strip(".") not in TITLES] if "NAME" in ph["type"] else [v]
            hit = any(t in s for t in toks) if toks else False
            by.setdefault(ph["type"], [0, 0])
            by[ph["type"]][0] += not hit
            by[ph["type"]][1] += 1
            tot += 1
            caught += not hit
            leaked |= hit
        clean += not leaked
        svc += r["requested_service"].lower()[:25] in s.lower()
        dx += r["diagnosis"].lower()[:20] in s.lower()
        age += r["age_phrase"] in s
        for m in re.finditer(r"\b([A-Z][a-z]{3,})\s+\(([a-z][a-z\- ]+)\)", r["original"]):  # Brand (generic)
            brand_tot += 1
            brand_kept += m.group(1) in s
    n = len(rows)
    return {"recall": round(caught / tot, 3), "n_identifiers": tot, "letters_fully_clean": f"{clean}/{n}",
            "recall_by_type": {k: round(a / b, 3) for k, (a, b) in by.items()},
            "kept_service": round(svc / n, 3), "kept_dx": round(dx / n, 3), "kept_age": round(age / n, 3),
            "brand_names_kept": f"{brand_kept}/{brand_tot}"}


def main():
    path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/privacy_v3_heldout.json")
    rows = json.load(open(path))["rows"]
    out = {"letters": len(rows), "v2": score(rows, v2.scrub), "v3": score(rows, v3.scrub)}
    json.dump(out, open(ROOT / "results/privacy_compare.json", "w"), indent=1)
    print(json.dumps(out, indent=1))




def targeted():
    """v2 vs v3 on the 30 photo-evaluation letters (where the bugs were found) and on targeted cases."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from multimodal_eval import make_letter
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]][:30]
    res = {}
    for name, mod in (("v2", v2), ("v3", v3)):
        leaks = damaged = 0
        for i, t in enumerate(test):
            letter, phi = make_letter(t, i)
            s = mod.scrub(letter)[0]
            vals = [v for v in (phi.values() if isinstance(phi, dict) else phi) if isinstance(v, str)]
            leaks += any(v in s for v in vals)
            damaged += "[NAME]:" in s or "[NAME] (" in s
        res[name] = {"letters": len(test), "letters_with_identifier_leak": leaks, "letters_with_label_or_drug_damage": damaged}
    cases = {"lowercase label": ("patient name: Li Wei Chen", "Li"),
             "upper-case label": ("PATIENT NAME: Robert Kim", "Robert"),
             "label after field": ("Patient: Diagnosis: type 2 diabetes", None),
             "brand drug + generic": ("We denied Ozempic (semaglutide) for Ms. Patel.", None),
             "brand drug 2": ("Coverage for Dupixent (dupilumab) is denied.", None)}
    for name, mod in (("v2", v2), ("v3", v3)):
        ok = 0
        for k, (t, leak) in cases.items():
            s = mod.scrub(t)[0]
            good = (leak not in s) if leak else ("[NAME]" not in s.replace("Ms. [NAME]", ""))
            ok += good
        res[name]["targeted_cases_correct"] = f"{ok}/{len(cases)}"
    return res


if __name__ == "__main__" and "--targeted" not in sys.argv:
    main()
elif __name__ == "__main__":
    r = targeted()
    out = json.load(open(ROOT / "results/privacy_compare.json"))
    out["photo_letters_and_targeted"] = r
    json.dump(out, open(ROOT / "results/privacy_compare.json", "w"), indent=1)
    print(json.dumps(r, indent=1))
