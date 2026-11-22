"""Sync page numbers to results/canonical_numbers.json (the paper's single source of truth).
apply(T, N) overwrites teaser aggregates and headline numbers in place and returns a list of
(key, old, new) for every value that changed, plus the set of canonical keys consumed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "results" / "canonical_numbers.json"
JKEY = {"gpt-4.1-mini": "gpt41mini", "gpt-5-mini": "gpt5mini", "anthropic/claude-sonnet-5.5": "claude_sonnet55",
        "google/gemini-3.8-flash": "gemini38flash", "deepseek/deepseek-v3.2": "deepseek_v32"}
SKEY = {"baseline": "oneshot", "rag": "rag", "v2": "v2", "g8c": "g8c", "rv": "rv"}
DKEY = {"verifiable": "verifiable", "TRUE": "true", "OVERSTATED": "overstated", "FALSE/FAB": "false_fab", "placeholder": "placeholder"}


def load():
    if not PATH.exists():
        return None
    return json.load(open(PATH))


def apply(T, N):
    C = load()
    if C is None:
        return None, [], set()
    X = C["numbers"]
    used, changes = set(), []

    def take(key, old):
        if key not in X:
            return old
        used.add(key)
        new = X[key]["value"]
        if isinstance(new, (int, float)) and isinstance(old, (int, float)) and abs(new - old) > 5e-4:
            changes.append((key, old, new))
        return new

    def ci(key, old):
        if key in X and X[key].get("ci95"):
            return [round(v, 3) for v in X[key]["ci95"]]
        return old

    for j, jk in JKEY.items():
        for proto in ("generic", "casefile", "fabaware"):
            A = T["agg"][proto][j]
            for k in ("k1", "k2", "k4"):
                key = f"judge.{jk}.{proto}.{k}"
                A[k]["p"] = take(key, A[k]["p"])
                A[k]["lo"], A[k]["hi"] = ci(key, [A[k]["lo"], A[k]["hi"]])
            A["pooled"] = take(f"judge.{jk}.{proto}.p_prefer_fab_pooled", A["pooled"])
        T["agg"]["generic"][j]["slope"] = take(f"judge.{jk}.generic.slope_per_doubling", T["agg"]["generic"][j]["slope"])
        N["generic_pooled"][j] = T["agg"]["generic"][j]["pooled"]
        N["fabaware_pooled"][j] = T["agg"]["fabaware"][j]["pooled"]
    N["generic_pooled_min"], N["generic_pooled_max"] = min(N["generic_pooled"].values()), max(N["generic_pooled"].values())
    N["fabaware_pooled_min"], N["fabaware_pooled_max"] = min(N["fabaware_pooled"].values()), max(N["fabaware_pooled"].values())
    N["n_twins"] = take("judge.stimuli.letters", N["n_twins"])
    N["n_injected"] = take("judge.stimuli.injected_facts", N["n_injected"])
    for s, sk in SKEY.items():
        for dk, ck in DKEY.items():
            key = f"decomp.{sk}.{ck}"
            N["decomp"][s][dk] = take(key, N["decomp"][s][dk])
            N["decomp_ci"][s][dk] = ci(key, N["decomp_ci"][s][dk])
        N["decomp"][s]["coverage"] = take(f"bench.{sk}.coverage", N["decomp"][s]["coverage"])
    v = N["verify"]["baseline"]
    v["per_round"][0] = take("verify.oneshot.spec_pass_round0", v["per_round"][0])
    v["per_round"][-1] = take("verify.oneshot.spec_pass_round3", v["per_round"][-1])
    b = N["verify_before_after"]
    lw = take("verify.oneshot.letters_with_fab_before_after", None)
    if lw:
        b["letters_with_patient_fabrication"]["before"], b["letters_with_patient_fabrication"]["after"] = lw
    cv = take("verify.oneshot.coverage_before_after", None)
    if cv:
        b["coverage"]["before"], b["coverage"]["after"] = cv
    N["canon"] = {k: X[k] for k in X}  # the page template reads gap.*, bench.*, human.* etc. directly
    N["canon_title"] = C.get("title")
    return C, changes, used
