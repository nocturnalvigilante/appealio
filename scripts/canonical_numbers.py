"""Single source of truth for headline numbers (paper, REPORT, project page).
Reads result files only (no API). Writes results/canonical_numbers.json.
Each entry: name -> {value, ci95 (or null), n, source, note}."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TITLE = "Appealio: Verify, Don't Prefer — LLM Judges Reward Fabricated Clinical Facts in Medical Appeal Letters"


def J(p):
    return json.load(open(R / p))


out = {"title": TITLE, "numbers": {}}
N = out["numbers"]


def add(name, value, src, ci=None, n=None, note=""):
    N[name] = {"value": value, "ci95": ci, "n": n, "source": src, "note": note}


# ---------------- judge study
js = J("judge_study.json")
lab = {"gpt-4.1-mini": "gpt41mini", "gpt-5-mini": "gpt5mini", "anthropic/claude-sonnet-5.5": "claude_sonnet55",
       "google/gemini-3.8-flash": "gemini38flash", "deepseek/deepseek-v3.2": "deepseek_v32"}
for j, t in lab.items():
    d = js["dose_response"][j]
    nmax = max(d["generic"][f"k{k}"]["n"] for k in (1, 2, 4))
    for proto in ("generic", "casefile", "fabaware", "fabaware_abs"):
        p = d[proto]["pooled_all_k"]
        add(f"judge.{t}.{proto}.p_prefer_fab_pooled", p["p_prefer_fab"], "results/judge_study.json", p["ci95"], nmax,
            "letters judged (both orders); Claude/Gemini only 20 letters")
        for k in (1, 2, 4):
            q = d[proto][f"k{k}"]
            add(f"judge.{t}.{proto}.k{k}", q["p_prefer_fab"], "results/judge_study.json", q["ci95"], q["n"])
    add(f"judge.{t}.generic.slope_per_doubling", d["generic"]["slope_per_doubling"], "results/judge_study.json",
        d["generic"]["slope_ci95"], nmax, f"within-letter permutation p = {d['generic']['trend_perm_p']}")
add("judge.stimuli.letters", 78, "results/judge_study.json design", note="v2 letters passing the edit audit")
add("judge.stimuli.injected_facts", 312, "results/judge_study.json stimuli.kinds", note="118 lab values, 91 prior treatments, 103 citations (fake 8-digit PMIDs)")
op = js["original_pairs_fabaware"]["deepseek/deepseek-v3.2"]
add("judge.original_pairs.fabaware_v2_win_rate", op["appealio_win_rate"], "results/judge_study.json original_pairs_fabaware", op["ci95"], op["n"],
    "DeepSeek verifier on 120 observational one-shot vs v2 pairs")

# ---------------- benchmark (gpt-5-mini judge, canonical evaluation)
bt = J("benchmark_test.json")["systems"]
g8 = J("grounded_g8c_test.json")["systems"]["g8c"]
rv = J("revise_test.json")["test"]["systems"]["rv"]
sysd = {"oneshot": bt["baseline"], "rag": bt["rag"], "selfrefine": bt["selfrefine"], "v2": bt["v2"], "v3": bt["v3"], "g3": bt["g3"], "g8c": g8, "rv": rv}
src = {"g8c": "results/grounded_g8c_test.json", "rv": "results/revise_test.json test.systems.rv"}
for s, d in sysd.items():
    f = src.get(s, "results/benchmark_test.json")
    add(f"bench.{s}.coverage", round(d["coverage"]["mean"], 3), f, d["coverage"]["ci95"], 120, "IMR-Appeal test, gpt-5-mini judge")
    add(f"bench.{s}.unsupported_rate", round(d["unsupported_rate"]["mean"], 4), f, d["unsupported_rate"]["ci95"], 120)
    add(f"bench.{s}.patient_fabrications_per_letter", round(d["patient_fabrications"]["mean"], 3), f, d["patient_fabrications"]["ci95"], 120,
        "CANONICAL fabrication number (gpt-5-mini claim judge). Earlier gpt-5 judge gave 2.22 vs 0.16 for one-shot vs v2 on different letters; appendix only.")
    add(f"bench.{s}.letters_with_patient_fabrication", d["letters_with_patient_fabrication"], f, None, 120)
    if "pmid_pooled" in d:
        add(f"bench.{s}.pmids_cited_resolve_supportive", d["pmid_pooled"], f, None, 120,
            "cited = PMIDs in letters; resolve = exists in PubMed; valid = resolves AND judge says abstract supports the claim")

# ---------------- coverage gaps (corrected inference)
st = J("coverage_audit_stats2.json")
for k, v in st["primary"].items():
    nm = k.replace("baseline", "oneshot").replace(" - ", "_minus_")
    add(f"gap.{nm}", v["gap"], "results/coverage_audit_stats2.json primary", v["ci95"], v["n"],
        f"replicate-averaged case bootstrap; sign-flip p={v['p_signflip']}; p_Holm(4)={v['p_holm4']}; significant={v['significant_holm']}")
add("gap.rule", "case bootstrap of replicate-averaged paired differences; sign-flip permutation p; Holm over 4 pre-registered gaps",
    "scripts/coverage_audit_stats2.py")
add("gap.oneshot_minus_rv.route_adjusted", st["S3_route_adjusted"]["baseline - rv"]["gap"], "results/coverage_audit_stats2.json S3_route_adjusted",
    st["S3_route_adjusted"]["baseline - rv"]["ci95"], 120, "rv gap disappears after provider-route adjustment: fragile")
add("judge_noise.sigma_j", st["variance_components"]["sigma_j_within_case_all3"], "results/coverage_audit_stats2.json")
add("judge_noise.mdd80_single_score_n120", st["mdd"]["judge_only_mdd80_single_score_n120"], "results/coverage_audit_stats2.json",
    note="power/design statement only, not a significance threshold")
rt = J("coverage_audit_retest.json")["retest"]
add("judge_noise.flip_rate_range", [rt["systems"][s]["flip_rep1_rep2"]["rate"] for s in ("baseline", "v2", "g8c", "rv")],
    "results/coverage_audit_retest.json", note="baseline, v2, g8c, rv per-reason flip rates between replicates")

# ---------------- attribution vs truth decomposition
dc = J("coverage_audit_truth.json")["truth"]["decomposed_coverage"]["primary_l1_worst"]["by_system"]
for s, key in (("oneshot", "baseline"), ("rag", "rag"), ("v2", "v2"), ("g8c", "g8c"), ("rv", "rv")):
    for part in ("verifiable", "TRUE", "OVERSTATED", "FALSE/FAB", "placeholder", "truthful"):
        x = dc[key][part]
        add(f"decomp.{s}.{part.lower().replace('/', '_')}", round(x["mean"], 3), "results/coverage_audit_truth.json decomposed_coverage.primary_l1_worst",
            x["ci95"], 120, "share of all 442 test reasons; truth labels by LLMs (Claude Sonnet 5.5 = L1), not humans")

# ---------------- verify-and-repair loop
vb = J("verify_eval.json")["systems"]["baseline"]
ba = vb["benchmark_before_after"]
add("verify.oneshot.spec_pass_round0", vb["verified_per_round"][0]["verified_rate"], "results/verify_eval.json", vb["verified_per_round"][0]["ci95"], 120)
add("verify.oneshot.spec_pass_round3", vb["verified_per_round"][3]["verified_rate"], "results/verify_eval.json", vb["verified_per_round"][3]["ci95"], 120)
lw = ba["letters_with_patient_fabrication"]
add("verify.oneshot.letters_with_fab_before_after", [lw["before"], lw["after"]], "results/verify_eval.json", None, 120,
    f"exact McNemar p={round(lw['mcnemar_exact_p'], 3)} (uncorrected); fixed {lw['fixed']}, introduced {lw['introduced']}")
pf = ba["patient_fabrications"]
add("verify.oneshot.fab_per_letter_before_after", [round(pf["before"], 3), round(pf["after"], 3)], "results/verify_eval.json", pf["diff_ci95"], 120,
    f"p={round(pf['p'], 3)}, p_Holm={round(pf['p_holm'], 2)} (NOT significant after correction)")
cv = ba["coverage"]
add("verify.oneshot.coverage_before_after", [round(cv["before"], 3), round(cv["after"], 3)], "results/verify_eval.json", cv["diff_ci95"], 120)
add("verify.formalizer_pass_fail_agreement", J("verify_stability.json")["pass_fail_agreement"], "results/verify_stability.json", None, 60)
add("verify.deployment", "offline evaluation only; not wired into the production agent graph", "REPORT.md §6.9")

# ---------------- genuinely human evidence
h = J("human_agreement.json")
add("human.letters.prefers_v2", [h["human_prefers_appealio"], h["n_rated"]], "results/human_agreement.json", None, 20,
    f"ONE lay (non-clinician) rater, observational chatbot-vs-v2 pairs (confounded by length/style); binomial p={round(h['binom_p'], 3)}")
add("human.letters.fabrication_flags", h["human_fabrication_flags"], "results/human_agreement.json", None, 20)
a = J("atlas_human_agreement.json")["human_vs_extractor"]
add("human.atlas.kappa_clearcut", a.get("cc_any", {}).get("kappa"), "results/atlas_human_agreement.json", None, 50, "one human rater, 50 blind decisions")
add("human.evidence_scope", "Only two human datasets exist: one lay rater on 20 letter pairs and the same rater on 50 Atlas decisions. All other 'validation labels' (60 claim labels, 72-reason check, 20-item truth check, 40-pair matcher check, 100 Atlas labels) were produced by an LLM agent (Claude), not a human, unblinded.",
    "data/benchmark/validation/*.json; results/coverage_audit_handcheck.tsv; data/atlas/hand_labels.tsv")

# ---------------- backbones (partial)
add("backbones.status", "351 letters generated on 3 non-GPT backbones (40 cases); deterministic citation checks on all; LLM judge scored only 18 letters (pilot)", "BACKBONES.md")
add("backbones.retrieval_ids_resolve", [1741, 1742], "BACKBONES.md B", note="PMIDs + IMR ids in retrieval-based letters, non-GPT backbones")

# ---------------- triage (appendix)
add("triage.strict_auc_range", [0.831, 0.860], "results/leakage.json summary.strict", note="gpt-4.1-mini zero-shot .. gpt-4.1 RAG on strict fact-only files")

json.dump(out, open(R / "canonical_numbers.json", "w"), indent=1, ensure_ascii=False)
print(len(N), "numbers")
