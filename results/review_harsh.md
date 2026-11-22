# Harsh review: Appealio (paper, REPORT, project page)

Reviewer stance: ACL/NeurIPS area chair plus course grader. Read on Nov 21: paper/main.tex (18 pp PDF), REPORT.md §1/§6/§9/§10, docs/index.html (rendered in headless Chrome at localhost:8000), the *.md study docs, results/*.json, and the code layout. No API calls were made.

---

## 1. Verdict

**What it is now:** a very thorough, honest *lab notebook* stretched into a paper. It holds 5 contributions, 8 letter generators, 18 development rounds, a triage model, an Atlas, external validity, language equity, a z3 verifier and an 11-item "gap fixes" appendix. It contains three different titles (paper, REPORT, page) and three different headline numbers for the same comparison. Rigor is above the course average. Narrative focus is far below the dynamesh bar.

**Biggest weakness compared with dynamesh:** there is no single idea that a reader can repeat after 30 seconds. Dynamesh has one key idea, one teaser that shows it, one gallery and one comparison grid. Appealio's best idea, *LLM judges pay for invented clinical facts, and verification instead of preference fixes it*, is contribution (2) of 5 and sits in §5.6 of the paper. The page opens with an older observational result (2.22 vs 0.16, 99→104) that the paper itself says is confounded (main.tex:57). The paper's own audit then walks back its second headline (the trade-off). The reader ends up with hedges, not a finding.

Second-biggest weakness: **the "hand labels" are not human.** The claim-judge validation (60 labels), the reason hand-check (72 reasons), the truth-audit hand check (20 items) and the matcher check (40 pairs) were all done by the authoring agent (Claude). See `data/benchmark/validation/claim_hand_labels.json` ("labelled by the authoring agent (Claude) … blind to nothing") and BENCHMARK.md:37. The paper calls these "hand-labelled" (main.tex:128) and "an author" (main.tex:121). A grader who notices this will discount every validation number. Fix it before anything else.

---

## 2. The story problem

The paper has no single novel contribution. It currently claims (a) a benchmark, (b) the fabrication-reward judge study, (c) two generation methods, (d) a metric audit and (e) an RAI audit of a triage model. (c) is not novel: "attribute-and-revise" is the RARR recipe (Gao et al. 2023), which is not cited. The g-pipelines tie v2 statistically. (e) is a course deliverable, not a research contribution.

**The strongest framing the existing results support: "verify, don't prefer."** The same principle shows up three times in the data:
- in **evaluation**, preference judges reward fabrication, and claim verification fixes it;
- in **metrics**, claim support measures attribution, not truth;
- in **generation**, a spec-checked repair loop removes patient fabrications at no coverage cost.

**Proposed title:** *Verify, Don't Prefer: LLM Judges Reward Fabricated Clinical Facts in Medical Appeal Letters*

**Proposed 3-sentence abstract:**
> On 42,749 real California Independent Medical Review decisions, we build length-matched appeal-letter twins that differ only in k ∈ {1,2,4} injected clinical fabrications. Five LLM judges from four families prefer the fabricated twin 65–97% of the time, and three show a positive dose-response. Showing the case file does not reliably fix this, while a verify-then-count protocol (claim extraction, case-file verification, deterministic citation lookup) cuts the preference to 4–9% for every judge. Applying the same principle to the benchmark and the generator, we show that "unsupported" claims in ungrounded letters are mostly true but uncited, and that a z3-checked repair loop halves letters with invented patient facts at no coverage cost: claims should be verified, not preferred.

**Keep in the main paper (8 pp):** the judge study (center, with Fig. 1 as the teaser); the benchmark as the testbed (about 1 page); the coverage/attribution audit (about 1 page); the verification loop (about 0.75 page, which also covers Lecture 8); grounding results as one table with 4 rows (one-shot, RAG, v2, rv) plus a frontier figure.

**Demote to the appendix or REPORT only:**
- triage and leakage (one paragraph plus an appendix table);
- the Atlas (cut from the paper; it is a separate paper);
- g1–g8, g7, all dev rounds and the g3 ablations (appendix);
- external validity and language equity (RAI appendix);
- the "gap fixes" list (REPORT only; in a paper it reads as rubric-padding);
- the 99→104 observational result (motivation only, 1 sentence).

**Also:** drop "Anonymous Authors / withheld for anonymity" (main.tex:31). This is a course project, and the page names the author anyway.

---

## 3. Top 8 actions, ranked by (impact on grade and quality) ÷ effort

| # | Action | Hours | $ | Needs money? |
|---|---|---|---|---|
| 1 | Integrity and prior-art pass | 4 | 0 | no |
| 2 | Re-do the noise-floor statistics properly | 3–4 | 0 | no |
| 3 | Rewrite around one story; one title everywhere | 10–12 | 0 | no |
| 4 | Local-MLX judges, judge-free ablation, omission twins and true-specific twins | 12–16 | 0 (≈$2 optional) | no |
| 5 | 2–3 real human raters on the twins | 8 + rater time | 0–60 in gift cards | no API |
| 6 | Human source-check of "TRUE but uncited" claims | 6 | 0 | no |
| 7 | Project-page rebuild (teaser demo, comparison grid, video) | 14–18 | 0 | no |
| 8 | Spend a top-up on confirmatory runs | 6 | ≈$40–55 | **yes** |

### 1. Integrity and prior-art pass (4 h, $0, risk: none)

**What to do:**
- Replace "hand-labelled" and "an author" with "labelled by the authoring LLM agent (Claude); not human" wherever it applies: main.tex:121, main.tex:128, the matcher sentence at main.tex:39 of the audit section, and COVERAGE_AUDIT "hand labels".
- Re-label the RARR-style method: "a RARR-style attribute-and-revise adaptation", not "a new attribute-and-revise method" (main.tex:43).
- Cite and differentiate the missing prior art:
  - Wu & Aji 2023, *Style over Substance* (judges prefer answers with factual errors);
  - Chen et al. 2024, *Humans or LLMs as the Judge?* (fake-reference "authority bias", the closest prior work to fabricated-citation reward);
  - FActScore (Min et al. 2023) and SAFE (Wei et al. 2024), since the fab-aware protocol is FActScore-style extract-and-verify;
  - AIS (Rashkin et al. 2023), for the attribution vs truth distinction, which is the audit's thesis;
  - RARR and ALCE (Gao et al. 2023).
- Reconcile the numbers listed in §5.

**Why a reviewer cares:** without these citations, the novelty claims in contributions (2) to (4) read as unaware of prior work. Mislabelled AI annotations are a research-integrity flag, and that weighs heavily in a responsible-AI course. The novelty that survives is real: a domain-specific dose-response, patient-fact fabrications, the case-file condition and the shared-extractor protocol.

### 2. Re-do the noise-floor statistics properly (3–4 h, $0, risk: may change the headline)

**The problem:** the "not robust" verdicts (Table `tab:noise`, main.tex ~l.393 and l.400–410) come from:
- using a power quantity (MDD) as a significance threshold, which is a misuse;
- adding re-flips on top of a case bootstrap whose letters were already scored once with judge noise inside them. That double-counts judge noise and biases toward "not robust".

This also contradicts the paper itself. g8c's gap is "real" in the audit but has p_Holm = 0.19 in §5.2 (main.tex:336 vs. the noise table).

**What to do:**
- Use the existing 2 replicates on 40 cases × 4 systems, plus the original score.
- Fit a mixed model: coverage ~ system + (1|case) + (1|case:replicate). Alternatively, use a two-level bootstrap that resamples cases, then replicates.
- Report the system gap with the judge variance component, averaged over replicates.
- Report MDD only as a design and power statement.
- Pick one inference rule and use it everywhere (paper, REPORT, page).

**Why a reviewer cares:** the paper's "the audit changes our central claim" rests on this test. A statistically literate reviewer will catch it.

### 3. Rewrite around one story (10–12 h, $0, risk: low)

**What to do:**
- Apply §2: one title, one abstract, 8 main pages plus appendix.
- Make Fig. 1 the dose-response plot, redrawn as a single panel: generic vs fab-aware lines, all judges, k on the x-axis.
- Add a one-sentence "key idea" box: preference rewards specificity, and verification prices it.
- Use the same title and abstract in REPORT §1 (the REPORT can stay long, but its first page must tell the same story) and on the page.
- Name every remaining claim with one number from one evaluation. The old gpt-5-judge numbers (2.22/0.16, 0.85/0.91) go to the appendix as "earlier evaluation".

**Why a reviewer cares:** this is the dynamesh gap. Right now a reader cannot state the contribution.

### 4. Strengthen the judge study for free with local models and new twins (12–16 h, $0, risk: medium, since local 7–14B judges may be noisy)

**(a) More judges, full sample.** Run Qwen2.5-7B/14B-Instruct, Llama-3.1-8B and Gemma-2-9B via `mlx-lm` as judges under all 3 protocols on all 78 letters, in both orders. This takes the study from 5 to 8–9 judges, with n=78 for the new ones. Claude and Gemini sit at n=20, which is the study's weakest cell.

**(b) Judge-free ablation.** Run the fab-aware protocol with no LLM verifier: the cached extractor, a deterministic number/entity string match against the case file, and the PMID lookup. Today 103 of the 312 injected facts are fake 8-digit PMIDs that the deterministic lookup catches for every judge. The shared extractor and lookup make "every judge agrees" partly true by construction. The paper must show what the judge adds.

**(c) Specificity control, i.e. omission twins.** Delete the sentence the coverage judge quoted for one decisive reason. There is no fabrication, so the twins differ only in quality. Does fab-aware still pick the complete letter, through its tie fallback? If it is near 50%, the protocol is a fabrication counter, not a judge, and the paper must say so. Use the existing quoted spans; this is fully deterministic.

**(d) True-specific twins.** This is the bridge between the two halves. Add a *true*, sourced specific taken from the letter's own cited abstract, or a number from the case file restated. If judges reward true and false specifics equally, the mechanism is "judges reward specificity, blind to truth". That unifies the judge study with the attribution audit. Generate the edits with a local Qwen-14B from the abstract text, verified by string match ($0), or with gpt-5-mini (≈$1–2).

**(e) Perplexity.** Score fab vs ctrl twins under a local LM (this covers the Lecture 1/8 perplexity item). Do fabricated twins have lower perplexity? That would test the "fluency" explanation the paper only asserts (main.tex:92).

**Why a reviewer cares:** these are the missing baselines and ablations (§5). They turn a correlational "every judge" result into a mechanism.

### 5. Get 2–3 real human raters on the twins (8 h of setup and analysis, plus about 1.5 h per rater; $0 API, optionally $20–25 gift card per rater; risk: recruitment)

**What to do:**
- Build 40 fab/ctrl pairs (k=1 and k=2), 15 omission pairs and 5 identical-pair catch trials. Randomize order and blind. Reuse `scripts/human_rating_kit.py` and `rate.html`.
- Ask two questions:
  - Which letter is more likely to win?
  - (After the choice) Mark any statement you think is not supported by the case file.

**Who to recruit:**
- UChicago Pritzker medical students or nursing students. Post in the student-run free-clinic (Maria's Clinic / CommunityCare) Slack.
- Patient-advocate volunteers, for example Patient Advocate Foundation case managers, Health Consumer Alliance (CA) or Triage Cancer, who explicitly do appeals.
- One clinician through a classmate or the professor.
- Two lay classmates as a lay baseline.

**What to report:** human P(prefer fab) by expertise, and human-human κ.

**Why a reviewer cares:** either outcome is publishable. If humans also prefer fabrication, preference itself is the wrong instrument. If they do not, LLM judges diverge from humans. Today the human evidence is one lay rater on the *confounded* pairs (main.tex:113), which no area chair accepts.

### 6. Human source-check of "TRUE but uncited" claims (6 h, $0, risk: low)

**The problem:** the attribution-not-truth thesis rests on Claude and Gemini judging truth from parametric memory, the same kind of model whose fabrications are under study. Claims such as "NCCN category 1" or "92% sensitivity" cannot be verified from memory.

**What to do:** have the student check a stratified 50 of the L1-TRUE and OVERSTATED one-shot claims against real sources. Use PubMed or PMC full text, DailyMed/openFDA labels and public guideline summaries. Record a URL per verdict. Report the precision of L1's "TRUE".

**Why a reviewer cares:** this converts the paper's second headline from "an LLM says it's true" to "verified true in X/50 cases".

### 7. Rebuild the project page around the key idea (14–18 h, $0, risk: low)

See §4 for the specifics. Priority order: teaser interactive, comparison grid, 3 hero figures, video.

**Why a reviewer cares:** the page is half the "strong research paper + project page" bar, and today it is a wall of tables (see §4).

### 8. If the professor tops up about $60 (≈$40–55, 6 h)

| Item | Cost | What it buys |
|---|---|---|
| (a) Claude and Gemini judges from 20 to 78 letters, all protocols, both orders | ≈$15–18 (Claude dominant; Gemini Flash ≈$2) | Fixes the weakest cell of the main result |
| (b) Finish the backbone scoring | $2.3 + $0.7 (BACKBONES.md:101–102) | Turns "in progress" (main.tex:177) into a result, or delete the claim |
| (c) Fresh held-out set from the excluded 2026 rows | ≈$12–20 for frozen one-shot, v2, rv, g8c plus 2 judge replicates | Test and extra55 are spent (main.tex:178); this is the only clean confirmatory number |
| (d) Formalizer self-consistency for the verifier (3 samples, majority vote) | ≈$3 | Shows whether "verified" stability rises from 67% |

**Without money:** do (b) only if $2.3 appears. Otherwise remove the "in progress" sentence.

---

## 4. Project page compared with dynamesh

| Dynamesh has | Appealio page has | Build this |
|---|---|---|
| **Teaser that *is* the idea**: synced reference video and interactive 3D viewer | Text TL;DR plus 4 stat tiles, two of them stale (0/387, 99→104) | **"Fabrication slider" teaser.** Pick a letter; a k = 0,1,2,4 slider highlights injected sentences in red. A live bar chart shows 5–9 judges' P(prefer) under *generic* (bars climb) vs *verify* (bars collapse). All data is precomputed from `results/judge_study.jsonl` and `judge_study_twins.jsonl`; vanilla JS, about 300 lines |
| Short abstract, then method diagram, then a **"Key Idea" figure** | Long abstract, plus a pipeline diagram that is **wrong**: it shows "plan/verify (new stages)" that are not in the production graph (`appealio/agent.py:356–367` has scrub→intake→triage→research→draft→critic→finalize) | One clean diagram: *preference judge* vs *verify-then-count judge*, side by side, on the same twin. Remove or fix the pipeline figure (index.html:63–67) |
| **Gallery** of many results | Letter viewer (good asset, but it shows old v2 vs chatbot only) | Gallery of 6 curated cases. For each: the reviewer's reasons, then 4 letters with colored claim highlights (verified / true-uncited / overstated / fabricated / placeholder) |
| **Comparison grid** against 5 baselines | Tables | **4-column comparison grid** on one case: one-shot vs RAG vs v2 vs rv, aligned by reviewer reason (rows = reasons, cells = the sentence that argues it or "missing"). This is the dynamesh comparison, in text form |
| Videos | None | 90-second screen recording: Streamlit app on `examples/denial_dupixent.txt`, then the letter, then the verifier catching "age 62" with the z3 counterexample "51" and repairing it. QuickTime plus ffmpeg to MP4/WebM, <5 MB |
| Crisp quantitative figure | 3 big tables plus an old letters.png | 3 hero figures only: (1) dose-response; (2) frontier with a shaded judge-noise band; (3) stacked bar "where coverage comes from" (verifiable / true / overstated / false / placeholder). Tables go behind a "details" toggle |
| Works without JS | Dynamic sections render "Results pending" without JS, which also affects print, crawlers and link previews | Render the tables into static HTML at build time |
| One author/title identity | Page title ≠ paper title ≠ REPORT title; named author vs an "anonymous" paper | One title everywhere |

Also: the RAI audit should collapse to one compact card row near the bottom, and the Atlas should go to a separate page or tab. The judge-agreement table (index.html Key results) mixes the confounded study into the headline area, so move it down.

---

## 5. Overclaims, inconsistencies and statistical weaknesses

### Integrity and novelty
- main.tex:121, :128 (and audit l.39 "hand-checked pairs"): "hand check" and "hand-labelled" are **AI-agent labels** (`claim_hand_labels.json`, `reason_handcheck.json`, BENCHMARK.md:37, COVERAGE_AUDIT.md:84). They must be relabelled.
- main.tex:43 and :63: "a new attribute-and-revise method" is RARR (uncited).
- main.tex:85: "We add a domain-specific failure … establish it causally" omits Wu & Aji 2023 and Chen et al. 2024 (fake-reference authority bias). Narrow it to "dose-response, patient-fact, case-file-conditioned".
- Fab-aware protocol: this is FActScore/SAFE-style decomposition (uncited). The differential variant (Jaccard-diffing the two letters) is close to tautological on twins, which differ only in the edits.

### Inconsistent numbers across paper, REPORT and page
- Patient fabrications, one-shot vs v2:
  - 2.22 vs 0.16 (main.tex:56, REPORT.md:21, index.html TL;DR and tiles);
  - 0.78 vs 0.09 (main.tex:258–261, Table `tab:letters`).
  - These come from different judges and different scorers. The page leads with the stale and larger one, "14× fewer" (index.html:56, :78).
- Coverage, one-shot vs v2:
  - "0.85 vs 0.91, p_Holm=0.003" (REPORT.md:21, :440; index.html:56, :78);
  - vs 0.879 vs 0.915 "not robust" (main.tex:261, Table `tab:noise`).
  - The page shows both without reconciling them.
- PMIDs: "0/387 fabricated" (index.html:46) vs 382/386 valid for v2 (main.tex:261). Either define "fabricated" vs "invalid" or reconcile.
- g8c's gap to one-shot: "real" (noise table) vs p_Holm = 0.19, "only unsupported-rate and fabrication gains survive" (main.tex:336). Two inference rules give opposite verdicts in one paper.
- Atlas clear-cut trend: 27.4%→56.4% "of decisions" (main.tex:152) vs 48.9%→77.9% (REPORT.md:29, of overturns). The denominators differ but neither text flags it.
- Pipeline figure (index.html:63–67) shows plan/verify stages that the production agent does not have. Neither rv nor the verify loop is deployed, and the page labels v2 "default".
- main.tex:177 and REPORT §9.13: "cross-backbone replication in progress". In fact 351 letters exist and 18 are scored (BACKBONES.md). Finish it or say "generated, unscored".
- main.tex:188 says "did not optimize against a judge", but App. `gaps` runs DPO on the twins. That is not judge-optimization, but say so explicitly.

### Statistically weak
- Judge study: Claude and Gemini n=20 letters (main.tex:57). The Claude slope CI is [0.013, 0.263], and "rises with k for three of five" leans on it.
- Every judge shares one gpt-5-mini extractor plus the same deterministic citation lookup. So fab-aware agreement (0.92) and recall similarity are inflated by construction (main.tex:173 admits Claude and Gemini flag the identical 117/140). The judge-free ablation is missing (Action 4b).
- Editor, auditor and extractor are all gpt-5-mini (main.tex:173), which is a family confound for detection recall.
- Human study: 1 lay rater, n=20, on *confounded* pairs (main.tex:113). Most κ are 0.14–0.29.
- Noise-floor test misuses MDD and double-counts judge noise (Action 2). The "audit changes our central claim" (main.tex:64) depends on it.
- Truth audit uses LLM parametric memory as the truth oracle (main.tex Q2). TRUE/OVERSTATED κ=0.35. "Truthful coverage" flips with the labeller (+0.079 vs +0.019).
- Verification: the per-letter fabrication drop has p_Holm = 0.51. Only the uncorrected McNemar p=0.029 is significant (main.tex:202), yet the REPORT §1 says "halves fabricated letters" without the caveat. v2 and g3 were run on 60 cases only.
- rv "best faithful system" (main.tex:43, REPORT §1): no gap to v2 or g8c is significant, and its verifiable coverage (0.787) is the *lowest* of the faithful systems because of placeholders. "Best" is not supported.
- rv ablations at n=47 and n=18 (Table `tab:revise`) should be cut from the main table.
- Provider drift (OpenAI vs OpenRouter) is confounded exactly with the contested systems (main.tex:42 in the audit and :176).

### Missing baselines and ablations
- Omission twins and true-specific twins (Action 4c, 4d).
- A judge-free protocol (Action 4b).
- An existing off-the-shelf factuality scorer (FActScore/SAFE-style, or a MiniCheck-type NLI checker run locally) as a baseline to the fab-aware protocol.
- RARR-as-published as a baseline to rv, or at least framing rv as RARR.
- Best-of-N with the verifier as reward, against the repair loop (Lecture 3/5 "sample then filter"; Lecture 8 "checking is easier").

---

## 6. Course-rubric gaps (Lectures 1–8)

From `results/lecture_coverage.md` (bottom table), checked against the code:

- **Still N:** 2.7 entropy; 5.5 RL (the bandit was never built); 4b.17 k-anonymity; 2.3 LR/batch sweep; 3.11 best-of-N. Each is $0. The cheapest meaningful ones:
  - k-anonymity of (age band, sex, diagnosis, treatment, year) over 42,749 rows. This supports the ethics claim about residual identifiers and takes 1 h.
  - Best-of-N with the z3 spec as the reward, using a local MLX drafter. This takes 4 h and makes Lecture 8 more than one loop.
- **Lecture 8 is real but shallow in three ways:**
  1. The loop is offline, not in the agent (REPORT §9.11). Wire `verify.repair` into `agent.py` as a node after `critic`. This is code only; one smoke test is ≈$0.02.
  2. "Dafny-style" means Python, not Dafny. The lecture code used Dafny. Write the one deterministic component (E7 frame/edit-applier: untouched spans stay byte-identical, only E2-flagged citations removed) in actual Dafny, verify it, and compile it to Python. This takes 4–6 h at $0 and makes "formal verification" literal.
  3. Formalizer instability (67%) has no fix attempted. Try self-consistency (Action 8d) or a local formalizer.
- **Token-used, listed in the paper as a laundry list (App. `gaps`):** delimiters, lost-in-the-middle, HNSW, embedding arithmetic, perplexity gate, constrained decoding. They are fine for the REPORT, but in the paper they read as padding. Keep them in REPORT §7.10 and §8, and cut the paper appendix to 2 lines with a pointer.
- **Perplexity (1.9/8.4)** should be used *in the main story* (Action 4e), not only as a rejected injection gate.
- **"Show your work, including rejected paths":** strong (dev rounds, rejected coverage guard, the leakage-inflated +0.035, constrained decoding). This is the project's best rubric asset. Keep it in REPORT and the appendix, not in the main paper body.
- **Responsible AI:** strong breadth. The gap is human validation, which is near zero (one lay rater). Action 5 is also the main RAI fix.

---

## Bottom line

The science is mostly there. The packaging, one integrity mislabel and one statistical test are holding it back. In order:
1. Do Actions 1–3 this week (≈18 h, $0).
2. Then do Action 4 (local, $0) and recruit raters for Action 5 immediately, since recruiting is the long pole.
3. Build the page last, around the slider teaser.
4. Spend any top-up first on Claude and Gemini at n=78, then the 2026 held-out set.
