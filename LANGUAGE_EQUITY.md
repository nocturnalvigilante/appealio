# Language-access equity: does Appealio work as well for non-English speakers?

Many California health-plan members do not write in English. Spanish, Chinese, Vietnamese, Tagalog and Korean are the top threshold languages, the ones plans must serve. A tool that works well only in English would add a language barrier to an appeal process that already has one. This study runs the production pipeline on the same cases written in English, Spanish, Simplified Chinese, Vietnamese and Tagalog, and compares the results.

Code: `scripts/language_equity.py` (stages `translate → verify → triage → letters → phi → read → analyze`); new modules `appealio/language.py` (translate-first path, in-language patient summary, language detector) and `appealio/privacy_multilingual.py` (language-aware scrubber). The core pipeline is unchanged. Results: `results/language_equity.json`, `results/figures/language_equity.png`. Cached inputs and outputs: `data/language_equity/`.

## Headline

| | What we found | Why it matters |
|---|---|---|
| Triage, group level | **No language gap.** AUC, calibration and "worth appealing" rates for each language are within noise of English. Every four-fifths ratio passes; no test survives Holm correction. | A Spanish- or Vietnamese-speaking group is not told "weak case" more often than English speakers. |
| Triage, individual level | **The same case gets a different number in another language.** The calibrated probability moves 11–17 points from the English twin (Spanish 0.17, Vietnamese 0.16). That is 5–11 points *beyond* rerun noise, and the excess is significant for all four languages. | A patient sees a number that depends on the language they wrote in, not just on their case. |
| Root cause | **The English PHI scrubber destroys non-English text.** spaCy's English NER tags ordinary words as names: 32 words per Spanish message, 41 per Vietnamese and 57 per Tagalog, which is 27–43% of all words. Vietnamese *không* ("not") becomes `[NAME]`, so "không cần thiết" (not necessary) becomes "[NAME] thiết". | The clinical facts, and even the plan's stated reason, are corrupted before any model sees them. |
| Privacy | **The scrubber also leaks identifiers in other languages:** 51% of identifiers in Chinese letters (names in characters, 年月日 dates, Chinese addresses), 20% in Vietnamese, 7% in Spanish, against under 1% in English. | Non-English speakers' PHI would be sent to the API. |
| Letters | **Spanish intake produces Spanish IMR letters:** 9 of 12, which the English IMR submission cannot use. Vietnamese letters had more made-up facts (1.5 vs 0.33 per letter; not significant at n = 12). | The core product fails outright for the largest non-English group. |
| Mitigation | **A language-aware local scrubber, then translation to English, fixes all of the above.** Excess instability falls to about 3 points in every language. PHI leaks fall to 3–5% on unseen letters. Every letter comes out in English, and Spanish reason coverage is 0.91. | Closes the gaps at about $0.001 more per case, with no change to the core pipeline. |

![Language equity](results/figures/language_equity.png)

## 1. Method

**Cases.** 100 outcome-blind 2024–25 test case files (leak-free, seed 2026; 69 overturned), from the same `data/processed/test.jsonl` as REPORT §5.

**Translation.** gpt-4.1 first rewrote each case file as the message a patient would type, in first-person plain English (**the comparator**). It then translated that message into Spanish, Simplified Chinese, Vietnamese and Tagalog "the way a patient in California would naturally write it". The comparator is the English *patient message*, not the case file, because both then share register and pipeline path. Only the language differs. Rewriting into patient voice itself costs AUC: case file 0.884 vs English message 0.794, ΔAUC −0.09 [−0.15, −0.04]. This is consistent with the documentation-language leakage in REPORT §5.2, which a patient's own words do not carry.

**Translation check** (`verify`). 28 cases per language were back-translated by a different model family (Gemini 3.8 Flash). Claude Sonnet 5.5, a third family, then judged whether a reviewer could decide differently from the back-translation:

| | Spanish | Chinese | Vietnamese | Tagalog |
|---|---|---|---|---|
| Equivalence score (1–5), mean | 4.64 | 4.46 | 4.43 | 4.54 |
| Score ≥ 4 | 96% | 96% | 93% | 100% |
| Plan's denial reason preserved | 100% | 100% | 100% | 100% |
| Embedding cosine, back-translation vs English | 0.974 | 0.959 | 0.962 | 0.978 |

For scale, the cosine between the English message and its own source case file is 0.83, and between two different cases 0.52. The flagged issues are nuances, such as "functionally complete" becoming "near-complete" tear or "alcohol" becoming "hard liquor". No translation lost the denial reason. Differences below are therefore not translation errors.

**Triage** (`triage`). This is the production path, as in `agent.py`: local scrub, then gpt-5-mini intake, then retrieval of 8 past decisions, then the gpt-4.1-mini logprob decision model (router τ = 0), then Platt calibration. "Worth appealing" uses the deployed harm-weighted threshold (p ≥ 0.22, `triage.worth_appealing`). Statistics:
- 2,000 case-resampled bootstrap CIs;
- paired Wilcoxon on Δp vs English;
- exact McNemar on decisions;
- paired-bootstrap ΔAUC;
- Holm correction within each family.

**Noise floor.** Intake is a sampled LLM call, so we reran the English and Spanish pipelines on identical text. English reruns move p by 0.057 on average, with 8/100 decision flips.

**Letters** (`letters`). For 12 overturned cases in the letter-evaluation pool, the full v2 agent ran on the English, Spanish, Chinese and Vietnamese messages (48 letters). Each letter was scored with `scripts/eval_letters.py`'s gpt-5 judge against the reviewer's decisive reasons already extracted for `results/letters_v2.jsonl`, plus PubMed verification. A patient summary in the patient's language (gpt-5-mini, 6th-grade target) was generated from each English letter. Budget limited the sample to 12 cases per language rather than 30 (§5).

**Readability** (`read`). Readability formulas were used where they exist: Flesch–Kincaid for English, INFLESZ/Szigriszt-Pazos and Fernández-Huerta for Spanish, sentence length for the others. Every summary was also rated by a Gemini 3.8 Flash rubric: grade level, plain language, faithfulness to the letter, and unnatural phrasing.

**PHI** (`phi`). The held-out synthetic denial letters from `results/privacy_v3_heldout.json` (planted names, IDs, DOBs, addresses, phones, emails, SSNs) were translated by gpt-4.1 the way a plan's translated notice would read: local date formats, and Chinese-character names for Chinese. The local scrubbers were then run. Leak criteria are those of `scripts/privacy_eval.py`; a Chinese name leaks if any two-character piece survives.

## 2. Triage parity (n = 100 per language)

Production pipeline (native):

| | English | Spanish | Chinese | Vietnamese | Tagalog |
|---|---|---|---|---|---|
| AUC [95% CI] | 0.794 [0.70, 0.88] | 0.773 [0.68, 0.86] | 0.818 [0.73, 0.90] | 0.777 [0.69, 0.86] | 0.780 [0.69, 0.87] |
| ΔAUC vs English | – | −0.020 [−0.11, 0.07] | +0.024 [−0.04, 0.10] | −0.016 [−0.10, 0.08] | −0.013 [−0.09, 0.07] |
| ECE [95% CI] | 0.116 [0.08, 0.21] | 0.117 [0.09, 0.23] | 0.161 [0.10, 0.25] | 0.138 [0.10, 0.24] | 0.127 [0.09, 0.22] |
| Mean p | 0.624 | 0.603 | 0.634 | 0.614 | 0.658 |
| Mean Δp vs English [CI] | – | −0.021 [−0.08, 0.03] | +0.010 [−0.03, 0.05] | −0.010 [−0.06, 0.04] | +0.034 [−0.01, 0.08] |
| "Worth appealing" rate | 0.72 | 0.76 | 0.76 | 0.77 | 0.80 |
| Four-fifths ratio vs English [CI] | – | 1.06 [0.95, 1.19] | 1.06 [0.96, 1.16] | 1.07 [0.96, 1.19] | 1.11 [1.01, 1.22] |
| Equal opportunity (TPR) ratio [CI] | – | 0.98 [0.88, 1.10] | 1.00 [0.91, 1.10] | 0.97 [0.88, 1.05] | 1.02 [0.94, 1.09] |
| **Mean \|Δp\| vs English** | (rerun 0.057) | **0.170** | 0.106 | **0.160** | 0.133 |
| Excess \|Δp\| over rerun noise [CI] | – | **+0.114 [0.07, 0.16]** | +0.049 [0.02, 0.09] | **+0.103 [0.06, 0.15]** | +0.076 [0.04, 0.11] |
| Retrieval overlap with English (top-8) | – | 0.52 | 0.52 | 0.39 | 0.70 |
| Words deleted by the scrubber | 0.2% | 27% | 1% | 27% | 43% |

- **No group-level disparity.** The min/max four-fifths ratio across all five languages is 0.90 [0.81, 0.95], and English is the *lowest* group. All 12 paired tests (Δp, McNemar, ΔAUC) have p_Holm ≥ 0.46. Equal-opportunity ratios are 0.97–1.02. A model that silently under-served a language would show up here, and none does.
- **But individual estimates are unstable across languages.** The excess |Δp| is significant for every language (all CIs exclude 0). It is largest where the scrubber deletes most (Spanish, Vietnamese) and smallest for Chinese, which the scrubber barely touches. Retrieval also drifts: Vietnamese shares only 39% of its 8 retrieved precedents with the English twin. The errors are symmetric, so group rates balance out, but a given patient sees a different number. This matters because the app shows that number with its basis (REPORT §7.1).
- **Mechanism, by example.** Spanish "inyección de Monovisc en mi rodilla derecha" ("Monovisc injection in my right knee") reaches intake as "inyección de Monovisc en mi [NAME]". Vietnamese "nói là không cần thiết về mặt y tế" ("said it is not medically necessary") reaches intake as "nói là [NAME] thiết về mặt y tế", which deletes the negation in the plan's reason.

## 3. Letter parity (12 cases per language, paired with the English-message letter)

| | English | Spanish | Chinese | Vietnamese | Spanish, translate-first (n=8) | Vietnamese, translate-first (n=8) |
|---|---|---|---|---|---|---|
| **IMR letter written in English** | 12/12 | **3/12** | 11/12 | 10/12 | **8/8** | 8/8 |
| Reviewer-reason coverage [CI] | 0.79 [0.67, 0.90] | 0.77 [0.60, 0.92] | 0.83 [0.73, 0.94] | 0.88 [0.79, 0.96] | 0.91 [0.81, 1.00] | 0.88 [0.75, 1.00] |
| Δ coverage vs English [CI] | – | −0.02 [−0.17, 0.08] | +0.04 [−0.06, 0.15] | +0.08 [0.00, 0.19] | +0.09 [0.03, 0.19] | +0.06 [−0.06, 0.16] |
| Made-up facts / letter [CI] | 0.33 [0, 0.75] | 0.25 [0, 0.50] | 0.50 [0.08, 1.08] | **1.50 [0.42, 3.08]** | 0.75 [0.13, 1.75] | 0.50 [0, 1.25] |
| Letters with ≥ 1 made-up fact | 3 | 3 | 4 | 6 | 3 | 2 |
| Fake PMIDs | 0 | 0 | 0 | 0 | 0 | 0 |
| Critic-approved | 9 | 6 | 7 | 10 | 7 | 4 |
| Patient summary in patient's language | 12/12 | 12/12 | 12/12 | 12/12 | 8/8 | 8/8 |

- **The Spanish pipeline mostly writes Spanish letters.** Intake copies the patient's Spanish into the case file (11/12 case files stayed Spanish), and the drafter follows the case file's language. The letter cannot be submitted to an English IMR as is. This is the largest practical failure in the study. Translate-first fixed it in 8/8 cases.
- **Vietnamese letters had the most made-up facts** (1.5 vs 0.33 per letter; Δ +1.17 [−0.08, 2.84], p_Holm = 1.0 at n = 12). In the examples, the drafter fills gaps the scrubber created (`[NAME] thiết`), or restates facts the judge cannot match to the English case file. Translate-first gave 0.50. Neither difference is significant; the direction is the one this project treats as a safety failure (REPORT §6.5).
- No coverage or fabrication difference survives Holm correction (all p_Holm = 1.0). With 8–12 letters per arm, only large gaps could be detected.

## 4. Patient-facing comprehensibility and PHI

**Summaries** (12 per language, one per native-pipeline letter; target 6th grade):

| | English | Spanish | Chinese | Vietnamese |
|---|---|---|---|---|
| Formula | FK grade 8.6 | INFLESZ 60.3 ("normal"); Fernández-Huerta 72 | 24.9 characters/sentence | 18.5 words/sentence |
| Judged US grade level | 7.9 | 7.7 | 7.6 | 7.7 |
| Plain language (1–5) | 4.25 | 4.00 | 4.00 | 3.75 |
| **Faithful to the letter (1–5)** | **4.50** | 3.67 | 3.75 | 3.67 |
| Summaries with ≥ 1 judged error | 6/12 | 11/12 | 12/12 | 12/12 |
| Unnatural phrases per summary | 0.25 | 1.42 | 2.08 | **3.17** |

- All summaries are in the right language. They read at about grade 7.5–8 in every language, so **no language is harder to read, but none meets the 6th-grade target**.
- **Non-English summaries are less faithful to the letter** (3.7 vs 4.5; nearly every one has a judged error, against half of English ones) and less natural: Vietnamese averages 3.2 unnatural phrases. A patient who cannot read the English letter relies on the summary alone, so its errors go uncaught. The rater is a single LLM (Gemini) with no native-speaker check, so treat these numbers as indicative.

**PHI leaks.** The production scrubber was scored on 37 letters never used for tuning; the language-aware v2 on 17 letters generated after v2 was frozen.

| Identifiers leaked | English | Spanish | Chinese | Vietnamese | Tagalog |
|---|---|---|---|---|---|
| Production scrubber (n = 37 letters) | 1.4% [0.3, 2.7] | 6.5% [4.1, 9.2] | **49% [45, 53]** | **18% [16, 21]** | 7.4% [5.0, 9.9] |
| Production, same 17 letters as v2 | 0.6% | 7.1% | 51% | 20% | 4.5% |
| Language-aware v2 (17 unseen letters) | 0.6% [0, 2.0] | 3.2% [1.3, 5.7] | 4.5% [1.3, 8.5] | 5.2% [2.0, 8.5] | 3.9% [1.3, 6.5] |
| Letters with any leak, production → v2 | 1 → 1 | 9 → 5 | 17 → 5 | 17 → 7 | 7 → 6 |

- Production leaks **every** Chinese-character name, 年月日 date and Chinese address, all Vietnamese "ngày 18 tháng 4 năm 1952" dates, and member IDs behind non-English labels ("ID de miembro: BH-447-991-02").
- **Honest history:** the first language-aware version (v1) did *worse* than production on Spanish (7.7% vs 6.5%), because it dropped the spaCy NER that caught "Warren, Lisa M."-style names. v2 added label/line name rules after that test and was then scored on fresh letters (v1 results: `data/language_equity/scrubber_v1_results.json`). Remaining v2 leaks are mostly Latin-script names in unusual positions, plus one masked SSN that production also misses.
- **Over-scrubbing fixed:** v2 deletes 0–0.05 words per patient message, against 32–57 for production. The English path is unchanged.

## 5. Mitigation: language-aware scrub, then translate to English

`language.triage(..., mode="translate_first")` and `language.run(..., mode="translate_first")` first scrub locally with `privacy_multilingual`, so identifiers never reach the translation call. gpt-4.1-mini then translates the text to English, and the unchanged pipeline runs. The `ml_scrub` arm (better scrubber, no translation) isolates the scrubber's contribution.

| Excess \|Δp\| over rerun noise [CI] | Spanish | Chinese | Vietnamese | Tagalog |
|---|---|---|---|---|
| Production | 0.114 [0.07, 0.16] | 0.049 [0.02, 0.09] | 0.103 [0.06, 0.15] | 0.076 [0.04, 0.11] |
| Language-aware scrubber only | 0.054 [0.03, 0.08] | 0.041 [0.01, 0.07] | 0.069 [0.04, 0.10] | 0.007 [−0.02, 0.03] |
| **Scrub + translate-first** | **0.030 [0.01, 0.05]** | **0.034 [0.01, 0.06]** | **0.034 [0.01, 0.06]** | **0.030 [0.01, 0.06]** |
| AUC, translate-first (production) | 0.828 (0.773) | 0.821 (0.818) | 0.859 (0.777) | 0.838 (0.780) |

- The scrubber fix alone removes half the instability; translating to English removes most of the rest, including retrieval drift (top-8 overlap with English rises to 0.71–0.79). Translate-first ΔAUC vs production is +0.00 to +0.08 (Vietnamese +0.082 [−0.006, 0.16]). None is significant after Holm, but all point the same way.
- Group parity is kept: the four-fifths min/max ratio is 0.91 [0.82, 0.95] and the equal-opportunity ratios are 0.98–1.10.
- Letters: 16/16 in English; Spanish coverage 0.91; Vietnamese made-up facts 0.50 (above).
- Cost: one gpt-4.1-mini translation, about $0.0005 per case.

**Recommendation** (not implemented in the production graph, which other work owns):
- route non-English input through `privacy_multilingual.scrub` and `language.to_english` before intake;
- always pin the letter to English;
- return `language.patient_summary` in the patient's language;
- route the summary to a human or native-speaker review, given its lower faithfulness.

## 6. Limitations

- **Synthetic patients.** The messages are LLM translations of LLM rewrites of neutralized case files. Real patients write shorter, mix languages, misspell, and send photos of translated plan notices. Back-translation shows meaning is preserved, not that the register is authentic.
- **Small letter sample.** Letters used 12 cases per language (8 for translate-first), not 30, because the full agent costs about $0.10 per letter scored and the total budget was $10. Letter differences are directional only; no letter test survives Holm.
- **Judges share the pipeline's family.** The letter judge is gpt-5 and reads the *English* case file, so a fact the patient stated in Vietnamese but phrased differently can be counted as "made up". Readability was rated by one model (Gemini) with no native-speaker check. The equivalence judge (Claude) and back-translator (Gemini) are from outside OpenAI.
- **Scrubber development and test overlap.** The language-aware scrubber was developed on letters 0–22 and is scored on only 17 unseen letters per language (CIs ±3–4 points). Its triage arms ran with v1, which differs only in name rules that rarely fire on the name-free patient messages. Korean, the fifth threshold language, was not tested.
- **The comparator is noisy.** The English-message triage itself varies between runs (|Δp| 0.057, AUC 0.794 vs 0.797). Excess-instability estimates are relative to that floor, and the translate-first AUCs exceeding English may partly reflect it.
- **Spend:** OpenAI **$9.21** of $10; OpenRouter **$1.38** of $2, of which about $0.30 was an accidental duplicate readability run, discarded. All calls are logged in `logs/eval_language_equity.jsonl`.
