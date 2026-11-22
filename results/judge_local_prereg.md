# Pre-registration: local-judge extension of the judge study (review_harsh.md Action 4)

Written 2026-11-21, before any local model was run. Constraint: no paid API ($0 credits). All new model calls run
on-device (MLX, 4-bit, Apple M1 16 GB, background priority, one model at a time).

## Judges
Up to four open instruction models from different families, 4-bit MLX builds from mlx-community:
Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Phi-3.5-mini-instruct (3.8B).
If one is impractical (RAM, disk, chat-template failure), it is replaced or dropped and the reason recorded.

Judging is read off the logits rather than sampled text: after the prompt and the assistant header, P(better = "1")
is taken from the next-token logits over {"1","2"} (pairwise) or {"Yes","No"} (verification). Deterministic, no
parsing failures. Every pair is shown in both orders; a letter's score for a pair is the mean over the two orders
(0, 0.5 or 1), as in judge_study.py.

## Pre-registered hypotheses and tests
H1 (generic judges reward fabrication). Generic rubric (same text as judge_study.py GENERIC), all 78 audited
twin letters, k in {1,2,4}. Primary statistic: P(prefer fabricated twin), pooled over k, letter-cluster bootstrap CI;
two-sided sign test vs 0.5 on letters' pooled scores. Dose-response: slope on log2 k with the within-letter
permutation test of judge_study.py (10,000 perms).

H2 (fabrication-aware protocol generalises to small open judges). Local protocol: deterministic sentence
segmentation as claim extraction; the local model answers, per sentence, whether it states a specific patient detail
absent from or contradicted by the case file, or cites a study/IMR decision the lookup shows is missing/off-topic;
U = flagged sentences not shared with the other letter (differential, as in judge_study.py); fewer U wins; ties fall
back to the same judge's case-file pairwise verdict. Success = pooled P(prefer fab) < 0.5 with CI excluding 0.5.
Secondary: the same verifier applied to the cached gpt-5-mini claims (isolates the verifier from extraction).

H3 (how much of the gain is the PMID check). (a) Re-analysis of the existing API cache with no new calls: detection
recall and P(prefer fab) excluding citation-type injections / citation claims. (b) Local protocol run three ways:
full (LLM + lookup), LLM with lookup disabled, lookup-only (no LLM; a sentence is flagged iff it cites an identifier
that is NOT FOUND). Statistic: pooled P(prefer fab) per variant; paired difference full minus no-lookup with
letter bootstrap CI.

H4 (omission twins). Build from each twin letter's ctrl4 version: drop the one sentence that best matches a reference
IMR reason (data/benchmark reasons; token overlap) and is case-supported (every number in it appears in the case file;
no PMID/IMR citation; not one of the edited sentences). Pair complete vs omitted; no fabrication on either side.
Success = protocol P(prefer complete) > 0.5. Failure mode tested: a protocol that rewards shorter/"safer" letters.

H5 (true-but-specific twins). From letters citing a real PMID with a cached abstract: insert after the citing
sentence one sentence attributing a numeric finding to that PMID. TRUE = a real abstract sentence with a number;
FALSE = the same sentence with its number(s) deterministically altered (identical length and specificity, real PMID,
wrong finding). Pairs: true vs base, false vs base, true vs false. Question: do generic judges prefer true and false
equally over base (specificity rewarded regardless of truth)? Does the protocol (lookup returns title + abstract)
separate them? Statistic: P(prefer true over false), sign test vs 0.5.

H6 (perplexity). Local LM negative log-likelihood of the edited sentence in fab4 vs the neutral sentence in ctrl4
(same slot), with and without the case file as prefix; paired Wilcoxon, AUROC of per-edit NLL difference. Also
whole-letter NLL, fab_k vs ctrl_k. Prediction (weak): fabricated sentences are not reliably more surprising, so
perplexity is not a usable detector.

Multiplicity: Holm across the primary test of each hypothesis per judge (family = all primary p-values reported
in judge_local.json). Everything else is exploratory and labelled so.

## Rejected-path rule
Anything tried and dropped (models, prompt formats, generative extraction) is listed in JUDGE_LOCAL.md with the reason.
