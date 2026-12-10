# Appealio

**An AI agent that turns a health-insurance denial into an appeal letter that cites only what it can prove.**

**Raj Hansini** · MPCS 57200 Generative AI, final project, University of Chicago, Autumn 2026.

| | |
|---|---|
| Website | https://nocturnalvigilante.github.io/appealio/ |
| GitHub | https://github.com/nocturnalvigilante/appealio |
| Video presentation (10.5 min) | [`docs/media/appealio_presentation.mp4`](docs/media/appealio_presentation.mp4) · full resolution on [Google Drive](https://drive.google.com/drive/folders/1zj-MHbHyPVthZF71vlMx9v6qCc2163RS?usp=sharing) |
| Full report | [`REPORT.pdf`](REPORT.pdf) (source: [`REPORT.md`](REPORT.md)) |
| Paper version | [`paper/main.pdf`](paper/main.pdf) |
| Model card / datasheet | [`MODEL_CARD.md`](MODEL_CARD.md), [`DATASHEET.md`](DATASHEET.md) |

## For the grader

**In 5 minutes:** watch the [video](docs/media/appealio_presentation.mp4), skim the [website](https://nocturnalvigilante.github.io/appealio/), then run the free demo (below, no API key needed).

| Requirement | Where it is |
|---|---|
| Code | [`appealio/`](appealio/) (agent), [`app.py`](app.py) (app), [`scripts/`](scripts/) (every experiment), [`tests/`](tests/) |
| Screenshots | [Screenshots](#screenshots) below |
| Video | [`docs/media/appealio_presentation.mp4`](docs/media/appealio_presentation.mp4), also on [Google Drive](https://drive.google.com/drive/folders/1zj-MHbHyPVthZF71vlMx9v6qCc2163RS?usp=sharing) and the website |
| GitHub | https://github.com/nocturnalvigilante/appealio (public) |
| Large files | [Where the large files are](#where-the-large-files-are) below |
| Design reasoning | [Design reasoning](#design-reasoning) below; full detail in [`REPORT.pdf`](REPORT.pdf) |
| Paths not taken | [Paths not taken](#paths-not-taken-and-why) below |
| Results | [What I found](#what-i-found) below; every number with its CI and source file in [`REPORT.pdf`](REPORT.pdf) |

Start with the first two pages of the report: one real denial, start to finish.

---

## The problem, in one case

A woman in her fifties has arthritis in both knees. Her plan denies a hyaluronic acid injection as not medically necessary. In California, an independent doctor (Independent Medical Review, IMR) overturns about half of the denials that get appealed. Few people appeal: the letter is the hard part.

I gave this real case (IMR decision MN24-43160) to gpt-5-mini. Its letter invented three facts about the patient, cited studies with no way to check them, and missed the guideline argument the reviewer decided on. Told to penalize invented facts, a GPT-5 judge still picked it.

Appealio's letter invents nothing, asks the doctor to fill in what is missing, and all nine of its references exist. It argued all three of the reviewer's reasons.

![Same denial, two letters](results/figures/two_letters.png)

Three questions, tested on hundreds of real cases:

1. Can an AI write appeals that make the winning arguments without inventing facts?
2. Can an AI judge be trusted to say which letter is better?
3. Can the system estimate who will win, and is it safe to put in front of patients?

## What I found

- **AI judges reward invented facts.** I made pairs of letters that were identical except that one copy had invented clinical facts added. Five judges from four companies preferred the invented copy 65–97% of the time. When the judge has to check each claim instead of picking a favourite, that falls to 4–9%.
- **Grounding stops the inventing.** On 120 held-out cases, 26% of the chatbot letters' claims had no support, against under 1% for Appealio. On 120 fresh decisions from 2026, which nothing in the system had seen, it went from 27% to under 1%.
- **The cost is smaller than it looked.** Grounded letters cover a few points fewer of the reviewer's reasons, but most of what the chatbot adds is true and simply uncited. I checked 50 such claims by hand: 47 were true and none were false. What Appealio does lose is mostly "the patient meets the criteria": the facts are not in the file, so it asks the doctor instead of asserting them. The clearest case is mental-health level-of-care denials, where the reviewer decides on ASAM ratings (13 cases, not significant after correction).
- **Predicting the outcome works, within limits.** I caught a leak where the case files carried the reviewer's phrasing. On strict, fact-only files the AUC I stand behind is 0.83–0.86. It is a California tool: on Texas and New York data it falls to about 0.55.
- **The safety checks found real problems.** Photos of denial letters were leaking identifiers 97% of the time; after the fix it is 0–3%. A fake citation planted in a denial fooled an undefended assistant 40% of the time and never fooled Appealio.

Each number is in the report with its confidence interval and source file.

## Screenshots

These screenshots show the real `app.py` replaying a stored run of the production agent on a de-identified benchmark case (a Dupixent denial for eczema), so no API calls are made.

| | |
|---|---|
| ![How it works](docs/media/screenshots/1_how_it_works.png) The app says what it does and its limits before you start. | ![Agent steps](docs/media/screenshots/2_agent_steps.png) Each step of the agent appears as it runs: scrub, intake, triage, research, draft, critic. |
| ![Chance and letter](docs/media/screenshots/3_chance_and_letter.png) A calibrated chance of winning, then the letter, editable before sending. | ![Letter citations](docs/media/screenshots/4_letter_citations.png) Every PubMed and IMR citation in the letter came from the agent's own searches. |
| ![Precedents and feedback](docs/media/screenshots/5_precedents_feedback.png) The past decisions behind the estimate, and a form to contest the result. | ![Verify and repair](docs/media/screenshots/6_verify_repair.png) The verify-and-repair loop on a chatbot letter: unsupported claims are found and replaced. |

![Benchmark numbers](docs/media/screenshots/7_benchmark_numbers.png)
Formal verify-and-repair on 120 chatbot letters (offline evaluation, §6.9 of the report): spec-passing letters rise from 12.5% to 82.5% after up to three repair rounds, letters with an invented patient fact fall from 23 to 11, and coverage of the reviewer's reasons is unchanged.

## How it works

```
denial letter (text / PDF / photo)
  └─ scrub      names and IDs removed on the device, before any model sees the text
  └─ intake     structured case file; flags instructions hidden in the letter      gpt-5-mini
  └─ triage     8 most similar of 36,758 past IMR decisions → chance of winning    gpt-4.1-mini log-probs, Platt-calibrated
  └─ research   tool-calling agent: PubMed + past-case search → evidence list      gpt-5-mini (tools also served over MCP)
  └─ draft      may cite only what is on the evidence list                         gpt-5-mini, or gpt-5 for hard cases
  └─ critic     AI reviewer + plain-code citation check; up to 2 revisions          gpt-5
  └─ finalize   letter + chance + disclaimer
```

Main code: [`appealio/agent.py`](appealio/agent.py) (the graph), [`privacy.py`](appealio/privacy.py), [`triage.py`](appealio/triage.py), [`llm.py`](appealio/llm.py) (one gateway that logs every call's tokens and cost), [`budget.py`](appealio/budget.py) (hard spending caps), [`mcp_server.py`](appealio/mcp_server.py), and [`app.py`](app.py) (Streamlit).

## Design reasoning

**Why California IMR.** California publishes every IMR decision with the reviewer's written reasons: 42,749 decisions from 2001 to 2026. That gave me something most letter-writing projects don't have, a real answer key. I could score a letter by whether it argued the reasons the actual reviewer used, instead of asking a model whether it sounds good.

**Why the patient's text never reaches the drafting model.** The denial is untrusted input. It is scrubbed on the device first, then turned into a typed case file, and only that file goes downstream. An instruction hidden in a letter has nowhere to go, and identifiers don't leave the machine.

**Why citations are checked by code, not by a model.** Everything the research agent finds goes onto an evidence list. The drafter may cite only from that list, and a few lines of plain code reject any citation ID that is not on it. I trust that check more than any prompt, because a model can't talk its way past it.

**Why the letter asks the doctor instead of guessing.** When a helpful fact is missing, the letter writes "[Doctor: state the dates and outcome of the steroid injections]" instead of inventing one. A false fact in a letter to a regulator is the patient's misrepresentation, so a blank is safer than a guess.

**Why one token for the estimate.** The triage model answers a multiple-choice question with a single token, and I read the probability from its log-probs. It was the cheapest option I tested (about $0.10 per 1,000 cases) and as accurate as few-shot, RAG, gpt-4.1 and chain-of-thought. The raw probabilities were overconfident, so a two-parameter Platt fit makes "75%" mean roughly 75%.

**Why I evaluated against reviewers, not judges.** Once I saw a GPT-5 judge prefer the letter with invented facts, I stopped trusting preference judges as a metric. Letters are scored claim by claim against the case file and against the real reviewer's reasons. Case files are rewritten so they don't give away the outcome, and the test years (2024–25) are never in the agent's memory (2001–2023).

## Paths not taken, and why

| What I tried or considered | What happened | Decision |
|---|---|---|
| A strict critic that blocked any uncited claim (v1) | Letters became timid: only 18 of 40 passed | Replaced by v2: only invented patient facts, false statements and fake citations block a letter |
| A generic "which letter is better" judge as the metric | Picked the fabricating letter 99 of 120 times, despite being told to penalize invented facts | Dropped in favour of claim-by-claim checking |
| Fine-tuning gpt-4.1-mini as the triage model | The OpenAI job never left validation; even a 10-line dummy file stalled, because self-serve fine-tuning was closed to the account | Fine-tuned a small Qwen model locally instead. It learned (AUC 0.43 → 0.71) but stayed well below the prompted model, so it is not deployed |
| Routing uncertain cases to the bigger gpt-4.1 | No accuracy gain on training data; mixing two models' scores made the ranking worse | Learned policy: never escalate |
| GraphRAG over past decisions | No better than plain vector retrieval for a question about one case | Kept as an experiment only |
| Planning every claim before drafting (g8c, eight rounds) | Lowest fabrication of any design, but it measurably loses arguments | An option when faithfulness matters most; v2 stays the default |
| Letting the repair loop rewrite whole letters | It silently dropped valid citations | Switched to find-and-replace edits only |
| Temperature scaling for calibration | Can't fix probabilities stuck at 0 or 1 | Platt scaling deployed |
| Logit-bias decoding, delimiter tags, a perplexity filter for injections | Each failed for a measurable reason: the API hides the probability; the "untrusted data" rule already did the job; the signal was too weak | Rejected |
| A FAISS / HNSW vector index | About 90× faster, but exact search is already fast enough at 36,758 cases | Not used |
| Running the full agent on the 2026 set too | About $0.12 per letter, over the budget I had committed to | Ran the two cheaper grounded systems instead, and said so in the report |

Each of these is written up with numbers in the report: §5.4–5.9, §6.3–6.13 and §7.10.

## Running it

Needs **Python 3.12 or newer** (the pinned packages do not install on 3.11).

**Free, no API key: the demo app.** This replays a stored run through the real app.
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run docs/build/demo/replay_app.py
```

**The live agent** (needs an OpenAI key and the data below):
```bash
.venv/bin/python -m spacy download en_core_web_sm
echo "OPENAI_API_KEY=sk-..." > .env                                   # never committed
.venv/bin/python -c "from appealio import memory; memory.build()"     # embed 2001–2023 decisions
.venv/bin/streamlit run app.py
.venv/bin/python -m appealio.mcp_server                               # MCP server, 4 tools
```

**Tests:** `.venv/bin/python -m pytest tests` (37 tests, all pass, no API calls).

**Every experiment:** `run_all.sh` runs them in order, with paid steps marked. Every hosted call goes through [`appealio/budget.py`](appealio/budget.py), which refuses a request before sending it if its worst-case cost could pass the cap. `python -m appealio.budget status` shows spending.

<details><summary>Experiment scripts</summary>

| Script | What it measures |
|---|---|
| `scripts/neutralize.py` | Outcome-blind case files with an LLM leak check |
| `scripts/evaluate.py` | Triage arms: AUC, Brier, ECE, log-loss, cost |
| `scripts/leakage_audit.py` | Leakage probes: TF-IDF, strict re-extraction |
| `scripts/calibrate.py`, `calibration_compare.py` | Platt vs temperature vs isotonic |
| `scripts/finetune.py`, `finetune_local.py` | OpenAI fine-tune (blocked) and local LoRA fine-tune |
| `scripts/eval_letters.py` | Letters vs one-shot, scored against the reviewer's reasons |
| `scripts/judge_study.py` | Controlled judge study: twins with 1, 2 or 4 invented facts |
| `scripts/cross_judge.py`, `cross_model.py` | Claude, Gemini and other families via OpenRouter |
| `scripts/fairness.py`, `robustness.py`, `privacy_eval.py` | Responsible-AI audit |
| `scripts/graphrag_eval.py`, `interpretable.py`, `error_analysis.py` | GraphRAG, interpretable baseline, error analysis |
| `scripts/multimodal_eval.py`, `image_injection_eval.py` | Photo intake and injection inside photos |
| `scripts/truth_human_score.py` | My hand check of 50 claims |
| `scripts/coverage_loss_analysis.py` | Where grounded letters lose arguments, by reason kind and treatment |
| `scripts/figures.py`, `build_pdf.py` | Figures and the report PDF |

</details>

## Other documents

| File | What it covers |
|---|---|
| [`BENCHMARK.md`](BENCHMARK.md) | IMR-Appeal, the letter benchmark: how cases and reference reasons were built |
| [`COVERAGE_AUDIT.md`](COVERAGE_AUDIT.md) | Audit of my own metric: judge noise, and whether "unsupported" claims are false |
| [`REVISE.md`](REVISE.md) | Attribute-and-revise: grounding a chatbot letter in place |
| [`VERIFY.md`](VERIFY.md) | Formal verify-and-repair with z3 |
| [`BACKBONES.md`](BACKBONES.md) | The same systems with Claude, DeepSeek and Qwen writing the letters |
| [`EXTERNAL.md`](EXTERNAL.md) | Outcome prediction on Texas and New York data |
| [`LANGUAGE_EQUITY.md`](LANGUAGE_EQUITY.md) | Privacy scrubbing on non-English letters |
| [`ATLAS.md`](ATLAS.md) | Wrongful-Denial Atlas: trends across all California decisions |

## Where the large files are

The zip leaves out the datasets and the big result files (about 1 GB). They are all on the public GitHub repo:

- **GitHub repo** (above): `data/` (case memory, embeddings, benchmark cases, PubMed cache), `results/*.jsonl` (every generated letter and score), and `large/` (files over GitHub's 100 MB limit, as split archives; restore with `bash scripts/restore_large.sh`).
- A full working copy, data included, is also on the TTIC cluster at `/share/data/ranalab/rajhansini/appelio/` (lab-group access only, so GitHub is the place to get them).

The raw source is public: the CHHS "Independent Medical Review (IMR) Determinations, Trend" dataset at data.chhs.ca.gov, saved as `data/raw/imr.csv`.

## Limits

Most labels come from AI models. The human checks are mine, and I am not a clinician. No doctor rated a letter, and no letter went to a real review. The outcome estimate works only for California. The full list is in §9 of the report.

Appealio is a research prototype, not legal or medical advice.
