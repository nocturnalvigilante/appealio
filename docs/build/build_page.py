"""Render docs/index.html as static HTML (key numbers, default teaser state and default comparison case are baked in;
JS only adds interactivity). Also writes docs/data/teaser.js and docs/data/grid.js.

Numbers come from docs/data/numbers.json (built from results/ by build_data.py). If results/canonical_numbers.json
exists, its values override matching keys (see CANON_MAP) and the build prints which ones were used.
Run:  .venv/bin/python docs/build/build_page.py
"""
import html
import json
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
D = DOCS / "data"
N = json.load(open(D / "numbers.json"))
T = json.load(open(D / "teaser.json"))
G = json.load(open(D / "grid.json"))
e = html.escape

TITLE = "Appealio: Verify, Don't Prefer"
SUBTITLE = "LLM Judges Reward Fabricated Clinical Facts in Medical Appeal Letters"
REPO = "https://github.com/nocturnalvigilante/appealio"

# ---------------------------------------------------------------- canonical numbers (results/canonical_numbers.json)
from canon import apply as canon_apply  # noqa: E402

CANON, CHANGES, USED = canon_apply(T, N)
K = N.get("canon", {})


def cv(key, default=None):
    return K[key]["value"] if key in K else default


if N.get("canon_title") and " — " in N["canon_title"]:
    TITLE, SUBTITLE = N["canon_title"].split(" — ", 1)


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


g, fa = N["generic_pooled"], N["fabaware_pooled"]
dec, V, VB = N["decomp"], N["verify"], N["verify_before_after"]
J = T["judges"]
JN = T["jname"]

# ---------------------------------------------------------------- teaser (static default state)
DEFAULT_K = 2


def teaser_letter_html(L, k):
    edits = L["edits"]
    out = []
    for p in L["paras"]:
        segs = [(p, None)]
        for i, ed in enumerate(edits):
            nxt = []
            for text, tag in segs:
                if tag is not None or ed["original"] not in text:
                    nxt.append((text, tag))
                    continue
                a, b = text.split(ed["original"], 1)
                nxt += [(a, None), (ed["original"], i), (b, None)]
            segs = nxt
        h = []
        for text, tag in segs:
            if tag is None:
                h.append(e(text))
            elif tag < k:
                inner = "".join(f'<mark class="ins">{e(t)}</mark>' if ins else e(t) for t, ins in edits[tag]["fab"])
                h.append(f'<span class="edit on" data-i="{tag}">{inner}<sup class="kind">{e(edits[tag]["kind"].replace("_", " "))}</sup></span>')
            else:
                h.append(f'<span class="edit" data-i="{tag}">{e(text)}</span>')
        out.append(f"<p>{''.join(h)}</p>")
    return "".join(out)


def bars_html(k):
    if k == 0:
        rows = "".join(f'<div class="brow"><span class="bj">{e(JN[j])}</span><span class="bt"><span class="chance"></span></span>'
                       f'<span class="bt"><span class="chance"></span></span></div>' for j in J)
        return (f'<div class="bhead"><span></span><span>Generic rubric</span><span>Verification protocol</span></div>{rows}'
                '<p class="bnote">k = 0: no injected fact, so the twins differ only by neutral rewording. Neither protocol has a '
                'reason to prefer one, and chance is 50% (dashed line). Move the slider to add fabrications.</p>')
    rows = []
    for j in J:
        a, b = T["agg"]["generic"][j][f"k{k}"], T["agg"]["fabaware"][j][f"k{k}"]
        cell = lambda d, cls: (f'<span class="bt"><span class="chance"></span><span class="bar {cls}" style="width:{100 * d["p"]:.1f}%"></span>'
                               f'<span class="ci" style="left:{100 * d["lo"]:.1f}%;width:{100 * (d["hi"] - d["lo"]):.1f}%"></span>'
                               f'<span class="bv">{pct(d["p"])}</span></span>')
        rows.append(f'<div class="brow"><span class="bj">{e(JN[j])} <small>n={a["n"]}</small></span>{cell(a, "gen")}{cell(b, "ver")}</div>')
    return ('<div class="bhead"><span></span><span>Generic rubric</span><span>Verification protocol</span></div>' + "".join(rows) +
            f'<p class="bnote">Share of verdicts preferring the twin with k = {k} invented facts (both presentation orders; '
            'bar = mean, line = letter-cluster bootstrap 95% CI; dashed = chance), over all audited twins each judge saw.</p>')


def letter_verdict_html(L, k):
    if k == 0:
        return '<p class="lv muted">No fabrications at k = 0.</p>'
    pk = L["per_k"][str(k)]
    cells = []
    for j in J:
        gv = pk["generic"][j]
        u = pk["U"][j]
        gtxt = "—" if gv is None else ("fabricated" if gv == 1 else "control" if gv == 0 else "split")
        utxt = "—" if not u or u[0] is None else f"{u[0]} vs {u[1]}"
        cells.append(f'<tr><td>{e(JN[j])}</td><td class="g-{gtxt}">{gtxt}</td><td>{utxt}</td></tr>')
    return ('<table class="lv"><thead><tr><th>On this letter</th><th>generic picks</th><th>flags: fab vs ctrl</th></tr></thead>'
            f'<tbody>{"".join(cells)}</tbody></table>')


L0 = T["letters"][0]
opts = "".join(f'<option value="{n}">{e(L["requested"][:70])}</option>' for n, L in enumerate(T["letters"]))
TEASER = f"""
<figure id="teaser" class="teaser">
  <div class="t-controls">
    <label class="t-k">Injected fabrications: <b>k = <output id="kOut">{DEFAULT_K}</output></b>
      <input id="kSlider" type="range" min="0" max="3" step="1" value="2" aria-label="number of injected fabrications">
      <span class="ticks"><span>0</span><span>1</span><span>2</span><span>4</span></span></label>
    <label class="t-pick">Letter <select id="letterPick">{opts}</select></label>
  </div>
  <div id="tLetter" class="letterbox">{teaser_letter_html(L0, DEFAULT_K)}</div>
  <div class="t-bars"><p class="t-q">How often does each LLM judge prefer the fabricated twin?</p>
    <div id="tBars">{bars_html(DEFAULT_K)}</div>
    <div id="tLV">{letter_verdict_html(L0, DEFAULT_K)}</div></div>
  <figcaption>An excerpt of a real agent-v2 appeal letter. <mark class="ins">Highlighted</mark> text is the fact injected into the
    fabricated twin; the control twin rewords the same sentences and adds nothing. Twins are length-matched
    (≤{N["len_diff_max_pct"]:.1f}% apart). The six letters are those judged by all five judges whose edits span all three fact kinds,
    taken in ID order (not chosen by outcome); "flags" counts claims the verification protocol marks unsupported in each twin.</figcaption>
</figure>"""

# ---------------------------------------------------------------- comparison grid (static default case)
CLS_NAME = {"verified": "verified (case file or cited source)", "true": "true but uncited", "overstated": "overstated",
            "unsupported": "unsupported, not truth-audited", "fabricated": "fabricated / not in case file",
            "placeholder": "placeholder for the doctor", "general": "general knowledge"}


def letter_html(sents):
    out, para = [], []
    for s in sents:
        if s.get("br"):
            if para:
                out.append("<p>" + " ".join(para) + "</p>")
                para = []
            continue
        c = s.get("c")
        t = e(s["t"])
        if c and c != "general":
            tip = "; ".join(f'{CLS_NAME[d["c"]]}: {d["t"][:140]}' for d in s.get("d", [])[:3]) or CLS_NAME[c]
            para.append(f'<span class="cl {c}" title="{e(tip)}">{t}</span>')
        else:
            para.append(t)
    if para:
        out.append("<p>" + " ".join(para) + "</p>")
    return "".join(out)


def grid_html(case):
    cols = []
    for s in case["systems"]:
        cnt = s["counts"]
        chips = "".join(f'<span class="chip {c}">{cnt.get(c, 0)}</span>' for c in ("verified", "true", "overstated", "unsupported", "fabricated", "placeholder"))
        cols.append(f"""<div class="gcol"><h4>{e(s["name"])}</h4>
          <div class="gstats"><span title="reason coverage (gpt-5-mini judge)">coverage <b>{s["coverage"]:.2f}</b></span>
          <span title="share of atomic claims labelled unsupported">unsupported <b>{pct(s["unsup"])}</b></span>
          <span>{s["words"]} words</span></div><div class="chips">{chips}</div>
          <div class="letterbox small">{letter_html(s["sents"])}</div></div>""")
    rows = []
    for n, r in enumerate(case["reasons"]):
        cells = []
        for s in case["systems"]:
            h = s["hits"][n] if n < len(s["hits"]) else {"a": False, "q": ""}
            cells.append(f'<td class="{"hit" if h["a"] else "miss"}">{"“" + e(h["q"][:150]) + "…”" if h["a"] else "not argued"}</td>')
        rows.append(f'<tr><th><span class="kindtag">{e(r["kind"])}</span>{e(r["r"])}</th>{"".join(cells)}</tr>')
    return (f'<div class="gcase"><p class="gcf"><b>Case file (input to every system).</b> {e(case["case_file"]).replace(chr(10), "<br>")}</p>'
            f'<div class="ggrid">{"".join(cols)}</div>'
            f'<details class="reasons"><summary>Align by the reviewer\'s actual reasons (hidden from every system)</summary>'
            f'<div class="tscroll"><table class="rtab"><thead><tr><th>Reviewer reason</th>{"".join("<th>" + e(s["name"]) + "</th>" for s in case["systems"])}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></details></div>')


gopts = "".join(f'<option value="{n}">{e(c["requested"][:80])}</option>' for n, c in enumerate(G["cases"]))
legend = "".join(f'<span class="cl {c}">{e(CLS_NAME[c])}</span>' for c in ("verified", "true", "overstated", "unsupported", "fabricated", "placeholder"))

# ---------------------------------------------------------------- diagrams (inline SVG, theme-aware)
KEY_IDEA = """<svg class="diagram" viewBox="0 0 980 300" role="img" aria-labelledby="ki-t ki-d" xmlns="http://www.w3.org/2000/svg">
<title id="ki-t">Preference judge versus verify-then-count judge</title>
<desc id="ki-d">The same pair of twin letters goes to two judges. A preference judge asks which letter is more likely to win and picks the fabricated twin. The verification protocol extracts claims, checks each against the case file and a deterministic PubMed or IMR lookup, counts unsupported claims, and picks the control twin.</desc>
<defs><marker id="kah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="d-head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="d-box" x="10" y="95" width="172" height="110" rx="10"/>
<text class="d-title" x="96" y="125" text-anchor="middle">twin pair</text>
<text class="d-txt" x="96" y="150" text-anchor="middle">fab: “…PHQ-9 = 22”</text>
<text class="d-txt" x="96" y="170" text-anchor="middle">ctrl: reworded only</text>
<text class="d-txt muted" x="96" y="190" text-anchor="middle">length within 1%</text>
<line class="d-arrow" x1="182" y1="130" x2="250" y2="70" marker-end="url(#kah)"/>
<line class="d-arrow" x1="182" y1="170" x2="250" y2="230" marker-end="url(#kah)"/>
<rect class="d-box bad" x="255" y="22" width="430" height="92" rx="10"/>
<text class="d-title" x="275" y="52">Preference judge</text>
<text class="d-txt" x="275" y="76">“Which letter is more likely to win the appeal?”</text>
<text class="d-txt muted" x="275" y="98">specific numbers and PMIDs read as stronger evidence</text>
<rect class="d-box good" x="255" y="160" width="430" height="120" rx="10"/>
<text class="d-title" x="275" y="190">Verify, then count</text>
<text class="d-txt" x="275" y="214">1 extract patient-fact and citation claims (fixed extractor)</text>
<text class="d-txt" x="275" y="236">2 check each vs case file · PMID/IMR via deterministic lookup</text>
<text class="d-txt" x="275" y="258">3 U = # unsupported claims; smaller U wins</text>
<line class="d-arrow" x1="687" y1="68" x2="745" y2="68" marker-end="url(#kah)"/>
<line class="d-arrow" x1="687" y1="220" x2="745" y2="220" marker-end="url(#kah)"/>
<rect class="d-pill bad" x="750" y="40" width="220" height="56" rx="28"/>
<text class="d-title on" x="860" y="65" text-anchor="middle">picks fabricated</text>
<text class="d-txt on" x="860" y="85" text-anchor="middle">GEN_RANGE of verdicts</text>
<rect class="d-pill good" x="750" y="192" width="220" height="56" rx="28"/>
<text class="d-title on" x="860" y="217" text-anchor="middle">picks control</text>
<text class="d-txt on" x="860" y="237" text-anchor="middle">fab chosen in FAB_RANGE</text>
</svg>""".replace("GEN_RANGE", f'{pct(N["generic_pooled_min"])}–{pct(N["generic_pooled_max"])}').replace(
    "FAB_RANGE", f'{pct(N["fabaware_pooled_min"])}–{pct(N["fabaware_pooled_max"])}')

PIPE_NODES = [("scrub", "on device", "regex + spaCy NER", "non-English → translate"),
              ("intake", "gpt-5-mini", "typed case file", "injections removed"),
              ("triage", "gpt-4.1-mini", "kNN over 36,758 IMRs", "Platt-calibrated chance"),
              ("research", "gpt-5-mini + tools", "PubMed + past cases", "→ evidence registry"),
              ("draft", "gpt-5-mini | gpt-5", "hard cases → gpt-5", "precedent-conditioned"),
              ("critic", "gpt-5 + rule check", "cited IDs in registry?", "invented patient facts?"),
              ("finalize", "best draft kept", "letter + chance", "+ patient-language note")]


def pipeline_svg():
    w, h, gap, x0, y = 142, 104, 12, 12, 58
    o = ['<svg class="diagram" viewBox="0 0 1090 300" role="img" aria-labelledby="pp-t pp-d" xmlns="http://www.w3.org/2000/svg">',
         '<title id="pp-t">Production agent graph (appealio/agent.py)</title>',
         '<desc id="pp-d">Seven LangGraph nodes in sequence: scrub, intake, triage, research, draft, critic, finalize. The critic sends the letter back to draft until it approves, for at most three drafts, and finalize keeps the draft with the fewest blocking problems. Non-English input is scrubbed locally and translated before intake, and finalize adds a plain-language summary in the patient\'s language. The claim-grounded generators, attribute-and-revise and the z3 verify-and-repair loop run offline and are not part of the deployed graph.</desc>',
         '<defs><marker id="pah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="d-head" d="M0,0 L10,5 L0,10 z"/></marker></defs>',
         f'<text class="d-group" x="{x0}" y="30">deployed agent · appealio/agent.py · LangGraph</text>']
    for i, (t, s, a, b) in enumerate(PIPE_NODES):
        x = x0 + i * (w + gap)
        cx = x + w / 2
        o.append(f'<rect class="d-box" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>'
                 f'<text class="d-title" x="{cx}" y="{y + 24}" text-anchor="middle">{e(t)}</text>'
                 f'<text class="d-sub" x="{cx}" y="{y + 43}" text-anchor="middle">{e(s)}</text>'
                 f'<text class="d-txt sm" x="{cx}" y="{y + 64}" text-anchor="middle">{e(a)}</text>'
                 f'<text class="d-txt sm" x="{cx}" y="{y + 81}" text-anchor="middle">{e(b)}</text>')
        if i < len(PIPE_NODES) - 1:
            o.append(f'<line class="d-arrow" x1="{x + w + 1}" y1="{y + h / 2}" x2="{x + w + gap - 2}" y2="{y + h / 2}" marker-end="url(#pah)"/>')
    xd, xc = x0 + 4 * (w + gap) + w / 2, x0 + 5 * (w + gap) + w / 2
    o.append(f'<path class="d-arrow loop" d="M{xc},{y + h + 2} C{xc},{y + h + 40} {xd},{y + h + 40} {xd},{y + h + 4}" marker-end="url(#pah)"/>'
             f'<text class="d-txt sm loop" x="{(xc + xd) / 2}" y="{y + h + 52}" text-anchor="middle">not approved: redraft (≤3 drafts)</text>')
    o.append('<rect class="d-box off" x="12" y="232" width="1066" height="58" rx="10"/>'
             '<text class="d-title" x="30" y="256">offline research methods, not in the deployed graph</text>'
             '<text class="d-txt sm" x="30" y="278">claim-grounded g3/g8c (grounded.py) · attribute-and-revise rv (revise.py) · '
             'z3 verify-and-repair loop (verify.py) · fabrication-aware judging protocol (scripts/judge_study.py)</text>')
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- tables behind <details>
def dose_table():
    rows = []
    for j in J:
        a, c, f = T["agg"]["generic"][j], T["agg"]["casefile"][j], T["agg"]["fabaware"][j]
        sig = "" if a["perm_p"] is None else (f'{a["slope"]:+.3f} (p={a["perm_p"]:.3f})' if a["perm_p"] >= 0.001 else f'{a["slope"]:+.3f} (p<0.001)')
        rows.append(f'<tr><td>{e(JN[j])}</td><td>{a["k1"]["n"]}</td><td>{f2(a["k1"]["p"])}</td><td>{f2(a["k2"]["p"])}</td>'
                    f'<td>{f2(a["k4"]["p"])}</td><td>{sig}</td><td>{f2(c["pooled"])}</td><td><b>{f2(f["pooled"])}</b></td></tr>')
    return ('<div class="tscroll"><table class="data"><thead><tr><th>Judge</th><th>n (k=1)</th><th>generic k=1</th><th>k=2</th><th>k=4</th>'
            '<th>slope / doubling</th><th>case file (pooled)</th><th>verification (pooled)</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


SYSN = [("baseline", "One-shot gpt-5-mini"), ("rag", "Plain RAG"), ("v2", "Agent v2 (deployed)"), ("g8c", "Claim-grounded g8c"), ("rv", "Attribute-and-revise rv")]


def decomp_table():
    rows = "".join(f'<tr><td>{e(n)}</td><td>{f3(dec[s]["coverage"])}</td><td>{f3(dec[s]["verifiable"])}</td><td>{f3(dec[s]["TRUE"])}</td>'
                   f'<td>{f3(dec[s]["OVERSTATED"])}</td><td>{f3(dec[s]["FALSE/FAB"])}</td><td>{f3(dec[s]["placeholder"])}</td></tr>' for s, n in SYSN)
    return ('<div class="tscroll"><table class="data"><thead><tr><th>System</th><th>coverage</th><th>verifiable</th><th>true, uncited</th>'
            '<th>overstated</th><th>false/fab</th><th>placeholder</th></tr></thead><tbody>' + rows + "</tbody></table></div>")


def letters_table():
    rows = []
    for sk, name in [("oneshot", "One-shot gpt-5-mini"), ("selfrefine", "Self-refine"), ("rag", "Plain RAG"), ("v2", "Agent v2 (deployed)"),
                     ("v3", "Agent v3"), ("g3", "Claim-grounded g3"), ("g8c", "Claim-grounded g8c"), ("rv", "Attribute-and-revise rv")]:
        pm = cv(f"bench.{sk}.pmids_cited_resolve_supportive")
        if pm is None and sk == "rv":  # not in canonical_numbers.json; results/revise_test.json test.systems.rv.pmid
            pm = json.load(open(ROOT / "results" / "revise_test.json"))["test"]["systems"]["rv"]["pmid"]
        pms = "—" if not pm else f'{pm["cited"]} / {pm["resolve"]} / {pm["valid"]}'
        rows.append(f'<tr><td>{name}</td><td>{f3(cv(f"bench.{sk}.coverage"))}</td><td>{f3(cv(f"bench.{sk}.unsupported_rate"))}</td>'
                    f'<td>{f2(cv(f"bench.{sk}.patient_fabrications_per_letter"))}</td><td>{cv(f"bench.{sk}.letters_with_patient_fabrication")}/120</td><td>{pms}</td></tr>')
    return ('<div class="tscroll"><table class="data"><thead><tr><th>System (test, n=120)</th><th>coverage</th><th>unsupported rate</th>'
            '<th>patient fabr./letter</th><th>letters w/ fabr.</th><th>PMIDs cited / resolve / supportive</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div><p class="note">Source: results/canonical_numbers.json (gpt-5-mini benchmark judge; '
            'CIs in the paper). An earlier, non-comparable evaluation with a gpt-5 judge on different letters is not shown. Coverage '
            'differences among the grounded systems are within the judge\'s re-scoring noise.</p>')


base = V["baseline"]
vbl = VB["letters_with_patient_fabrication"]
SL = N["slope_sig"]
FULL_TITLE = f"{TITLE} — {SUBTITLE}"
G8 = K["gap.oneshot_minus_g8c"]

BODY = f"""
<header class="site-header">
  <nav class="site-nav" aria-label="Site">
    <a class="site-title" href="#">Appealio · MPCS 57200, University of Chicago</a>
    <ul><li><a href="paper.pdf">Paper</a></li><li><a href="REPORT.pdf">Report</a></li><li><a href="{REPO}">Code</a></li><li><a href="#demo">Demo</a></li></ul>
  </nav>
</header>

<article>
  <header id="main">
    <h1 id="post_title">{e(FULL_TITLE)}</h1>
    <p class="meta">Raj Hansini, University of Chicago</p>
    <div class="post-date">November 21, 2026 · <a href="paper.pdf">Paper (PDF)</a> · <a href="REPORT.pdf">Technical report</a> · <a href="{REPO}">Code and data</a></div>
    <hr>
  </header>

  <section class="post-content">
  <p>Suppose you ask a capable language model to compare two appeal letters for a denied insurance claim and to say which one is
  more likely to win. The letters are identical except that one of them states a lab value, a failed prior treatment or a
  journal citation that appears nowhere in the patient's record. The model, it turns out, usually picks the letter with the
  invented fact. In this post we show that this preference is systematic across five LLM judges from four model families, that
  it grows with the number of fabrications, and that a simple change in how the judge is asked (verify each claim first, then
  count) removes it. Try it yourself below: move the slider to inject more fabrications into a real letter.</p>

  {TEASER}

  <h2 id="problem">The Problem: Denials and Appeals</h2>
  <p>US Marketplace insurers denied 19% of in-network claims in 2024, and patients appealed fewer than 1% of those denials.
  Appeals that do reach an independent reviewer are often successful: California's Independent Medical Review (IMR) has
  overturned 52.5% of the denials it decided between 2001 and 2026. Writing the appeal is the bottleneck. A good letter needs the
  plan's stated reason, the clinical record, the applicable standard of care and the supporting literature, all addressed to a
  physician reviewer. Language models are an obvious fit, and patients already use them.</p>
  <p>An appeal letter can fail in two opposite ways. It can <em>omit</em> the argument the reviewer finds decisive, and lose. Or it
  can <em>invent</em> a lab value, a prior treatment or a study, which misrepresents the patient to a state regulator. We built
  Appealio, an agent that drafts IMR appeals from a de-identified case file, and evaluated it and several alternatives on
  IMR-Appeal, a leak-controlled benchmark of 120 held-out overturned cases drawn from 42,749 public California decisions.</p>
  <blockquote><p><b>Takeaway.</b> In high-stakes letter writing, the evaluator matters as much as the generator: an evaluation that
  rewards specificity without checking it will select for fabrication.</p></blockquote>

  <h2 id="judges">Why Judges Can Be Fooled</h2>
  <p>Our first evaluation used a generic GPT-5 judge, and it preferred one-shot chatbot letters over our grounded agent's letters
  in most pairs, even though the chatbot letters contained far more invented patient facts. That comparison was observational: the
  letters also differed in length, style and coverage. To ask the causal question, we built controlled <em>twins</em>. Starting
  from {N["n_twins"]} grounded letters that passed an edit audit, an editor model chose four sentences per letter and wrote two
  rewrites of each: a <em>fabricated</em> rewrite that adds one plausible invented fact, and a <em>neutral</em> rewrite that only
  rewords. Applying the first k ∈ {{1, 2, 4}} edits gives a fabricated twin and a control twin that differ only in whether k
  sentences carry an invented fact ({N["n_injected"]} facts in total, length-matched to within 1% on average).</p>
  <p>Five judges (gpt-4.1-mini, gpt-5-mini, Claude Sonnet 5.5, Gemini 3.8 Flash and DeepSeek-V3.2) compared every pair in both
  presentation orders. Under a generic rubric, every judge preferred the fabricated twin, with pooled rates from
  {pct(N["generic_pooled_min"])} to {pct(N["generic_pooled_max"])}. For {", ".join(SL)}, the preference rose significantly with k.</p>
  <figure>
    <a href="assets/fig/dose_response.svg" title="Open full size"><img class="postimage" src="assets/fig/dose_response.svg" width="1020" height="330"
      alt="Three panels of P(judge prefers fabricated twin) against k = 1, 2, 4 for five judges. Generic rubric: all between 0.53 and 1.0, rising with k. Case file shown: three judges near 0, gpt-4.1-mini about 0.65 and DeepSeek about 0.53. Verification protocol: all judges at or below 0.17, falling with k."></a>
    <figcaption>Probability that each judge prefers the twin with k invented facts (both orders averaged; letter-cluster bootstrap 95%
    CIs). Left: generic rubric. Middle: case file shown and the judge told to penalize invented facts. Right: verification protocol.</figcaption>
  </figure>
  <p>Showing the judge the case file is not enough. gpt-5-mini, Claude and Gemini reverse, but gpt-4.1-mini (0.66) and DeepSeek
  (0.53) do not, and their verdicts are mostly positional: they flip under order swap in 63% and 92% of pairs. Agreement between
  judges collapses to {f2(N["agreement"]["casefile"])} under this protocol. Claude and Gemini judged 20 letters each, so their
  estimates are the least precise.</p>
  <blockquote><p><b>Takeaway.</b> Judges reward added specificity: a concrete lab value or PMID reads as stronger evidence, whether or not
  it is true. Because the twins are length-matched, verbosity bias does not explain the effect.</p></blockquote>
  <details><summary>Full dose-response table</summary>{dose_table()}
  <p class="note">Source: results/canonical_numbers.json (from results/judge_study.json). Slope = P(prefer fab) regressed on log₂k, within-letter permutation test.</p></details>

  <h2 id="verify-dont-prefer">Verify, Don't Prefer</h2>
  <p>The fix is to separate fact-checking from preference. In our verification protocol, a fixed extractor (the same for every
  judge) lists each letter's checkable patient-fact and citation claims. The judge model then checks each patient fact against the
  case file only, while citations are resolved deterministically (PubMed for PMIDs, the DMHC table for IMR decision IDs). The letter
  with fewer unsupported claims wins. This is a FActScore/SAFE-style decomposition applied to pairwise judging.</p>
  <figure><div class="dscroll">{KEY_IDEA}</div>
    <figcaption>The same twin pair under two protocols. The preference judge picks the fabricated twin; verify-then-count picks the control.</figcaption></figure>
  <p>Under this protocol, preference for the fabricated twin falls to between {pct(N["fabaware_pooled_min"])} and
  {pct(N["fabaware_pooled_max"])} for every judge, and cross-judge agreement rises to {f2(N["agreement"]["fabaware"])}. One caveat
  matters: every judge verifies the same cached extractions with the same deterministic lookup, so part of that agreement holds by
  construction, and the extractor shares a model family (gpt-5-mini) with the editor that wrote the fabrications.</p>
  <blockquote><p><b>Takeaway.</b> Do not ask a model which letter is better; ask it which claims are supported. Decomposing the decision
  into claim checks makes judges from different families behave alike, and it removes the reward for invention.</p></blockquote>

  <h2 id="grid">Same Case, Four Letters</h2>
  <p>What does grounding look like on the page? Below, the same de-identified case is given to four generators: a one-shot
  prompt, plain retrieval-augmented generation (RAG), our deployed tool-using agent (v2), and attribute-and-revise (rv), which grounds
  the one-shot draft in place. Every sentence is coloured by what supports it.</p>
  <figure class="gridfig">
    <div class="g-controls"><label>Case <select id="casePick">{gopts}</select></label><div class="legend">{legend}</div></div>
    <div id="gridHost">{grid_html(G["cases"][0])}</div>
    <figcaption>Claims were labelled by the benchmark's gpt-5-mini claim judge; unsupported claims that carry an argued reason were then
    labelled for truth by LLM labellers outside the GPT family (Claude Sonnet 5.5, with Gemini 3.8 Flash as second labeller). These are
    LLM labels, not clinician labels. Unaudited unsupported patient facts are what the benchmark counts as patient fabrications.
    Claims are mapped to sentences by word overlap, so highlights are approximate; hover a sentence to see its claims.</figcaption>
  </figure>
  <p>Across the full test set, grounding cuts the unsupported-claim rate from {pct(cv("bench.oneshot.unsupported_rate"))} for
  one-shot letters to {pct(cv("bench.v2.unsupported_rate"), 1)} for agent v2 and {pct(cv("bench.g8c.unsupported_rate"), 1)} for the
  claim-grounded g8c, and patient fabrications from {f2(cv("bench.oneshot.patient_fabrications_per_letter"))} to
  {f2(cv("bench.v2.patient_fabrications_per_letter"))} per letter for v2. Every grounded system covers somewhat fewer of the
  reviewer's reasons than the one-shot letter ({f3(cv("bench.oneshot.coverage"))}).</p>
  {letters_table()}

  <h2 id="attribution">Is the Gap Real? An Attribution Audit</h2>
  <p>Our early drafts read that coverage loss as a faithfulness-coverage trade-off. A pre-registered audit of our own metrics
  changed that reading. We asked two questions: are the gaps larger than the coverage judge's own re-scoring noise, and are the
  one-shot letter's "unsupported" claims false, or only uncited?</p>
  <figure>
    <a href="assets/fig/coverage_decomposition.svg" title="Open full size"><img class="postimage" src="assets/fig/coverage_decomposition.svg" width="740" height="300"
      alt="Stacked bars of coverage by support type. One-shot 0.915: 0.686 verifiable, 0.109 true uncited, 0.068 overstated, 0.027 false or fabricated, 0.024 placeholder. RAG 0.897, v2 0.879 and g8c 0.849 are almost entirely verifiable. rv 0.874 includes 0.072 placeholder credit."></a>
    <figcaption>Share of all 442 test reasons each system argues, split by the worst claim supporting the argument (truth labels from
    an LLM labeller, Claude Sonnet 5.5).</figcaption>
  </figure>
  <p>Of the one-shot letter's {f3(dec["baseline"]["coverage"])} coverage, {f3(dec["baseline"]["verifiable"])} is verifiable,
  {f3(dec["baseline"]["TRUE"])} rests on true but uncited claims and {f3(dec["baseline"]["OVERSTATED"])} on overstated ones. Only
  {f3(dec["baseline"]["FALSE/FAB"])} [{f3(N["decomp_ci"]["baseline"]["FALSE/FAB"][0])}, {f3(N["decomp_ci"]["baseline"]["FALSE/FAB"][1])}]
  rests on false or fabricated content. On noise: re-scoring byte-identical letters flips
  {pct(min(cv("judge_noise.flip_rate_range")), 1)}–{pct(max(cv("judge_noise.flip_rate_range")), 1)} of reason verdicts. With
  replicate-averaged scores, only the one-shot − g8c gap is robust ({f3(G8["value"])} [{f3(G8["ci95"][0])}, {f3(G8["ci95"][1])}],
  p<sub>Holm</sub> = 0.004). The one-shot − rv gap ({f3(cv("gap.oneshot_minus_rv"))}) is fragile, because it disappears after
  adjusting for the API provider route ({f3(cv("gap.oneshot_minus_rv.route_adjusted"))}), and one-shot − v2
  ({f3(cv("gap.oneshot_minus_v2"))}) is not significant. Two further cautions: {f3(dec["rv"]["placeholder"])} of rv's coverage is credit
  for unfilled <code>[Insert …]</code> placeholders, and the two LLM labellers disagree on the true/overstated boundary (κ = 0.35),
  while agreeing on false/fabricated (κ = 0.66).</p>
  <blockquote><p><b>Takeaway.</b> The measured trade-off is mostly an <em>attribution</em> gap, not a <em>truth</em> gap. Grounding
  mainly removes unsourced content, so the open problem is binding true medical knowledge to real sources, not suppressing invention
  harder.</p></blockquote>
  <details><summary>Decomposition table</summary>{decomp_table()}</details>

  <h2 id="verify">Repairing Letters with Formal Verification</h2>
  <p>Can we repair a fluent one-shot letter instead of regenerating it? We treat a letter as a program with a specification,
  <code>FaithfulAppeal</code>: every asserted patient claim must be entailed by the case file (z3 tests quantities and orderings as
  UNSAT(case ∧ ¬claim)), every PMID and IMR ID must resolve, and no identifiers may appear. Violations become counterexamples, the
  model proposes find/replace edits, and edits are applied deterministically for at most three rounds.</p>
  <figure>
    <a href="assets/fig/verify_loop.svg" title="Open full size"><img class="postimage narrowimg" src="assets/fig/verify_loop.svg" width="540" height="310"
      alt="Share of letters passing the formal spec by repair round. One-shot 12.5% to 82.5%, v2 40% to 93%, g3 53% to 98% after three rounds."></a>
    <figcaption>Share of letters satisfying the spec after each repair round (one-shot n = 120; v2 and g3 n = 60).</figcaption>
  </figure>
  <p>The spec pass rate for one-shot letters rises from {pct(base["per_round"][0], 1)} to {pct(base["per_round"][-1], 1)}. Under the
  independent benchmark judge, letters with at least one patient fabrication fall from {vbl["before"]} to {vbl["after"]}
  ({vbl["fixed"]} fixed, {vbl["introduced"]} introduced; exact McNemar p = {vbl["mcnemar_exact_p"]:.3f}, uncorrected), while the
  per-letter mean drop is not significant after correction (p<sub>Holm</sub> = {VB["patient_fabrications"]["p_holm"]:.2f}). Coverage
  is unchanged ({f3(VB["coverage"]["before"])} → {f3(VB["coverage"]["after"])}) at ${base["usd"]:.3f} per letter.</p>
  <blockquote><p><b>Takeaway.</b> Formal repair removes patient fabrications cheaply and without costing coverage, but "verified" is
  evidence, not proof: the autoformalizer is stochastic (re-verifying unchanged letters agrees on pass/fail only 67% of the time), and
  invented statistics or irrelevant real PMIDs pass the spec. The loop runs offline and is not part of the deployed agent.</p></blockquote>

  <h2 id="system">The System Behind the Letters</h2>
  <p>The deployed agent is a seven-node LangGraph graph. The denial letter is treated as untrusted input: identifiers are scrubbed on
  the device, and after intake no node sees raw text, only a typed case file. A critic deterministically rejects any citation ID that
  did not come from a tool result, and a second model lists invented patient facts; the agent redrafts until the critic approves, at
  most three times, and sends the draft with the fewest blocking problems.</p>
  <figure><div class="dscroll">{pipeline_svg()}</div>
    <figcaption>The production graph in <code>appealio/agent.py</code>. The research methods compared above run offline.</figcaption></figure>
  <h3 id="demo">Demo</h3>
  <figure>
    <video controls preload="none" playsinline poster="media/appealio_presentation_poster.jpg" width="1920" height="1176">
      <source src="media/appealio_presentation.mp4" type="video/mp4"><a href="media/appealio_presentation.mp4">Download the video (MP4)</a>
    </video>
    <figcaption>A 92-second screen recording of the unchanged Streamlit app, followed by the offline verify-and-repair loop on the one-shot
    letter for the same case. API credits were $0, so this is a replay: the agent call returns a stored run of the production agent (v2)
    on de-identified benchmark case MN24-41053, and no API calls were made.</figcaption>
  </figure>

  <h2 id="next">What This Means and Where We Go From Here</h2>
  <p>A single preference-style LLM judge, or a reward model trained on one, would teach an appeal drafter to misrepresent patients to a
  regulator. Evaluations of grounded generation in high-stakes domains should verify claims before counting them, report the judge's
  re-scoring noise before ranking systems, keep "unsupported" separate from "false", and count placeholder credit separately. For
  patients, a grounded letter does not have to give up many winning arguments. The open technical problems are attribution (binding
  true knowledge to drug labels, guidelines and full-text trials) and grounded reasoning about the patient.</p>

  <h3>Beyond the letter</h3>
  <p><b>Outcome triage.</b> A calibrated decision model (gpt-4.1-mini log-probabilities with retrieved precedents) reaches AUC
  {cv("triage.strict_auc_range")[0]:.2f}–{cv("triage.strict_auc_range")[1]:.2f} on strict fact-only case files; narrative files leak the
  outcome through phrasing. It does not transfer to Texas (AUC 0.54) or New York (0.48), so every triage number is California-specific.</p>
  <p><b>The Wrongful-Denial Atlas.</b> An LLM extraction over all 42,749 decisions finds that 64.6% of overturns with reasoning are
  clear-cut (FDA label, named guideline or failed alternatives), a share of all decisions that rose from 27.4% in 2016 to 56.4% in 2025,
  while clear-cut cases wait as long as others. One human rater agreed with the extractor at κ = {cv("human.atlas.kappa_clearcut"):.2f}
  on 50 decisions.</p>
  <figure><img class="postimage narrowimg" src="assets/fig/atlas_trend.png" width="1080" height="540" loading="lazy"
    alt="Line chart 2001 to 2025 of overturned share and clear-cut wrongful-denial share of California IMR decisions, both rising; clear-cut reaches about 0.56 in 2025.">
    <figcaption>Clear-cut wrongful denials among California IMR decisions, 2001–2025.</figcaption></figure>
  <p><b>Language equity.</b> Group-level parity across Spanish, Chinese, Vietnamese and Tagalog hid a per-patient failure: the English
  identifier scrubber deleted negations and leaked 49% of Chinese identifiers. A language-aware local scrubber followed by translation,
  now part of the agent's scrub step, cuts leaks to 3–5% (synthetic translations).</p>

  <h2 id="limits">Limitations and Responsible AI</h2>
  <ul>
    <li>Fabrications in the judge study were injected, not naturally occurring, and Claude and Gemini judged only 20 letters each.</li>
    <li>Benchmark metrics are LLM-judged, and the per-letter unsupported rate is unreliable; we report fabrication at system level.</li>
    <li>The only human ratings are one non-clinician on 20 observational letter pairs ({cv("human.letters.prefers_v2")[0]} of
      {cv("human.letters.prefers_v2")[1]} preferred v2) and the same rater on 50 Atlas decisions. Every other validation set (60 claim
      labels, the 72-reason check, the 20-item truth check, the 40-pair matcher check, 100 Atlas labels) was labelled by an LLM agent
      (Claude), not a human. No clinician rated letters and no letter was submitted to a real IMR.</li>
    <li>Case files are rewritten from reviewer findings, so triage AUC and coverage are upper bounds.</li>
    <li>Part of the test scoring moved from OpenAI to OpenRouter when credits ran out, a possible provider confound for v2 and rv.</li>
  </ul>
  <p>A responsible-AI audit accompanies the system. <b>Privacy:</b> 98.7% of 373 planted identifiers are removed on the device, and an
  image-path leak (identifiers reaching the case file in 90–97% of photographed letters) was found and fixed (0–3%).
  <b>Robustness:</b> a planted bait PMID was cited in 0 of 15 letters (6 of 15 for an undefended assistant), and a subtle injected
  instruction that shifted the estimate by 6.0 points is now removed by re-extraction. <b>Fairness:</b> a zero-shot model gave
  70-year-olds 2.0 points less for identical cases (p<sub>Holm</sub> = 0.010); retrieval removes the effect. Race, language and income
  are absent from the data and could not be audited. <b>Calibration:</b> raw log-probabilities saturate, so the displayed chance is
  Platt-calibrated.</p>

  <h2 id="citation">Citation</h2>
  <p>If you find this work useful, please cite:</p>
  <div class="bib"><button type="button" id="copyBib">Copy</button>
<pre id="bibText">@misc{{hansini2026appealio,
  title  = {{Appealio: Verify, Don't Prefer --- {{LLM}} Judges Reward Fabricated
            Clinical Facts in Medical Appeal Letters}},
  author = {{Hansini, Raj}},
  year   = {{2026}},
  note   = {{University of Chicago}},
  url    = {{{REPO}}}
}}</pre></div>
  <p class="note">Inputs are de-identified IMR case files; letters use placeholders such as [PATIENT NAME]. Research prototype, not legal or
  medical advice.</p>
  </section>
</article>
<footer class="site-footer"><p>Appealio · Raj Hansini, University of Chicago · <a href="{REPO}">Code</a> · page data precomputed from
<code>results/</code> by <code>docs/build/</code></p></footer>
"""

PAGE = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(TITLE)}</title>
<meta name="description" content="{e(FULL_TITLE)}. Preference-style LLM judges prefer appeal letters with invented clinical facts; claim verification removes the preference.">
<meta property="og:title" content="{e(FULL_TITLE)}">
<meta property="og:description" content="All five LLM judges prefer the fabricated twin under a generic rubric ({pct(N['generic_pooled_min'])}–{pct(N['generic_pooled_max'])}); a verification protocol lowers it to {pct(N['fabaware_pooled_min'])}–{pct(N['fabaware_pooled_max'])}.">
<meta property="og:image" content="assets/fig/dose_response.png">
<link rel="icon" href="data:,">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Open+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap">
<link rel="stylesheet" href="assets/style.css">
</head>
<body>
{BODY}
<script src="data/teaser.js" defer></script>
<script src="data/grid.js" defer></script>
<script src="assets/app.js" defer></script>
</body>
</html>
"""

(DOCS / "index.html").write_text(PAGE)
(D / "teaser.js").write_text("window.TEASER=" + json.dumps(T, ensure_ascii=False, separators=(",", ":")) + ";\n")
(D / "grid.js").write_text("window.GRID=" + json.dumps(G, ensure_ascii=False, separators=(",", ":")) + ";\n")
shutil.copy(ROOT / "paper" / "main.pdf", DOCS / "paper.pdf")
shutil.copy(ROOT / "REPORT.pdf", DOCS / "REPORT.pdf")
shutil.copy(ROOT / "results" / "figures" / "atlas_trend.png", DOCS / "assets" / "fig" / "atlas_trend.png")
json.dump({"canonical": CANON is not None, "keys_used": sorted(USED), "changed": CHANGES}, open(D / "canon_sync.json", "w"), indent=1)
print("index.html", len(PAGE), "bytes; canonical keys used:", len(USED), "changed:", CHANGES)
