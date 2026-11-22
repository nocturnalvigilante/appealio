"""Static cards for the demo video: intro, verify-and-repair replay (from results/verify_runs.jsonl), outro."""
import difflib, html, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V = json.load(open(ROOT / "docs/data/verify_example.json"))
N = json.load(open(ROOT / "docs/data/numbers.json"))
case = (HERE / "case_input.txt").read_text()
r0, r1 = V["rounds"][0], V["rounds"][-1]
e = html.escape


def diff_html(a, b):
    sa, sb = re.split(r"(?<=\n)|(?<=[.!?])\s+", a), re.split(r"(?<=\n)|(?<=[.!?])\s+", b)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old, new = " ".join(sa[i1:i2]).strip(), " ".join(sb[j1:j2]).strip()
        wa, wb = re.findall(r"\S+\s*", old), re.findall(r"\S+\s*", new)
        seg = []
        for o, a1, a2, b1, b2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
            if o == "equal":
                seg.append(e("".join(wa[a1:a2])))
            else:
                if a2 > a1:
                    seg.append(f'<del>{e("".join(wa[a1:a2]))}</del>')
                if b2 > b1:
                    seg.append(f'<ins>{e("".join(wb[b1:b2]))}</ins>')
        out.append(f'<div class="edit">{"".join(seg)}</div>')
    return "".join(out)


viol = "".join(f'<div class="v"><b>{e(v["rule"])}</b> <span class="claim">“{e(v["claim"][:180])}”</span>'
               f'<div class="msg">{e(re.sub(r"\s*\(proposed span not found:.*?'\)", "", v["msg"], flags=re.S)[:260])}</div></div>'
               for v in r0["violations"])
vb = N["verify_before_after"]
page = f"""<!doctype html><html><head><meta charset="utf-8"><title>verify walkthrough</title><style>
body{{margin:0;font:18px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:#f7f7f5;color:#1f2328}}
section{{min-height:800px;box-sizing:border-box;padding:56px 90px}}
h1{{font-size:44px;margin:0 0 10px}} h2{{font-size:30px;margin:0 0 6px}} .sub{{color:#5b6470;font-size:20px}}
.card{{background:#fff;border:1px solid #dfe2e6;border-radius:12px;padding:18px 22px;margin:16px 0}}
pre{{white-space:pre-wrap;font:15px/1.45 ui-monospace,Menlo,monospace;margin:0}}
.v{{border-left:4px solid #c2362f;padding:8px 14px;margin:10px 0;background:#fff5f4}} .claim{{font-style:italic}}
.msg{{font:14px ui-monospace,Menlo,monospace;color:#8c2620;margin-top:4px}}
.edit{{padding:10px 0;border-bottom:1px dashed #dfe2e6}} del{{background:#fbd5d2;color:#8c2620}} ins{{background:#d4efdf;color:#1d5c3f;text-decoration:none}}
.ok{{font-size:28px;color:#2f7d5b;font-weight:700}} .tag{{display:inline-block;background:#eef1f4;border-radius:6px;padding:2px 10px;font-size:15px;color:#5b6470}}
.big{{font-size:64px;font-weight:800;letter-spacing:-1px}} .grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px}}
</style></head><body>
<section id="intro" style="display:flex;flex-direction:column;justify-content:center">
<div class="tag">demo · replay of stored outputs · no API calls</div>
<h1 style="margin-top:18px">Appealio</h1>
<div class="sub" style="font-size:26px">Verify, Don't Prefer: an appeal-letter agent for California Independent Medical Review</div>
<div class="card" style="margin-top:34px;max-width:900px">1 · The Streamlit app (app.py, unchanged) on a de-identified benchmark case.<br>
2 · The offline z3 verify-and-repair loop on the one-shot letter for the same case.</div></section>
<section id="verify">
<div class="tag">offline research loop · appealio/verify.py · not part of the deployed agent</div>
<h2 style="margin-top:12px">Verify-and-repair: the one-shot chatbot letter for the same case</h2>
<div class="card"><b>Case file</b><pre>{e(case)}</pre></div>
<div class="card"><b>Round 0: spec check fails</b> <span class="tag">{len(r0["violations"])} violations of E1 (every asserted patient claim must be entailed by the case file)</span>{viol}</div>
<div class="card"><b>Repair: find/replace edits (applied deterministically)</b>{diff_html(r0["body"], r1["body"])}</div>
<div class="card"><span class="ok">✓ Round {r1["round"]}: spec passes (E1–E7)</span><div class="sub">Untouched text stays byte-identical. Verification is evidence, not proof: the formalizer is stochastic.</div></div>
</section>
<section id="outro" style="display:flex;flex-direction:column;justify-content:center">
<h2>Across the benchmark test split</h2>
<div class="grid" style="margin-top:20px">
<div class="card"><div class="big">{N["verify"]["baseline"]["per_round"][0]:.0%}→{N["verify"]["baseline"]["per_round"][-1]:.0%}</div>one-shot letters passing the spec after ≤3 repair rounds (n={N["verify"]["baseline"]["n"]})</div>
<div class="card"><div class="big">{vb["letters_with_patient_fabrication"]["before"]}→{vb["letters_with_patient_fabrication"]["after"]}</div>letters with a patient fabrication (independent judge; exact McNemar p={vb["letters_with_patient_fabrication"]["mcnemar_exact_p"]:.3f})</div>
<div class="card"><div class="big">{vb["coverage"]["before"]:.3f}→{vb["coverage"]["after"]:.3f}</div>reason coverage, unchanged</div></div>
<div class="sub" style="margin-top:24px">Paper, code and data: see the project page.</div></section>
</body></html>"""
(HERE / "walkthrough.html").write_text(page)
print("ok")
