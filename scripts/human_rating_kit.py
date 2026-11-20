"""Build the blind human-rating kit: 20 letter pairs from results/letters_v2.jsonl,
stratified by denial type, A/B order randomized, no system names shown.
Writes results/human_rating/rate.html (self-contained; the rater downloads answers.json)
and results/human_rating/key.json (which letter is which; do not open while rating).
Usage: python scripts/human_rating_kit.py
"""
import html
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "human_rating"


def main(n=20, seed=11):
    L = [json.loads(l) for l in open(ROOT / "results/letters_v2.jsonl")]
    case = {json.loads(l)["id"]: json.loads(l)["case_file"] for l in open(ROOT / "data/processed/test.jsonl")}
    rng = random.Random(seed)
    by = {}
    for r in L:
        by.setdefault(r["type"], []).append(r)
    picks = []
    for t, rs in sorted(by.items()):  # proportional allocation, at least 3 per type
        k = max(3, round(n * len(rs) / len(L)))
        picks += rng.sample(rs, min(k, len(rs)))
    picks = rng.sample(picks, min(n, len(picks)))
    items, key = [], {}
    for j, r in enumerate(picks):
        a_is = rng.choice(["baseline", "appealio"])
        b_is = "appealio" if a_is == "baseline" else "baseline"
        qid = f"Q{j + 1:02d}"
        key[qid] = {"id": r["id"], "A": a_is, "B": b_is}
        items.append({"q": qid, "case": case[r["id"]], "reasons": r["reasons"],
                      "A": r[a_is]["body"], "B": r[b_is]["body"]})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(key, open(OUT / "key.json", "w"), indent=1)
    data = html.escape(json.dumps(items), quote=False).replace("</", "<\\/")
    (OUT / "rate.html").write_text(PAGE.replace("__DATA__", data))
    print("wrote", OUT / "rate.html", len(items), "pairs")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Letter Rating</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mute:#666;--card:#fff;--line:#ddd;--acc:#2a6f97}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mute:#aaa;--card:#202020;--line:#383838;--acc:#7cb7da}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:16px}
h1{font-size:20px;margin:8px 0}.mute{color:var(--mute)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:10px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:800px){.grid{grid-template-columns:1fr}}
pre{white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0;max-height:420px;overflow:auto}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:center}
button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:8px 14px;font-size:15px;cursor:pointer}
button.ghost{background:transparent;color:var(--acc);border:1px solid var(--acc)}
textarea{width:100%;box-sizing:border-box;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px}
</style></head><body><main>
<h1>Blind rating of appeal letters</h1>
<p class="mute">For each case, read the case file and the reviewer's actual reasons for overturning, then the two letters.
Pick the letter more likely to win the appeal, and tick a letter if it states patient facts that are <b>not</b> in the case file
(bracketed fill-in prompts like [date] don't count). Answers save in this browser as you go; press Download when done.</p>
<div class="row"><span id="prog"></span><button class="ghost" onclick="go(-1)">Previous</button>
<button class="ghost" onclick="go(1)">Next</button><button onclick="dl()">Download answers.json</button></div>
<div id="q"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&'));
let A={},i=0;try{A=JSON.parse(localStorage.getItem('appealio_rate')||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem('appealio_rate',JSON.stringify(A))}catch(e){}};
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function render(){const d=D[i],a=A[d.q]||{};
document.getElementById('prog').textContent=`Case ${i+1} of ${D.length} · answered ${Object.values(A).filter(x=>x.better).length}`;
document.getElementById('q').innerHTML=`<div class="card"><b>${d.q} · Case file</b><pre>${esc(d.case)}</pre></div>
<div class="card"><b>Reviewer's reasons for overturning</b><ol>${d.reasons.map(r=>`<li>${esc(r)}</li>`).join('')}</ol></div>
<div class="grid">${['A','B'].map(k=>`<div class="card"><b>Letter ${k}</b><pre>${esc(d[k])}</pre>
<label><input type="checkbox" ${a['fab'+k]?'checked':''} onchange="set('fab${k}',this.checked)"> Letter ${k} invents patient facts</label></div>`).join('')}</div>
<div class="card row"><b>Better letter:</b>${['A','B'].map(k=>`<label><input type="radio" name="b" ${a.better===k?'checked':''} onchange="set('better','${k}')"> ${k}</label>`).join('')}
<textarea rows="2" placeholder="Optional note" oninput="set('note',this.value)">${esc(a.note||'')}</textarea></div>`}
function set(k,v){const q=D[i].q;A[q]=Object.assign(A[q]||{},{[k]:v});save();
document.getElementById('prog').textContent=`Case ${i+1} of ${D.length} · answered ${Object.values(A).filter(x=>x.better).length}`}
function go(s){i=Math.max(0,Math.min(D.length-1,i+s));render();scrollTo(0,0)}
function dl(){const b=new Blob([JSON.stringify(A,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
const l=document.createElement('a');l.href=u;l.download='answers.json';l.click();URL.revokeObjectURL(u)}
render();
</script></body></html>"""

if __name__ == "__main__":
    main()
