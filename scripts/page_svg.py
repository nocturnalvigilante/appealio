import html
N=[("scrub","on-device","regex + spaCy NER","98.7% PHI recall",False),
   ("intake","gpt-5-mini","typed case file","injection flagged",False),
   ("triage","gpt-4.1-mini logprobs","RAG, 36,758 IMRs","Platt-calibrated",False),
   ("research","tool-calling agent","PubMed + past cases","→ evidence registry",False),
   ("plan","claim-grounded","each claim → evidence ID","missing facts marked",True),
   ("verify","claim check","claims vs case file","+ evidence registry",True),
   ("draft","gpt-5-mini | gpt-5","conditional edge","[Doctor: …] prompts",False),
   ("critic","gpt-5 meta-agent","citation-ID check","fabrication review",False)]
e=html.escape
def node(x,y,w,h,n,center=True):
    t,s,a,b,new=n; cx=x+w/2
    o=f'<g><rect class="d-box{" new" if new else ""}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>'
    o+=f'<text class="d-title" x="{cx}" y="{y+26}" text-anchor="middle">{e(t)}</text>'
    o+=f'<text class="d-sub{" new" if new else ""}" x="{cx}" y="{y+44}" text-anchor="middle">{e(s)}</text>'
    o+=f'<text class="d-txt" x="{cx}" y="{y+64}" text-anchor="middle">{e(a)}</text>'
    o+=f'<text class="d-txt" x="{cx}" y="{y+80}" text-anchor="middle">{e(b)}</text></g>'
    return o
def defs(p):
    return (f'<defs><marker id="{p}ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="d-head" d="M0,0 L10,5 L0,10 z"/></marker>'
            f'<marker id="{p}al" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="d-head loop" d="M0,0 L10,5 L0,10 z"/></marker></defs>')
# horizontal
W,H=1000,470; w,h,g=176,94,32; xs=[16+i*(w+g) for i in range(4)]; y1,y2=46,262
o=[f'<svg class="h-only" viewBox="0 0 {W} {H}" role="img" aria-labelledby="dgh-t dgh-d" xmlns="http://www.w3.org/2000/svg"><title id="dgh-t">Appealio pipeline</title><desc id="dgh-d">Eight stages: scrub, intake, triage, research, claim-grounded planning, verify, draft, critic. The critic sends drafts back to draft up to two times, then finalize outputs the letter and calibrated chance.</desc>',defs('h')]
o.append(f'<text class="d-group" x="16" y="30">1 · understand the case</text>')
o.append(f'<text class="d-group" x="{16+w/2+14}" y="{y2-16}">2 · ground, write, check</text>')
for i in range(4): o.append(node(xs[i],y1,w,h,N[i]))
for i in range(4): o.append(node(xs[i],y2,w,h,N[4+i]))
for i in range(3):
    o.append(f'<line class="d-arrow" x1="{xs[i]+w+2}" y1="{y1+h/2}" x2="{xs[i+1]-3}" y2="{y1+h/2}" marker-end="url(#hah)"/>')
    o.append(f'<line class="d-arrow" x1="{xs[i]+w+2}" y1="{y2+h/2}" x2="{xs[i+1]-3}" y2="{y2+h/2}" marker-end="url(#hah)"/>')
# connector research -> plan
cx3=xs[3]+w/2; cx0=xs[0]+w/2; my=(y1+h+y2-26)/2+6
o.append(f'<path class="d-arrow" d="M{cx3},{y1+h+2} V{my} H{cx0+60} " /><path class="d-arrow" d="M{cx0+60},{my} H{cx0} V{y2-3}" marker-end="url(#hah)"/>')
# finalize
fx=xs[3]+w+g; fw=W-16-fx
o.append(f'<rect class="d-box out" x="{fx}" y="{y2+8}" width="{fw}" height="{h-16}" rx="10"/>')
o.append(f'<text class="d-title" x="{fx+fw/2}" y="{y2+36}" text-anchor="middle">finalize</text>')
o.append(f'<text class="d-txt" x="{fx+fw/2}" y="{y2+56}" text-anchor="middle">letter + chance</text>')
o.append(f'<text class="d-txt" x="{fx+fw/2}" y="{y2+72}" text-anchor="middle">+ disclaimer</text>')
# shrink: finalize sits right of critic, arrow
o.append(f'<line class="d-arrow" x1="{xs[3]+w+2}" y1="{y2+h/2}" x2="{fx-3}" y2="{y2+h/2}" marker-end="url(#hah)"/>')
# critic -> finalize arrow (critic is xs[3]) : finalize must be beyond W? check
# loop critic -> draft
c2=xs[3]+w/2; d2=xs[2]+w/2; by=y2+h
o.append(f'<path class="d-loop" d="M{c2},{by+2} C{c2},{by+62} {d2},{by+62} {d2},{by+4}" marker-end="url(#hal)"/>')
o.append(f'<text class="d-label" x="{(c2+d2)/2}" y="{by+66}" text-anchor="middle">revise ≤ 2×, keep best draft</text>')
o.append(f'<text class="d-label" x="{(xs[4-4]+xs[1]+w)/2}" y="{by+40}" text-anchor="middle">dashed = new stages</text>')
o.append('</svg>')
print(fx,fw)
H_SVG="".join(o)
# vertical
VW=360; vw,vh,vg=260,94,26; vx=60; y=36
o=[f'<svg class="v-only" viewBox="0 0 {VW} {{VH}}" role="img" aria-labelledby="dgv-t" xmlns="http://www.w3.org/2000/svg"><title id="dgv-t">Appealio pipeline (vertical)</title>',defs('v')]
ys=[]
for i,n in enumerate(N):
    if i==0: o.append(f'<text class="d-group" x="{vx}" y="{y-12}">1 · understand the case</text>')
    if i==4: y+=22; o.append(f'<text class="d-group" x="{vx}" y="{y-12}">2 · ground, write, check</text>')
    o.append(node(vx,y,vw,vh,n)); ys.append(y); y+=vh+vg
for i in range(len(N)-1):
    o.append(f'<line class="d-arrow" x1="{vx+vw/2}" y1="{ys[i]+vh+2}" x2="{vx+vw/2}" y2="{ys[i+1]-3}" marker-end="url(#vah)"/>')
o.append(f'<rect class="d-box out" x="{vx}" y="{y}" width="{vw}" height="60" rx="10"/><text class="d-title" x="{vx+vw/2}" y="{y+26}" text-anchor="middle">finalize</text><text class="d-txt" x="{vx+vw/2}" y="{y+46}" text-anchor="middle">letter + calibrated chance + disclaimer</text>')
o.append(f'<line class="d-arrow" x1="{vx+vw/2}" y1="{ys[-1]+vh+2}" x2="{vx+vw/2}" y2="{y-3}" marker-end="url(#vah)"/>')
# loop critic -> draft on left
o.append(f'<path class="d-loop" d="M{vx-2},{ys[7]+vh/2} H{vx-28} V{ys[6]+vh/2} H{vx-4}" marker-end="url(#val)"/>')
o.append(f'<text class="d-label" x="{vx-34}" y="{(ys[6]+ys[7])/2+vh/2}" text-anchor="middle" transform="rotate(-90 {vx-34} {(ys[6]+ys[7])/2+vh/2})">revise ≤ 2×</text>')
o.append('</svg>')
V_SVG="".join(o).replace("{VH}",str(y+76))
import sys
t=open(sys.argv[1]).read().replace("<!--SVG_H-->",H_SVG).replace("<!--SVG_V-->",V_SVG)
open(sys.argv[2],"w").write(t)
