import json,re,sys
src,out=sys.argv[1],sys.argv[2]
rows=[json.loads(l) for l in open(src)]
STOP=set("that this with from have been were their there which would could should about into than then they them also only does not the and for are was its his her patient patients letter states state stating claims claim claiming case file record records documented document documentation provided asserts asserting assert says saying mentions describes described specific specifically".split())
def words(s): return set(w for w in re.findall(r"[a-z0-9][a-z0-9\-]+",s.lower()) if len(w)>=4 and w not in STOP)
def sentences(body):
    out=[]
    for m in re.finditer(r"[^\n]+",body):
        line,off=m.group(0),m.start()
        pos=0
        for part in re.split(r"(?<=[.!?;])\s+(?=[A-Z\[(“\"])",line):
            i=line.find(part,pos); 
            if part.strip(): out.append((off+i,off+i+len(part),part))
            pos=i+len(part)
    return out
def locate(body,claim,sents):
    quotes=[q for q in re.findall(r"[“\"‘']([^”\"’]{12,})[”\"’]",claim)]
    for q in quotes:
        q2=q.strip().rstrip('.,')
        i=body.lower().find(q2.lower())
        if i>=0: return (i,i+len(q2),'quote')
    C=words(claim)
    if len(C)<3: return None
    best=None
    for a,b,s in sents:
        S=words(s); k=len(C&S)
        if k<3: continue
        sc=k/len(C)
        if not best or sc>best[0]: best=(sc,a,b)
    if best and best[0]>=0.35: return (best[1],best[2],'approx')
    return None
def marks(body,groups):
    sents=sentences(body); hs=[]
    for kind,claims in groups:
        for j,c in enumerate(claims):
            loc=locate(body,c,sents)
            hs.append({"kind":kind,"i":j,"start":loc[0] if loc else None,"end":loc[1] if loc else None,"match":loc[2] if loc else None})
    return hs
cases=[]
for r in rows:
    b,a=r['baseline'],r['appealio']
    cr=a.get('critique',{})
    cases.append({
      "id":r['id'],"type":r['type'],"reasons":r['reasons'],
      "preferred_generic":r.get('preferred'),"preferred_strict":r.get('preferred_strict'),
      "baseline":{"body":b['body'],"coverage":b.get('coverage'),"persuasiveness":b.get('persuasiveness'),
        "fabricated":b.get('fabricated',[]),"pmids_real":len(b['refs']['pmids_real']),"pmids_fake":len(b['refs']['pmids_fake']),
        "secs":b.get('secs'),"marks":marks(b['body'],[("fabricated",b.get('fabricated',[]))])},
      "appealio":{"body":a['body'],"coverage":a.get('coverage'),"persuasiveness":a.get('persuasiveness'),
        "fabricated":a.get('fabricated',[]),"unsupported":cr.get('unsupported_claims',[]),"approved":cr.get('approved'),
        "pmids_real":len(a['refs']['pmids_real']),"pmids_fake":len(a['refs']['pmids_fake']),"route":a.get('route'),"revisions":a.get('revisions'),
        "secs":a.get('secs'),"marks":marks(a['body'],[("fabricated",a.get('fabricated',[])),("unsupported",cr.get('unsupported_claims',[]))])},
    })
# PHI guard
pats=[r"\b\d{3}-\d{2}-\d{4}\b",r"\S+@\S+\.\w+",r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",r"\bDr\.?\s+[A-Z][a-z]+",r"(?<!doi:10\.1007/s40520-)\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"]
for c in cases:
    for s in ('baseline','appealio'):
        for p in pats:
            m=re.search(p,c[s]['body'])
            if m: print("PHI?",c['id'],s,m.group(0))
tot=found=0
for c in cases:
    for s in ('baseline','appealio'):
        for m in c[s]['marks']:
            tot+=1; found+= m['start'] is not None
print("claims",tot,"located",found)
open(out,'w').write("/* Generated from results/letters_v2.jsonl (de-identified IMR case files). */\nwindow.APPEALIO_LETTERS = "+json.dumps(cases,ensure_ascii=False,separators=(',',':'))+";\n")
