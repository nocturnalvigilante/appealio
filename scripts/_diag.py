import json,sys
sysA, sysB = sys.argv[1], sys.argv[2]
split = sys.argv[3] if len(sys.argv) > 3 else 'dev'
ids={json.loads(x)['id'] for x in open('data/benchmark/imr_appeal.jsonl') if json.loads(x)['split']==split}
L={}
for l in open('results/grounded_letters.jsonl'):
    r=json.loads(l); L[(r['id'],r['system'])]=r
import hashlib
sc={}
for l in open('results/benchmark_scores.jsonl'):
    r=json.loads(l)
    if (r['id'],r['system']) in L and hashlib.sha1(L[(r['id'],r['system'])]['body'].encode()).hexdigest()[:12]==r['hash']:
        sc[(r['id'],r['system'])]=r
ref={json.loads(l)['id']:json.loads(l) for l in open('data/benchmark/imr_appeal_reference.jsonl')}
print('== unsupported claims in', sysA)
for (i,s),r in sc.items():
    if s==sysA and i in ids:
        for c in r['claims']:
            if c['label']=='unsupported': print(' ',i,c['kind'],'|',c['text'][:220])
print('== reasons missed by', sysA, 'but argued by', sysB)
for (i,s),r in sc.items():
    if s!=sysA or i not in ids or (i,sysB) not in sc: continue
    for k,(ha,hb) in enumerate(zip(r['reason_hits'],sc[(i,sysB)]['reason_hits'])):
        if hb['argued'] and not ha['argued']:
            print(' ',i,'|',ref[i]['reasons'][k]['reason'][:200])
