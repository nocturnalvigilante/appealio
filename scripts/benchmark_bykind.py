import json,sys,hashlib,collections
systems=sys.argv[1].split(','); split=sys.argv[2]
ids={json.loads(x)['id'] for x in open('data/benchmark/imr_appeal.jsonl') if json.loads(x)['split']==split}
L={}
for l in open('results/grounded_letters.jsonl'):
    r=json.loads(l); L[(r['id'],r['system'])]=r
sc={}
for l in open('results/benchmark_scores.jsonl'):
    r=json.loads(l)
    k=(r['id'],r['system'])
    if k in L and r['id'] in ids and hashlib.sha1(L[k]['body'].encode()).hexdigest()[:12]==r['hash'] and r.get('judge','gpt-5-mini').split('/')[-1]=='gpt-5-mini': sc[k]=r
ref={json.loads(l)['id']:json.loads(l) for l in open('data/benchmark/imr_appeal_reference.jsonl')}
common=[i for i in ids if all((i,s) in sc for s in systems)]
agg=collections.defaultdict(lambda: collections.defaultdict(list))
for i in common:
    for s in systems:
        for k,h in enumerate(sc[(i,s)]['reason_hits']):
            kind=ref[i]['reasons'][k]['kind'].lower()
            agg[kind][s].append(h['argued'])
print('n cases',len(common))
print('kind'.ljust(14),'n'.rjust(4),*[s.rjust(10) for s in systems])
for kind,d in sorted(agg.items(), key=lambda x:-len(list(x[1].values())[0])):
    n=len(d[systems[0]]); print(kind.ljust(14),str(n).rjust(4),*[f"{sum(d[s])/n:10.3f}" for s in systems])
