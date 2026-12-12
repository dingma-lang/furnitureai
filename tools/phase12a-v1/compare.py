"""CPU metrics only after decision lock. No performance-based selection."""
from collections import Counter
import numpy as np
import torch
from binding import anchor,PLAN,C,R,HERE,OUT,read,write,require,sha,CLASSES,historical
from common_b import metric,scope,digest,predictions
from capture_b import references
from chair_b import coverage,from_square,cxcywh_to_xyxy
from evaluate_b import snapshot
from evidence12 import sample,examine,summarize,rooms,CACHE,truth

ARMS=('original','11B')


def measured(rows,p):
    x=metric.evaluate(rows,p)
    x.pop('pr_curve')
    x['detections']=sum(d['score']>=.15 for ds in p.values() for d in ds)
    return x


def synthetic():
    data=rooms()
    truthset=[truth(r) for r in data[24:]]
    net=anchor()
    records={k:[] for k in ARMS}
    byarm={k:{} for k in ARMS}
    for i in range(24,32):
        z,_,y,boxes=sample(i,net)
        for name,a in zip(ARMS,(z,y)):
            record,pp=examine(data[i],a,boxes)
            records[name].append(record)
            byarm[name][str(i)]=pp
    report={}
    for name in ARMS:
        group={}
        for family in ('loft','suite'):
            rows=[g for g in truthset if data[int(g['image_id'])]['config']['family']==family]
            m=measured(rows,{g['image_id']:byarm[name][g['image_id']] for g in rows})
            group[family]={k:m[k] for k in ('tp','fp','fn','detections','ap50','ap75')}
        report[name]=dict(measured(truthset,byarm[name]),evidence=summarize(records[name]),families=group)
    def ids(name,partial=False):
        return {(r['i'],a['id']) for r in records[name] for a in r['chairs']
                if a['whole'] and (not partial or a['occluded'] or a['clipped'])}
    report['changes']=dict(gained=len(ids('11B')-ids('original')),lost=len(ids('original')-ids('11B')),
        partial_lost=len(ids('original',True)-ids('11B',True)))
    return report,records


def diagnostic(rows,refs,done):
    out={}
    details=[]
    for p in rows:
        uid=p['image_id']
        require(p['role']=='diagnostic','Leaked cohort')
        z,b,_=refs[uid]
        boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).tolist()
        y=torch.from_numpy(snapshot(done,uid)['logits'])
        result={}
        for name,l in zip(ARMS,(z,y)):
            a,c,n=coverage(p,l,boxes)
            result[name]=dict(hits50=sorted(a),hits75=sorted(c),chair_outputs=n)
        labels=[a['label'] for a in p['targets']]
        details.append(dict(group=digest(p['group'])[:16],labels=labels,**result))
    require(len(details)==len({d['group'] for d in details})==13,'Diagnostic identity')
    for name in ARMS:
        def count(field):
            return dict(Counter(d['labels'][i] for d in details for i in d[name][field]))
        out[name]=dict(hit50=count('hits50'),hit75=count('hits75'),
                       chair_outputs=sum(d[name]['chair_outputs'] for d in details))
    out['targets']=dict(Counter(c for d in details for c in d['labels']))
    out['groups']=[dict(group=d['group'],hits=[len(d[k]['hits50']) for k in ARMS],
                      chair_outputs=[d[k]['chair_outputs'] for k in ARMS]) for d in details]
    return out


def real():
    done=read(R/'complete.json')
    order,dev,raw=scope()
    refs=references(order,dev,raw)
    diag=diagnostic(order[55:68],refs,done)
    rows=[metric.scopes(r) for r in dev]
    new=[dict(a,**snapshot(done,r['image_id'])) for a,r in zip(raw,dev,strict=True)]
    sets={arm:predictions(arrays,dev) for arm,arrays in zip(ARMS,(raw,new))}
    panel={arm:measured(rows,sets[arm]) for arm in ARMS}
    require([panel['11B'][k] for k in ('tp','fp','fn')]==[45,25,16],'Historical drift')
    groups=[]
    for r in rows:
        uid=r['image_id']
        per=[measured([r],{uid:sets[arm][uid]}) for arm in ARMS]
        groups.append(dict(group=digest(r['identity_group'])[:16],
                           counts=[[x[k] for k in ('tp','fp','fn','detections')] for x in per]))
    panel['groups']=groups
    return diag,panel


def main():
    torch.set_num_threads(1)
    gate=read(OUT/'qualification.json')
    require(not gate['result']['passed'] and gate['cache_sha256']==sha(CACHE/'done.json'),'Only stopped branch')
    require(historical()==read(OUT/'preflight.json')['history'],'Preservation')
    lock=dict(status='stopped_before_updates',checkpoint=PLAN['adapter'],arms=ARMS,
              qualification=sha(OUT/'qualification.json'),updates=0,epochs=0)
    if not (OUT/'decision.json').exists():
        write(OUT/'decision.json',lock)
    require(read(OUT/'decision.json')==dict(lock,arms=list(ARMS)),'Decision lock')
    syn,recs=synthetic()
    diag,panel=real()
    report=dict(decision=lock,synthetic_diagnostic=syn,real_diagnostic=diag,exposed=panel,
                training_query_summary=gate['result'],quality=read(OUT/'quality.json'),
                rendering=read(OUT/'render.json'),capture=read(CACHE/'exit.json'),
                max_alignment_error=max(x['max_logit_error'] for x in read(CACHE/'done.json')['receipts']))
    write(OUT/'diagnostic-queries.json',recs)
    write(OUT/'results.json',report)
    for name in ARMS:
        print(name,syn[name]['evidence'],diag[name])
        for m in (syn[name],panel[name]):
            print({k:m[k] for k in ('precision','recall','tp','fp','fn','detections','ap50','ap75')},
                  m['categories']['chair'])


if __name__=='__main__':
    main()
