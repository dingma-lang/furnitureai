"""Independent NumPy replay. No Torch import, parameter selection or threshold search."""
import sys
import numpy as np
from setup11 import (ROOT,HERE,RUN,PREP,CLASSES,inputs,split,dataset,check,metric,
                     read,sha,predictions,baseline_gate,envelope,quantiles,emit,digest)


def final(done,ident):
    rec=done['snapshots'][ident]
    path=RUN/'final'/rec['file']
    check(sha(path)==rec['sha256'],'Changed endpoint')
    with np.load(path,allow_pickle=False) as a:
        return dict(a)


def diagnostic(done,rows):
    index={r['image_id']:ROOT/r['cache'] for r in read(PREP/'teacher-index.json')['records']}
    hashes=read(RUN/'preflight.json')['cache_digests']
    counts={c:dict(n=0,original=[0,0],adapter=[0,0]) for c in CLASSES}
    for p in rows:
        if p['role']!='diagnostic':
            continue
        ident=p['image_id']
        path=index.get(ident)
        if path is None:
            path=ROOT/'data/licensed-rooms/diagnostics/phase10e21-v1'/f"{int(ident.split(':')[1])}.npz"
        check(sha(path)==hashes[ident],'Original diagnostic drift')
        with np.load(path,allow_pickle=False) as arr:
            b=arr['square_cxcywh']
            boxes=np.concatenate([b[:,:2]-b[:,2:]*.5,b[:,:2]+b[:,2:]*.5],1)
            boxes=(boxes/np.array(p['dims']*2,np.float32)*max(p['dims'])).clip(0,1)
            if 'normalized_clipped' in arr:
                boxes=arr['normalized_clipped']
            scores=arr['scores'] if 'scores' in arr else 1/(1+np.exp(-arr['logits'].astype(float)))
            orig=dict(scores=scores.max(1),labels=scores.argmax(1))
        for g in p['targets']:
            counts[g['label']]['n']+=1
        for label,raw in [('original',orig),('adapter',final(done,ident))]:
            pred=predictions([dict(raw,boxes=boxes)],[p])[ident]
            for j,cut in enumerate((.5,.75)):
                used=set()
                for d in pred:
                    if d['score']<.15:
                        continue
                    quality,k=max([(metric.iou(d['box'],g['norm']),i) for i,g in enumerate(p['targets'])
                                    if i not in used and g['label']==d['label']],default=(0,-1))
                    if quality>=cut:
                        used.add(k)
                        counts[d['label']][label][j]+=1
    return counts


def details(rows,arrays,m,p,recall):
    def boxkey(b):
        return tuple(b)
    hits={};fps={};unknown={}
    for c in CLASSES:
        events,_,unknown[c]=metric.events(rows,p,c,floor=.15)
        for e in events:
            ident=e['image_id']
            item=p[ident][e['index']]
            event=dict(photo=digest(ident)[:16],category=c,score=e['score'])
            if e['outcome']=='tp':
                hits[ident,c,e['gt_index']]=dict(event,gt=e['gt_index'],iou=e['iou'],box=boxkey(item['box']))
            else:
                fps[ident,c,boxkey(item['box'])]=dict(event,duplicate=e['duplicate'])
    above=[d for ps in p.values() for d in ps if d['score']>=.15]
    logits=np.concatenate([a['logits'] for a in arrays]).astype(float)
    probs=1/(1+np.exp(-logits))
    stats=dict(headline={k:m[k] for k in ('precision','recall','ap50','ap75','tp','fp','fn')},
               classes=m['categories'],matched=envelope(m,recall),unknown=unknown,
               diagnostics=m['diagnostic_heuristics'],post_count=len(above),
               post_class={c:sum(d['label']==c for d in above) for c in CLASSES},
               raw_top_count=int((probs.max(1)>=.15).sum()),
               post_scores=quantiles([d['score'] for d in above]),
               tp_scores=quantiles([d['score'] for d in hits.values()]),
               fp_scores=quantiles([d['score'] for d in fps.values()]),
               raw_scores={c:quantiles(probs[:,i]) for i,c in enumerate(CLASSES)})
    return stats,hits,fps,logits


def run():
    check('torch' not in sys.modules and read(RUN/'status.json')['code']==0,'CPU replay only')
    ctx,dev,base=inputs()
    data=dataset(ctx)
    check(split(data)==read(HERE/'protocol.json'),'Split drift')
    done=read(RUN/'complete.json')
    check(sha(RUN/'adapter.pt')==done['checkpoint'] and done['resources']['updates']==70,'Not final adapter')
    adapted=[dict(a,**final(done,r['image_id'])) for r,a in zip(dev,base)]
    rows=[metric.scopes(r) for r in dev]
    old=baseline_gate(dev,base)
    p=predictions(adapted,dev)
    new=metric.evaluate(rows,p)
    a,h,f,z=details(rows,base,old,predictions(base,dev),old['recall'])
    b,j,g,y=details(rows,adapted,new,p,old['recall'])
    shared=sorted(h.keys()&j.keys())
    changes=dict(recovered=[j[k] for k in sorted(j.keys()-h.keys())],
                 lost=[h[k] for k in sorted(h.keys()-j.keys())],
                 new_fp=[g[k] for k in sorted(g.keys()-f.keys())],
                 removed_fp=[f[k] for k in sorted(f.keys()-g.keys())],
                 common=len(shared),box_switches=sum(h[k]['box']!=j[k]['box'] for k in shared),
                 up75=sum(h[k]['iou']<.75<=j[k]['iou'] for k in shared),
                 down75=sum(j[k]['iou']<.75<=h[k]['iou'] for k in shared),
                 mean_iou_delta=float(np.mean([j[k]['iou']-h[k]['iou'] for k in shared])))
    # Optimistic ceiling given unchanged class winner and a full +0.5 correction on a matching query.
    missed=[]
    for r,v,u in zip(rows,base,adapted):
        for c in ('sofa','chair','bed'):
            for i,gt in enumerate([x for x in r['annotations'] if x['label']==c and not x['ignore']]):
                if (r['image_id'],c,i) in h:
                    continue
                ids=[q for q,bx in enumerate(v['boxes'].tolist()) if metric.iou(bx,gt['box'])>=.5]
                col=CLASSES.index(c)
                peak=max([float(v['logits'][q,col]) for q in ids],default=-100.)
                missed.append('no_geometry' if not ids else 'outside_bound' if peak+.5<np.log(.15/.85)
                              else 'vote_or_suppression' if peak>=np.log(.15/.85) else 'inside_bound')
    delta=y-z
    drift=dict(shared_mean=float(delta.mean()),max_query_mean=float(abs(delta.mean(1)).max()),
               abs_quantiles=quantiles(abs(delta)),saturated=int((abs(delta)>=.495).sum()),
               changed_top=int((y.argmax(1)!=z.argmax(1)).sum()),
               classes={c:dict(mean=float(delta[:,i].mean()),quantiles=quantiles(delta[:,i])) for i,c in enumerate(CLASSES)})
    report=dict(original=a,adapter=b,changes=changes,drift=drift,diagnostic=diagnostic(done,data),
                miss_bounds={reason:missed.count(reason) for reason in sorted(set(missed))},
                frozen=done['frozen'],checkpoint=done['checkpoint'],resources=read(RUN/'exit.json'),
                training=done['epoch_logs'],positive=done['positive'],terms=done['terms'])
    emit('metrics.json',dict(original=old,adapter=new))
    emit('comparison.json',report)
    for x in (a,b):
        print(x['headline'],x['matched'],x['post_count'])
    print(changes,report['miss_bounds'],report['diagnostic'])


if __name__=='__main__':
    run()
