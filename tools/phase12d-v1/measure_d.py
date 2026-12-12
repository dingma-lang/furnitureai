"""CPU-only measurements of the locked endpoint. No threshold or model selection."""
from collections import Counter
import numpy as np
import torch
from quality_d import OUT,DIR,CFG,PREVIOUS,CLASSES,post,read,write,require,metric,sha,allocated
from targets_d import records,summary,baseline
from common_b import digest
from setup11 import envelope
from train_d import weights
from replay_d import cohorts
from evidence12 import truth

ARMS=('original','11B','12D')


def quant(a):
    return np.quantile(a,[0,.1,.5,.9,1]).tolist() if len(a) else []


def quality(data,pred,constant):
    rows=records(data)
    keys=[(a['group'],a['photo'],a['object']) for a,r in rows]
    y=np.array([r['iou'] for a,r in rows])
    q=np.asarray(pred,dtype=float)
    require(y.shape==q.shape and len(q),'Quality alignment')
    w=weights(keys).astype(float)
    w/=w.sum()
    def error(value):
        residual=np.abs(y-value)
        return dict(mae=float(residual.mean()),balanced=float(residual@w))
    def band(mask):
        return dict(n=int(mask.sum()),actual=float(y[mask].mean()),predicted=float(q[mask].mean()),
                    mae=float(np.abs(y-q)[mask].mean()))
    def order(values):
        correct=[]
        for key in sorted(set(keys)):
            ids=[i for i,k in enumerate(keys) if k==key]
            pairs=[float(values[i]>values[j])+.5*(values[i]==values[j]) for i in ids for j in ids if y[i]-y[j]>=.1]
            if pairs:
                correct.append(float(np.mean(pairs)))
        return dict(instances=len(correct),concordance=float(np.mean(correct)) if correct else None)
    groups=[]
    for g in sorted(set(k[0] for k in keys)):
        idx=np.array([k[0]==g for k in keys])
        groups.append(dict(group=g,n=int(idx.sum()),weight=float(w[idx].sum()),
                          mae=float(np.abs(y-q)[idx].mean()),reference=float(np.abs(y-constant)[idx].mean())))
    return dict(data=summary(data),head=error(q),neutral=error(.5),constant=error(constant),value=constant,
                pearson=float(np.corrcoef(q,y)[0,1]),prediction=quant(q),multiplier=quant(.75+.5*q),
                moderate=band(y<.75),high=band(y>=.75),groups=groups,
                within_object={k:order(v) for k,v in [('quality',q),('11B',np.array([r['base'] for a,r in rows])),
                  ('12D',np.minimum(1,np.array([r['base'] for a,r in rows])*(.75+.5*q)))]})


def annotation(name,p):
    if name=='exposed':
        r=metric.scopes(p)
        group=digest(p['identity_group'])[:16]
    elif name=='diagnostic':
        native={a['id']:a['native_annotation'] for a in p['context']}
        r=dict(image_id=p['image_id'],coverage=dict.fromkeys(CLASSES,True),fp_coverage=dict.fromkeys(CLASSES,False),
               annotations=[dict(label=g['label'],box=g['norm'],ignore=False,original_annotation=native[g['id']])
                            for g in p['targets']])
        group=digest(p['group'])[:16]
    else:
        r=truth(p)
        if name=='12B':
            r['image_id']=str(p['config']['scene'])
        for a in r['annotations']:
            obj=p['objects'][a['id']-1]
            a['partial']=bool(obj['truncated'] or obj['occluded_pixels'])
        group=p['config']['family']
    for a in r['annotations']:
        flags=a.get('original_annotation',{}).get('flags',a.get('original_annotation',{}))
        a.setdefault('partial',any(str(flags.get(k))=='1' for k in ('IsOccluded','IsTruncated')))
    return dict(r,group=group)


def labels(rows,pred):
    matches={}
    fps=set()
    fragments=set()
    partial=set()
    for c in CLASSES:
        events,_,_=metric.events(rows,pred,c,floor=.15)
        groups={r['image_id']:[a for a in r['annotations'] if not a['ignore'] and a['label']==c] for r in rows}
        for e in events:
            uid=e['image_id']
            item=pred[uid][e['index']]
            if e['outcome']=='tp':
                key=(uid,c,e['gt_index'])
                matches[key]=(item['q'],e['iou'])
                if groups[uid][e['gt_index']]['partial']:
                    partial.add(key)
            else:
                key=(uid,c,item['q'])
                fps.add(key)
                box=item['box']
                if any(metric.iou(box,g['box'])<.5 and metric.inter(box,g['box'])>=.8*metric.area(box) and
                       metric.area(box)<.6*metric.area(g['box']) for g in groups[uid]):
                    fragments.add(key)
    return matches,fps,fragments,partial


def evaluate(name,rows,ps):
    partial=name=='diagnostic'
    require(len(rows)==len({r['image_id'] for r in rows}),'Scene collision')
    details={k:labels(rows,ps[k]) for k in ARMS}
    out={}
    ref=None if partial else metric.evaluate(rows,ps['11B'])['recall']
    for arm in ARMS:
        pred=ps[arm]
        hits,fp,frags,part=details[arm]
        scores=metric.evaluate(rows,pred)
        classes=scores['categories']
        high=sum(e['outcome']=='tp' for c in CLASSES for e in metric.events(rows,pred,c,.75,.15)[0])
        counts=Counter(v['label'] for vs in pred.values() for v in vs if v['score']>=.15)
        r=dict(hits50=len(hits),hits75=high,partial_hits=len(part),detections=sum(counts.values()),
               outputs=dict(counts),mean_iou=float(np.mean([v[1] for v in hits.values()])))
        if partial:
            r['known_hits']={c:m['tp'] for c,m in classes.items()}
            r['known_targets']={c:m['tp']+m['fn'] for c,m in classes.items()}
        else:
            r.update({k:scores[k] for k in ('precision','recall','tp','fp','fn','ap50','ap75','categories')})
            r.update(matched=envelope(scores,ref),scored_fragments=len(frags),
                     diagnostics=scores['diagnostic_heuristics'])
        out[arm]=r
    h0,f0,a0,p0=details['original']
    h,f,a,p=details['11B']
    j,g,b,t=details['12D']
    common=h.keys()&j.keys()
    gained=h.keys()-h0.keys()
    chairs={key for key in gained if key[1]=='chair'}
    def cats(keys):
        return dict(Counter(k[1] for k in keys))
    changes=dict(new=cats(j.keys()-h.keys()),lost=cats(h.keys()-j.keys()),
                 recovered_chairs=len(chairs),retained_chairs=len(chairs&j.keys()),
                 partial_kept=cats(p&t),partial_new=cats(t-p),partial_lost=cats(p-t),
                 switched=sum(h[k][0]!=j[k][0] for k in common),
                 up75=sum(h[k][1]<.75<=j[k][1] for k in common),
                 down75=sum(j[k][1]<.75<=h[k][1] for k in common))
    if not partial:
        changes.update(fp_removed=cats(f-g),fp_added=cats(g-f),scored_fragments_removed=cats(a-b),
                       scored_fragments_added=cats(b-a))
    out['changes']=changes
    out['frames']=[]
    for r in rows:
        uid=r['image_id']
        per=dict(group=r['group'],photo=digest(uid)[:16] if name in ('diagnostic','exposed') else uid)
        for k,(hh,ff,_,pp) in details.items():
            obs=[v for key,v in hh.items() if key[0]==uid]
            per[k]=[len(obs),None if partial else sum(key[0]==uid for key in ff),
                    sum(v['score']>=.15 for v in ps[k][uid]),sum(key[0]==uid for key in pp)]
        out['frames'].append(per)
    return out


def measure():
    torch.set_num_threads(1)
    receipt=read(OUT/'replay.json')
    require(receipt['predictions']==sha(OUT/'qualities.npz') and receipt['diagnostic']==sha(OUT/'diagnostic.json')
            and receipt['model']==sha(OUT/'quality.pt') and receipt['code']==sha(DIR/'replay_d.py'),'Quality seal')
    history=baseline()
    gate=read(OUT/'gate.json')
    require(all(history[k]==gate[k] for k in history) and sha(OUT/'instances.json')==gate['instances'],'Data')
    train=read(OUT/'instances.json')
    diag=read(OUT/'diagnostic.json')
    require(not {r['group'] for r in train}&{r['group'] for r in diag},'Overlap')
    constant=float(np.median([r['iou'] for a,r in records(train)]))
    grouped={}
    lookup={}
    with np.load(OUT/'qualities.npz',allow_pickle=False) as raw:
        for i,(name,p,z,y,boxes,orig,base,_) in enumerate(cohorts()):
            rows,ps,scales=grouped.setdefault(name,([],{k:{} for k in ARMS},[]))
            row=annotation(name,p)
            rows.append(row)
            uid=row['image_id']
            q=raw[f'{name}_{i}']
            if name=='diagnostic':
                lookup[digest(uid)[:16]]=q
            scales.extend((.75+.5*q[(base[1]<2)&(base[0]>=.12)]).tolist())
            ps['original'][uid]=post(boxes,*orig)
            ps['11B'][uid]=post(boxes,*base)
            ps['12D'][uid]=post(boxes,*base,q)
        quality_stats=dict(train=quality(train,raw['train'],constant),
           diagnostic=quality(diag,[lookup[a['photo']][r['q']] for a,r in records(diag)],constant))
    results={}
    old=read(PREVIOUS/'comparison.json')
    for name,(rows,ps,scales) in grouped.items():
        r=evaluate(name,rows,ps)
        r['raw_seat_multiplier_at_or_above_012']=quant(scales)
        for arm in ARMS[:2]:
            prev=old[dict(diagnostic='real_diagnostic',exposed='exposed',**{'12A':'old_synthetic','12B':'new_synthetic'})[name]][arm]
            if name=='diagnostic':
                require(r[arm]['known_hits']=={c:prev['hit50'].get(c,0) for c in CLASSES} and
                        r[arm]['hits75']==sum(prev['hit75'].values()) and
                        r[arm]['outputs']['chair']==prev['chair_outputs'],'Diagnostic drift')
            else:
                require(all(prev[k]==r[arm][k] for k in ('precision','recall','ap50','ap75','tp','fp','fn','categories','detections')),
                        'Baseline drift '+name+' '+arm)
        results[name]=r
        print(name,[(r[k]['hits50'],r[k].get('fp'),r[k]['hits75'],r[k]['detections']) for k in ARMS],r['changes'])
    require(allocated()+2**20<CFG['max_private_bytes'] and not torch.cuda.is_initialized(),'Resource')
    report=dict(training=read(OUT/'complete.json'),exit=read(OUT/'exit.json'),quality=quality_stats,
                comparisons=results,private_bytes=allocated(),preservation=history,
                receipts={k:sha(OUT/k) for k in ('gate.json','complete.json','replay.json','intent.json')})
    write(DIR/'results.json',report)


if __name__=='__main__':
    measure()
