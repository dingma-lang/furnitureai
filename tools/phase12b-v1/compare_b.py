"""CPU-only closed-gate replay using frozen arrays and the historical evaluator."""
from collections import Counter
import numpy as np
import torch
from PIL import Image
from common12b import DIR,OUT,CACHE,OLD,PLAN,CLASSES,W,H,read,write,sha,require,history
from verify_b12 import validate_all,frame
from qualify_b import load_cache,examine,describe,MODELS,anchor,dedup,enough,pixels,stats,DIMS
from evidence12 import sample,examine as old_examine,truth
from quality import rooms as old_rooms
from compare import measured,real


def lock():
    data=read(OUT/'qualification.json')
    require(data['cache']==sha(CACHE/'done.json') and data['plan']==sha(DIR/'plan.json'),'Gate binding')
    pairs,neg=dedup(data['records']['11B'])
    require(not data['passed'] and not enough(pairs) and pairs==data['report']['11B']['pairs']
            and neg==data['report']['11B']['negative'],'Closed gate only')
    frozen=dict(decision='ranking gate failed',adapter=PLAN['adapter'],epochs=0,updates=0,
                qualification=sha(OUT/'qualification.json'))
    p=OUT/'decision.json'
    if p.exists():
        require(read(p)==frozen,'Decision drift')
    else:
        write(p,frozen)
    return data


def attribution(scenes,records,net):
    # Count geometric evidence even where every score is below the reporting floor.
    totals=Counter()
    peak=0.
    clean_peak=0.
    peak_dominance=0.
    categories=Counter()
    for i in range(48):
        r=scenes[i]
        z,_,y,boxes=load_cache(i,net)
        boxes=np.array(boxes)*DIMS
        w=np.ceil(boxes-.5).astype(int)
        areas=np.prod(w[:,2:]-w[:,:2],axis=1)
        ids=np.array(Image.open(frame(i)/'instances.png'))
        parts=np.array(Image.open(frame(i)/'parts.png'))
        for a in records[i]['chairs']:
            j=a['id']
            obj=r['objects'][j-1]
            geom,overlap,ratio=stats(boxes,obj['visible_xyxy'])
            included=pixels(ids==j,w)
            clean=(areas>0)&(geom<.5)&(overlap>=.8)&(ratio<.6)&(included>=areas*.8)
            if clean.any():
                best=np.zeros(len(w))
                for p in r['parts']:
                    if p['instance']==j:
                        best=np.maximum(best,pixels(parts==p['id'],w))
                component=clean&(best>=areas*.6)
                totals['component']+=int(component.sum())
                if component.any():
                    peak=max(peak,float(y[component,1].sigmoid().max()))
                    totals['above_cut']+=int((y[component,1].sigmoid()>=.15).sum())
                    if not a['truncated'] and not a['occlusion'] and a['whole'] is not None:
                        other=pixels((ids>2)&(ids!=j),w)
                        pure=component&(other==0)
                        totals['supported_unclipped_unique']+=int(pure.sum())
                        if pure.any():
                            clean_peak=max(clean_peak,float(y[pure,1].sigmoid().max()))
                            totals['below_floor_inversions']+=int((y[pure,1]>=y[a['whole'],1]).sum())
            for p in a['active_parts']:
                peak_dominance=max(peak_dominance,p['dominant'])
                totals['instance_pass']+=int(p['inside']>=.8)
                totals['part_threshold_pass']+=int(p['dominant']>=.6)
                categories[a['kind']]+=1
                if p['gap'] is not None and p['gap']<=0:
                    totals['inversion_protected' if a['truncated'] or a['occlusion'] else 'inversion_unobscured']+=1
    return dict(counts=dict(totals),max_component_score=peak,clean_max=clean_peak,
                highest_active_part_fraction=peak_dominance,by_chair=dict(categories))


def metrics(rows,ps):
    x=measured(rows,ps)
    return {k:x[k] for k in ('tp','fp','fn','precision','recall','ap50','ap75','detections','categories')}


def compact(x):
    return [x[k] for k in ('tp','fp','fn','detections')]


def differences(before,after):
    def subset(records,partial):
        return {(r['i'],a['id']) for r in records for a in r['chairs'] if a['hit'] and
                (not partial or a['occluded'] or a['clipped'])}
    def fragments(records):
        return {(r['i'],j) for r in records for j in r['parts']}
    a,b=subset(before,False),subset(after,False)
    x,y=subset(before,True),subset(after,True)
    p,q=fragments(before),fragments(after)
    return dict(gained=len(b-a),lost=len(a-b),partial_kept=len(x&y),partial_lost=len(x-y),
        partial_gained=len(y-x),partlike_before=len(p),partlike_after=len(q),
        partlike_added=len(q-p),partlike_removed=len(p-q))


def replay(scenes,net,prior=False):
    select=range(24,32) if prior else range(48,64)
    rows=[]
    ps={k:{} for k in MODELS}
    detail={k:[] for k in MODELS}
    per_frame=[]
    for i in select:
        r=scenes[i]
        z,_,y,boxes=(sample if prior else load_cache)(i,net)
        group=r['config']['family']
        photo=dict(scene=i,group=group,counts={})
        for k,l in zip(MODELS,(z,y)):
            if prior:
                rec,pp=old_examine(r,l,boxes)
                row=truth(r)
                chairs=[dict(a,hit=a['whole']) for a in rec['chairs']]
                parts=[p['q'] for p in rec['candidates']]
            else:
                rec,row,pp=examine(r,l,boxes)
                chairs=[dict(id=a['id'],hit=a['hit'],occluded=bool(a['occlusion']),clipped=a['truncated'])
                        for a in rec['chairs']]
                parts=[p['q'] for a in rec['chairs'] for p in a['active_parts'] if p['post']]
            detail[k].append(dict(i=i,family=group,chairs=chairs,parts=parts,rec=rec))
            ps[k][str(i)]=pp
            photo['counts'][k]=compact(metrics([row],{str(i):pp}))
        rows.append(row)
        per_frame.append(photo)
    report={k:metrics(rows,ps[k]) for k in MODELS}
    report.update(changes=differences(*detail.values()),frames=per_frame)
    report['families']={}
    for f in sorted({r['group'] for r in per_frame}):
        sets=[[r for r in detail[k] if r['family']==f] for k in MODELS]
        report['families'][f]=dict(changes=differences(*sets),counts={
            k:np.sum([r['counts'][k] for r in per_frame if r['group']==f],axis=0).tolist() for k in MODELS})
    if not prior:
        bands=[]
        for v in range(4):
            band={}
            for k in MODELS:
                group=rows[v::4]
                scores=metrics(group,{r['image_id']:ps[k][r['image_id']] for r in group})
                cut=detail[k][v::4]
                band[k]=dict(targets=describe([r['rec']['chairs'][0] for r in cut]),
                             counts=compact(scores),chair_tp=scores['categories']['chair']['tp'],
                             ap50=scores['ap50'],ap75=scores['ap75'])
            bands.append(band)
        report['bands']=bands
    return report,detail


def main():
    torch.set_num_threads(1)
    q=lock()
    require(history()==read(OUT/'prior.json'),'History changed')
    data=validate_all()
    net=anchor()
    stats=attribution(data,q['records']['11B'],net)
    new,detail=replay(data,net)
    old,_=replay(old_rooms(),net,True)
    diag,panel=real()
    baseline=read(OLD/'results.json')
    require(diag==baseline['real_diagnostic'] and panel==baseline['exposed'],'Real metrics drift')
    for arm in MODELS:
        require(all(value==baseline['synthetic_diagnostic'][arm][key] for key,value in old[arm].items()),
                'Old scene metrics drift')
    write(OUT/'diagnostic.json',detail)
    write(OUT/'comparison.json',dict(attribution=stats,new_synthetic=new,old_synthetic=old,
        real_diagnostic=diag,exposed=panel,decision=sha(OUT/'decision.json')))
    print(stats,new['changes'])
    for k in MODELS:
        m=new[k]
        print(k,compact(m),m['ap50'],m['ap75'],m['categories']['chair'])
        print([(b[k]['targets']['detected'],b[k]['targets']['status']) for b in new['bands']])


if __name__=='__main__':
    main()
