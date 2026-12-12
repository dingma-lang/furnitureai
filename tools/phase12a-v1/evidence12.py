"""Conservative query attribution. Diagnostic cases can never enter the loss."""
from collections import Counter
import numpy as np
from PIL import Image
from binding import PLAN,C,anchor,R,OUT,CLASSES,read,write,require,sha
from quality import rooms
from render import W,H,HERE
from common_b import metric
from chair_b import features,checked,from_square,cxcywh_to_xyxy
import torch

CACHE=OUT/'synthetic-cache'
DIMS=np.array([W,H,W,H])


def sample(i,net):
    done=read(CACHE/'done.json')
    require(done['resources']['completed']==done['resources']['forwards']==32 and
            done['preflight']==sha(OUT/'preflight.json') and read(OUT/'preflight.json')['plan']==PLAN
            and done['adapter']==PLAN['adapter'] and done['frozen']==read(R/'model.json')['frozen'],'Capture seal')
    receipt=done['receipts'][i]
    f=CACHE/f'{i:02}.npz'
    require(sha(f)==receipt['cache'] and receipt['scene_sha256']==read(OUT/'render.json')['records'][i],
            'Cache identity')
    with np.load(f,allow_pickle=False) as a:
        require(np.array_equal(a['query'],np.arange(3600)),'Query order')
        z,b,y=[torch.from_numpy(a[k]) for k in ('logits','square_cxcywh','adapted')]
        x=features(z,torch.from_numpy(a['aliases']),torch.from_numpy(a['visual']))
        require(torch.equal(checked(net,z,x),y) and np.array_equal(a['scores'],z.sigmoid().numpy()) and
                np.array_equal(a['adapted_scores'],y.sigmoid().numpy()),'11B replay')
        boxes=from_square(cxcywh_to_xyxy(b),W,H).clamp(0,1)
        require(np.array_equal(boxes.numpy(),a['boxes']),'Box alignment')
    return z,x,y,boxes.tolist()


def truth(r):
    annotations=[]
    require(r['complete_visible']==dict.fromkeys(CLASSES,True),'Incomplete')
    for a in r['objects']:
        if a['label'] in CLASSES and a['visible_pixels']:
            annotations.append(dict(id=a['id'],box=(a['visible_xyxy']/DIMS).tolist(),
                                    label=a['label'],ignore=False))
    return dict(image_id=str(r['config']['index']),annotations=annotations,
                coverage=r['complete_visible'],fp_coverage=r['complete_visible'])


def predict(z,boxes):
    scores,labels=z.sigmoid().max(1)
    return metric.nms([dict(q=q,score=s,label=CLASSES[j],box=b)
        for q,(s,j,b) in enumerate(zip(scores.tolist(),labels.tolist(),boxes,strict=True))
        if s>=C['floor'] and metric.area(b)>0],C['nms'],C['limit'])


def hits(row,pred):
    match={}
    for k in CLASSES:
        targets=[x['id'] for x in row['annotations'] if x['label']==k]
        events,_,_=metric.events([row],{row['image_id']:pred},k,floor=C['score'])
        for e in events:
            if e['outcome']=='tp':
                match[targets[e['gt_index']]]=dict(pred[e['index']],iou=e['iou'])
    return match


def gate(a,whole,part):
    reasons=[]
    if a['occluded_pixels'] or a['truncated']:
        reasons.append('incomplete_or_clipped')
    if whole is None or whole['iou']<.75:
        reasons.append('missing_precise_whole')
    if part['inside']<.8 or part['dominant']<.6:
        reasons.append('weak_component_evidence')
    if part['other'] or part['assigned']:
        reasons.append('other_instance_or_matched')
    if whole and whole['q']==part['q']:
        reasons.append('same_query')
    if whole and part['gap']>=PLAN['margin']:
        reasons.append('already_ranked')
    return reasons


def examine(r,z,boxes):
    row=truth(r)
    i=r['config']['index']
    pp=predict(z,boxes)
    matched=hits(row,pp)
    used={d['q'] for d in matched.values()}
    annotated={a['id']:a for a in r['objects'] if a['label'] in CLASSES}
    chairs=[a for a in annotated.values() if a['label']=='chair']
    folder=OUT/f'room{i:02}'
    ids=np.asarray(Image.open(folder/'instances.png'))
    parts=np.asarray(Image.open(folder/'parts.png'))
    candidates,negative,pairs=[],[],[]
    observations=[]
    for a in chairs:
        j=a['id']
        whole=matched.get(j)
        observations.append(dict(id=j,kind=a['kind'],whole=whole,occluded=a['occluded_pixels']>0,
                                 clipped=a['truncated']))
    for p in pp:
        if p['label']!='chair' or p['score']<C['score']:
            continue
        box=np.multiply(p['box'],DIMS).tolist()
        left,top,right,bottom=np.ceil(np.array(box)-.5).astype(int)
        win=np.s_[top:bottom,left:right]
        region=ids[win]
        if not region.size:
            continue
        q=p['q']
        values,counts=np.unique(region,return_counts=True)
        owner=int(values[counts.argmax()])
        # Require a known non-Chair object, with no Chair amodal bounds intersecting.
        if (q not in used and owner in annotated and annotated[owner]['label']!='chair'
                and counts.max()/region.size>=.8 and
                not any(metric.inter(box,a['amodal_xyxy'])>0 for a in chairs)):
            negative.append(dict(q=q,owner=owner,label=annotated[owner]['label'],score=p['score']))
        for a in chairs:
            j=a['id']
            g=a['visible_xyxy']
            if (not g or metric.area(box)>=.6*metric.area(g) or metric.iou(box,g)>=.5 or
                    metric.inter(box,g)<.8*metric.area(box)):
                continue
            mask=region==j
            if not mask.any():
                continue
            whole=matched.get(j)
            comp=np.bincount(parts[win][mask])
            other=any(v!=j and v in annotated for v in values)
            part=dict(id=j,q=q,score=p['score'],inside=float(mask.mean()),other=other,
                      component=r['parts'][int(comp.argmax())-1]['name'],
                      dominant=float(comp.max()/region.size),assigned=q in used,
                      whole=whole['q'] if whole else None,
                      gap=float(z[whole['q'],1]-z[q,1]) if whole else None)
            part['blockers']=gate(a,whole,part)
            candidates.append(part)
    for p in sorted(candidates,key=lambda x:(-x['score'],x['q'])):
        if not p['blockers'] and not any(t['id']==p['id'] or t['q']==p['q'] for t in pairs):
            pairs.append(p)
    require(not {p['q'] for p in negative}&{p['q'] for p in pairs},'Polarity collision')
    def confusion(src,dst):
        return sum(any(p['label']==dst and p['score']>=.15 and metric.iou(p['box'],g['box'])>=.5
                       for p in pp) for g in row['annotations'] if g['label']==src)
    return dict(i=i,family=r['config']['family'],role=r['config']['partition'],chairs=observations,
                negative=negative,candidates=candidates,pairs=pairs,
                chair_as_sofa=confusion('chair','sofa'),sofa_as_chair=confusion('sofa','chair'),
                post=sum(p['score']>=.15 for p in pp)),pp


def summarize(records):
    chairs=[x for rec in records for x in rec['chairs']]
    parts=[p for rec in records for p in rec['candidates']]
    return dict(chairs=len(chairs),matched=sum(bool(x['whole']) for x in chairs),
        precise=sum(bool(x['whole']) and x['whole']['iou']>=.75 for x in chairs),
        partial=sum(x['occluded'] or x['clipped'] for x in chairs),
        partial_matched=sum((x['occluded'] or x['clipped']) and bool(x['whole']) for x in chairs),
        occluded_matched=sum(x['occluded'] and bool(x['whole']) for x in chairs),
        chair_as_sofa=sum(x['chair_as_sofa'] for x in records),
        sofa_as_chair=sum(x['sofa_as_chair'] for x in records),
        detections=sum(x['post'] for x in records),
        possible_parts=len(parts),inversions=sum(x['gap'] is not None and x['gap']<=0 for x in parts),
        blockers=dict(Counter(b for p in parts for b in p['blockers'])),
        negatives=sum(len(r['negative']) for r in records),
        pairs=sum(len(r['pairs']) for r in records),families=len({r['family'] for r in records if r['pairs']}))


def eligible(records):
    require(len(records)==24 and all(r['role']=='train' and r['i']==i for i,r in enumerate(records)),
            'Diagnostic leakage')
    info=summarize(records)
    return info['pairs']>=PLAN['min_pairs'] and info['families']>=PLAN['min_families']


def qualify():
    net=anchor()
    rows=rooms()
    train={'original':[],'11B':[]}
    for i in range(24):
        z,x,y,boxes=sample(i,net)
        for k,a in [('original',z),('11B',y)]:
            train[k].append(examine(rows[i],a,boxes)[0])
    result={k:summarize(v) for k,v in train.items()}
    result['passed']=eligible(train['11B'])
    write(OUT/'qualification.json',dict(result=result,records=train,cache_sha256=sha(CACHE/'done.json')))
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    qualify()
