"""Raw query attribution against physical IDs. Ranking eligibility uses training scenes only."""
from collections import Counter
import numpy as np
import torch
from PIL import Image

from common12b import DIR,OUT,CACHE,PLAN,W,H,CLASSES,read,write,sha,require
from verify_b12 import frame,validate_all
from binding import anchor,C,R
from evidence12 import truth,predict,hits,metric
from chair_b import features,from_square,cxcywh_to_xyxy,checked
from mixed import corrected

DIMS=np.array([W,H,W,H])
MODELS=['original','11B']


def load_cache(i,net):
    d=read(CACHE/'done.json')
    require(d['resources']['completed']==d['resources']['forwards']==64 and
            d['preflight']==sha(OUT/'preflight.json') and read(OUT/'preflight.json')['plan']==PLAN and
            d['adapter']==PLAN['adapter'] and d['frozen']==read(R/'model.json')['frozen'],'Capture seal')
    rec=d['receipts'][i]
    p=CACHE/f'{i:02}.npz'
    require(rec['scene_sha256']==sha(frame(i)/'scene.json') and rec['cache']==sha(p),'Cache identity')
    with np.load(p,allow_pickle=False) as a:
        require(np.array_equal(a['query'],np.arange(3600)),'Lost query identity')
        z,b,y=[torch.from_numpy(a[k]) for k in ('logits','square_cxcywh','adapted')]
        x=features(z,torch.from_numpy(a['aliases']),torch.from_numpy(a['visual']))
        require(torch.equal(checked(net,z,x),y) and np.array_equal(a['scores'],z.sigmoid().numpy()) and
                np.array_equal(a['adapted_scores'],y.sigmoid().numpy()),'Frozen replay')
        require(torch.equal(corrected(z,x,net.w,torch.zeros(512,1)),y),'Initial mismatch')
        boxes=from_square(cxcywh_to_xyxy(b),W,H).clamp(0,1)
        require(np.array_equal(boxes.numpy(),a['boxes']),'Box coordinates')
    return z,x,y,boxes.tolist()


def pixels(mask,windows):
    a=np.pad(mask.astype('i'),((1,0),(1,0))).cumsum(0).cumsum(1)
    x,y,w,h=windows.T
    return a[h,w]+a[y,x]-a[h,x]-a[y,w]


def stats(boxes,g):
    a=np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(1)
    b=np.prod(np.subtract(g[2:],g[:2]))
    overlap=np.maximum(0,np.minimum(boxes[:,2:],g[2:])-np.maximum(boxes[:,:2],g[:2])).prod(1)
    return overlap/(a+b-overlap),overlap/np.maximum(a,1e-12),a/b


def reasons(a,p):
    errors=[]
    if a['truncated'] or a['occluded_pixels']:
        errors.append('protected')
    if p['whole'] is None:
        errors.append('no_unique_whole')
    if p['score']<.15 or not p['winner']:
        errors.append('inactive_part')
    if p['inside']<.8 or p['dominant']<.6:
        errors.append('component')
    if p['other'] or p['assigned']:
        errors.append('conflict')
    if p['gap'] is not None and p['gap']>=PLAN['margin']:
        errors.append('easy')
    return errors


def target(a,chairs,ids,parts,r,box,windows,z,labels,chair,kept,matched):
    j=a['id']
    iou,inside,relative=stats(box,a['visible_xyxy'])
    mask=ids==j
    support=pixels(mask,windows)
    size=np.prod(windows[:,2:]-windows[:,:2],1)
    whole=iou>=.75
    # A precise raw whole is allowed to lose class competition or NMS.
    unique=whole & (support>=.85*mask.sum())
    for other in chairs:
        if other['id']!=j:
            unique&=pixels(ids==other['id'],windows)==0
    valid=np.flatnonzero(unique)
    hi=int(valid[np.argmax(chair[valid])]) if valid.size else None
    active=(labels==1)&(chair>=.15)
    kept_ids={p['q'] for p in kept if p['label']=='chair' and p['score']>=.15}
    def status():
        if not whole.any():
            return 'no_geometry'
        if not unique.any():
            return 'identity_or_support'
        if not (unique&(chair>=.15)).any():
            return 'low_score'
        if not (unique&active).any():
            return 'competition'
        if not any(unique[q] for q in kept_ids):
            return 'suppressed'
        return 'retained'
    # Scan every raw query. Even below-floor components enter the geometric counts.
    possible=(iou<.5)&(relative<.6)&(inside>=.8)&(support>0)&(size>0)
    purity=support/np.maximum(size,1)
    pure=possible&(purity>=.8)
    selected=[]
    dominant=0
    for q in np.flatnonzero(pure | (possible & active)):
        q=int(q)
        x,y,u,v=windows[q]
        region=ids[y:v,x:u]
        components=np.bincount(parts[y:v,x:u][region==j])
        main=int(components.argmax())
        fraction=float(components.max()/size[q])
        dominant+=int(fraction>=.6 and pure[q])
        if not active[q]:
            continue
        entry=dict(q=q,whole=hi,object=j,inside=float(purity[q]),dominant=fraction,
                   score=float(chair[q]),component=r['parts'][main-1]['name'],winner=True,
                   gap=None if hi is None else float(z[hi,1]-z[q,1]),
                   iou=float(iou[q]),relative_area=float(relative[q]),post=q in kept_ids,
                   other=bool(np.any((region!=j)&(region>2))),
                   assigned=any(p['q']==q for p in matched.values()))
        entry['blockers']=reasons(a,entry)
        selected.append(entry)
    return dict(id=j,kind=a['kind'],truncated=a['truncated'],occlusion=a['occlusion'],iou_max=float(iou.max()),
        geometry=int(whole.sum()),identity=int(unique.sum()),status=status(),whole=hi,
        best_score=float(chair[hi]) if hi is not None else None,
        whole_iou=float(iou[hi]) if hi is not None else None,whole_winner=CLASSES[labels[hi]] if hi is not None else None,
        sofa_overlap=any(p['score']>=.15 and p['label']=='sofa' and iou[p['q']]>=.5 for p in kept),
        hit=matched.get(j),possible=int(possible.sum()),pure=int(pure.sum()),
        dominant=dominant,active_parts=selected)


def examine(r,z,boxes):
    i=r['config']['scene']
    row=truth(r)
    row['image_id']=str(i)
    pp=predict(z,boxes)
    matched=hits(row,pp)
    box=np.asarray(boxes)*DIMS
    windows=np.ceil(box-.5).astype(int)
    ids,parts=[np.array(Image.open(frame(i)/name)) for name in ('instances.png','parts.png')]
    objects={a['id']:a for a in r['objects'] if a['label'] in CLASSES}
    chairs=[a for a in objects.values() if a['label']=='chair']
    labs=z.argmax(1).numpy()
    scores=z[:,1].sigmoid().numpy()
    observations=[target(a,chairs,ids,parts,r,box,windows,z,labs,scores,pp,matched)
                  for a in chairs if a['visible_pixels']]
    negatives=[]
    for p in pp:
        if p['label']!='chair' or p['score']<.15 or any(d['q']==p['q'] for d in matched.values()):
            continue
        q=p['q']
        if any(metric.inter(box[q],a['amodal_xyxy'])>0 for a in chairs):
            continue
        x,y,u,v=windows[q]
        crop=ids[y:v,x:u]
        if crop.size:
            n=np.bincount(crop.ravel())
            j=int(n.argmax())
            if j in objects and objects[j]['label']!='chair' and n[j]>=.8*crop.size:
                negatives.append(dict(q=q,object=j,score=p['score'],label=objects[j]['label'],purity=float(n[j]/crop.size)))
    return dict(i=i,family=r['config']['family'],role=r['config']['partition'],chairs=observations,
                negatives=negatives,detections=sum(p['score']>=.15 for p in pp)),row,pp


def dedup(records):
    require(len(records)==48 and all(r['i']==i and r['role']=='train' for i,r in enumerate(records))
            and len({r['family'] for r in records})==12,'Training isolation')
    pairs={}
    negatives={}
    for rec in records:
        for a in rec['chairs']:
            for p in a['active_parts']:
                if not p['blockers']:
                    key=(rec['family'],a['id'])
                    if key not in pairs or p['score']>pairs[key]['score']:
                        pairs[key]=dict(p,i=rec['i'],family=rec['family'])
        for n in rec['negatives']:
            key=(rec['family'],n['object'])
            if key not in negatives or n['score']>negatives[key]['score']:
                negatives[key]=dict(n,i=rec['i'],family=rec['family'])
    return list(pairs.values()),list(negatives.values())


def describe(items):
    parts=[p for a in items for p in a['active_parts']]
    return dict(n=len(items),detected=sum(a['hit'] is not None for a in items),
        any75=sum(bool(a['geometry']) for a in items),raw75=sum(a['geometry'] for a in items),
        retained75=sum(bool(a['hit']) and a['hit']['iou']>=.75 for a in items),
        status=dict(Counter(a['status'] for a in items)),sofa_overlap=sum(a['sofa_overlap'] for a in items),
        possible=sum(a['possible'] for a in items),pure=sum(a['pure'] for a in items),
        dominant=sum(a['dominant'] for a in items),raw_active_parts=len(parts),
        post_parts=sum(p['post'] for p in parts),inverted=sum(p['gap'] is not None and p['gap']<=0 for p in parts),
        informative=sum(p['gap'] is not None and p['gap']<PLAN['margin'] for p in parts),
        blockers=dict(Counter(k for p in parts for k in p['blockers'])))


def enough(pairs):
    return len(pairs)>=PLAN['min_pairs'] and len({p['family'] for p in pairs})>=PLAN['min_families']


def qualify():
    torch.set_num_threads(1)
    net=anchor()
    scenes=validate_all()
    records={k:[] for k in MODELS}
    for i in range(48):
        z,x,y,boxes=load_cache(i,net)
        for k,l in zip(MODELS,(z,y)):
            records[k].append(examine(scenes[i],l,boxes)[0])
    report={}
    for name,rows in records.items():
        pairs,negative=dedup(rows)
        report[name]=dict(all_chairs=describe([a for r in rows for a in r['chairs']]),
            targets=[describe([r['chairs'][0] for r in rows[j::4]]) for j in range(4)],
            pairs=pairs,negative=negative,negative_observations=sum(len(r['negatives']) for r in rows))
        print(name,report[name]['all_chairs'],len(pairs),len(negative))
    passed=enough(report['11B']['pairs'])
    write(OUT/'qualification.json',dict(report=report,records=records,passed=passed,
          cache=sha(CACHE/'done.json'),plan=sha(DIR/'plan.json')))
    print('Ranking gate',passed)


if __name__=='__main__':
    qualify()
