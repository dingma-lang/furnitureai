"""Native-mask registration, scoped query selection and versioned CPU preflight."""
import sys
from collections import Counter
import numpy as np
import torch
from PIL import Image
from quality_d import DIR,OUT,CFG,inputs,post,Quality,sha,read,write,allocated,require
from evidence_c import load_real,preserve,R,anchor,snapshot,digest,scope,CLASSES
from common_b import ROOT
from compare import real
from qualify_b import pixels,stats
from evidence12 import predict
sys.path.insert(0,str(DIR.parent/'phase11d-v1'))
from evidence import canonical,geometry_issues,polygon_mask


def baseline():
    prev=DIR.parent/'phase12c-v1'
    c=read(prev/'results.json')
    require(preserve()==c['history'] and sha(OUT.parent/'phase12c-v1/evidence.json')==c['audit_sha256'],'Preservation')
    d,p=real()
    old=read(OUT.parent/'phase12b-v1/comparison.json')
    require(d==old['real_diagnostic'] and p==old['exposed'],'Historical baseline')
    order=scope()[0]
    s=order[:68]
    counts=[sum(len(p['targets']) for p in s),sum(a['mask'] for p in s for a in p['targets']),
            sum(len(p['restricted']) for p in s),sum(len(p['prior_local_negative_evidence']) for p in s)]
    require(counts==[204,160,186,41] and not any(t.requires_grad for t in anchor().parameters()),'Inventory')
    return dict(history=c['history'],counts=counts,baseline={k:p['11B'][k] for k in
                ('tp','fp','fn','precision','recall','ap50','ap75')},config=sha(DIR/'config.json'))


def registration(p,g):
    a,=[v for v in p['context'] if v['id']==g['id']]
    raw=a['native_annotation']
    require((a['dataset'],raw['category_id'],g['label']) in
            [('COCO',62,'chair'),('COCO',63,'sofa'),('LVIS',232,'chair')] and
            raw['category_id']==a['native_category_id'] and a['native_sha256']==canonical(raw)
            and g['id']==a['dataset']+':'+str(raw['id']) and p['image_id']==f"coco2017:{raw['image_id']:012}"
            and not (raw.get('ignore') or raw.get('iscrowd') or a['native_ignored'] or a['uncertain_part']
                     or a['mask_checks'] or geometry_issues(a,*p['dims'])),'Native binding')
    x,y,w,h=raw['bbox']
    require(g['mask'] and g['box']==a['box']==[x,y,x+w,y+h] and
            np.allclose(np.array(g['norm'])*(p['dims']*2),g['box'],rtol=0,atol=1e-5),'Pixel frame')
    return polygon_mask(raw['segmentation'],p['dims'])


def restrictions(p,g):
    def same(box):
        return np.max(np.abs(np.asarray(box)-g['box']))<1e-5
    for r in p['restricted']:
        if not (same(r['box_pixels']) and r['reason']=='known Chair/seating-positive region'):
            yield r['box_pixels']
    for box in p['legacy']:
        b=np.array(box)*(p['dims']*2)
        if not same(b):
            yield b
    for a in p['context']:
        if a['id']!=g['id'] and (a['protect_furniture'] or a['native_ignored'] or a['uncertain_part']):
            yield a['box']


def pick(indices,boxes,scores):
    # Deduplicate in deployment confidence order, independent of the IoU target.
    chosen=[]
    for q in sorted(indices,key=lambda i:(-float(scores[i]),i)):
        if chosen and stats(boxes[chosen],boxes[q])[0].max()>=CFG['dedup_iou']:
            continue
        chosen.append(int(q))
        if len(chosen)==CFG['max_per_instance']:
            break
    return chosen


def extract(p,boxes,z,y,role):
    require(role in ('train','diagnostic') and p['role']==role and not p['blocked_group_overlap'],'Cohort')
    with Image.open(ROOT/p['path']) as im:
        require(list(im.size)==p['dims'] and im.getexif().get(274,1)==1,'Orientation')
    point=boxes*np.array(p['dims']*2)
    windows=np.ceil(point-.5).astype(int)
    original=z.sigmoid().numpy()
    scores,labels=y.sigmoid().max(1)
    labels=labels.numpy()
    scores=scores.numpy()
    targets=[]
    seen=set()
    for g in p['targets']:
        if not g['mask'] or g['label'] not in ('chair','sofa'):
            continue
        mask=registration(p,g)
        col=CLASSES.index(g['label'])
        iou,_,area=stats(point,g['box'])
        coverage=pixels(mask,windows)/mask.sum()
        other=np.zeros(len(point))
        blocked=np.zeros(len(point),bool)
        for a in p['targets']:
            if a['id']!=g['id']:
                other=np.maximum(other,stats(point,a['box'])[0])
        for region in restrictions(p,g):
            blocked|=stats(point,region)[1]>0
        # The visible mask is the denominator. Empty pixels inside a box incur no purity penalty.
        proposed=(labels==col)&(iou>=CFG['min_iou'])&(coverage>=CFG['min_mask_coverage'])
        valid=proposed&~blocked&(other<.25)
        ids=np.flatnonzero(valid)
        keep=pick(ids,point,scores)
        require(not seen.intersection(ids),'Ambiguous query')
        seen.update(ids)
        candidates=[dict(q=int(q),iou=iou[q],coverage=coverage[q],relative_area=area[q],
                         other_iou=other[q],original=float(original[q,col]),base=float(scores[q])) for q in ids]
        targets.append(dict(photo=digest(p['image_id'])[:16],group=digest(p['group'])[:16],
            object=g['id'],label=g['label'],boundary=bool(mask[0].any() or mask[-1].any() or
            mask[:,0].any() or mask[:,-1].any()),occlusion='unknown; visible mask only',
            proposed=int(proposed.sum()),candidates=candidates,selected=keep))
    return targets


def records(data):
    return [(a,r) for a in data for r in a['candidates'] if r['q'] in a['selected']]


def summary(data):
    pairs=records(data)
    valid=[a for a in data if a['selected']]
    y=np.array([r['iou'] for a,r in pairs])
    return dict(examined=len(data),instances=len(valid),classes=dict(Counter(a['label'] for a in valid)),
        groups=len({a['group'] for a in valid}),photos=len({a['photo'] for a in valid}),
        proposed=sum(a['proposed'] for a in data),eligible=sum(len(a['candidates']) for a in data),
        selected=len(pairs),moderate=int((y<CFG['high_iou']).sum()),high=int((y>=CFG['high_iou']).sum()),
        sd=float(y.std()) if y.size else 0,quantiles=np.quantile(y,[0,.1,.5,.9,1]).tolist() if y.size else [])


def sufficient(d):
    return (d['instances']>=CFG['min_instances'] and d['groups']>=CFG['min_groups']
            and d['sd']>=CFG['min_target_sd'] and min(d['moderate'],d['high'])>0)


def prepare():
    torch.set_num_threads(1)
    pre=baseline()
    require(not OUT.exists(),'Single run')
    allrows=[]
    done=read(R/'complete.json')
    zero=Quality()
    features=[]
    target=[]
    reference=[]
    for p,z,x,y,boxes,t,err in load_real():
        uid=p['image_id']
        snap=snapshot(done,uid)
        with np.load(R/done['receipts'][uid]['file'],allow_pickle=False) as f:
            X=inputs(f['visual'],boxes,z,snap['scores'])
        neutral=zero(X).detach().numpy()
        args=(boxes,snap['scores'],snap['labels'])
        require(np.all(neutral==.5) and post(*args,neutral)==post(*args),'Initial mismatch')
        obs=extract(p,boxes,z,y,'train')
        allrows.extend(obs)
        for a,r in records(obs):
            features.append(X[r['q']])
            target.append(r['iou'])
            reference.append((a['group'],a['photo'],a['object'],r['q']))
    stats=summary(allrows)
    require(stats['examined']==94 and len(set(reference))==len(reference),'Training identity')
    require(not torch.cuda.is_initialized() and allocated()==0,'Isolation')
    OUT.mkdir()
    write(OUT/'instances.json',allrows)
    passed=sufficient(stats)
    if passed:
        from furniture_bench.persistence import atomic_write
        def validate(path):
            with np.load(path,allow_pickle=False) as f:
                require(np.array_equal(f['x'],torch.stack(features).numpy()) and
                        np.array_equal(f['y'],target) and np.array_equal(f['keys'],reference),'Serialization')
        atomic_write(OUT/'train.npz',lambda f:np.savez(f,x=torch.stack(features).numpy(),y=np.array(target),
                     keys=np.array(reference)),validator=validate,overwrite=False)
    write(OUT/'gate.json',dict(pre,stats=stats,passed=passed,instances=sha(OUT/'instances.json'),
           tensors=sha(OUT/'train.npz') if passed else None,
           code={k:sha(DIR/k) for k in ('quality_d.py','targets_d.py')}))
    print(stats,passed,allocated())


if __name__=='__main__':
    prepare()
