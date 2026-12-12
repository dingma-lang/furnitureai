"""CPU evidence from the 55 real optimization photos. No detector or optimizer."""
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from common12b import history, OUT as B, read, write, require, sha, CLASSES
from binding import anchor, C, R, PRIOR
from common_b import scope, digest, OTHER, PREP
from chair_b import features, checked, training, from_square, cxcywh_to_xyxy
from capture_b import references, aligned, request_for, cache_spec
from evaluate_b import snapshot
from evidence12 import predict
from mixed import corrected
from qualify_b import stats

DIR=Path(__file__).resolve().parent
OUT=B.parent/'phase12c-v1'
PLAN=read(DIR/'plan.json')


def preserve():
    require(history()==read(B/'prior.json'),'Historical binding')
    seals=read(DIR.parent/'phase12b-v1/metrics.json')['seals']
    require(all(sha(B/k)==v for k,v in seals.items()),'12B receipts')
    for i,v in enumerate(read(B/'synthetic-cache/done.json')['receipts']):
        d=B/f'rooms/{i:02}'
        require(sha(d/'scene.json')==v['scene_sha256'] and
                sha(B/f'synthetic-cache/{i:02}.npz')==v['cache'] and
                all(sha(d/k)==h for k,h in read(d/'scene.json')['files'].items()),'12B scene')
    require(sha(R/'masks.json')==PLAN['masks'] and sha(R/'adapter.pt')==PLAN['adapter']
            and PLAN['detector']==C['base_sha256'] and PLAN['margin']==C['margin']
            and CLASSES[:2]==['sofa','chair'] and C['score']==.15 and C['nms']==.5,'Protocol')
    tree={str(p.relative_to(B)):sha(p) for p in sorted(B.rglob('*')) if p.is_file()}
    return dict(phase12b_files=len(tree),phase12b=digest(tree),phase12a=read(B/'prior.json')['prior_sha'],
                masks=sha(R/'masks.json'),checkpoint=sha(R/'adapter.pt'),split=C['split_sha256'],
                original=PLAN['detector'],semantic=sha(R/'complete.json'))


def load_real():
    rows,dev,raw=scope()
    train=rows[:55]
    masks=read(R/'masks.json')
    require(Counter(p['role'] for p in rows)=={'train':55,'diagnostic':13,'panel':19} and
            all(p['role']=='train' for p in train) and {p['image_id'] for p in train}==set(masks)
            and len({p['group'] for p in train})==52 and
            not {p['group'] for p in train}&{p['group'] for p in rows[55:]},'Partition drift')
    refs=references(rows,dev,raw)
    done=read(R/'complete.json')
    model=read(R/'model.json')
    amp={r['image_id'] for r in read(PREP/'teacher-index.json')['records']}
    prior=read(PRIOR/'preflight.json')['matches']
    net=anchor()
    require(not any(p.requires_grad for p in net.parameters()),'Frozen anchor')
    for p in train:
        uid=p['image_id']
        rec=done['receipts'][uid]
        spec=cache_spec(model['pins'],uid in amp,model['text']['text']['sha256'])
        req=request_for(p,spec)
        z,b,h=refs[uid]
        require(rec['image_id']==uid and rec['role']==p['role'] and rec['ref']==h and
                rec['key']==req['full_key'] and sha(R/rec['file'])==rec['sha256'],'Receipt')
        with np.load(R/rec['file'],allow_pickle=False) as f:
            require(np.array_equal(f['query'],np.arange(3600)) and aligned(torch.from_numpy(f['logits']),
                    torch.from_numpy(f['square_cxcywh']),refs[uid])==rec['max_error'],'Query drift')
            x=features(z,torch.from_numpy(f['aliases']),torch.from_numpy(f['visual']))
        y=torch.from_numpy(snapshot(done,uid)['logits'])
        cpu=checked(net,z,x)
        err=(cpu-y).abs().max().item()
        require(err<=5e-6 and torch.equal(cpu,corrected(z,x,net.w,torch.zeros(512,1)))
                and torch.equal(z[:,OTHER],y[:,OTHER]) and (y[:,1]-z[:,1]).abs().max()<=1
                and torch.equal(cpu.argmax(1),y.argmax(1)) and
                torch.equal(cpu.sigmoid()>=C['score'],y.sigmoid()>=C['score']),'11B equivalence')
        require(training(p,z,b,prior[uid])==masks[uid],'Mask drift')
        boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).numpy().astype(float)
        yield p,z,x,y,boxes,masks[uid],err


def evidence(label,old,new,m0,m1):
    if label=='chair':
        return 'wrong' if new=='sofa' else None
    require(label=='sofa','Seat taxonomy')
    if new=='chair':
        return 'wrong'
    if old=='sofa' and m1<m0 and (m0-m1>=PLAN['margin'] or m1<PLAN['margin']):
        return 'eroded'
    return None


def guard(p,g,box,ious,masked,q):
    if (ious>=.25).sum()!=1:
        return 'multiple_targets'
    if g['label']=='chair' and str(q) in masked['negative']:
        return 'negative'
    if any(t['q']==q for t in masked['positive']) and g['label']=='sofa':
        return 'positive'
    if any(i==q and CLASSES[c]!=g['label'] for i,c,_ in masked['competition']):
        return 'competition'
    if any(q in pair[:2] for pair in masked['rank']) and g['label']=='sofa':
        return 'ranking'
    active={a['id'] for a in p['targets']}
    pixels=box*np.array(p['dims']*2)
    def blocked(region,sensitive):
        overlap,inside,_=stats(pixels[None,:],region)
        return overlap[0]>=.3 or (sensitive and inside[0]>0)
    for reg in p['restricted']:
        if g['label']=='sofa' and blocked(reg['box_pixels'],True):
            return 'restricted'
        if reg['reason']=='ignored or restricted native region' and blocked(reg['box_pixels'],False):
            return 'restricted'
    for a in p['context']:
        if a['id']==g['id']:
            continue
        name=a['native_label'].lower()
        chair=any(s in name for s in ('chair','stool','seat','bench','ottoman'))
        other=any(s in name for s in ('couch','sofa'))
        ambiguous=a['native_ignored'] or a['uncertain_part']
        if g['label']=='sofa' and (chair or ambiguous) and blocked(a['box'],True):
            return 'other_seating_or_ignored'
        if g['label']=='chair' and other and blocked(a['box'],True):
            return 'other_sofa'
        if a['id'] not in active and (ambiguous or a['protect_furniture']) and blocked(a['box'],False):
            return 'ambiguous'
    return None


def inspect(p,z,y,boxes,mask):
    require(p['role']=='train','Not train')
    quality=np.stack([stats(boxes,a['norm'])[0] for a in p['targets']],1)
    kept=[{v['q'] for v in predict(a,boxes.tolist()) if v['score']>=C['score']} for a in (z,y)]
    logits=np.stack([z.numpy(),y.numpy()])
    wins=logits.argmax(2)
    active=logits.max(2)>=np.log(C['score']/(1-C['score']))
    records=[]
    for k,g in enumerate(p['targets']):
        label=g['label']
        if label not in ('chair','sofa'):
            continue
        native,=[a for a in p['context'] if a['id']==g['id']]
        require(native['native_label'].lower()==dict(chair='chair',sofa='couch')[label]
                and native['box']==g['box'] and not native['native_ignored'] and not native['uncertain_part']
                and not native['native_annotation'].get('iscrowd',0),'Native scope')
        c=CLASSES.index(label)
        j=quality[:,k]
        record=dict(target=g['id'],label=label,mask=g['mask'],best_iou=float(j.max()))
        for t,name in enumerate(('original','adapter')):
            valid=j>=.5
            rival=valid&(wins[t]==1-c)
            record[name]=dict(raw=int(rival.sum()),active=int((rival&active[t]).sum()),
               kept=[q for q in sorted(kept[t]) if rival[q]],
               correct=[q for q in sorted(kept[t]) if valid[q] and wins[t,q]==c])
        observations=[]
        for qi in np.flatnonzero((j>=.5)&active.any(0)&(wins<=1).any(0)):
            q=int(qi)
            old,new=[CLASSES[wins[t,q]] if active[t,q] else None for t in (0,1)]
            a,b=map(float,logits[:,q,c]-logits[:,q,1-c])
            reason=evidence(label,old,new,a,b)
            blocker='iou' if j[q]<.75 else guard(p,g,boxes[q],quality[q],mask,q)
            observations.append(dict(q=q,iou=float(j[q]),old=old,new=new,before=a,after=b,
                original_kept=q in kept[0],kept=q in kept[1],evidence=reason,blocked=blocker))
        eligible=[v for v in observations if v['evidence'] and not v['blocked']]
        record['observations']=observations
        record['selected']=max(eligible,key=lambda v:(v['evidence']=='wrong',v['kept'],v['iou'],-v['q']),default=None)
        records.append(record)
    selected=[a['selected']['q'] for a in records if a['selected']]
    require(len(set(selected))==len(selected),'Conflict')
    return dict(image_id=p['image_id'],group=p['group'],role=p['role'],targets=records)


def summary(records):
    require(all(p['role']=='train' for p in records),'Diagnostic leak')
    result={}
    for label in ('chair','sofa'):
        items=[(p,a) for p in records for a in p['targets'] if a['label']==label]
        def counts(test):
            hits=[p for p,a in items if test(a)]
            return [len(hits),len({p['image_id'] for p in hits}),len({p['group'] for p in hits})]
        out={'native':counts(lambda a:True),'precise':counts(lambda a:a['best_iou']>=.75)}
        for arm in ('original','adapter'):
            out[arm]={k:counts(lambda a:bool(a[arm][k])) for k in ('raw','active','kept','correct')}
            out[arm]['only_wrong']=counts(lambda a:a[arm]['kept'] and not a[arm]['correct'])
        for tag in ('wrong','eroded'):
            out[tag]=counts(lambda a:any(o['evidence']==tag for o in a['observations']))
            out['qualified_'+tag]=counts(lambda a:a['selected'] and a['selected']['evidence']==tag)
        out['informative']=counts(lambda a:a['selected'])
        out['blockers']=dict(Counter(o['blocked'] for p,a in items for o in a['observations']
                                     if o['evidence'] and o['blocked']))
        result[label]=out
    return result


def passed(result):
    return all(result[k]['informative'][2]>=PLAN['min_groups_per_direction'] for k in ('chair','sofa'))


def main():
    torch.set_num_threads(1)
    before=preserve()
    photos=[]
    errors=[]
    for p,z,x,y,boxes,t,err in load_real():
        photos.append(inspect(p,z,y,boxes,t))
        errors.append(err)
    result=summary(photos)
    require(len(photos)==55 and [result[k]['native'][0] for k in ('chair','sofa')]==[88,30],'Inventory')
    audit=dict(history=before,plan=sha(DIR/'plan.json'),evidence_code=sha(Path(__file__)),
               records=photos,summary=result,passed=passed(result),max_error=max(errors))
    require(before==preserve() and not torch.cuda.is_initialized(),'Preservation')
    import json
    require(len(json.dumps(audit).encode())*3+2**20<PLAN['max_private_bytes'],'Output budget')
    OUT.mkdir(exist_ok=False)
    write(OUT/'evidence.json',audit)
    print(result,'passed',audit['passed'],'error',audit['max_error'])


if __name__=='__main__':
    main()
