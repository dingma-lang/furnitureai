"""Closed-pool evidence audit. No detector, optimization or evaluation entry point."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from prepare_i import (OUT as I, DEST, PRIOR as H, R, CLASSES, must, read, sha, write,
                       train, history, identity, processor, phrases)
from pilot_i import receipts, restore
from map_h import postprocess
from cache_g import full_frame
from quality_d import metric, post
from measure_d import annotation
from outcomes_f import _photo, _known, _details, _headline
from common_b import ROOT, PRIOR
from chair_b import training, assign
from geometry_f import load_photo
from evidence import (canonical, geometry_issues, polygon_mask, window, conflicts,
                      measure, blockers, publisher)

DIR = Path(__file__).resolve().parent
OUT = I.parent/'phase12j-v1'
POLICY = read(DIR/'policy.json')
OLD = DIR.parent/'phase11d-v1'


def verify():
    must(not torch.cuda.is_initialized(), 'Offline CPU only')
    for name,h in POLICY['inputs'].items():
        must(sha(DIR.parent/name)==h, 'Prior digest '+name)
    doc,frozen,done,end=receipts()
    pilot=read(DIR.parent/'phase12i-v1/pilot.json')
    final=read(DIR.parent/'phase12i-v1/results.json')
    must(history()==frozen['history'] and end==pilot['resources'] and
         sha(I/'pilot-decisions.json')==pilot['decisions'] and
         sha(I/'final-decisions.json')==final['decisions'] and
         sha(DIR.parent/'phase12i-v1/precision-recall.csv')==final['curves'], 'Historical change')
    for name,base in [('lock',I),('intent',I),('done',DEST),('exit',DEST)]:
        must(pilot['proof'][name]==sha(base/(name+'.json')), 'Proof '+name)
    prior=read(OLD/'qualification.json')
    must(sha(R/'masks.json')==prior['masks'] and sha(R/'adapter.pt')==prior['checkpoint']
         and sha(DIR.parent/'phase11a-v1/protocol.json')==prior['split']
         and sha(DIR.parent/'phase11b-v1/config.json')==prior['config'], '11B controls')
    return doc,done,pilot,prior


def pool(ps,pilot):
    rows=[annotation('diagnostic',p) for p in ps]  # positive-only view of training rows
    pred={}
    for p in ps:
        must(p['role']=='train' and not p['blocked_group_overlap'], 'Training only')
        v=full_frame(p)
        pred[p['image_id']]=post(v['box'],*v['adapted_recorded'])
    known=_known(rows)
    d=_details(rows,pred,known)
    actual=_headline(rows,pred,d,known,False)
    actual['additions']=actual.pop('crop_detections')
    expected=pilot['arms']['11B']
    must(actual=={k:v for k,v in expected.items() if k!='scoped_chair'} and
         len(d['frag'])==52 and d['frag']<=d['unscored'] and not d['fp'], '12I pool')
    return d,pred


def geometric(box,g):
    return (metric.iou(box,g)<.5 and metric.area(box)<.6*metric.area(g)
            and metric.inter(box,g)>=.8*metric.area(box))


def source_mask(p,g,a):
    w,h=p['dims']
    raw=a['native_annotation']
    must(g['id']==a['id'] and canonical(raw)==a['native_sha256'] and
         a['native_category_id']==raw.get('category_id',raw.get('LabelName')) and
         not (a['native_ignored'] or a['uncertain_part'] or a['mask_checks']) and
         np.allclose(np.array(g['norm'])*[w,h,w,h],g['box'],rtol=0,atol=1e-5),
         'Source geometry or admissibility')
    if a['dataset']=='OpenImages':
        box=[float(raw[k])*s for k,s in zip(('XMin','YMin','XMax','YMax'),[w,h,w,h])]
        must(raw['ImageID']==p['image_id'] and box==g['box']==a['box'] and not g['mask'],
             'Open Images frame')
        return None
    x,y,bw,bh=raw['bbox']
    must(g['id']==a['dataset']+':'+str(raw['id']) and
         p['image_id']==f"coco2017:{raw['image_id']:012}" and
         g['box']==a['box']==[x,y,x+bw,y+bh] and g['mask'] and
         not (raw.get('iscrowd') or raw.get('ignore') or geometry_issues(a,w,h)), 'Mask identity')
    return polygon_mask(raw['segmentation'],p['dims'])


def support(mask,box,dims):
    if mask is None:
        return None
    v=mask[window(box,dims)]
    n=int(v.sum())
    total=int(mask.sum())
    must(total>0 and v.size>0, 'Mask geometry')
    return dict(inside=n,pixels=int(v.size),visible_pixels=total,
                purity=n/v.size,coverage=n/total)


def region(p,a,mask,b):
    pixels=np.array(b,dtype=float)*(p['dims']*2)
    return dict(iou=metric.iou(pixels,a['box']),mask=support(mask,pixels,p['dims']),
                conflicts=conflicts(p,a,pixels))


def secondary(p,g,a,mask,part,raw,pre,kept):
    """Each DINO query index is local to one photo and one detector."""
    label=g['label']
    c=CLASSES.index(label)
    eligible=[v for v in kept if v['label']==label]
    native=[v for v in pre if v['label']==label]
    ranks=lambda v:(metric.iou(v['box'],g['norm']),v['score'],-v['q'])
    ids=np.flatnonzero(raw['valid'] & (raw['winner']==c))
    candidates=[dict(q=int(j),box=raw['boxes'][j].tolist(),score=float(raw['categories'][j,c])) for j in ids]
    result={}
    for tag,items in [('raw_vote',candidates),('before_nms',native),('qualified',eligible)]:
        best=max(items,key=ranks,default=None)
        row=None
        if best is not None:
            j=best['q']
            row=dict(query=j,score=best['score'],iou=ranks(best)[0],
                     unresolved=bool(raw['unresolved'][j]),partial_phrase=bool(raw['partial'][j]),
                     passed_phrase=any(v['q']==j for v in native),survived=any(v['q']==j for v in eligible))
        result[tag]=row
    high=[v for v in eligible if ranks(v)[0]>=.75]
    result['strict_count']=len(high)
    result['supports']=False
    if eligible and result['qualified']['iou']>=.5:
        d=max(eligible,key=ranks)
        box=d['box']
        r=region(p,a,mask,box)
        r['part_containment']=metric.inter(box,part)/metric.area(part)
        r['other_targets']=sum(t['id']!=g['id'] and metric.iou(t['norm'],box)>=.5 for t in p['targets'])
        result['association']=r
        result['supports']=bool(len(high)==1 and r['mask'] and r['mask']['coverage']>=.85 and
                                r['part_containment']>=.80 and not r['other_targets'] and not r['conflicts'])
    return result


def old_key(m):
    return m['photo'],m['instance'],m['whole'],m['part']


def review_legacy(p,a,w,q,v,masks,prior,old):
    saved=dict(logits=v['adjusted'],labels=v['adapted_recorded'][1])
    m=measure((p,a,w,q,v['box'],saved),masks,prior)
    prev=old[old_key(m)]
    for k,x in m.items():
        expected=prev[k]
        if isinstance(x,float):
            must(abs(x-expected)<1e-5,'Legacy geometry '+k)
        else:
            must(x==expected,'Legacy decision evidence '+k)
    why=blockers(dict(m,observation=prev['observation']))
    must(why==prev['blockers'] and why and prev['decision']=='protected','Prior rejection')
    return dict(number=prev['number'],observation=prev['observation'],blockers=why)


def assess(p,j,q,active,v,d,assignment,masks,prior,old,raw,pre,kept):
    uid=p['image_id']
    g=p['targets'][j]
    label=g['label']
    a,=[a for a in p['context'] if a['id']==g['id']]
    mask=source_mask(p,g,a)
    b=active[q]['box']
    part=region(p,a,mask,b)
    part.update(score=active[q]['score'],area_ratio=metric.area(b)/metric.area(g['norm']))
    sec=secondary(p,g,a,mask,b,raw,pre,kept)
    w=assignment[j]
    c=CLASSES.index(label)
    whole=region(p,a,mask,v['box'][w].tolist())
    t=masks[uid]
    assigned=[w,c] in prior[uid]['pos']
    if label=='chair':
        must(assigned==any(z['q']==w and z['object']==j for z in t['positive']), 'Chair assignment')
    whole.update(q=w,admitted=assigned,score=float(v['adapted'][w,c]),
                 vote=CLASSES[v['adapted_recorded'][1][w]],active=w in active)
    gap=float(v['adjusted'][w,c])-float(v['adjusted'][q,c])
    native=a['native_annotation']
    partial=any(str(native.get(k))=='1' for k in ('IsOccluded','IsTruncated'))
    edge=any(x==0 for x in g['norm'][:2]) or any(x==1 for x in g['norm'][2:])
    previous=None
    if label=='chair' and mask is not None and assigned and whole['iou']>=.75:
        previous=review_legacy(p,a,w,q,v,masks,prior,old)
    key=(uid,label,q)
    fixed={
        'outside_chair':label!='chair', 'no_native_mask':mask is None,
        'no_admitted_whole':not assigned, 'whole_below_075':whole['iou']<.75,
        'part_below_80pct':mask is not None and 5*part['mask']['inside']<4*part['mask']['pixels'],
        'part_conflict':bool(part['conflicts']), 'whole_conflict':bool(whole['conflicts']),
        'prior_assignment':q in {k for k,_ in prior[uid]['pos']} or str(q) in t['negative'],
        'existing_rank':any({w,q}==set(x[:2]) for x in t['rank']),
        'not_distinct':q==w,'duplicate':key in d['dup'],'partial_or_edge':partial or edge}
    more={'whole_not_active_same_class':w not in active or whole['vote']!=label,
          'low_whole_coverage':mask is not None and whole['mask']['coverage']<.85,
          'margin_already_met':gap>=.25,'no_clean_dino_support':not sec['supports']}
    association=sec.get('association')
    return dict(target_index=j,instance=_photo(g['id']),dataset=a['dataset'],native_label=a['native_label'],
                part=part,whole=whole,logit_gap=gap,dino=sec,
                better_than_whole=bool(assigned and association and association['iou']>whole['iou']),
                legacy=previous,hard_blocks=[k for k,v in fixed.items() if v],
                additional_blocks=[k for k,v in more.items() if v])


def audit():
    torch.set_num_threads(1)
    doc,done,pilot,prior_report=verify()
    old={old_key(m):m for m in prior_report['rows']}
    must(len(old)==15 and prior_report['gate']['pairs']==[], 'Previous pool')
    ps=train()
    d,pred=pool(ps,pilot)
    proc=processor()
    spec=phrases(proc)
    must(spec==read(H/'lock.json')['phrases'], 'Changed prompts')
    masks=read(R/'masks.json')
    must(sha(PRIOR/'preflight.json')=='5b18d9ab2c02430ceee7b9d7ac061d49dc10b248cf19d8434dbe3c55c06fe4ae',
         'Assignment digest')
    prior=read(PRIOR/'preflight.json')['matches']
    master=read(R/'complete.json')
    totals=Counter()
    candidates=[]
    found=[]
    for i,(p,row,rec) in enumerate(zip(ps,doc['rows'],done['records'],strict=True)):
        uid=p['image_id']
        must(identity(p)=={k:v for k,v in row.items() if k!='preprocessing'}, 'Image binding')
        load_photo(ROOT/p['path'],p['sha256'],p['dims'])
        kept=restore(i,proc,spec,row,rec)
        with np.load(R/master['receipts'][uid]['file'],allow_pickle=False) as f:
            z=torch.from_numpy(f['logits'])
            b=torch.from_numpy(f['square_cxcywh'])
            must(training(p,z,b,prior[uid])==masks[uid],'Existing supervision')
            assignment=assign(z,b,p['targets'],p['dims'])
        totals.update({k:len(v) for k,v in masks[uid].items()})
        qs=sorted(q for (u,_,q) in d['frag'] if u==uid)
        if not qs:
            continue
        found.append((p,))
        active={x['q']:x for x in pred[uid] if x['score']>=.15}
        v=full_frame(p)
        with np.load(DEST/f'{i:02}.npz',allow_pickle=False) as f:
            raw={k:f[k] for k in f.files}
        outputs,_=postprocess(raw,spec)
        must(outputs['reference']==kept and np.array_equal(raw['query'],np.arange(900)),'Raw linkage')
        for q in qs:
            x=active[q]
            matches=[]
            for j,g in enumerate(p['targets']):
                if x['label']==g['label'] and geometric(x['box'],g['norm']):
                    matches.append(assess(p,j,q,active,v,d,assignment,masks,prior,old,
                                          raw,outputs['reference_raw'],kept))
            must(bool(matches), 'Unbound query')
            candidates.append(dict(number=len(candidates)+1,photo=_photo(uid),group=_photo(p['group']),
                                   category=x['label'],query=q,associations=matches))
    legacy=[a['legacy']['number'] for r in candidates for a in r['associations'] if a['legacy']]
    must(sorted(legacy)==list(range(1,16)) and len(candidates)==52, 'Previous query coverage')
    must(totals==dict(positive=84,negative=262,competition=58,rank=6),'Supervision totals')
    provenance=publisher(found)
    must(not torch.cuda.is_initialized(),'CUDA')
    return dict(policy=sha(DIR/'policy.json'),bindings=pilot['proof'],publisher=provenance,
                preserved=dict(totals),records=candidates)


if __name__=='__main__':
    import json
    doc=audit()
    must(len(json.dumps(doc))<2**20,'Size')
    OUT.mkdir(mode=0o700)
    write(OUT/'audit.json',doc)
    print('Publisher',doc['publisher']['rows'],'candidates',len(doc['records']),flush=True)
