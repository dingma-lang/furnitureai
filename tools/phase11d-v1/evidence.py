"""Read-only qualification of the fixed Phase 11C optimization queries."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent/'phase11c-v1'
sys.path.insert(0,str(PREV))
from panel import R, C, CUT, identity, metric, scope, snapshot, index_predictions, read, check, sha, digest, atomic_json
from common_b import PRIOR
sys.path.insert(0,str(HERE.parent/'phase10e18-v1'))
from prepare import canonical, geometry_issues

PROPOSAL = PREV/'phase11d-disabled.json'
SPLIT = HERE.parent/'phase11a-v1/protocol.json'
EXPECTED = [(104986,1232),(104986,1165),(100718,790),(110534,1098),(109780,1497),
            (373860,1280),(373860,1466),(2120643,1239),(2120643,689),(839538,2043),
            (290154,988),(103919,1220),(290042,818),(381583,1744),(101031,1431)]


def candidates():
    done = identity()
    check(sha(PROPOSAL)=='cb283c82ca38144799336176e77bb4b167ab8fb17849209a3bf5b83332de196d',
          'Proposal drift')
    check(sha(R/'masks.json')=='56da7a7e9a902f46381831885a48380510b1fe8be9e16087815fba5ecb43b3aa',
          'Mask drift')
    cfg = read(PROPOSAL)['initialization']
    check(done['checkpoint']==cfg['frozen_11b_sha256'] and cfg['detector_sha256']==C['base_sha256']
          and sha(SPLIT)==cfg['partition_sha256'],'Wrong weights or split')
    rows,_,_ = scope()
    masks = read(R/'masks.json')
    train = [p for p in rows if p['role']=='train']
    check(len(train)==55 and len({p['group'] for p in train})==52 and
          set(masks)=={p['image_id'] for p in train} and
          sum(len(p['targets']) for p in rows[:68])==204,'Cohort drift')
    found = []
    for p in train:
        uid = p['image_id']
        rec = done['receipts'][uid]
        check(rec['role']=='train' and rec['image_id']==uid and sha(R/rec['file'])==rec['sha256'],
              'Feature binding')
        with np.load(R/rec['file'],allow_pickle=False) as s:
            check(np.array_equal(s['query'],np.arange(3600)),'Query order')
            b = s['square_cxcywh']
            corners = np.concatenate([b[:,:2]-b[:,2:]*.5,b[:,:2]+b[:,2:]*.5],1)
            boxes = (corners*max(p['dims'])/np.array(p['dims']*2,np.float32)).clip(0,1)
        final = snapshot(done,uid)
        _,kept = index_predictions(dict(final,boxes=boxes))
        for item in masks[uid]['positive']:
            target = p['targets'][item['object']]
            check(target['label']=='chair','Wrong class')
            g = target['norm']
            whole = item['q']
            if not target['mask'] or metric.iou(boxes[whole].tolist(),g)<.75:
                continue
            for d in kept:
                x = d['box']
                if d['label']=='chair' and d['score']>=CUT and metric.area(x)<.6*metric.area(g) and (
                        metric.iou(x,g)<.5 and metric.inter(x,g)>=.8*metric.area(x)):
                    native, = [a for a in p['context'] if a['id']==target['id']]
                    found.append((p,native,whole,d['q'],boxes,final))
    check([(a['native_annotation']['id'],q) for p,a,w,q,*_ in found]==EXPECTED and
          len({p['image_id'] for p,*_ in found})==len({p['group'] for p,*_ in found})==12,
          '11C identity mismatch')
    return found


def publisher(found):
    from source_verify import compare_native
    rows = {p['image_id']:p for p,*_ in found}
    files = {a['original_source']:a['source_file_sha256'] for p in rows.values() for a in p['context']}
    check(all(sha(ROOT/k)==v for k,v in files.items()),'Publisher file changed')
    counts = compare_native(list(rows.values()))
    check(sum(counts.values())==sum(len(p['context']) for p in rows.values()),'Incomplete cross-check')
    return dict(rows=counts,files=sorted(files.values()))


def polygon_mask(polys,dims):
    """Union of visible components at original pixel centers, even-odd fill per polygon."""
    w,h = dims
    check(isinstance(polys,list) and polys,'Expected native polygons')
    union = np.zeros((h,w),dtype=bool)
    for poly in polys:
        xy = np.asarray(poly,dtype=float).reshape(-1,2)
        check(len(xy)>=3 and np.isfinite(xy).all() and (xy>=0).all() and
              (xy<=np.array(dims)).all(),'Bad native polygon')
        x,y = xy.T
        u,v = np.roll(x,-1),np.roll(y,-1)
        component = np.zeros_like(union)
        for row in range(max(0,int(y.min())),min(h,int(y.max())+1)):
            scan = row+.5
            cuts = (y>scan)!=(v>scan)
            intersections = x[cuts]+(scan-y[cuts])*(u[cuts]-x[cuts])/(v[cuts]-y[cuts])
            ix = np.ceil(np.sort(intersections)-.5).astype(int)
            check(len(ix)%2==0,'Unpaired polygon crossing')
            for left,right in ix.reshape(-1,2):
                component[row,left:right] = True
        check(component.any(),'Empty polygon component')
        union |= component
    return union


def window(box,dims):
    x,y,X,Y = box
    w,h = dims
    check(0<=x<X<=w and 0<=y<Y<=h,'Wrong pixel frame')
    i,j,k,l = np.ceil(np.array(box)-.5).astype(int)
    check(k>i and l>j,'No pixel centers')
    return np.s_[j:l,i:k]


def check_source(p,a):
    check(p['role']=='train' and not p['blocked_group_overlap'],'Wrong cohort')
    uid = p['image_id']
    check(sha(ROOT/p['path'])==p['sha256']==p['photo']['image_sha256'],'Photo drift')
    with Image.open(ROOT/p['path']) as im:
        im.load()
        check(list(im.size)==p['dims'] and im.getexif().get(274,1)==1,'Registration')
    raw = a['native_annotation']
    check(a['native_label']=='chair' and (a['dataset'],raw['category_id']) in
          [('COCO',62),('LVIS',232)] and raw['category_id']==a['native_category_id'] and
          a['id']==a['dataset']+':'+str(raw['id']) and uid==f"coco2017:{raw['image_id']:012}" and
          a['native_sha256']==canonical(raw),'Instance binding')
    x,y,w,h = raw['bbox']
    check(a['box']==[x,y,x+w,y+h] and not a['native_ignored'] and not raw.get('iscrowd')
          and not raw.get('ignore') and not a['uncertain_part'] and not a['mask_checks']
          and not geometry_issues(a,*p['dims']),'Native registration')
    target, = [g for g in p['targets'] if g['id']==a['id']]
    check(target['box']==a['box'] and target['mask'] and target['label']=='chair','Target')
    return polygon_mask(raw['segmentation'],p['dims'])


def conflicts(p,a,x):
    """Keep other-source overlaps unresolved. Only the exact current positive is exempt."""
    def same(box):
        return max(abs(u-v) for u,v in zip(box,a['box'],strict=True))<1e-6
    counts = Counter()
    for region in p['restricted']:
        box = region['box_pixels']
        if same(box) and region['reason']=='known Chair/seating-positive region':
            continue
        if metric.inter(x,box)>0:
            counts['restricted']+=1
    for box in p['legacy']:
        pix = np.array(box)*(p['dims']*2)
        if not same(pix) and metric.inter(x,pix)>0:
            counts['legacy']+=1
    for c in p['context']:
        if a['id']==c['id'] or metric.inter(x,c['box'])<=0:
            continue
        if c['native_ignored'] or c['uncertain_part']:
            counts['ignored_or_ambiguous']+=1
        if c['protect_furniture']:
            counts['protected_furniture']+=1
        if any(token in c['native_label'].lower() for token in
               ('chair','stool','sofa','couch','bench','seat','ottoman')):
            # This is possible other seating, including potential cross-publisher aliases.
            counts['seat_box']+=1
            seg = c['native_annotation'].get('segmentation')
            if isinstance(seg,list) and seg and not geometry_issues(c,*p['dims']):
                if polygon_mask(seg,p['dims'])[window(x,p['dims'])].any():
                    counts['seat_mask']+=1
            else:
                counts['seat_mask_unresolved']+=1
    return dict(counts)


def measure(row,admitted,prior):
    p,a,w,q,boxes,f = row
    uid = p['image_id']
    mask = check_source(p,a)
    target = a['box']
    size = p['dims']*2
    whole,part = [np.array(boxes[k],float)*size for k in (w,q)]
    inside = mask[window(part,p['dims'])]
    whole_pixels = mask[window(whole,p['dims'])]
    t = admitted[uid]
    check(w!=q and any(i['q']==w and p['targets'][i['object']]['id']==a['id']
                       for i in t['positive']),'Assignment mismatch')
    positives = {i[0] for i in prior[uid]['pos']}
    scores = 1/(1+np.exp(-f['logits'][[w,q],1].astype(float)))
    raw = a['native_annotation']
    return dict(photo=digest(uid)[:16],group=digest(p['group'])[:16],instance=a['id'],
                native_sha256=a['native_sha256'],whole=w,part=q,
                whole_iou=metric.iou(whole,target),part_iou=metric.iou(part,target),
                area_ratio=metric.area(part)/metric.area(target),
                mask_pixels=int(mask.sum()),part_pixels=inside.size,intersection=int(inside.sum()),
                mask_fraction=float(inside.mean()),object_fraction=float(inside.sum()/mask.sum()),
                whole_object_fraction=float(whole_pixels.sum()/mask.sum()),
                whole_chair=float(scores[0]),part_chair=float(scores[1]),
                whole_vote=int(f['labels'][w]),components=len(raw['segmentation']),
                native_area=raw['area'],touches_edge=any(t==0 for t in target[:2]) or
                any(t==n for t,n in zip(target[2:],p['dims'])),
                whole_minus_part=float(scores[0]-scores[1]),
                other_positive=q in positives,scoped_negative=str(q) in t['negative'],
                part_conflicts=conflicts(p,a,part),whole_conflicts=conflicts(p,a,whole))


def blockers(m):
    reasons = []
    if 5*m['intersection'] < 4*m['part_pixels']:
        reasons.append('below_80_percent')
    if m['part_conflicts']:
        reasons.append('part_overlap')
    if m['whole_conflicts']:
        reasons.append('whole_overlap')
    if m['other_positive'] or m['scoped_negative']:
        reasons.append('existing_assignment')
    if m['touches_edge']:
        reasons.append('edge_uncertain')
    if m['observation']!='unambiguous_same_chair_fragment':
        reasons.append('visual_or_identity_uncertainty')
    return reasons


def qualify(rows):
    # Enforce new query identity before deduplicating by object. Each row is
    # already tied to a distinct, post-NMS 11B Chair query by candidates().
    check(len({(m['photo'],m['part']) for m in rows})==len(rows),'Repeated query')
    whole_ids = {(m['photo'],m['whole']) for m in rows}
    pairs = {}
    for m in sorted(rows,key=lambda m:(-m['part_chair'],m['part'])):
        check(m['whole_iou']>=.75 and m['part_iou']<.5 and m['area_ratio']<.6 and
              m['part_chair']>=CUT and m['part_pixels']>0 and
              (m['photo'],m['part']) not in whole_ids,'Pair geometry or polarity')
        key = (m['photo'],m['instance'])
        why = blockers(m)
        if not why and key in pairs:
            why.append('same_object_lower_priority')
        m['blockers'] = why
        m['decision'] = 'protected' if why else 'ranking_only'
        if not why:
            pairs[key] = m
    groups = Counter(m['group'] for m in pairs.values())
    selected = [dict(photo=m['photo'],instance=m['instance'],group=m['group'],
                     whole=m['whole'],part=m['part']) for m in pairs.values()]
    return dict(pairs=selected,objects=len(pairs),groups=len(groups),
                passed=len(pairs)>=6 and len(groups)>=3)


def report(found):
    for name,expected in [
        ('publisher.json','179074579641d5b6f14dd6bf94bf822c201c1f15cfef3ebf551351407f7cc0af'),
        ('inspection.json','fbd085c34d5031dcb8e7cf5d5170647475de8e8706480a27be2fee57a172af0b')]:
        check(sha(HERE/name)==expected,'Evidence changed')
    pub = read(HERE/'publisher.json')
    expected_files = {a['source_file_sha256'] for p,*_ in found for a in p['context']}
    check(sorted(expected_files)==pub['files'],'Source binding')
    observations = read(HERE/'inspection.json')['rows']
    masks = read(R/'masks.json')
    prior = read(PRIOR/'preflight.json')['matches']
    rows = []
    for i,(row,obs) in enumerate(zip(found,observations,strict=True),1):
        check(tuple(obs[:2])==EXPECTED[i-1],'Observation order')
        m = measure(row,masks,prior)
        rows.append(dict(number=i,observation=obs[2],**m))
    gate = qualify(rows)
    distribution = {field:np.quantile([r[field] for r in rows],[0,.5,1]).tolist()
                    for field in ('whole_chair','part_chair','whole_minus_part','whole_iou','part_iou',
                                  'area_ratio','mask_fraction','object_fraction')}
    out = dict(checkpoint=identity()['checkpoint'],proposal=sha(PROPOSAL),config=sha(PREV.parent/'phase11b-v1/config.json'),
               split=sha(SPLIT),masks=sha(R/'masks.json'),publisher=pub,rows=rows,
               distributions_min_median_max=distribution,
               gate=gate,mask_pass=sum('below_80_percent' not in m['blockers'] for m in rows),
               whole_scored_higher=sum(m['whole_minus_part']>0 for m in rows),
               active=False,background_labels_added=0)
    print(gate,distribution,'mask passes',out['mask_pass'],'whole higher',out['whole_scored_higher'])
    for m in rows:
        print(m['number'],m['whole'],m['part'],*[round(m[k]*100,2) for k in
              ('mask_fraction','object_fraction','whole_chair','part_chair')],m['blockers'])
    return out


if __name__=='__main__':
    found = candidates()
    if '--publisher' in sys.argv:
        check(publisher(found)==read(HERE/'publisher.json'),'Publisher evidence drift')
    outcome = report(found)
    path = HERE/'qualification.json'
    if '--publish' in sys.argv:
        atomic_json(path,outcome,overwrite=False)
    if path.exists():
        check(read(path)==outcome,'Decision drift')
