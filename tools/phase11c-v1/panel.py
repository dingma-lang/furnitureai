"""Read-only Phase 11C development replay. Original matching, NMS, and scope rules."""
from collections import Counter
import sys
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
B = HERE.parent/'phase11b-v1'
sys.path.insert(0, str(B))
from common_b import (C, CLASSES, RECOVERY as R, check, read, sha, digest, scope,
                      metric, atomic_json, predictions, baseline_gate)
from evaluate_b import snapshot

CHECKPOINT = 'aed0112cf7fbacc61dbf45c629a6985e114ed1d1bfb18626ca22f2dcc2aa6897'
CUT = .15
LOGIT = np.log(CUT/(1-CUT))


def identity():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Explicit CPU isolation required')
    done = read(R/'complete.json')
    seal = read(B/'recovery-results.json')
    check(sha(R/'adapter.pt')==done['checkpoint']==seal['checkpoint']==CHECKPOINT and
          sha(R/'complete.json')==seal['complete_sha256'] and
          sha(B/'config.json')==seal['config'] and C==read(R/'launch.json')['config']
          and sha(B/'panel-results.json')==seal['panel_sha256'], 'Frozen configuration or output drift')
    return done


def publish(name, record):
    path = HERE/name
    if '--publish' in sys.argv:
        atomic_json(path,record,overwrite=False)
    if path.exists():
        check(read(path)==record,'Analysis drift '+name)


def summary(rows,p,match=None):
    result = metric.evaluate(rows,p)
    out = {k:result[k] for k in ('tp','fp','fn','precision','recall','ap50','ap75')}
    out['chair'] = result['categories']['chair']
    out['post'] = sum(d['score']>=CUT for ps in p.values() for d in ps)
    out['chairs'] = sum(d['label']=='chair' and d['score']>=CUT for ps in p.values() for d in ps)
    if match is not None:
        out['exact_precision'] = max((d['precision'] for d in result['pr_curve']
                                      if d['tp']==match), default=None)
    return out


def index_predictions(a):
    raw = [dict(q=q, label=CLASSES[c], score=score, box=box)
           for q,(c,score,box) in enumerate(zip(a['labels'].tolist(),a['scores'].tolist(),
                                                a['boxes'].tolist(),strict=True))
           if score>=C['floor'] and metric.area(box)>0]
    return raw,metric.nms(raw,C['nms'],C['limit'])


def events(row,kept):
    hits,fp,unknown = {},{},set()
    uid = row['image_id']
    for c in CLASSES:
        ev,_,n = metric.events([row],{uid:kept},c,floor=CUT)
        for event in ev:
            p = kept[event['index']]
            if event['outcome']=='tp':
                hits[c,event['gt_index']] = dict(p,iou=event['iou'])
            else:
                fp[c,tuple(p['box'])] = dict(p,duplicate=event['duplicate'])
        # No scored Chair example can be counted as unknown. Handle ignored regions separately.
        if c=='chair':
            scored = {e['index'] for e in ev}
            ignored = [g['box'] for g in row['annotations'] if g['label']==c and g['ignore']]
            for j,p in enumerate(kept):
                if p['label']!=c or p['score']<CUT or j in scored:
                    continue
                if not row['coverage'][c] or not any(
                    metric.inter(p['box'],g)/metric.area(p['box'])>=.5 for g in ignored):
                    unknown.add(tuple(p['box']))
            check(len(unknown)==n,'Ambiguous Chair accounting')
    return hits,fp,unknown


def miss(c,gt,original,adapted,kept):
    """Optimistic bound tests ignore NMS and competing claims on a single query."""
    overlaps = np.array([metric.iou(b,gt) for b in adapted['boxes'].tolist()])
    ids = np.flatnonzero(overlaps>=.5)
    col = CLASSES.index(c)
    z = original['logits'][ids].astype(float)
    y = adapted['logits'][ids].astype(float)
    info = dict(geometric_queries=len(ids),max_iou=float(overlaps.max()))
    if not len(ids):
        return dict(info,reason='localization')
    best = int(y[:,col].argmax())
    winner = int(y[best].argmax())
    winners = y.argmax(1)==col
    above = y[:,col]>=LOGIT
    info.update(query=int(ids[best]),peak=float(1/(1+np.exp(-y[best,col]))),
                peak_winner=CLASSES[winner],original_winner=CLASSES[z[best].argmax()],
                peak_iou=float(overlaps[ids[best]]))
    if c=='chair':
        cap = z[:,1]+C['bound']
        rivals = np.delete(z,1,axis=1).max(1)
        info['bound'] = ('score_ceiling' if cap.max()<LOGIT else
                         'competition_ceiling' if not ((cap>=LOGIT)&(cap>rivals)).any()
                         else 'possible_before_nms')
    eligible = set(ids[winners & above])
    if not above.any():
        reason = 'below_threshold'
    elif not eligible:
        reason = 'chair_sofa' if {CLASSES[winner],c}=={'sofa','chair'} else 'other_competition'
    elif any(p['q'] in eligible for p in kept):
        reason = 'ranking_or_assignment'
    else:
        reason = 'nms_or_cap'
    return dict(info,reason=reason)


def mismatch(p,gt):
    """Use geometric evidence only. No mismatch is promoted to a verified negative."""
    box = p['box']
    same = [g['box'] for g in gt if g['label']==p['label']]
    other = [(metric.iou(box,g['box']),g['label']) for g in gt if g['label']!=p['label']]
    cross,rival = max(other,default=(0,None))
    best = max((metric.iou(box,g) for g in same),default=0)
    mixed = sum(metric.inter(box,g)/metric.area(g)>=.7 for g in same)>=2
    part = any(metric.inter(box,g)/metric.area(box)>=.8 and
               metric.area(box)<.6*metric.area(g) for g in same)
    reason = ('duplicate' if p['duplicate'] else 'other_label_overlap' if cross>=.5 else
              'mixed' if mixed else 'fragment' if part else 'near_iou' if best>=.3 else
              'weak_or_no_overlap')
    return dict(category=p['label'],query=p['q'],score=p['score'],same_iou=best,
                other_iou=cross,other_label=rival if cross>0 else None,reason=reason)


def direction(gain,loss):
    return 'mixed' if gain and loss else 'benefit' if gain else 'regression' if loss else 'unchanged'


def analyze():
    done = identity()
    _,dev,raw = scope()
    rows = [metric.scopes(r) for r in dev]
    new = [dict(a,**snapshot(done,r['image_id'])) for a,r in zip(raw,dev,strict=True)]
    check(len(rows)==len({r['identity_group'] for r in rows})==19,'Group by identity before counting')
    base = baseline_gate(dev,raw)
    sets = [predictions(a,dev) for a in (raw,new)]
    scores = [summary(rows,p,base['tp']) for p in sets]
    b = scores[1]
    expected = read(B/'panel-results.json')['11B']
    check(all(b[k]==v for k,v in expected['headline'].items()) and b['chair']==expected['classes']['chair']
          and [b[k] for k in ('tp','fp','fn')]==[45,25,16] and
          [round(100*v,2) for v in (b['precision'],b['recall'],b['ap50'],b['ap75'],
                                    b['chair']['precision'],b['chair']['recall'],b['exact_precision'])]
          ==[64.29,73.77,79.31,60.67,58.70,69.23,80.77],'Failed reproduction')
    photos,misses,fps = [],[],[]
    gain_groups = set()
    for r,a,s in zip(rows,raw,new,strict=True):
        uid = r['image_id']
        ref = digest(uid)[:16]
        group = digest(r['identity_group'])[:16]
        _,old = index_predictions(a)
        _,kept = index_predictions(s)
        for p,bound in zip((old,kept),sets):
            check([{k:v for k,v in d.items() if k!='q'} for d in p]==bound[uid],'NMS drift')
        h,f,u = events(r,old)
        j,g,v = events(r,kept)
        gained,lost = j.keys()-h.keys(),h.keys()-j.keys()
        if gained:
            gain_groups.add(group)
        newfp,removed = g.keys()-f.keys(),f.keys()-g.keys()
        gt = [x for x in r['annotations'] if not x['ignore']]
        eligible = 0
        for c in CLASSES:
            if not r['coverage'][c]:
                continue
            for i,obj in enumerate(x for x in gt if x['label']==c):
                eligible += 1
                if (c,i) not in j:
                    misses.append(dict(photo=ref,category=c,gt=i,**miss(c,obj['box'],a,s,kept)))
        for key in sorted(g):
            fps.append(dict(photo=ref,added=key in newfp,**mismatch(g[key],gt)))
        photos.append(dict(photo=ref,group=group,source=r['source'],objects=eligible,
                           original=[len(h),len(f)],adapter=[len(j),len(g)],
                           gained=len(gained),lost=len(lost),added_fp=len(newfp),removed_fp=len(removed),
                           unknown_chair=[len(u),len(v)],new_unknown=len(v-u),removed_unknown=len(u-v),
                           iou75_up=sum(h[k]['iou']<.75<=j[k]['iou'] for k in h.keys()&j.keys()),
                           direction=direction(len(j)>len(h) or len(g)<len(f),len(j)<len(h) or len(g)>len(f))))
    check(len(gain_groups)==1 and len(misses)==16 and len(fps)==25,'Unexpected panel counts')
    remaining = [r for r in rows if digest(r['identity_group'])[:16] not in gain_groups]
    reduced = [summary(remaining,{r['image_id']:p[r['image_id']] for r in remaining}) for p in sets]
    report = dict(checkpoint=CHECKPOINT,original=scores[0],adapter=scores[1],photos=photos,
                  direction=dict(Counter(p['direction'] for p in photos)),without_gain_group=reduced,
                  misses=misses,scored_mismatches=fps,
                  fp_counts=dict(Counter(p['reason'] for p in fps)))
    publish('development.json',report)
    print('Directions',report['direction'],'excluded group',reduced)
    print('FP',report['fp_counts'],'unknown added/removed',
          [sum(p[k] for p in photos) for k in ('new_unknown','removed_unknown')])
    for obj in misses:
        print(obj['photo'],obj['category'],obj['reason'],obj.get('peak_winner'),obj.get('bound'))


if __name__=='__main__':
    analyze()
