"""One fixed, annotation-free policy. All boxes here are normalized full-frame XYXY."""
from pathlib import Path
import math
import numpy as np
from quality_d import CLASSES,metric,read,require,post,write,sha,OUT as D

DIR=Path(__file__).resolve().parent
PLAN=read(DIR/'plan.json')
OUT=D.parent/PLAN['phase']
S=PLAN['select']
M=PLAN['merge']
CUT=PLAN['score']


def hit(a,b):
    return metric.inter(a,b)/min(metric.area(a),metric.area(b))


def conflict(a,b):
    if a['label']!=b['label']:
        return metric.iou(a['box'],b['box'])>=M['cross_iou']
    return (metric.iou(a['box'],b['box'])>=M['same_iou'] or
            hit(a['box'],b['box'])>=M['containment'])


def window(box,dims):
    b=np.array(box)*np.tile(dims,2)
    side=b[2:]-b[:2]
    if min(side)<S['min_short'] or max(side)<S['min_long'] or max(side)>min(side)*S['max_aspect']:
        return None
    span=math.ceil(max(S['min_side'],S['min_fraction']*max(dims),max(side)*S['padding_factor']))
    if span>S['max_fraction']*max(dims) or min(dims)<S['min_side']:
        return None
    size=np.minimum(dims,span)
    origin=np.clip(np.floor((b[:2]+b[2:]-size)/2+.5).astype(int),0,dims-size)
    return np.r_[origin,origin+size].tolist()


def select(dims,boxes,saved):
    """Raw full-image 11B votes, including NMS losers. No annotation arguments."""
    scores,labels=saved['scores'],saved['labels']
    active=[d for d in post(boxes,scores,labels) if d['score']>=CUT]
    votes=[]
    for q in np.flatnonzero((scores>=S['anchor_min'])&(scores<=S['anchor_max'])):
        b=boxes[q].tolist()
        crop=window(b,dims)
        if not crop:
            continue
        cls=CLASSES[labels[q]]
        weak=scores[q]<CUT
        supported=any(d['label']==cls and metric.iou(d['box'],b)>=.5 for d in active)
        top=np.sort(saved['logits'][q].astype(float))
        ambiguity=math.exp(top[-2]-top[-1])
        priority=(1.2*(weak and not supported)+.6*(cls in ('chair','sofa'))+
                  .45*min(float(scores[q])/CUT,1)+.25*ambiguity+.3*(1-math.sqrt(metric.area(b))))
        votes.append(dict(anchor=int(q),label=cls,crop=crop,priority=float(priority),
                         full_score=float(scores[q]),weak_uncovered=bool(weak and not supported)))
    chosen=[]
    for v in sorted(votes,key=lambda a:(-a['priority'],a['anchor'])):
        if all(metric.iou(v['crop'],c['crop'])<S['region_nms'] for c in chosen):
            chosen.append(v)
        if len(chosen)==S['per_photo']:
            break
    return chosen


def proposals(boxes,boundary,valid,adapted,crop,index):
    scores,labels=adapted.max(1),adapted.argmax(1)
    # Only records with a valid image intersection can survive postprocessing.
    pp=post(boxes,np.where(valid,scores,0),labels)
    margin=max(M['edge_pixels'],M['edge_fraction']*max(crop[2]-crop[0],crop[3]-crop[1]))
    for item in pp:
        q=item['q']
        item.update(q=3600*(1+index)+q,view=index,edge=bool(boundary[q]<=margin))
    return pp


def merge(boxes,saved,views):
    original=post(boxes,saved['scores'],saved['labels'])
    active=[dict(d) for d in original if d['score']>=CUT]
    tail=[d for d in original if d['score']<CUT]
    raw=[dict(q=int(i),label=CLASSES[saved['labels'][i]],score=float(saved['scores'][i]),box=boxes[i].tolist())
         for i in np.flatnonzero(saved['scores']>=M['support']) if metric.area(boxes[i])>0]
    additions=[]
    changes=[]
    candidates=sorted([v for view in views for v in view if v['score']>=CUT],
                      key=lambda a:(-a['score'],a['q']))
    for c in candidates:
        box=c['box']
        similar=[d for d in raw if d['label']==c['label']]
        support=max(similar,key=lambda d:metric.iou(d['box'],box),default=None)
        overlap=metric.iou(support['box'],box) if support else 0.
        event=dict(q=c['q'],score=c['score'],label=c['label'],edge=c['edge'],box=box,
                   paired_full_q=support['q'] if support else None,paired_iou=overlap,
                   full_score=support['score'] if support else None)
        changes.append(event)
        discount=c['score']*M['discount']
        if c['edge']:
            event['action']='boundary'
            continue
        if discount<CUT:
            event['action']='discount'
            continue
        if overlap<M['support_iou']:
            event['action']='unsupported'
            continue
        matches=[d for d in active+additions if conflict(c,d)]
        if matches:
            event['action']='overlap'
            d=matches[0]
            if (len(matches)!=1 or d['q']>=3600 or d['label']!=c['label'] or
                d['score']>=M['refine_below'] or 'refinement' in d or
                metric.iou(d['box'],box)<M['refine_min'] or
                min(d['box'][:2])<=.005 or max(d['box'][2:])>=.995):
                continue
            blended=[a+M['blend']*(b-a) for a,b in zip(d['box'],box)]
            if any(o is not d and o['label']==d['label'] and metric.iou(o['box'],blended)>PLAN['nms']
                   for o in active+additions):
                continue
            event.update(action='refined',full_q=d['q'],previous=d['box'],new=blended)
            d.update(box=blended,refinement=c['q'])
        elif len(additions)<M['max_added']:
            additions.append(dict(c,score=discount))
            event.update(action='added',discounted=discount,support_was_active=support['score']>=CUT)
        else:
            event['action']='cap'
    out=metric.nms(active+additions+tail,PLAN['nms'],PLAN['cap'])
    require({d['q'] for d in out if d['score']>=CUT}=={d['q'] for d in active+additions},'Full-image protection')
    require(not any(d['edge'] and d['action'] in ('added','refined') for d in changes),'Edge')
    return out,changes
