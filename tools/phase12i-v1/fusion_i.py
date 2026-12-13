"""One deterministic, prediction-only policy. Inputs have already passed each detector's NMS."""
from pathlib import Path
from acquire_h import must,read
from quality_d import metric,CLASSES

DIR=Path(__file__).resolve().parent
CFG=read(DIR/'plan.json')
CUT=CFG['score']


def conflict(a,b):
    u,v=a['box'],b['box']
    if a['label']!=b['label']:
        return metric.iou(u,v)>=CFG['cross_iou']
    return (metric.iou(u,v)>=CFG['same_iou'] or
            metric.inter(u,v)>=CFG['containment']*min(metric.area(u),metric.area(v)))


def boundary(d):
    x,y,X,Y=d['box']
    return min(x,y)<=CFG['boundary'] or max(X,Y)>=1-CFG['boundary']


def best(d,pool):
    eligible=[(metric.iou(d['box'],v['box']),-v['q'],v) for v in pool if d['label']==v['label']]
    score,_,candidate=max(eligible,default=(0.,0,None))
    return candidate if score>=CFG['association'] else None


def crowded(d,items,skip):
    return any(p is not skip and conflict(d,p) for p in items)


def fuse(primary,secondary):
    """Preserve all active primary detections. Use separate query ranges for new objects."""
    for items,ceiling in ((primary,3600),(secondary,900)):
        must(len({d['q'] for d in items})==len(items) and all(0<=d['q']<ceiling for d in items),
             'Invalid or repeated detector query')
        for d in items:
            metric.valid(d)
    must(all(d['score']>CFG['native_threshold'] for d in secondary),'Unqualified secondary')
    original=[d for d in primary if d['score']>=CUT]
    active={d['q']:dict(d) for d in original}
    tail=[d for d in primary if d['score']<CUT]
    ranked=sorted(secondary,key=lambda d:(-d['score'],d['q']))
    choices={d['q']:best(d,ranked) for d in original}
    events=[]
    unused=[]
    for s in ranked:
        p=best(s,original)
        e=dict(secondary=s['q'],label=s['label'],score=s['score'])
        events.append(e)
        if boundary(s):
            e.update(action='boundary')
        elif p is None:
            unused.append((s,e))
        elif choices[p['q']] is not s:
            e.update(action='nonmutual')
        elif boundary(p):
            e.update(action='protected_edge')
        elif (crowded(p,ranked,s) or crowded(s,original,p) or crowded(s,ranked,s)
              or crowded(p,original,p) or crowded(s,active.values(),active[p['q']])):
            e.update(action='crowded')
        else:
            e.update(action='refined',primary=p['q'],iou=metric.iou(s['box'],p['box']))
            active[p['q']].update(box=list(s['box']),refinement=s['q'])
    additions=[]
    for s,e in unused:
        collisions=[v for v in [*original,*active.values(),*additions] if conflict(s,v)]
        if collisions:
            same=any(v['label']==s['label'] for v in collisions)
            e.update(action='duplicate' if same else 'competing')
        elif len(additions)>=CFG['max_additions']:
            e.update(action='limit')
        else:
            e.update(action='added')
            additions.append(dict(s,q=3600+s['q']))
    out=metric.nms([*active.values(),*additions,*tail],CFG['nms'],CFG['limit'])
    must([v for v in out if v['q']<3600 and v['score']>=CUT]==list(active.values())
         and [v for v in out if v['q']>=3600]==additions,'Active detection drift')
    return out,events
