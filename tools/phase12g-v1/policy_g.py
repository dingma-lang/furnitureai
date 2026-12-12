"""One optional runner-up proposal per query. No annotations enter this module."""
import numpy as np
from cache_g import PLAN,CLASSES,CUT,require
from quality_d import metric,post
from policy_f import conflict

RULE=PLAN['conditional_policy']


def alternatives(boxes,logits,scores,recorded):
    """Return historical baseline, augmented predictions and a decision ledger."""
    maxima,labels=recorded
    baseline=post(boxes,maxima,labels)
    active=[d for d in baseline if d['score']>=CUT]
    tail=[d for d in baseline if d['score']<CUT]
    require(np.array_equal(scores.argmax(1),labels) and np.isfinite(logits).all()
            and len(boxes)==len(scores)==len(labels)<=3600,'Query alignment')
    rest=scores.copy()
    rest[np.arange(len(labels)),labels]=-1
    second=rest.argmax(1)
    events=[]
    for q in np.flatnonzero(rest.max(1)>=CUT):
        first,other=labels[q],second[q]
        if CLASSES[first] not in PLAN['focus'] or metric.area(boxes[q])<=0:
            continue
        events.append(dict(q=3600+int(q),winner=CLASSES[first],label=CLASSES[other],
                           score=float(scores[q,other]),box=boxes[q].tolist(),
                           gap=float(logits[q,first])-float(logits[q,other])))
    events.sort(key=lambda v:(-v['score'],v['q']))
    added=[]
    for event in events:
        b=event['box']
        if event['gap']>RULE['max_logit_gap']:
            event['reason']='margin'
        elif min(b[:2])<=.005 or max(b[2:])>=.995:
            event['reason']='boundary'
        else:
            overlap=[v for v in active+added if conflict(event,v)]
            if overlap:
                same=any(v['label']==event['label'] for v in overlap)
                event['reason']='same_object' if same else 'cross_label'
            elif len(added)>=RULE['max_additions']:
                event['reason']='cap'
            else:
                event['reason']='added'
                added.append({k:event[k] for k in ('q','score','label','box')})
    result=metric.nms(active+added+tail,PLAN['nms'],PLAN['cap']) if added else baseline
    require([d for d in result if d['score']>=CUT and d['q']<3600]==active
            and [d for d in result if d['q']>=3600]==added,'Altered active prediction')
    return baseline,result,events
