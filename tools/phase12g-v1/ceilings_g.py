"""Ground-truth-assisted diagnosis. Only the historical A row is observed performance."""
import numpy as np
import torch
from quality_d import metric,post
from cache_g import CLASSES,PLAN,CUT,require
from match_g import maximum,overlaps

CHAIR=CLASSES.index('chair')
FOCUS=[CLASSES.index(c) for c in PLAN['focus']]


def limits(z):
    """Independent best-case eligibility relative to ORIGINAL logits, before NMS."""
    def extreme(sign):
        e=z.copy()
        e[:,CHAIR]+=sign*PLAN['bound']
        s=torch.from_numpy(e).sigmoid().numpy()
        return (s>=CUT) & (s.argmax(1)[:,None]==np.arange(len(CLASSES)))
    allowed=extreme(-1)
    allowed[:,CHAIR]=extreme(1)[:,CHAIR]
    return allowed


def observed(targets,kept,t):
    """Reproduce the historical greedy match order, including within-class target IDs."""
    byclass={c:[i for i,g in enumerate(targets) if g['label']==c] for c in CLASSES}
    truth=dict(image_id='frame',coverage=dict.fromkeys(CLASSES,True),
               fp_coverage=dict.fromkeys(CLASSES,False),
               annotations=[dict(label=g['label'],box=g['norm'],ignore=False) for g in targets])
    ids={}
    active=[p for p in kept if p['score']>=CUT]
    for c,idx in byclass.items():
        if idx:
            for e in metric.events([truth],{'frame':active},c,t,CUT)[0]:
                require(e['outcome']=='tp','Partial scope')
                ids[idx[e['gt_index']]]=active[e['index']]['q']
    require(len(set(ids.values()))==len(ids),'Query double counted')
    return ids


def graph(iou,labels,scores,top,allowed,interior,threshold,retained=None):
    """Each target has its own eligible class. Each query has one capacity across classes."""
    good=iou>=threshold
    correct=scores[:,labels].T>=CUT
    winner=labels[:,None]==top
    eligible=good & correct
    raw=eligible & winner
    union=dict(winner=raw, winner_no_cut=good & winner, B=eligible, C=good,
               bounded=good & allowed[:,labels].T, interior_B=eligible & interior, interior_D=good & interior)
    if retained is not None:
        active=np.zeros(len(top),bool)
        active[retained]=True
        postmask=raw & active
        # Optimistic screen allows any independently qualifying runner, ignoring
        # ranks, margins, conflicting outputs and a per-photo cap.
        secondary=eligible & ~winner & np.isin(top,FOCUS)
        union.update(A=postmask,focus=postmask | secondary,any_second=postmask | (eligible & ~winner))
    return union


def assignments(graphs,boxes,base=None):
    """Match globally within photo. Also collapse exact copies of any box across views."""
    capacity={}
    shared={}
    for j in np.flatnonzero(graphs['C'].any(0)):
        capacity[int(j)]=shared.setdefault(tuple(boxes[j]),int(j))
    assignments={}
    occupied={capacity[q] for q in (base or {}).values()}
    for key,mask in graphs.items():
        edges=[[capacity[q] for q in np.flatnonzero(row)] for row in mask]
        chosen=maximum(edges)
        # Keep the actual eligible query when its capacity is shared by identical boxes.
        assignments[key]={i:int(next(q for q in np.flatnonzero(mask[i]) if capacity[q]==canonical))
                          for i,canonical in chosen.items()}
        if base is not None and key in ('B','C','bounded','winner','focus','any_second'):
            require(all(mask[i,q] for i,q in base.items()) and len(occupied)==len(base),'Invalid anchor')
            free=[[] if i in base else [q for q in row if q not in occupied] for i,row in enumerate(edges)]
            additional=maximum(free)
            assignments['fixed_'+key]={**base,**{i:int(next(q for q in np.flatnonzero(mask[i])
                                   if capacity[q]==j)) for i,j in additional.items()}}
    # All seven logits exist on every valid raw query. With no score requirement,
    # oracle category selection and unconstrained geometry have the same edge set.
    assignments['D']=assignments['C'].copy()
    return assignments


def frame(targets,bundle,arm,t,*,kind='full',base=None):
    b=bundle['box']
    s=bundle[arm]
    a=np.array([CLASSES.index(g['label']) for g in targets])
    iou=overlaps([g['norm'] for g in targets],b)
    top=s.argmax(1)
    keep=None
    ids={}
    retained=None
    if kind=='full':
        keep=post(b,*bundle[arm+'_recorded'])
        ids=observed(targets,keep,t)
        retained=[p['q'] for p in keep if p['score']>=CUT]
    m=graph(iou,a,s,top,bundle['bound'],bundle['interior'],t,retained)
    matches=assignments(m,b,ids if kind=='full' else base)
    return dict(ious=iou,scores=s,top=top,labels=a,threshold=t,masks=m,assignment=matches,
                hits=ids,keep=keep,kind=kind,boxes=b,interior=bundle['interior'])


def make_bundle(views):
    arrays={k:np.concatenate([v[k] for v in views]) for k in ('box','original','adapted','logits','interior')}
    arrays['bound']=limits(arrays['logits'])
    if len(views)==1:
        for arm in ('original','adapted'):
            if arm+'_recorded' in views[0]:
                arrays[arm+'_recorded']=views[0][arm+'_recorded']
    return arrays


def explain(a,i,offset=0):
    """Describe each miss using the highest correct score on any suitable query."""
    ious=a['ious'][i]
    mask=a['masks']
    good=mask['C'][i]
    top=a['top']
    s=a['scores']
    c=a['labels'][i]
    ok=mask['B'][i]
    qualified=mask['winner'][i]
    feasible=mask['bounded'][i]
    include=np.flatnonzero(feasible)
    best=int(np.argmax(ious))
    out=dict(max_iou=float(ious[best]),best_geometry_q=best+offset,n=int(good.sum()),
             bound=bool(len(include)),bound_q=int(include[0])+offset if len(include) else None)
    if i in a['hits']:
        out.update(cause='hit',hit_q=a['hits'][i])
    elif not good.any():
        return dict(out,cause='geometry')
    elif not ok.any():
        out['cause']='confidence'
    elif not qualified.any():
        out['cause']='competition'
    elif a['kind']!='full':
        out['cause']='raw_winner'
    elif mask['A'][i].any():
        out['cause']='assignment'
    else:
        kept=[d for d in a['keep'] if d['score']>=CUT and d['label']==CLASSES[c]]
        blockers={}
        for q in np.flatnonzero(qualified):
            blocker=next((d for d in kept if d['score']>=float(s[q,c])-2e-7 and
                          metric.iou(d['box'],a['boxes'][q])>PLAN['nms']),None)
            if blocker:
                blockers[int(q)]=blocker['q']
        require(len(blockers)==qualified.sum() or len(a['keep'])>=PLAN['cap'],'Missing suppression evidence')
        out['cause']='nms' if len(blockers)==qualified.sum() else 'cap_or_nms'
        out['blocking_queries']=sorted(set(blockers.values()))
    q=int(np.argmax(np.where(good,s[:,c],-1)))
    other=int(np.argmax(np.where(np.arange(len(CLASSES))==c,-1,s[q])))
    out.update(q=q+offset,query_iou=float(ious[q]),score=float(s[q,c]),winner=CLASSES[top[q]],
               rival=CLASSES[other],rival_score=float(s[q,other]),scores=s[q].tolist(),
               best_is_interior=bool(a['interior'][q]),multi_object=int((a['ious'][:,q]>=a['threshold']).sum())>1,
               winners_at_cut=sorted({CLASSES[k] for k in top[ok]}))
    if 'focus' in mask:
        out['focus_opportunity']=bool((ok & (top!=c) & np.isin(top,FOCUS)).any())
    return out
