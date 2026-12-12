"""A single signed semantic residual. Only source-scoped supervision is used."""
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from common_b import C,OTHER,check,CLASSES
from adapter11 import targets,overlap,from_square,cxcywh_to_xyxy
from replay22 import grid,nms,area,assign,iou


def features(z,aliases,visual):
    x=torch.cat((16*visual.float(),(z/6).tanh(),((aliases-z[:,1:2])/3).tanh()),1).detach()
    top=z[:,1].argsort(descending=True,stable=True)[:64]
    return x-x[top].mean(0,keepdim=True)


class Chair(nn.Module):
    def __init__(self):
        super().__init__()
        self.w=nn.Parameter(torch.zeros(C['width'],1))

    def forward(self,z,x,enabled=True):
        if not enabled:
            return z
        base=z.detach()
        old=base[:,1:2]
        new=old+C['bound']*(x.detach()@self.w).tanh()
        new=torch.where((new-old).abs()>1,torch.nextafter(new.detach(),old),new)
        return torch.cat([base[:,:1],new,base[:,2:]],1)


def checked(net,z,x):
    out=net(z,x)
    check(torch.isfinite(out).all().item() and torch.equal(out[:,OTHER],z[:,OTHER]) and
          (out[:,1]-z[:,1]).abs().max().item()<=1,'Unsafe residual')
    return out


def coverage(p,z,boxes):
    score,label=z.sigmoid().max(1)
    pred=[dict(q=q,box=boxes[q],score=float(score[q]),label=CLASSES[int(label[q])])
          for q in (score>=.001).nonzero().flatten().tolist() if area(boxes[q])>0]
    kept=nms(pred,.5,300)
    cells=grid(kept,p['targets'])
    return cells['0.15/0.50'],cells['0.15/0.75'],sum(v['label']=='chair' and v['score']>=.15 for v in kept)


def training(p,z,b,reference):
    check(p['role']=='train','Training only')
    t=targets(p,z,b)
    t['negative']={str(k):v for k,v in t['negative'].items()}
    check(t==reference,'11A supervision mismatch')
    boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).numpy()
    hits,_,_=coverage(p,z,boxes.tolist())
    byquery={q:k for k,q in assign(z,b,p['targets'],p['dims']).items()}
    native={a['id']:a for a in p['context']}
    positives=[]
    for q,c in t['pos']:
        if c!=1:
            continue
        k=byquery[q]
        gt=p['targets'][k]
        r=native[gt['id']]
        check(gt['label']=='chair' and not r['native_ignored'] and iou(boxes[q],gt['norm'])>=.5,'Bad positive')
        positives.append(dict(q=q,object=k,miss=k not in hits,
                              occluded=r['native_annotation'].get('IsOccluded')=='1'))
    # A non-Chair may only compete at its uniquely matched query with no seating
    # intersection. It never creates a negative region.
    seating=[r['box_pixels'] for r in p['restricted']]
    seating.extend(a['box'] for a in p['context'] if 'chair' in a['native_label'].lower()
                   or 'stool' in a['native_label'].lower() or a['native_ignored'] or a['uncertain_part'])
    comp=[]
    for q,c,r in t['competition']:
        if c==1:
            comp.append([q,c,r])
        elif not any(overlap(boxes[q:q+1]*np.array(p['dims']*2),np.asarray(g))[0]>0 for g in seating):
            comp.append([q,c,1])
    rank=[v for v in t['rank'] if v[2]==1]
    for h,l,c,j,k in rank:
        check(j>=.75 and k>=.5 and j-k>=.1 and h!=l and any(
            g['label']=='chair' and abs(iou(boxes[h],g['norm'])-j)<1e-5 and
            abs(iou(boxes[l],g['norm'])-k)<1e-5 for g in p['targets']),'Invalid rank evidence')
    check(not {int(q) for q in t['negative']}&{a['q'] for a in positives},'Polarity collision')
    return dict(positive=positives,competition=comp,rank=rank,negative=t['negative'])


def loss(out,z,t):
    zero=out[:,1].sum()*0.
    def avg(xs):
        return torch.stack(xs).mean() if xs else zero
    pos=avg([(C['hard_weight'] if a['miss'] else 1.)*F.softplus(-out[a['q'],1]) for a in t['positive']])
    rank=avg([F.softplus(C['margin']+out[l,1]-out[h,1]) for h,l,*_ in t['rank']])
    comp=avg([F.softplus(C['margin']+out[q,r]-out[q,c]) for q,c,r in t['competition']])
    neg=avg([F.softplus(out[int(q),1]) for q in t['negative']])
    reg=(out[:,1]-z[:,1]).square().mean()
    terms=dict(positive=pos,rank=rank,competition=comp,negative=neg,regularizer=reg)
    return sum(C['loss'][k]*v for k,v in terms.items()),terms


def auc(a,b):
    check(len(a)>0 and len(b)>0,'Missing semantic comparison')
    d=np.asarray(a)[:,None]-np.asarray(b)[None,:]
    return float((d>0).mean()+.5*(d==0).mean())


def signals(train,cache,masks):
    rows={k:[] for k in ('positive','miss','hit','occluded','competitor','negative','stool','lost_vote')}
    gains=set()
    ranking=[]
    for p in train:
        check(p['role']=='train','Signal gate isolation')
        ident=p['image_id']
        z,a,b=cache[ident]
        t=masks[ident]
        def signal(q):
            best=float(a[q].max())
            return [best,float(z[q,1]),best-float(z[q,1]),best-float(z[q,OTHER].max())]
        for v in t['positive']:
            q=v['q']
            u=signal(q)
            rows['positive'].append(u)
            rows['miss' if v['miss'] else 'hit'].append(u)
            if v['occluded']:
                rows['occluded'].append(u)
            if z[q].argmax().item()!=1:
                rows['lost_vote'].append(u)
            if v['miss'] and u[2]>=C['semantic_gate']['min_gain']:
                gains.add(p['group'])
        for q,c,r in t['competition']:
            if c!=1:
                rows['competitor'].append(signal(q))
        neg={}
        for q,region in t['negative'].items():
            neg[region]=max(neg.get(region,[-float('inf')]),signal(int(q)))
        rows['negative'].extend(neg.values())
        for hi,lo,*_ in t['rank']:
            ranking.append(signal(hi)[0]-signal(lo)[0])
        for g in p['context']:
            if g['native_label'].lower()=='stool':
                norm=np.divide(g['box'],p['dims']*2)
                qlist=[q for q,box in enumerate(b) if iou(box,norm)>=.5]
                if qlist:
                    rows['stool'].append(signal(max(qlist,key=lambda q:float(a[q].max()))))
    def contrast(idx,k):
        return auc([v[idx] for v in rows['positive']],[v[idx] for v in rows[k]])
    measures=dict(negative_region_auc=contrast(0,'negative'),other_object_auc=contrast(0,'competitor'),
                  relative_auc=contrast(3,'competitor'),alias_minus_chair_auc=contrast(2,'competitor'),
                  original_chair_auc=contrast(1,'competitor'),min_groups=len(gains))
    gate=C['semantic_gate']
    passed=all(measures[k]>=gate[k] for k in ('negative_region_auc','other_object_auc','relative_auc')) and (
        len(gains)>=gate['min_groups'] or measures['alias_minus_chair_auc']>=gate['alias_minus_chair_auc'])
    return dict(passed=bool(passed),measures=measures,groups={k:dict(n=len(v),medians=np.median(v,axis=0).tolist()
                if v else None) for k,v in rows.items()},rank_alias_gap=ranking)
