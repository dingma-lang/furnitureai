"""FP32 query residual, with no gradients through original logits, geometry or matching."""
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from setup11 import HERE,CLASSES,CONFIG as C,check
sys.path.insert(0,str(HERE.parent/'phase10e22-v1'))
from replay22 import assign, cxcywh_to_xyxy, from_square, iou


def features(z,b):
    z,b=z.detach(),b.detach()
    q=torch.arange(len(b),device=b.device)
    anchor=(torch.stack((q%60,q//60),1).float()+.5)/60
    return torch.cat([torch.tanh(z/8),z.sigmoid(),b,(b[:,:2]-anchor).clamp(-1,1)],1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Linear(C['features'],C['hidden'],bias=False)
        self.out=nn.Linear(C['hidden'],7,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,z,x,enabled=True):
        if not enabled:
            return z
        u=self.out(self.hidden(x).tanh()).tanh()
        centered=u-u.mean(-1,keepdim=True)
        delta=C['bound']*centered/centered.abs().amax(-1,keepdim=True).clamp_min(1.)
        base=z.detach()
        shifted=base+delta
        # If rounding at the addition would cross the hard limit, step back one ULP.
        inward=torch.nextafter(shifted.detach(),base)
        return torch.where((shifted-base).abs()>C['bound'],inward,shifted)


def overlap(boxes,g):
    return (np.minimum(boxes[:,2:],g[2:])-np.maximum(boxes[:,:2],g[:2])).clip(min=0).prod(1)


def neg_indices(p,pixel):
    safe=np.ones(len(pixel),bool)
    protect=[x['box_pixels'] for x in p['restricted']]+[g['box'] for g in p['targets']]
    protect.extend(np.multiply(b,p['dims']*2) for b in p['legacy'])
    protect.extend(a['box'] for a in p['context'] if a['native_ignored'] or a['uncertain_part']
                   or a['protect_furniture'] or a['native_label'].lower() in ('chair','stool','armchair','rocking_chair'))
    for box in protect:
        safe &= overlap(pixel,np.array(box))==0
    look={}
    for r in p['prior_local_negative_evidence']:
        check(r['category']=='chair' and r['source_verified_under_policy'] and r['image_id']==p['image_id']
              and r['source_photo_sha256']==p['photo']['image_sha256'] and r['identity_group']==p['source_group']
              and r['internal_partition']=='optimization','Wrong scoped evidence')
        x,y,X,Y=r['box_pixels']
        contained=(pixel[:,0]>=x)&(pixel[:,1]>=y)&(pixel[:,2]<=X)&(pixel[:,3]<=Y)
        for q in np.flatnonzero(safe&contained&(pixel[:,2:]>pixel[:,:2]).all(1)):
            look[int(q)]=r['candidate_id']
    return look


def targets(p,z,b):
    check(p['role']=='train','No diagnostic supervision')
    dims=p['dims']
    anns=p['targets']
    assigned=assign(z,b,anns,dims)
    corners=cxcywh_to_xyxy(b)
    pixel=corners.double().numpy()*max(dims)
    boxes=from_square(corners,*dims).clamp(0,1).numpy()
    scores=z.sigmoid().numpy()
    area=(boxes[:,2:]-boxes[:,:2]).clip(min=0).prod(1)
    def jaccard(g):
        hit=overlap(boxes,np.asarray(g))
        return hit/np.maximum(1e-12,area+(g[2]-g[0])*(g[3]-g[1])-hit)
    quality=np.stack([jaccard(a['norm']) for a in anns],1)
    ambiguous=np.zeros(len(b),bool)
    for r in p['restricted']:
        if r['reason']=='ignored or restricted native region':
            ambiguous |= jaccard(np.divide(r['box_pixels'],dims*2))>=.3
    ids={g['id'] for g in anns}
    for a in p['context']:
        if a['id'] not in ids and (a['native_ignored'] or a['uncertain_part'] or a['protect_furniture']):
            ambiguous |= jaccard(np.divide(a['box'],dims*2))>=.3
    pos=[]; comp=[]; rank=[]; omitted=[]
    for k,g in enumerate(anns):
        col=CLASSES.index(g['label'])
        q=assigned[k]
        j=quality[:,k]
        unique=(quality>=.5).sum(1)==1
        if j[q]<.5 or not unique[q]:
            omitted.append([g['id'],'low_iou' if j[q]<.5 else 'ambiguous'])
            continue
        pos.append([q,col])
        # Relative competition only for isolated strong matches, never categorical background.
        clean=(quality>=.25).sum(1)==1
        if clean[q] and not ambiguous[q] and j[q]>=.75:
            runner=max((c for c in range(7) if c!=col),key=lambda c:scores[q,c])
            comp.append([q,col,runner])
        eligible=(j>=.5)&clean&~ambiguous&(scores[:,col]>=.01)&(scores.argmax(1)==col)
        if eligible.any():
            low=int(np.argmax(np.where(eligible,scores[:,col],-1)))
            high=int(np.argmax(np.where(eligible,j,-1)))
            if j[high]>=.75 and j[high]-j[low]>=C['rank_gap']:
                rank.append([high,low,col,float(j[high]),float(j[low])])
    neg=neg_indices(p,pixel)
    used={q for q,c in pos}|{v for hi,lo,*_ in rank for v in (hi,lo)}
    check(not used.intersection(neg) and len(set(q for q,c in pos))==len(pos),'Query collision')
    return dict(pos=pos,competition=comp,rank=rank,negative=neg,omitted=omitted)


def loss(out,z,t):
    zero=out.sum()*0
    def mean(xs):
        return torch.stack(xs).mean() if xs else zero
    pos=mean([F.softplus(-out[q,c]) for q,c in t['pos']])
    comp=mean([F.softplus(C['margin']+out[q,r]-out[q,c]) for q,c,r in t['competition']])
    rank=mean([F.softplus(C['margin']+out[lo,c]-out[hi,c]) for hi,lo,c,_,_ in t['rank']])
    neg=F.softplus(out[list(t['negative']),1]).mean() if t['negative'] else zero
    reg=(out-z).square().mean()
    parts=dict(positive=pos,competition=comp,rank=rank,negative=neg,regularizer=reg)
    return sum(C[k]*v for k,v in parts.items()),parts
