"""Inactive 12A objective. The evidence gate must pass before creating any trainable state."""
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from binding import anchor,PLAN,OUT,read,sha,require
from chair_b import loss
from evidence12 import eligible,CACHE


def check_evidence():
    gate=read(OUT/'qualification.json')
    train=gate['records']['11B']
    require(gate['cache_sha256']==sha(CACHE/'done.json') and
            eligible(train) and gate['result']['passed'],'Insufficient synthetic pairs')
    require(any(r['negative'] for r in train),'No verified synthetic negatives')
    require(not (OUT/'decision.json').exists(),'This experiment is closed')
    return train


def weights(groups,total):
    counts=Counter(groups)
    return [total/(len(counts)*counts[g]) for g in groups]


def corrected(z,x,frozen,delta):
    """Only one tanh. Addition to the pre-activation preserves the original correction bound."""
    old=z[:,1:2]
    q=old+torch.tanh(x@frozen+x[:,:512]@delta)
    q=torch.where((q-old).abs()>1,torch.nextafter(q.detach(),old),q)
    require(torch.isfinite(q).all().item() and (q-old).abs().max().item()<=1,'Bound')
    return torch.cat([z[:,:1],q,z[:,2:]],1)


def scene_term(y,rec):
    require(rec['role']=='train' and rec['i']<24,'Diagnostic training')
    negative={a['q'] for a in rec['negative']}
    ranks=[]
    for p in rec['pairs']:
        require(not p['blockers'] and p['gap']<PLAN['margin'] and p['q']!=p['whole']
                and not {p['q'],p['whole']}&negative,'Invalid pair')
        ranks.append(F.softplus(PLAN['margin']+y[p['q'],1]-y[p['whole'],1]))
    def mean(xs):
        return torch.stack(xs).mean() if xs else y[:,1].sum()*0
    return PLAN['synthetic_rank']*mean(ranks)+PLAN['synthetic_negative']*mean(
        [F.softplus(y[q,1]) for q in sorted(negative)])


def prepare(real,synthetic):
    """Inputs are cached (uid, group, z, x, mask) and (index, family, z, x, record)."""
    audited=check_evidence()
    original=anchor().w
    delta=nn.Parameter(torch.zeros((512,1),dtype=torch.float32))
    require([entry[-1] for entry in synthetic]==audited and
            all(index==r['i'] and family==r['family'] for index,family,_,_,r in synthetic),'Scene mismatch')
    from common_b import R,scope
    assigned={p['image_id']:p['group'] for p in scope()[0][:55]}
    masks=read(R/'masks.json')
    require(len(real)==len(assigned) and {u:g for u,g,*_ in real}==assigned and
            all(masks[u]==mask for u,_,_,_,mask in real),'Anchor mismatch')
    def objective():
        total=0.
        for synth,rows,coefficient in [(False,real,PLAN['real_weight']),(True,synthetic,PLAN['synthetic_weight'])]:
            for weight,(_,_,z,x,mask) in zip(weights([a[1] for a in rows],coefficient),rows,strict=True):
                y=corrected(z,x,original,delta)
                ref=corrected(z,x,original,torch.zeros_like(delta))
                term=scene_term(y,mask) if synth else loss(y,z,mask)[0]
                total=total+weight*(term+PLAN['distill_to_11b']*(y[:,1]-ref[:,1]).square().mean())
        return total
    initial=objective()
    gradient,=torch.autograd.grad(initial,delta)
    require(torch.isfinite(initial).item() and torch.isfinite(gradient).all().item(),'Numerical gate')
    return delta,objective
