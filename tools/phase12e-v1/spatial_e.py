"""Annotation-free spatial features from a single image's pre-NMS votes."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
NAMES=('no_neighbor','no_same','same_vote_share','same_iou','rival_iou','top_same_iou',
       'center_offset','center_spread','width_agreement','height_agreement','log_area_delta',
       'self_contained','neighbor_contained','boundary_error','local_score_mean','local_score_sd')


def check(condition,msg):
    if not condition:
        raise ValueError(msg)


def intersection(box,other):
    size=np.minimum(box[2:],other[:,2:])-np.maximum(box[:2],other[:,:2])
    return size.clip(min=0).prod(axis=1)


def diverse(order,boxes,area):
    """A dense near-duplicate cluster gets one representative per vote type."""
    out=[]
    while order.size:
        best=order[0]
        out.append(best)
        if len(out)==PLAN['max_per_vote']:
            break
        rest=order[1:]
        inter=intersection(boxes[best],boxes[rest])
        order=rest[inter/(area[best]+area[rest]-inter)<PLAN['near_duplicate_iou']]
    return np.asarray(out,dtype=int)


def spatial(boxes,scores,labels,indices):
    b=np.asarray(boxes,dtype=np.float64)
    s=np.asarray(scores,dtype=np.float64)
    c=np.asarray(labels)
    ids=np.asarray(indices,dtype=int)
    check(b.shape==(len(s),4) and s.shape==c.shape==(len(b),)
          and np.all((0<=b)&(b<=1)) and np.all((0<=s)&(s<=1))
          and np.all((0<=c)&(c<7)) and np.all((0<=ids)&(ids<len(s))),'Raw prediction schema')
    dims=b[:,2:]-b[:,:2]
    centers=(b[:,:2]+b[:,2:])/2
    area=dims.clip(min=0).prod(axis=1)
    order=np.argsort(-s,kind='stable')
    feat=np.zeros((len(ids),len(NAMES)))
    for row,i in enumerate(ids):
        if area[i]<=0:
            feat[row,:2]=1
            continue
        inter=intersection(b[i],b)
        iou=inter/(area[i]+area-inter)
        iou[i]=0
        pool=order[iou[order]>=PLAN['neighbor_iou']]
        if not pool.size:
            feat[row,:2]=1
            continue
        same=diverse(pool[c[pool]==c[i]],b,area)
        rival=diverse(pool[c[pool]!=c[i]],b,area)
        both=np.concatenate((same,rival))
        w=np.sqrt(s[both]+1e-12)
        n=len(same)
        r=feat[row]
        r[1]=not n
        r[2]=w[:n].sum()/w.sum()
        if len(rival):
            r[4]=np.average(iou[rival],weights=w[n:])
        r[14:]=[s[both].mean(),s[both].std()]
        if not n:
            continue
        u=w[:n]/w[:n].sum()
        r[3]=u@iou[same]
        r[5]=iou[same[0]]
        offset=(centers[same]-centers[i])/dims[i]
        r[6]=np.linalg.norm(u@offset)
        r[7]=np.sqrt(u@np.square(offset-u@offset).sum(axis=1))
        r[8:10]=u@(np.minimum(dims[same],dims[i])/np.maximum(dims[same],dims[i]))
        r[10]=u@np.abs(np.log(area[same]/area[i]))
        r[11]=u@inter[same]/area[i]
        r[12]=u@(inter[same]/area[same])
        r[13]=np.mean(abs(u@b[same]-b[i])/np.tile(dims[i],2))
    check(np.isfinite(feat).all(),'Nonfinite context')
    return feat
