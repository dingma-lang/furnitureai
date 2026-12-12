"""Independent FP32 localization head. Inputs come exclusively from frozen predictions."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common12b import read, require, sha, write, OUT as PREVIOUS
from binding import C
from common_b import metric, CLASSES

DIR=Path(__file__).resolve().parent
CFG=read(DIR/'config.json')
OUT=PREVIOUS.parent/CFG['name']
require([CFG[k] for k in ('floor','score','nms','cap')]==[C[k] for k in ('floor','score','nms','limit')]
        and CLASSES[:2]==['sofa','chair'],'Scoring configuration')


def allocated():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')] if p.exists())


class Quality(nn.Linear):
    def __init__(self):
        super().__init__(526,1,dtype=torch.float32)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self,x):
        return super().forward(x).flatten().sigmoid()


def inputs(visual,boxes,z,confidence):
    v,b,l,s=[torch.as_tensor(x,dtype=torch.float32).detach() for x in (visual,boxes,z,confidence)]
    x=torch.cat([16*v,b,b[:,2:]-b[:,:2],(l/6).tanh(),s[:,None]],1)
    require(x.shape==(len(b),526) and torch.isfinite(x).all().item() and not x.requires_grad,'Feature schema')
    return x


def adjust(scores,labels,quality=None):
    s=np.asarray(scores,dtype=float)
    if quality is None:
        return s.copy()
    q=np.asarray(quality,dtype=float)
    require(s.shape==q.shape==np.shape(labels) and np.all((q>=0)&(q<=1)),'Quality range')
    return np.where(np.isin(labels,[0,1]),np.minimum(1.,s*(.75+.5*q)),s)


def post(boxes,scores,labels,quality=None):
    values=adjust(scores,labels,quality)
    # Keep raw low scores until after reweighting. Never take argmax again.
    return metric.nms([dict(q=int(i),label=CLASSES[labels[i]],box=boxes[i].tolist(),score=float(values[i]))
                       for i in np.flatnonzero(values>=CFG['floor']) if metric.area(boxes[i])>0],
                      CFG['nms'],CFG['cap'])
