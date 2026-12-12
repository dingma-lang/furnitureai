"""Existing CPU records only. Never load a detector, run a forward or open a photograph."""
import os
from pathlib import Path
import numpy as np
import torch
from policy_f import CLASSES, read, sha, require, write, OUT as F, DIR as FCODE, PLAN as FP
from prepare_f import partitions, history, verify_lock, cached, R, C, E, replay, digest
from geometry_f import map_boxes

DIR=Path(__file__).resolve().parent
PLAN=read(DIR/'plan.json')
OUT=F.parent/PLAN['phase']
CUT=PLAN['score']


def seals():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
            and os.environ.get('HF_HUB_OFFLINE')=='1','Use offline CPU mode')
    verify_lock()
    baseline=read(F/'baseline.json')
    require(history()==baseline['prior'],'Historical data or weights changed')
    require(sha(F/'pilot-report.json')==sha(FCODE/'pilot.json')==PLAN['pilot_sha256'],'12F report')
    r=read(F/'pilot-report.json')
    require(r['lock']==sha(F/'lock.json') and r['baseline']==sha(F/'baseline.json')
            and r['manifest']==sha(F/'pilot-inputs.json') and r['receipt']==sha(F/'pilot/done.json')
            and r['train']['details_sha256']==sha(F/'train-provenance.json')
            and not r['gate']['passed'],'12F records')
    require([C[k] for k in ('score','nms','floor','limit','bound')]==
            [PLAN[k] for k in ('score','nms','floor','cap','bound')]==[.15,.5,.001,300,1.],
            'Operating protocol')
    require(CLASSES==['sofa','chair','table','bed','desk','cabinet','lamp'],'Taxonomy')
    return dict(baseline=r['baseline'],pilot=sha(FCODE/'pilot.json'),model=FP['base'],adapter=FP['adapter'],
                complete=sha(R/'complete.json'),split=C['split_sha256'],prior=digest(baseline['prior']))


def control():
    result=replay()
    require(result==read(E/'recall.json')==read(F/'baseline.json')['replay'],'Control drift')
    return result['arms']['11B']['fixed']


def arrays(b,z,y):
    require(z.shape==y.shape==(3600,7) and b.shape==(3600,4)
            and np.isfinite(z).all() and np.isfinite(y).all(),'Query schema')
    others=[0,2,3,4,5,6]
    require(np.array_equal(z[:,others],y[:,others]) and np.max(np.abs(y[:,1]-z[:,1]))<=PLAN['bound'],
            'Frozen logits')
    return dict(box=b,original=torch.from_numpy(z).sigmoid().numpy(),adapted=torch.from_numpy(y).sigmoid().numpy(),
                logits=z,adjusted=y,interior=np.ones(len(b),bool))


def full_frame(p,raw=None):
    b,saved,old=cached(p,raw)
    receipt=read(R/'complete.json')['receipts'][p['image_id']]
    with np.load(R/receipt['file'],allow_pickle=False) as f:
        v=arrays(b,f['logits'],saved['logits'])
    for name,(scores,labels) in [('original',old),('adapted',(saved['scores'],saved['labels']))]:
        m=v[name]
        require(np.array_equal(m.argmax(1),labels) and np.max(np.abs(scores-m.max(1)))<=2e-7
                and np.array_equal(m.max(1)>=CUT,scores>=CUT),'Recorded category or score mismatch')
        # Never splice a recorded GPU maximum into CPU sigmoid values. The last
        # bit can differ even for tied logits. Preserve the two arrays separately.
        v[name+'_recorded']=(scores,labels)
    return v


def crops():
    info=read(F/'pilot-inputs.json')
    done=read(F/'pilot/done.json')
    recs=done['receipts']
    private=read(F/'train-provenance.json')
    require(done['inputs']==sha(F/'pilot-inputs.json') and len(info['photos'])==len(private)==20
            and len(recs)==info['views']==60,'Crop ledger')
    index={}
    i=0
    for p,merged in zip(info['photos'],private,strict=True):
        uid=p['image_id']
        require(uid==merged['uid'] and p['role']=='train' and len(p['views'])==3 and uid not in index,
                'Crop scope')
        index[uid]=(p,recs[i:i+3],merged['kept'])
        i+=3
    return index


def views(p,record):
    item,receipts,_=record
    require(all(p[k]==item[k] for k in ('image_id','sha256','dims','group','role')),'Crop identity')
    result=[]
    for j,(view,r) in enumerate(zip(item['views'],receipts,strict=True)):
        cut=view['crop']
        path=F/'pilot'/f"{r['index']:03}.npz"
        require(r['view']==j and r['crop']==cut and p['sha256']==r['photo']
                and sha(path)==r['cache'],'Crop content')
        with np.load(path,allow_pickle=False) as f:
            b,valid,edge=map_boxes(f['square_cxcywh'],cut,p['dims'])
            require(np.array_equal(f['query'],np.arange(3600)) and np.array_equal(f['boxes'],b)
                    and np.array_equal(f['valid'],valid) and np.array_equal(f['edge'],edge),'Crop alignment')
            v=arrays(b,f['logits'],f['adapted'])
            require(np.array_equal(v['adapted'],f['scores']),'Crop prediction drift')
        side=max(cut[2]-cut[0],cut[3]-cut[1])
        v['interior']=valid & (edge>max(FP['merge']['edge_pixels'],FP['merge']['edge_fraction']*side))
        result.append(v)
    return result


def training():
    parts,_=partitions()
    train=parts['train']
    ids={p['image_id'] for p in train}
    groups={p['group'] for p in train}
    require(len(train)==len(ids)==55 and len(groups)==52
            and sum(len(p['targets']) for p in train)==158
            and ids==set(read(R/'masks.json')),'Training identity')
    require(not groups & {p['group'] for role in ('diagnostic','exposed') for p in parts[role]},
            'Group overlap')
    ledger=crops()
    require(set(ledger)<=ids,'Non-training crop records')
    for p in train:
        r=ledger.get(p['image_id'])
        yield p,full_frame(p),views(p,r) if r else [],r[2] if r else None
