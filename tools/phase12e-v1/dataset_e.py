"""Create spatial rows using only the sealed 12D optimization partition."""
import os
import numpy as np
import torch
from spatial_e import HERE,PLAN,NAMES,check,spatial
from verify_e import PRIVATE,verify,R,snapshot,digest,read,sha
from quality_d import write
from evidence_c import scope,from_square,cxcywh_to_xyxy
from furniture_bench.persistence import atomic_write

OUT=PRIVATE.parent/PLAN['phase']


def budget():
    used=sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')] if p.exists())
    check(used+8*2**20<PLAN['max_private_bytes'],'Private output budget')
    return used


def build():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not OUT.exists(),'Exclusive CPU preparation')
    receipt=verify()
    done=read(R/'complete.json')
    with np.load(PRIVATE/'train.npz',allow_pickle=False) as batch:
        keys=batch['keys']
        individual=batch['x']
    context=np.empty((len(keys),len(NAMES)))
    counts=np.zeros(len(keys),int)
    for p in scope()[0][:55]:
        uid=p['image_id']
        loc=np.flatnonzero(keys[:,1]==digest(uid)[:16])
        if not len(loc):
            continue
        rec=done['receipts'][uid]
        check(p['role']==rec['role']=='train' and np.all(keys[loc,0]==digest(p['group'])[:16])
              and sha(R/rec['file'])==rec['sha256'],'Training identity')
        with np.load(R/rec['file'],allow_pickle=False) as f:
            check(np.array_equal(f['query'],np.arange(3600)),'Raw order')
            b=from_square(cxcywh_to_xyxy(torch.from_numpy(f['square_cxcywh'])),*p['dims']).clamp(0,1).numpy()
        saved=snapshot(done,uid)
        q=keys[loc,3].astype(int)
        check(np.array_equal(b[q],individual[loc,512:516]) and
              np.array_equal(saved['scores'][q],individual[loc,-1]) and np.all(saved['labels'][q]<2),
              'Mismatch with 12D query')
        context[loc]=spatial(b,saved['scores'],saved['labels'],q)
        counts[loc]+=1
    check(np.all(counts==1) and np.isfinite(context).all() and not torch.cuda.is_initialized(),'Row coverage')
    OUT.mkdir()
    budget()
    def validate(path):
        with np.load(path,allow_pickle=False) as f:
            check(np.array_equal(f['keys'],keys) and np.array_equal(f['context'],context),'Save drift')
    atomic_write(OUT/'context.npz',lambda f:np.savez(f,keys=keys,context=context),validator=validate,overwrite=False)
    write(OUT/'preflight.json',dict(verified=receipt,context=sha(OUT/'context.npz'),features=NAMES,
        empty=int(context[:,0].sum()),no_same=int(context[:,1].sum()),pins={k:sha(HERE/k) for k in
        ['plan.json','verify_e.py','spatial_e.py','dataset_e.py']}))
    print('Bound',context.shape,'empty',context[:,0].sum(),'no_same',context[:,1].sum(),budget())


def load():
    data=read(OUT/'preflight.json')
    check(all(sha(HERE/k)==v for k,v in data['pins'].items()) and data['context']==sha(OUT/'context.npz')
          and sha(PRIVATE/'train.npz')==data['verified']['tensors'],'Preflight seal')
    with np.load(PRIVATE/'train.npz',allow_pickle=False) as f, np.load(OUT/'context.npz',allow_pickle=False) as z:
        check(np.array_equal(f['keys'],z['keys']) and f['x'].shape==(164,526) and
              data['features']==list(NAMES),'Joined rows')
        return np.column_stack((f['x'],z['context'])),f['y'],f['keys']


if __name__=='__main__':
    build()
