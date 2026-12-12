"""Offline endpoint-only replay. Persist raw quality arrays before CPU measurement."""
import numpy as np
import torch
from quality_d import DIR,OUT,PREVIOUS,CFG,Quality,inputs,sha,read,write,require,allocated
from targets_d import extract,baseline
from evidence_c import R,anchor,snapshot,scope,references,from_square,cxcywh_to_xyxy
from evidence12 import sample,CACHE as OLD
from qualify_b import load_cache,CACHE
from furniture_bench.persistence import atomic_write


def endpoint():
    done=read(OUT/'complete.json')
    path=OUT/'quality.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    intent=read(OUT/'intent.json')
    require(done['checkpoint']==sha(path) and ck['config']==CFG==intent['plan'] and
            intent['code']==sha(DIR/'train_d.py') and intent['gate']==sha(OUT/'gate.json')==ck['gate']
            and ck['epoch']==5 and ck['updates']==done['updates']==70,'Fixed endpoint')
    gate=read(OUT/'gate.json')
    require(all(gate[k]==v for k,v in baseline().items()) and
            all(sha(DIR/k)==v for k,v in gate['code'].items()),'Inputs changed')
    net=Quality()
    net.load_state_dict(ck['head'],strict=True)
    return net.eval().requires_grad_(False)


def winner(y):
    scores,labels=y.sigmoid().max(1)
    return scores.numpy(),labels.numpy()


def cohorts():
    order,dev,raw=scope()
    done=read(R/'complete.json')
    refs=references(order,dev,raw)
    for i,p in enumerate(order[55:]):
        uid=p['image_id']
        rec=done['receipts'][uid]
        z,b,_=refs[uid]
        s=snapshot(done,uid)
        y=torch.from_numpy(s['logits'])
        with np.load(R/rec['file'],allow_pickle=False) as f:
            require(rec['image_id']==uid and rec['role']==p['role'] and sha(R/rec['file'])==rec['sha256']
                    and np.array_equal(f['query'],np.arange(3600)) and np.array_equal(f['square_cxcywh'],b.numpy()),
                    'Real feature binding')
            visual=f['visual']
        if i<13:
            boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).numpy().astype(float)
            yield 'diagnostic',p,z,y,boxes,winner(z),winner(y),visual
        else:
            a=raw[i-13]
            yield 'exposed',dev[i-13],z,y,a['boxes'],(a['scores'],a['labels']),(s['scores'],s['labels']),visual
    frozen=anchor()
    for name,first,last,folder,loader in [('12A',24,32,OLD,sample),('12B',48,64,CACHE,load_cache)]:
        for i in range(first,last):
            z,_,y,boxes=loader(i,frozen)
            scene=folder.parent/(f'room{i:02}' if name=='12A' else f'rooms/{i:02}')/'scene.json'
            with np.load(folder/f'{i:02}.npz',allow_pickle=False) as f:
                yield name,read(scene),z,y,np.asarray(boxes),winner(z),winner(y),f['visual']


@torch.no_grad()
def replay():
    torch.set_num_threads(1)
    net=endpoint()
    results={}
    items=[]
    with np.load(OUT/'train.npz',allow_pickle=False) as f:
        results['train']=net(torch.from_numpy(f['x'])).numpy()
    for i,(key,p,z,y,boxes,orig,base,visual) in enumerate(cohorts()):
        q=net(inputs(visual,boxes,z,base[0])).numpy()
        require(q.shape==(3600,) and ((0<=q)&(q<=1)).all(),'Invalid head output')
        results[f'{key}_{i}']=q
        if key=='diagnostic':
            items.extend(extract(p,boxes,z,y,'diagnostic'))
    require(len(items)==33 and len(results)==57 and allocated()+8*2**20<CFG['max_private_bytes'],'Replay scope')
    def validate(path):
        with np.load(path,allow_pickle=False) as f:
            require(set(f.files)==set(results) and all(np.array_equal(v,f[k]) for k,v in results.items()),'Replay')
    path=OUT/'qualities.npz'
    atomic_write(path,lambda f:np.savez(f,**results),validator=validate,overwrite=False)
    write(OUT/'diagnostic.json',items)
    write(OUT/'replay.json',dict(model=sha(OUT/'quality.pt'),predictions=sha(path),
          diagnostic=sha(OUT/'diagnostic.json'),code=sha(DIR/'replay_d.py')))
    from targets_d import summary
    print(summary(items))


if __name__=='__main__':
    replay()
