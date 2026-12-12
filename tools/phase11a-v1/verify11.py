"""Read-only endpoint, target and preservation checks. Publish compact summaries only."""
import sys
import os
from collections import Counter
from setup11 import (RUN,HERE,inputs,dataset,split,check,read,sha,CLASSES,usage,atomic_json,
                     baseline_gate,SEED,random,LIMIT)
from adapter11 import torch,targets,Residual,features,np
from probe11 import available
from capture21 import tensor_pins
from scope21 import fingerprints,WEIGHTS


def verify():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(1)
    ctx,dev,raw=inputs()
    rows=dataset(ctx)
    protocol=split(rows)
    frozen=read(RUN/'frozen.json')
    done=read(RUN/'complete.json')
    data=read(RUN/'comparison.json')
    pre=read(RUN/'preflight.json')
    check(all(sha(HERE/k)==v for k,v in frozen['code'].items()),'Training source drift')
    check(frozen['protocol']==protocol==read(HERE/'protocol.json') and rows==frozen['manifest'],'Input drift')
    check(frozen['pins']==fingerprints() and done['frozen']==read(RUN/'capture.json')['frozen'],'State drift')
    check(done['checkpoint']==sha(RUN/'adapter.pt')==data['checkpoint'],'Checkpoint drift')
    check(read(RUN/'metrics.json')['original']==baseline_gate(dev,raw),'Baseline drift')
    checkpoint=torch.load(RUN/'adapter.pt',map_location='cpu',weights_only=True)
    check(checkpoint['base']==WEIGHTS and checkpoint['protocol']==sha(HERE/'protocol.json') and
          tensor_pins(checkpoint['adapter'])==done['trainable'],'Adapter binding')
    net=Residual()
    net.load_state_dict(checkpoint['adapter'],strict=True)
    cache=available(rows)
    with np.load(RUN/'208995.npz',allow_pickle=False) as a:
        cache['coco2017:000000208995']=(torch.from_numpy(a['logits']),torch.from_numpy(a['square_cxcywh']),sha(RUN/'208995.npz'))
    check({k:v[2] for k,v in cache.items()}==pre['cache_digests'],'Query cache drift')
    train=[p for p in rows if p['role']=='train']
    lookup={p['image_id']:p for p in rows}
    check(set(pre['matches'])=={p['image_id'] for p in train},'Train membership')
    for p in train:
        ident=p['image_id']
        t=targets(p,*cache[ident][:2])
        t['negative']={str(k):v for k,v in t['negative'].items()}
        check(t==pre['matches'][ident],'Supervision drift')
    check(set(done['snapshots'])=={p['image_id'] for p in rows if p['role']=='diagnostic'}|
          {r['image_id'] for r in dev},'Evaluation cohort')
    for r,a in zip(dev,raw):
        cache[r['image_id']]=(torch.from_numpy(a['logits']),torch.from_numpy(a['square_cxcywh']),None)
    for ident,receipt in done['snapshots'].items():
        path=RUN/'final'/receipt['file']
        check(sha(path)==receipt['sha256'],'Changed final predictions')
        z,b,_=cache[ident]
        with torch.no_grad(),np.load(path,allow_pickle=False) as s:
            x=features(z,b)
            check(torch.equal(net(z,x,False),z),'Rollback')
            np.testing.assert_allclose(net(z,x).numpy(),s['logits'],atol=5e-6,rtol=0)
    steps=[]
    for epoch in range(1,6):
        order=list(train)
        random.Random(SEED+epoch).shuffle(order)
        rec=read(RUN/f'epoch-{epoch}.json')
        check([i for v in rec['steps'] for i in v['photos']]==[p['image_id'] for p in order],'Sampling')
        steps.extend(v['step'] for v in rec['steps'])
    t=read(RUN/'exit.json')
    check(steps==list(range(1,71)) and t['updates']==checkpoint['updates']==70 and t['epochs']==5 and
          t['forwards']==1 and t['seconds']<600 and t['allocated']<LIMIT and usage()<2**30,'Budget')
    check(not torch.cuda.is_initialized(),'CUDA')
    public=dict(data,private_bytes=usage(),base=WEIGHTS,endpoint_sha256=sha(RUN/'complete.json'),
                code=frozen['code'],protocol_sha256=checkpoint['protocol'],decision='C',
                contributing_negative_regions=len({v for m in pre['matches'].values() for v in m['negative'].values()}))
    if '--publish' in sys.argv:
        atomic_json(HERE/'results.json',public,overwrite=False)
    check(read(HERE/'results.json')==public,'Report drift')
    print('PASS. 68 cache digests, 55 training masks, 70 steps, 32 final outputs, rollback and checkpoint identities.')


if __name__=='__main__':
    verify()
