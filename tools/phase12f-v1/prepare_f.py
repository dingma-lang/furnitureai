"""Seal the configuration before replaying the exposed control. Select only from full-image votes."""
import numpy as np
import torch
from policy_f import OUT,DIR,PLAN,CUT,read,require,sha,write,select,D
from geometry_f import load_photo
from binding import anchor,R,C
from common_b import digest,ROOT,A
from setup11 import inputs,dataset,split
from chair_b import from_square,cxcywh_to_xyxy,features,checked
from evaluate_b import snapshot
from reconcile_e import replay
from verify_e import seals
from scope21 import fingerprints

E=DIR.parent/'phase12e-v1'


def budget():
    n=sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')] if p.exists())
    require(n+32*2**20<PLAN['max_bytes'],'Private allocation ceiling')
    return n


def fingerprint():
    files={p.name:sha(p) for p in sorted(DIR.glob('*.py')) if not p.name.startswith('test_')}
    return dict(model_record=sha(R/'model.json'),plan=sha(DIR/'plan.json'),files=files,adapter_config=sha(A.parent/'phase11b-v1/config.json'),
                adapter=sha(R/'adapter.pt'),original=PLAN['base'],split=sha(A/'protocol.json'),
                recall=sha(E/'recall.json'))


def history():
    require(fingerprints()==read(R/"model.json")["pins"],"Model and processor mismatch")
    previous=read(E/'assessment.json')
    seal=seals()
    prior=D.parent/'phase12e-v1'
    require(all(previous['preflight']['verified'][k]==v for k,v in seal.items()) and
            previous['oof']==sha(prior/'oof.json') and previous['intent']==sha(prior/'cv-intent.json')
            and previous['preflight']==read(prior/'preflight.json') and
            previous['preflight']['context']==sha(prior/'context.npz'),'Prior integrity')
    return seal


def partitions():
    ctx,dev,raw=inputs()
    rows=dataset(ctx)
    require(split(rows)==read(A/'protocol.json'),'Partition')
    result={}
    for role in ('train','diagnostic'):
        result[role]=[dict(p,group=p['source_group'],sha256=p['photo']['image_sha256'])
                      for p in rows if p['role']==role]
    result['exposed']=[dict(p,group=p['identity_group'],dims=[p['width'],p['height']],role='panel') for p in dev]
    return result,raw


def cached(p,raw=None):
    done=read(R/'complete.json')
    uid=p['image_id']
    rec=done['receipts'][uid]
    require(rec['role']==p['role'] and rec['image_id']==uid and sha(R/rec['file'])==rec['sha256'],'Full cache')
    saved=snapshot(done,uid)
    with np.load(R/rec['file'],allow_pickle=False) as f:
        require(np.array_equal(f['query'],np.arange(3600)),'Full query order')
        z=torch.from_numpy(f['logits'])
        b=torch.from_numpy(f['square_cxcywh'])
        x=features(z,torch.from_numpy(f['aliases']),torch.from_numpy(f['visual']))
    require(rec['max_error']==0 and (checked(anchor(),z,x)-torch.from_numpy(saved['logits'])).abs().max()<=5e-6,
            'Adapter replay')
    boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).numpy().astype(float)
    scores,labels=z.sigmoid().max(1)
    if raw is not None:
        require(np.allclose(raw['boxes'],boxes,atol=1e-6,rtol=0) and np.array_equal(raw['logits'],z.numpy()),'Panel alignment')
        return raw['boxes'],saved,(raw['scores'],raw['labels'])
    return boxes,saved,(scores.numpy(),labels.numpy())


def manifest(role,rows,raw):
    candidates=[]
    for i,p in enumerate(rows):
        boxes,saved,_=cached(p,raw[i] if role=='exposed' else None)
        views=select(p['dims'],boxes,saved)
        # Label count can affect whether an optimization photograph is used, never its crops.
        item={k:p[k] for k in ('image_id','group','sha256','path','dims')}
        item.update(views=views,role=role,index=i)
        if role=='train':
            priority=(min(6,len(p['targets'])),sum(v['weak_uncovered'] for v in views),len(views),
                      sum(v['priority'] for v in views),digest(p['image_id']))
            if views:
                candidates.append((priority,item))
        else:
            candidates.append((i,item))
    chosen=[]
    for _,item in sorted(candidates,reverse=role=='train'):
        if any(x['group']==item['group'] for x in chosen):
            require(role=='train','Nontraining group drift')
            continue
        chosen.append(item)
        if len(chosen)==PLAN['photos'][role]:
            break
    require(len(chosen)==PLAN['photos'][role],'Photo count')
    for p in chosen:
        path=(ROOT/p['path']).resolve()
        require(path.is_relative_to(ROOT/'data'),'Photo path')
        load_photo(path,p['sha256'],p['dims'])
    return chosen


def verify_lock():
    require(read(OUT/'lock.json')==fingerprint() and
            sha(OUT/'lock.json')==read(OUT/'baseline.json')['lock'],'Policy drift')


def stage(name):
    require(name in ('pilot','final'),'Stage')
    if name=='final':
        verify_lock()
        require(read(OUT/'pilot-report.json')['gate']['passed'],'Closed gate')
    else:
        require(not OUT.exists() and sha(R/'adapter.pt')==PLAN['adapter'] and C['base_sha256']==PLAN['base']
                and [C[k] for k in ('score','nms','floor','limit')]==[CUT,PLAN['nms'],PLAN['floor'],PLAN['cap']],
                'Exclusive stage and frozen model')
        OUT.mkdir()
        write(OUT/'lock.json',fingerprint())
        prior=history()
        control=replay()
        require(control==read(E/'recall.json'),'Historical controls')
        write(OUT/'baseline.json',dict(lock=sha(OUT/'lock.json'),prior=prior,replay=control))
        print('Reproduced',control['arms']['11B']['fixed'],flush=True)
    verify_lock()
    parts,raw=partitions()
    items=[]
    for role in (['train'] if name=='pilot' else ['diagnostic','exposed']):
        items+=manifest(role,parts[role],raw)
    require(len({p['group'] for p in items})==len({p['sha256'] for p in items})==len(items),'Duplicate')
    budget()
    count=sum(len(p['views']) for p in items)
    require(count<=(60 if name=='pilot' else 96),'View limit')
    write(OUT/(name+'-inputs.json'),dict(name=name,photos=items,views=count,baseline=sha(OUT/'baseline.json'),
          pilot=sha(OUT/'pilot-report.json') if name=='final' else None))
    print(name,len(items),count,'crops',flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    stage(sys.argv[1])
