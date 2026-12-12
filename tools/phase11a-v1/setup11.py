"""Immutable E22 input, group assignment and single experiment constants."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from furniture_bench.persistence import atomic_json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'data/open-images/experiments/phase11a-v1'
DATA=ROOT/'data/licensed-rooms/preparation/phase10e22-v1/prepared-v1/native-import.json'
PREP=ROOT/'data/open-images/preparation/phase10e1-v1'
DEV=ROOT/'data/open-images/experiments/phase10c8-ab-v2/A-control/evaluation/epoch-0'
CLASSES=['sofa','chair','table','bed','desk','cabinet','lamp']
SEED=11061
LIMIT=6656*2**20
CONFLICT='OpenImages:664453e01ba8fbb24713'
EXCLUDE={CONFLICT}|{'COCO:'+str(i) for i in (122414,120066,1965366,1617903,2132318)}
CONFIG=dict(seed=SEED,optimizer='AdamW',lr=.0001,betas=[.9,.999],eps=1e-8,weight_decay=.01,
            clip=1.,epochs=5,batch=4,update_limit=75,detector_limit=1,seconds=600,allocated=LIMIT,
            private_bytes=2**30,bound=.5,features=20,hidden=32,classes=CLASSES,precision='float32',
            positive=.25,rank=1.,competition=.5,negative=.5,regularizer=1.,rank_gap=.1,
            margin=.25,score=.15,nms=.5,floor=.001,cap=300,endpoint='epoch5',teacher_loss=False)
PINS={DATA:'4aa261d7cc018efd20cb79eecf98a334c462f09e2f00532b84945cedd170d9aa',
      PREP/'training-context.json':'0b04b67086e2256c89806cc0ce86f86517a3f8fd8fc30fbfba770569d353f9ed',
      PREP/'historical-evidence.json':'904f3a4397c0256f2b89b5489b135bbe84e785cd2f778abe41401347c2a388bf',
      DEV/'raw-complete.json':'481ae8d7485814c4086d90526b961524f5a4accb413e5619d53eff187ede7128',
      HERE.parent/'phase10c-v1/metric_cpu.py':'a6a1c8454efca6969620a06739ee0b72d50027a7986f43551917bb88a90e8460'}
sys.path.insert(0,str(HERE.parent/'phase10d-v1'))
from analyzeD import load_raw, predictions, envelope, quantiles, metric, digest, read, sha


def check(value,msg):
    if not value:
        raise ValueError(msg)


def usage():
    return sum(p.stat().st_blocks*512 for p in [RUN,*RUN.rglob('*')] if p.exists())


def emit(name,value):
    check(usage()+2*len(json.dumps(value))+16*2**20<2**30,'Storage bound')
    atomic_json(RUN/name,value,overwrite=False)


def inputs():
    for path,h in PINS.items():
        check(sha(path)==h,'Changed '+str(path))
    ctx=read(PREP/'training-context.json')
    dev=ctx['development']
    check(digest(dev)==ctx['development_rows_sha256'] and len(dev)==19,'Exposed panel drift')
    baseline=load_raw(DEV,dev)
    return ctx,dev,baseline


def baseline_gate(dev,raw):
    result=metric.evaluate([metric.scopes(r) for r in dev],predictions(raw,dev))
    check({k:v for k,v in result.items() if k not in ('categories','pr_curve')}==
          read(PREP/'historical-evidence.json')['models']['original']['headline'],'Baseline mismatch')
    return result


def dataset(ctx):
    rows=[]
    legacy={x['row']['image_id']:x for x in ctx['entries']}
    blocked={r[k] for r in ctx['development'] for k in ('image_id','sha256','identity_group','source_photo_id')}
    withheld=set()
    for p in read(DATA)['photos']:
        if not p['envelopes']:
            continue
        ident=p['image_id']
        keys={ident,p['photo']['image_sha256'],p['rights']['source_photo_id'],p['source_group'],*p['known_groups']}
        check(not p['blocked_group_overlap'] and not keys&blocked and not p['active']
              and set(p['coverage'].values())=={'unknown'},'Partition or completeness')
        check(p['prior_local_negative_evidence']==legacy.get(ident,{}).get('source_regions',[]),'Negative scope')
        p['legacy']=legacy.get(ident,{}).get('legacy_protected',[])
        p['targets']=[]
        p['dims']=[p['photo']['width'],p['photo']['height']]
        for e in p['envelopes']:
            for a in e['annotations']:
                check(not a['native_ignored'] and not a['active'] and not a['uncertain_part'],'Ambiguous target')
                conflict=any(r['reason']=='ignored or restricted native region' and
                    max(abs(x-y) for x,y in zip(a['box'],r['box_pixels']))<.01 for r in p['restricted'])
                if a['id']==CONFLICT:
                    from furniture_bench.geometry import iou
                    conflict=any(b['native_label']=='Desk' and iou(b['box'],a['box'])>.95 for b in p['context'])
                check(conflict==(a['id'] in EXCLUDE),'Restriction changed')
                if conflict:
                    withheld.add(a['id'])
                    continue
                p['targets'].append(dict(id=a['id'],label=a['suggested_category'],box=a['box'],
                    norm=[x/y for x,y in zip(a['box'],p['dims']*2)],mask=bool(a['native_annotation'].get('segmentation'))))
        check(p['targets'],'Empty photo')
        rows.append(p)
    check(withheld==EXCLUDE and len({p['image_id'] for p in rows})==len(rows)==68 and
          sum(len(p['restricted']) for p in rows)==186 and sum(len(p['prior_local_negative_evidence']) for p in rows)==41,
          'Cohort drift')
    return rows


def split(rows):
    groups=sorted({p['source_group'] for p in rows})
    check(len(groups)==65,'Group drift')
    def stats(sub):
        a=[g for p in sub for g in p['targets']]
        return dict(photos=len(sub),groups=len({p['source_group'] for p in sub}),boxes=len(a),
            masks=sum(g['mask'] for g in a),classes=dict(Counter(g['label'] for g in a)),
            negatives=sum(len(p['prior_local_negative_evidence']) for p in sub))
    full=stats(rows)
    check(full['classes']==dict(zip(CLASSES,[40,115,11,28,6,1,3])) and full['masks']==160,'Target drift')
    # First seeded 13-group draw satisfying label support alone. No predictions involved.
    rng=random.Random(SEED)
    for _ in range(10000):
        draw=set(rng.sample(groups,13))
        diag=[p for p in rows if p['source_group'] in draw]
        a=stats(diag)['classes']
        if (a.get('lamp')==1 and a.get('desk')==1 and not a.get('cabinet') and
            2<=a.get('table',0)<=3 and 4<=a.get('sofa',0)<=12 and
            15<=a.get('chair',0)<=30 and 3<=a.get('bed',0)<=9):
            break
    else:
        raise ValueError('No split')
    train=[p for p in rows if p['source_group'] not in draw]
    def identities(sub):
        return {k for p in sub for k in [*p['known_groups'],p['source_group'],p['rights']['source_photo_id'],
                                        p['photo']['image_sha256'],p['image_id']]}
    check(not identities(train)&identities(diag) and len(train)<=60,'Group overlap or budget')
    for p in rows:
        p['role']='diagnostic' if p['source_group'] in draw else 'train'
    index=[dict(photo=digest(p['image_id']),group=digest(p['source_group']),role=p['role'],
                targets=digest(p['targets']),restrictions=digest(p['restricted'])) for p in rows]
    return dict(config=CONFIG,parent_sha256=PINS[DATA],excluded=sorted(EXCLUDE),all=full,
                train=stats(train),diagnostic=stats(diag),membership=index)


if __name__=='__main__':
    ctx,dev,raw=inputs()
    info=split(dataset(ctx))
    if '--pin' in sys.argv:
        atomic_json(HERE/'protocol.json',info,overwrite=False)
    check(info==read(HERE/'protocol.json'),'Protocol drift')
    print({k:info[k] for k in ('train','diagnostic')})
    m=baseline_gate(dev,raw)
    print('Original',m['precision'],m['recall'],m['ap75'])
