"""Read-only bindings to 11A and exclusive private 11B publication."""
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
A=HERE.parent/'phase11a-v1'
sys.path.insert(0,str(A))
from setup11 import (CLASSES,ROOT,RUN as PRIOR,PREP,check,read,sha,digest,inputs,dataset,split,
                     baseline_gate,atomic_json,predictions,metric,quantiles)

INTERRUPTED=PRIOR.parent/'phase11b-v1'
RECOVERY=PRIOR.parent/'phase11b-recovery-v1'
RUN=RECOVERY if os.environ.get('FURNITURE_11B_RECOVERY')=='1' else INTERRUPTED
C=read(HERE/'config.json')
OTHER=[0,2,3,4,5,6]


def usage():
    return sum(p.stat().st_blocks*512 for folder in (INTERRUPTED,RECOVERY)
               for p in [folder,*folder.rglob('*')] if p.exists())


def emit(name,value):
    check(usage()+len(json.dumps(value))*3+16*2**20<C['max_storage'],'Storage boundary')
    atomic_json(RUN/name,value,overwrite=False)


def scope():
    check(sha(A/'protocol.json')==C['split_sha256'] and
          sha(PRIOR/'preflight.json')=='5b18d9ab2c02430ceee7b9d7ac061d49dc10b248cf19d8434dbe3c55c06fe4ae' and
          sha(PRIOR/'complete.json')=='93d3edc86b4129a6e7bcf8dfb92bdc071aef2dfaab844b12b97483ffb3b7302f' and
          sha(PRIOR/'adapter.pt')=='6ac4083887b4dcd136961a8976a53b0aec27a8ba20d7892a9b102fbe20fdcdd5','11A drift')
    ctx,dev,raw=inputs()
    rows=dataset(ctx)
    check(split(rows)==read(A/'protocol.json'),'Partition drift')
    check(C['original_prompts']==['a photo of a '+c for c in CLASSES] and CLASSES[1]=='chair','Prompt order')
    for p in rows:
        p.update(group=p['source_group'],sha256=p['photo']['image_sha256'])
    # Exposed development remains output-only. Supervision is not attached to feature generation.
    panel=[dict(image_id=r['image_id'],role='panel',group=r['identity_group'],sha256=r['sha256'],
                dims=[r['width'],r['height']],path=r['path']) for r in dev]
    order=[p for role in ('train','diagnostic') for p in rows if p['role']==role]+panel
    check(len({p['image_id'] for p in order})==len({p['sha256'] for p in order})==len(order)==87,'Image overlap')
    check(all(sha(ROOT/p['path'])==p['sha256'] for p in order),'Image digest')
    return order,dev,raw


def sidecar(rec):
    import numpy as np
    path=RUN/rec['file']
    check(sha(path)==rec['sha256'],'Semantic cache drift')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def summary_split():
    return {k:read(A/'protocol.json')[k] for k in ('all','train','diagnostic')}
