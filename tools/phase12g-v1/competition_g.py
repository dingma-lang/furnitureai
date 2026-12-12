"""Bounded CPU comparison. The pilot receipt is written before any conditional evaluation."""
from collections import Counter,defaultdict
import json
import numpy as np
import torch
from cache_g import (DIR,OUT,PLAN,CUT,sha,read,write,require,full_frame,partitions,seals)
from audit_g import code,evidence,short
from policy_g import alternatives
from report_f import scoped
from outcomes_f import _known,_details,_headline,_changes,_deltas
from measure_d import annotation
from quality_d import post,OUT as QUALITY
from policy_f import metric


def lock():
    return {**code(),**{name:sha(DIR/name) for name in ('policy_g.py','competition_g.py','assessment.json')},
            'conflict':sha(DIR.parent/'phase12f-v1/policy_f.py')}


def used():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')])


def save_private(name,value):
    require(used()+len(json.dumps(value))*4+1024**2<PLAN['max_private_bytes'],'Storage stop')
    write(OUT/name,value)


def gate(summary):
    rule=PLAN['conditional_gate']
    a,b=summary['11B'],summary['12G']
    delta=summary['changes']
    groups=[g for g,d in summary['groups'].items() if d['new']]
    checks=dict(groups=len(groups)>=rule['min_groups'],retained=len(delta['lost_objects'])<=rule['max_lost'],
                count=b['detections']<=a['detections']*(1+rule['max_output_growth']),
                negatives=summary['negative_scope']['new']<=rule['max_new_scoped_negative'],
                duplicate=summary['known_duplicate_risks']<=rule['max_new_known_duplicates'])
    return dict(passed=all(checks.values()),checks=checks,recovered_groups=sorted(groups))


def compare(role,parts,raw):
    exposed=role=='exposed'
    predictions={k:{} for k in (['11B','12G'] if role=='train' else ['original','11B','12D','12G'])}
    frames=[]
    logs=[]
    reject=Counter()
    scopes=Counter(entries=0,before=0,after=0,new=0)
    groups=defaultdict(set)
    for i,p in enumerate(parts[role]):
        uid=p['image_id']
        v=full_frame(p,raw[i] if exposed else None)
        boxes=v['box']
        recorded=v['adapted_recorded']
        a,b,events=alternatives(boxes,v['adjusted'],v['adapted'],recorded)
        predictions['11B'][uid]=a
        predictions['12G'][uid]=b
        logs.append(dict(photo=short(uid),events=events))
        reject.update(e['reason'] for e in events)
        if role=='train':
            before,after=scoped(p,a),scoped(p,b)
            scopes.update(entries=len(p['prior_local_negative_evidence']),before=len(before),
                          after=len(after),new=len(after-before))
        else:
            predictions['original'][uid]=post(boxes,*v['original_recorded'])
            with np.load(QUALITY/'qualities.npz',allow_pickle=False) as f:
                qualities=f[role+'_'+str(i+(13 if exposed else 0))]
            predictions['12D'][uid]=post(boxes,*recorded,qualities)
        row=annotation('exposed' if exposed else 'diagnostic',p)
        groups[row['group']].add(uid)
        frames.append(row)
    known=_known(frames)
    details={k:_details(frames,ps,known) for k,ps in predictions.items()}
    out={k:_headline(frames,ps,details[k],known,exposed) for k,ps in predictions.items()}
    a,b=details['11B'],details['12G']
    # Include a competing label on a previously matched object as a risk even
    # if its label cannot be scored against the available annotation scope.
    risks=[]
    for uid,c,q in sorted(b['active']-a['active']):
        item=next(d for d in predictions['12G'][uid] if d['q']==q)
        labels=[k[1] for k in a['hits'] if k[0]==uid and metric.iou(item['box'],known[k]['box'])>=.5]
        if labels:
            risks.append(dict(photo=short(uid),query=q,proposed=c,known=labels))
    out.update(changes=_changes(a,b,exposed),candidates=dict(reject),negative_scope=dict(scopes),
               known_duplicate_risks=len(risks),risks=risks,
               groups={g:_deltas(a,b,ids,exposed) for g,ids in sorted(groups.items())})
    if role=='train':
        out['gate']=gate(out)
        require(out['11B']['hits50']==136 and out['11B']['hits75']==107 and
                out['11B']['unscored']==530 and scopes['entries']==30,'Base disagreement')
    else:
        reference=read(DIR.parent/'phase12d-v1/results.json')['comparisons'][role]
        fields=('precision','recall','tp','fp','fn','ap50','ap75','categories') if exposed else ('hits50','hits75')
        require(all(out[k][field]==reference[k][field] for k in ('original','11B','12D') for field in fields),
                'Baseline drift')
    save_private(role+'-decisions.json',logs)
    out['decisions']=sha(OUT/(role+'-decisions.json'))
    return out


def run():
    torch.set_num_threads(1)
    audit=read(DIR/'assessment.json')
    require(code()==audit['code'] and audit['before']==seals() and
            audit['private']==sha(OUT/'photos.json') and audit['inventory']==sha(DIR/'inventory.json')
            and audit['evidence']==evidence(read(OUT/'photos.json')) and audit['evidence']['eligible'],
            'Insufficient evidence or stale audit')
    save_private('intent.json',lock())
    parts,raw=partitions()
    pilot=compare('train',parts,raw)
    save_private('pilot.json',pilot)
    result=dict(train=pilot,lock=sha(OUT/'intent.json'),code=lock(),pilot=sha(OUT/'pilot.json'))
    print(pilot['gate'],pilot['candidates'],pilot['changes'],flush=True)
    if pilot['gate']['passed']:
        require(lock()==read(OUT/'intent.json') and gate(read(OUT/'pilot.json'))['passed'],'Closed gate')
        for role in ('diagnostic','exposed'):
            result[role]=compare(role,parts,raw)
    require(read(OUT/'intent.json')==lock() and seals()==audit['before'],'Post-run integrity')
    result['allocated_bytes']=used()
    require(used()<=PLAN['max_private_bytes'],'Budget')
    write(DIR/'result.json',result)


if __name__=='__main__':
    run()
