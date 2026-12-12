"""Phase 12G. One-to-one diagnostic ceilings on optimization photos only."""
from collections import Counter,defaultdict
import json
import torch
from cache_g import CLASSES,OUT,DIR,PLAN,CUT,digest,training,control,seals,sha,require,write
from ceilings_g import frame,make_bundle,observed,explain


def short(x):
    return digest(x)[:16]


def counts(result):
    out={k:len(v) for k,v in result['assignment'].items()}
    if result['kind']=='full':
        out.update(observed=len(result['hits']))
        require(out['observed']<=out['A']<=out['winner']<=out['B']<=out['C']==out['D']
                and out['winner']<=out['bounded']<=out['C']
                and out['A']<=out['focus']<=out['any_second']<=out['B'],'Impossible ceilings')
    return out


def record(objects,arm,full,crop,merged):
    hits=full['hits']
    misses={}
    for i,key in enumerate(objects):
        if i in hits:
            continue
        info=explain(full,i)
        if crop is not None:
            info['crop']=explain(crop,i,3600)
            info['crop']['interior_B']=bool(crop['masks']['interior_B'][i].any())
            info['crop']['interior_D']=bool(crop['masks']['interior_D'][i].any())
            if arm=='11B':
                info['actual_12F_hit']=i in merged
        misses[key]=info
    return misses


def row_report(p,v,views,kept):
    targets=p['targets']
    objects=[short([p['image_id'],g['id']]) for g in targets]
    require(len(set(objects))==len(objects),'Repeated target')
    tag=dict(group=short(p['group']),photo=short(p['image_id']))
    result={'targets':len(targets),**tag,'pilot':bool(views)}
    full=make_bundle([v])
    if views:
        crop=make_bundle(views)
        joined=make_bundle([v,*views])
    for t,band in [(.50,'50'),(.75,'75')]:
        merged=observed(targets,kept,t) if views else {}
        arms={}
        for name,arm in [('original','original'),('11B','adapted')]:
            base=frame(targets,full,arm,t)
            raw=frame(targets,crop,arm,t,kind='crop') if views else None
            both=frame(targets,joined,arm,t,kind='union',base=base['hits']) if views else base
            miss=record(objects,name,base,raw,merged)
            arms[name]=dict(full=counts(base),union=counts(both),crop=counts(raw) if views else {},
                            misses=miss,classes=dict(Counter(targets[i]['label'] for i in base['hits'])),
                            unscored=sum(d['score']>=CUT for d in base['keep'])-len(base['hits']))
            if name=='11B' and views:
                arms[name].update(kept12F=len(merged),lost12F=len(base['hits'].keys()-merged.keys()))
            if name=='original':
                original=base
        missed=arms['original']['misses'].keys() | arms['11B']['misses'].keys()
        for i,key in enumerate(objects):
            if key not in missed:
                continue
            r=dict(**tag,object=key,category=targets[i]['label'],iou=band,
                   mask=targets[i]['mask'],pilot=bool(views))
            for name,value in [('original',original),('11B',base)]:
                r[name]=(arms[name]['misses'][key] if key in arms[name]['misses'] else explain(value,i))
            yield r
        result[band]=arms
    yield result


def aggregate(rows,band,name):
    total=Counter()
    per=defaultdict(Counter)
    causes=Counter()
    for p in rows:
        obj=p[band][name]
        total.update(targets=p['targets'],unscored=obj['unscored'])
        for k in ('full','crop','union'):
            per[k].update(obj[k])
        if p['pilot']:
            total.update(pilot_targets=p['targets'])
            per['pilot_full'].update(obj['full'])
            per['pilot_union'].update(obj['union'])
            if name=='11B':
                total.update(kept12F=obj['kept12F'],lost12F=obj['lost12F'])
        per['hits'].update(obj['classes'])
        causes.update(a['cause'] for a in obj['misses'].values())
    require(total['targets']==158 and total['pilot_targets']==99 and
            sum(causes.values())+per['full']['observed']==158,'Target counts')
    # A raw union has no realized NMS result. Publish only columns populated
    # for both the 20 multiview rows and the remaining full-frame rows.
    per['union']={k:per['union'][k] for k in per['pilot_union']}
    require(all(v==per['full'][k]-per['pilot_full'][k]+per['pilot_union'][k]
                for k,v in per['union'].items()),'Mismatched cohort denominator')
    return dict(total,causes=dict(causes),**{k:dict(v) for k,v in per.items()})


def evidence(rows):
    stats=defaultdict(Counter)
    for p in rows:
        row=p['50']['11B']
        a=row['full']
        stats[p['group']].update({k:a[k]-a['observed'] for k in ('A','any_second','focus','fixed_focus','B')})
    groups={k:sorted(g for g in stats if stats[g][k]>0) for k in ('A','any_second','focus','fixed_focus','B')}
    # Even unconstrained reranking must have enough groups for the policy gate.
    return dict(groups=groups,eligible=len(groups['focus'])>=PLAN['min_groups'],
                required=PLAN['min_groups'],additional={k:sum(s[k] for s in stats.values()) for k in groups})


def code():
    return {k:sha(DIR/k) for k in ['plan.json','cache_g.py','audit_g.py','match_g.py','ceilings_g.py']}


def audit():
    before=seals()
    fixed=control()
    print('Reproduced',fixed,flush=True)
    photos=[]
    missed=[]
    tallies=Counter()
    for p,*data in training():
        *inventory,photo=row_report(p,*data)
        photos.append(photo)
        missed.extend(inventory)
        tallies.update(g['label'] for g in p['targets'])
    require(len(photos)==len({r['photo'] for r in photos})==55 and len({r['group'] for r in photos})==52
            and len({(r['object'],r['iou']) for r in missed})==len(missed),'Identity drift')
    summary={band:{name:aggregate(photos,band,name) for name in ('original','11B')} for band in ('50','75')}
    for band,expected in [('50',85),('75',65)]:
        panel=summary[band]['11B']
        require(panel['kept12F']==panel['pilot_full']['observed']==expected and panel['lost12F']==0,
                '12F historical pilot mismatch')
    status=evidence(photos)
    print('Training support',status,flush=True)
    for band in ('50','75'):
        for name,totals in summary[band].items():
            print(band,name,totals['full'],totals['causes'])
    return photos,missed,dict(before=before,code=code(),baseline=fixed,targets=dict(tallies),
                              classes=CLASSES,cohorts=summary,evidence=status)


def run():
    torch.set_num_threads(1)
    require(not OUT.exists() and not (DIR/'assessment.json').exists(),'Single assessment')
    photos,missed,result=audit()
    require(result['before']==seals() and result['code']==code(),'Restoration check')
    require(len(json.dumps(photos))*3+1048576<PLAN['max_private_bytes'],'Private limit')
    OUT.mkdir()
    write(OUT/'photos.json',photos)
    write(DIR/'inventory.json',missed)
    result.update(private=sha(OUT/'photos.json'),inventory=sha(DIR/'inventory.json'))
    write(DIR/'assessment.json',result)


if __name__=='__main__':
    run()
