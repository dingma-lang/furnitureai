"""Summarize a failed evidence gate. Publishes only hashed training provenance and query measurements."""
from collections import Counter
from evidence_c import DIR,OUT,PLAN,read,write,sha,digest,require,preserve,summary,passed,evidence


def case_summary(photos):
    cases=[]
    original_sofas=[]
    for p in photos:
        require(p['role']=='train','Training only')
        for a in p['targets']:
            label=a['label']
            for o in a['observations']:
                require(o['evidence']==evidence(label,o['old'],o['new'],o['before'],o['after']),'Decision drift')
                if label=='sofa' and o['old']=='sofa' and o['original_kept']:
                    original_sofas.append(o)
                if o['evidence'] or (o['original_kept'] and o['old'] in ('chair','sofa') and o['old']!=label):
                    # Upper bound only. The same Chair coefficient vector applies to all queries.
                    cases.append(dict(photo=digest(p['image_id'])[:16],group=digest(p['group'])[:16],
                        target=digest(a['target'])[:16],label=label,mask=a['mask'],selected=o==a['selected'],
                        best_possible_margin=o['before']+1,**o))
    require(len({(v['photo'],v['q']) for v in cases if v['selected']})==sum(v['selected'] for v in cases),
            'Duplicate query')
    return dict(cases=cases,original_retained_sofa=dict(overlaps=len(original_sofas),
                retained=sum(o['kept'] and o['new']=='sofa' for o in original_sofas),
                degraded=sum(o['after']<o['before'] for o in original_sofas),
                material=sum(o['evidence']=='eroded' for o in original_sofas)),
                masks=dict(Counter(a['label'] for p in photos for a in p['targets'] if a['mask'])))


def report():
    data=read(OUT/'evidence.json')
    require(sha(DIR/'plan.json')==data['plan'] and sha(DIR/'evidence_c.py')==data['evidence_code']
            and preserve()==data['history'],'Historical or configuration drift')
    result=summary(data['records'])
    require(data['summary']==result and not passed(result) and data['passed'] is False,'Stop binding')
    allocated=sum(f.stat().st_blocks*512 for f in [OUT,*OUT.rglob('*')])
    require(allocated<PLAN['max_private_bytes'] and list(OUT.iterdir())==[OUT/'evidence.json'],'Output integrity')
    return dict(history=data['history'],plan=data['plan'],evidence_code=data['evidence_code'],
        audit_sha256=sha(OUT/'evidence.json'),max_cpu_difference=data['max_error'],summary=result,
        **case_summary(data['records']),decision='insufficient_groups',epochs=0,updates=0,
        gpu_seconds=0,forwards=0,private_bytes=allocated)


if __name__=='__main__':
    result=report()
    write(DIR/'results.json',result)
    print(result['original_retained_sofa'],result['private_bytes'])
