"""One CPU feasibility comparison, followed only on success by cached evaluation."""
from collections import Counter
from time import perf_counter
import numpy as np
import torch
from furniture_bench.persistence import atomic_write
from fusion_i import CFG,DIR,CUT,fuse
from prepare_i import (OUT,DEST,read,write,sha,must,history,train,identity,publish,
                       processor,phrases,lock,usage,PRIOR,budget)
from cache_g import full_frame,R
from map_h import decode,postprocess
from quality_d import post,metric
from report_f import scoped
from report_h import curve_bytes
from measure_d import annotation
from outcomes_f import _known,_details,_headline,_count
from metrics_h import _compare
from final_i import _attribution,_validate,active_oracle,evaluate


def receipts():
    doc,intent,frozen=lock()
    done=read(DEST/'done.json')
    end=read(DEST/'exit.json')
    must(done['state_hash']==frozen['history']['state'] and done['inputs']==intent['inputs']
         and len(done['records'])==55 and usage()<CFG['disk'],'Capture provenance')
    for t in (done['stats'],end):
        must(t['forwards']==t['completed']==55 and t['seconds']<=CFG['gpu_seconds']
             and t['peak_allocated']<=CFG['allocated'] and t['updates']==0,'Resource receipt')
    for i,(row,rec) in enumerate(zip(doc['rows'],done['records'],strict=True)):
        pre=read(DEST/f'intent-{i:02}.json')
        must(read(DEST/f'{i:02}.json')==rec and rec['cache']==sha(DEST/f'{i:02}.npz') and
             pre['index']==i==rec['index']==pre['state']['forwards']==pre['state']['completed']
             and pre['source']==row['sha256']==rec['source'] and
             pre['inputs']==intent['inputs']==rec['input_digest'],'Raw identity')
    return doc,frozen,done,end


def restore(i,proc,spec,row,rec):
    with np.load(DEST/f'{i:02}.npz',allow_pickle=False) as f:
        data,text,error=decode(proc,spec,torch.from_numpy(f['ids'])[None],torch.from_numpy(f['logits'])[None],
                               torch.from_numpy(f['cxcywh']),row['dims'])
        must(set(data)==set(f.files) and all(np.array_equal(f[k],v) for k,v in data.items()) and
             text==rec['native_text'] and error==rec['max_pixel_error'],'Mapping drift')
    outputs,stats=postprocess(data,spec)
    must(stats==rec['summary'] and rec['reference']==outputs['reference'],'Native qualification drift')
    return outputs['reference']


def gate(a,b,groups,risks,max_added):
    def count(keys):
        return Counter(groups[k[0]] for k in keys)
    new=count(b['hits'].keys()-a['hits'].keys())
    strict=count(b['high'])-count(a['high'])  # Counter subtraction retains only positive group deltas
    g=CFG['gate']
    repeated={name:len(count(keys)) for name,keys in risks.items()}
    checks=dict(retention=len(a['hits'].keys()-b['hits'].keys())==g['lost50'],
                benefit=len(new)>=g['new_groups50'] or
                    (len(strict)>=g['net_gain_groups75'] and len(b['high'])>=len(a['high'])),
                additions=max_added<=CFG['max_additions'],
                scoped=len(risks['scoped'])<=g['new_scoped_chairs'],
                systematic=all(n<g['systematic_groups'] for n in repeated.values()))
    return dict(passed=all(checks.values()),checks=checks,new50_groups=len(new),
                improved75_groups=len(strict),worse75_groups=len(count(a['high'])-count(b['high'])),
                max_added=max_added,risk_groups=repeated,risk_counts={k:len(v) for k,v in risks.items()})


def spatial_review(p,items,known,correct):
    """Report unresolved overlaps separately. Only known-object collisions enter the gate."""
    uid=p['image_id']
    regions=[(r['reason'],np.divide(r['box_pixels'],p['dims']*2).tolist()) for r in p['restricted']]
    regions.extend(('legacy',box) for box in p['legacy'])
    flags=set()
    cross=set()
    for d in items:
        if d['score']<CUT:
            continue
        k=(uid,d['label'],d['q'])
        for reason,box in regions:
            if reason.startswith('known Chair') and d['label']=='chair':
                continue
            if metric.iou(box,d['box'])>=.30:
                flags.add((*k,reason))
        for target in correct:
            if target[0]==uid and target[1]!=d['label'] and metric.iou(known[target]['box'],d['box'])>=.50:
                cross.add((*k,target))
    return flags,cross,{(uid,q,name) for q,name in scoped(p,items)}


def analyze(ps,rows,raw):
    known=_known(rows)
    groups={r['image_id']:r['group'] for r in rows}
    must(len(known)==158 and len(set(groups.values()))==52 and
         all(not any(r['fp_coverage'].values()) for r in rows),'Partial training scope')
    details={k:_details(rows,v,known) for k,v in ps.items()}
    a,b=details['11B'],details['12I']
    must(len(a['hits'])==136 and len(a['high'])==107 and len(a['active'])==666,'Primary control')
    arms={}
    for k,d in details.items():
        h=arms[k]=_headline(rows,ps[k],d,known,False)
        h['additions']=h.pop('crop_detections')
        must(not d['fp'] and h['detections']==h['hits50']+h['unscored'],'Unverified negatives')
    risks=dict(duplicate=b['dup']-a['dup'],fragment=b['frag']-a['frag'],scoped=set(),cross=set())
    overlap=Counter()
    maximum=0
    for p in raw:
        uid=p['image_id']
        maximum=max(maximum,sum(d['q']>=3600 for d in ps['12I'][uid]))
        reviews={}
        for k in ps:
            reviews[k]=spatial_review(p,ps[k][uid],known,a['hits'])
            arms[k]['scoped_chair']=arms[k].get('scoped_chair',0)+len(reviews[k][2])
        (old,x,n),(new,y,m)=reviews['11B'],reviews['12I']
        risks['cross'].update(y-x)
        risks['scoped'].update(m-n)
        overlap.update(key[-1] for key in new-old)
    change=_compare(rows,a,b,False)
    change['changes']=_attribution(a,b,False)
    # Inspect the output immediately before inserting new qualified detections.
    # All original active queries survive both steps. No policy rerun.
    stage={uid:[d for d in items if d['q']<3600] for uid,items in ps['12I'].items()}
    r=_details(rows,stage,known)
    must(r['active']==a['active'],'Stage identity')
    return dict(arms=arms,vs_11B=change,refinement=_attribution(a,r,False),
                recovery=_attribution(r,b,False),new_unresolved_overlaps=dict(overlap),
                gate=gate(a,b,groups,risks,maximum),active_oracle=active_oracle(rows,ps['11B'],ps['reference']))


def run():
    torch.set_num_threads(1)
    doc,frozen,done,end=receipts()
    must(not torch.cuda.is_initialized() and history()==frozen['history'],'CPU and history')
    raw=train()
    proc=processor()
    spec=phrases(proc)
    must(spec==read(PRIOR/'lock.json')['phrases'],'Phrase drift')
    proof=dict(lock=sha(OUT/'lock.json'),intent=sha(OUT/'intent.json'),done=sha(DEST/'done.json'),
               exit=sha(DEST/'exit.json'),policy=frozen['policy'])
    ps={k:{} for k in ('11B','reference','12I')}
    rows,private,clock=[],[],[]
    for i,(p,row,rec) in enumerate(zip(raw,doc['rows'],done['records'],strict=True)):
        uid=p['image_id']
        must(identity(p)=={k:v for k,v in row.items() if k!='preprocessing'},'Training drift')
        rows.append(annotation('diagnostic',p))
        ps['reference'][uid]=restore(i,proc,spec,row,rec)
        v=full_frame(p)
        ps['11B'][uid]=post(v['box'],*v['adapted_recorded'])
        old=read(R/'intent'/f'{i:02}.json')
        must(old['photo']==uid and old['resources']['forwards']==i+1,'Timing source')
        clock.append(old['resources']['seconds'])
    must(all(x<y for x,y in zip(clock,clock[1:])),'Timing sequence')
    publish('pilot-intent.json',proof)
    seconds=0.
    actions=Counter()
    for uid,primary in ps['11B'].items():
        secondary=ps['reference'][uid]
        start=perf_counter()
        merged,events=fuse(primary,secondary)
        seconds+=perf_counter()-start
        _validate(primary,secondary,merged)
        actions.update(e['action'] for e in events)
        ps['12I'][uid]=merged
        private.append(dict(image_id=uid,events=events,fused=merged))
    publish('pilot-decisions.json',private)
    report=analyze(ps,rows,raw)
    stats=Counter()
    for r in done['records']:
        stats.update(r['summary'])
    timing={k:sum(r[k] for r in done['records'])/55 for k in ('detector_s','preprocess_s','processing_s')}
    timing['fusion_s']=seconds/55
    timing['historical_interforward_s']=(clock[-1]-clock[0])/54
    timing['sequential_proxy_s']=timing['historical_interforward_s']+timing['processing_s']+timing['fusion_s']
    report.update(proof=proof,replay=frozen['replay'],resources=end,device=done['device'],mean=timing,
                  actions=dict(actions),queries=dict(stats),decisions=sha(OUT/'pilot-decisions.json'),
                  max_pixel_error=max(r['max_pixel_error'] for r in done['records']))
    must(history()==frozen['history'] and receipts()[1]==frozen,'Preservation')
    publish('pilot.json',report)
    write(DIR/'pilot.json',report)
    print(report['gate'],report['actions'],timing,flush=True)
    if not report['gate']['passed']:
        return
    publish('evaluation-intent.json',dict(pilot=sha(DIR/'pilot.json'),proof=proof))
    summary,curves,private=evaluate(fuse)
    publish('final-decisions.json',private)
    must(history()==frozen['history'] and receipts()[1]==frozen,'Final integrity')
    budget()
    atomic_write(DIR/'precision-recall.csv',lambda f:f.write(curve_bytes(curves)),overwrite=False)
    summary.update(pilot=sha(DIR/'pilot.json'),curves=sha(DIR/'precision-recall.csv'),
                   decisions=sha(OUT/'final-decisions.json'))
    publish('results.json',summary)
    write(DIR/'results.json',summary)
    print('Exposed',summary['exposed']['arms']['12I'],flush=True)


if __name__=='__main__':
    run()
