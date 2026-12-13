"""Trace post-hoc localization opportunities using saved actions, never rerunning fusion."""
from collections import Counter
import torch
from prepare_i import DIR,OUT,PRIOR,read,sha,write,partitions,must
from cache_g import full_frame
from quality_d import post,metric
from measure_d import annotation
from outcomes_f import _known,_details,_photo
from final_i import _validate
from report_h import restore,processor,phrases


def trace():
    torch.set_num_threads(1)
    result=read(DIR/'results.json')
    proof=read(DIR/'pilot.json')['proof']
    earlier=read(OUT/'lock.json')['history']
    must(proof['lock']==sha(OUT/'lock.json') and earlier['receipts']==sha(PRIOR/'capture/done.json')
         and sha(OUT/'final-decisions.json')==result['decisions'] and
         sha(DIR/'pilot.json')==result['pilot'],'Decision identity')
    saved=read(OUT/'final-decisions.json')
    secondary=read(PRIOR/'capture/done.json')['receipts']
    parts,raw=partitions()
    out={}
    proc=processor()
    spec=phrases(proc)
    for role,start in [('diagnostic',0),('exposed',13)]:
        rows=[]
        predictions=[{}, {}, {}]
        actions={}
        for i,(p,d) in enumerate(zip(parts[role],saved[role],strict=True)):
            uid=p['image_id']
            rows.append(annotation(role,p))
            r=secondary[i+start]
            must(d['image_id']==uid and p['sha256']==r['source'],'Image identity')
            v=full_frame(p,raw[i] if role=='exposed' else None)
            old=post(v['box'],*v['adapted_recorded'])
            # 12H stores phrase and tensor receipts. The corresponding post-NMS
            # list is reconstructed from the same qualified raw arrays on CPU.
            ref=restore(i+start,spec,proc,p,r)[1]['reference']
            _validate(old,ref,d['fused'])
            for m,items in zip(predictions,(old,ref,d['fused']),strict=True):
                m[uid]=items
            actions[uid]={e['secondary']:e['action'] for e in d['events']}
        known=_known(rows)
        a,b,c=[_details(rows,ps,known) for ps in predictions]
        records=[]
        for key,target in sorted(known.items()):
            uid,cat,idx=key
            bands=[]
            for k,field in [('50','hits'),('75','high')]:
                if key in b[field] and key not in a[field]:
                    bands.append(k)
            lost=[k for k,field in [('50','hits'),('75','high')] if key in a[field] and key not in c[field]]
            if not bands and not lost:
                continue
            # List geometric options. An overlap alone is not a one-to-one match.
            candidates=[dict(q=d['q'],iou=metric.iou(target['box'],d['box']),action=actions[uid][d['q']])
                        for d in predictions[1][uid] if d['label']==cat and metric.iou(target['box'],d['box'])>=.5]
            records.append(dict(photo=_photo(uid),category=cat,instance=idx,flagged_partial=target['partial'],
                                secondary_only=bands,lost=lost,options=candidates,
                                matched_ious_at_50=[x['hits'].get(key,(None,None))[1] for x in (a,b,c)]))
        out[role]=dict(first_actions=dict(Counter(e for events in actions.values() for e in events.values())),
                       scored_fp_fragment_categories=dict(Counter(k[1] for k in c['frag'] & c['fp'])),
                       records=records)
    must(not torch.cuda.is_initialized(),'Unexpected GPU usage')
    return out


if __name__=='__main__':
    write(DIR/'attribution.json',trace())
