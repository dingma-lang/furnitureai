"""Conditional CPU evaluation on Phase 12H caches. Caller must enforce the pilot gate."""
from collections import Counter
from copy import deepcopy
import time
import numpy as np

from complement_h import _ceilings
from match_g import overlaps
from metrics_h import ARMS, measure, _compare, _curves, recall_at_precision
from outcomes_f import (_known, _details, _headline, _changes, _photo, _count,
                        CLASSES, require)


def active_oracle(rows, first, second):
    """One-to-one ground-truth upper bound on the exact two eligible input sets."""
    known = _known(rows)
    totals = {k: Counter() for k in ('50', '75')}
    for row in rows:
        uid = row['image_id']
        targets = [a for k,a in known.items() if k[0] == uid]
        labels = np.asarray([CLASSES.index(t['label']) for t in targets], dtype=int)
        views = []
        for source in (first, second):
            active = [p for p in source[uid] if p['score'] >= .15]
            boxes = [p['box'] for p in active]
            cats = np.asarray([CLASSES.index(p['label']) for p in active], dtype=int)
            iou = overlaps([t['box'] for t in targets], boxes)
            views.append((boxes, labels[:,None] == cats, iou))
        for band,t in (('50',.50), ('75',.75)):
            m = _ceilings([(b, c & (iou>=t)) for b,c,iou in views])
            totals[band].update({'11B':m['11B'], 'reference':m['dino'], 'union':m['union']})
    return {b:dict(v) for b,v in totals.items()}


def _attribution(a,b,exposed):
    # Predictions keep primary query IDs. Added DINO identities have an offset.
    changes = _changes(a,b,exposed)
    changes['addition_recoveries'] = changes.pop('crop_recoveries')
    changes['retained_with_addition'] = changes.pop('retained_with_crop')
    added = b['active'] - a['active']
    require(all(q >= 3600 for _,_,q in added) and a['active'] <= b['active'], 'Primary drift')
    changes['unscored_additions'] = _count(added & b['unscored'])
    if exposed:
        changes['removed_scored_fp'] = [dict(photo=_photo(uid),label=c,q=q)
                                        for uid,c,q in sorted(a['fp']-b['fp'])]
        changes['scored_fp_on_additions'] = _count(added & b['fp'])
    return changes


def _validate(primary,secondary,fused):
    before = {p['q']:p for p in primary if p['score']>=.15}
    qualified = {p['q']:p for p in secondary}
    new = {p['q']:p for p in fused}
    require(len(new)==len(fused) and len(qualified)==len(secondary)
            and all(p['score']>.25 for p in secondary),'Query scope or threshold')
    require(before.keys() <= new.keys(),'Missing primary')
    used = set()
    additions = 0
    for q,p in new.items():
        if p['score'] < .15:
            continue
        if q >= 3600:
            additions += 1
            ref = q-3600
        else:
            old = before[q]
            require(old['label']==p['label'] and old['score']==p['score'],'Primary score drift')
            if 'refinement' not in p:
                require(old['box']==p['box'],'Unexpected box change')
                continue
            ref = p['refinement']
        require(ref in qualified and ref not in used,'Secondary identity drift')
        used.add(ref)
        d = qualified[ref]
        require(d['label']==p['label'] and d['box']==p['box'] and
                (q<3600 or d['score']==p['score']),'Incompatible secondary')
    require(additions<=2,'Too many additions')


def assess(role,rows,ps,fuse,expected):
    """Verify all controls before passing prediction-only lists to the frozen function."""
    historical,_ = measure(role,rows,ps)
    require(historical['arms']==expected['arms'],'12H control drift')
    pred,private = {},[]
    seconds = 0.
    for row in rows:
        uid = row['image_id']
        a,b = ps['11B'][uid],ps['reference'][uid]
        primary,secondary = deepcopy(a),deepcopy(b)
        tick = time.perf_counter()
        merged,events = fuse(primary,secondary)
        seconds += time.perf_counter()-tick
        _validate(a,b,merged)
        pred[uid]=merged
        private.append(dict(image_id=uid,events=events,fused=merged))
    exposed = role=='exposed'
    known = _known(rows)
    a,b = [_details(rows,p,known) for p in (ps['11B'],pred)]
    headline = _headline(rows,pred,b,known,exposed)
    headline['additions']=headline.pop('crop_detections')
    curves = {}
    if exposed:
        curves['12I']=_curves(rows,pred,headline)
        headline['recall_at_precision']=recall_at_precision(curves['12I']['50']['all'])
    require(headline['hits50']+headline.get('fp',0)+headline['unscored']==headline['detections'],
            'Scored and unresolved count drift')
    diff=_compare(rows,a,b,exposed)
    diff['changes']=_attribution(a,b,exposed)
    # Historical 12H pairwise deltas are already available in its own report.
    historical['vs_11B']={'12I':diff}
    historical['arms']['12I']=headline
    historical['active_oracle']=active_oracle(rows,ps['11B'],ps['reference'])
    historical['latency']=dict(fusion_s=seconds,fusion_mean_s=seconds/len(rows))
    return historical,curves,private


def _timing(rows,receipts,start,cache_dir,read):
    """Offline timing proxy. Historic 11B did not record isolated per-frame latency."""
    times=[]
    for i,row in enumerate(rows,55+start):
        intent=read(cache_dir/'intent'/f'{i:02}.json')
        require(intent['photo']==row['image_id'] and intent['resources']['forwards']==i+1,
                'Timing receipt identity')
        times.append(intent['resources']['seconds'])
    require(all(x<y for x,y in zip(times,times[1:])),'Timing sequence')
    dino=sum(r['processing_s'] for r in receipts[start:start+len(rows)])/len(rows)
    return dict(phase11b_interforward_mean_s=(times[-1]-times[0])/(len(rows)-1),
                intervals=len(times)-1,dino_processing_mean_s=dino)


def evaluate(fuse):
    """Use each authorized cached photo once. No file writes or detector forwards."""
    import torch
    from cache_g import R
    from report_h import (receipts,read,sha,DIR,DEST,processor,phrases,partitions,
                          annotation,digest,restore,full_frame,post,D)
    require(not torch.cuda.is_initialized(),'CPU-only comparison')
    doc,config,done,_=receipts()
    ref=read(DIR/'results.json')
    require(ref['config']==config and ref['done']==sha(DEST/'done.json')
            and ref['inputs']==done['inputs'],'12H receipts')
    proc=processor()
    spec=phrases(proc)
    require(spec==config['phrases'],'Phrase qualification drift')
    parts,raw=partitions()
    summaries,private={},{}
    for role,start in [('diagnostic',0),('exposed',13)]:
        rows=[]
        ps={k:{} for k in ARMS}
        with np.load(D/'qualities.npz',allow_pickle=False) as archive:
            for i,p in enumerate(parts[role]):
                uid=p['image_id']
                row=annotation(role,p)
                rows.append(row)
                j=i+start
                entry=doc['rows'][j]
                require(entry['index']==i and entry['scope']==digest(row) and entry['cohort']==role
                        and all(entry[k]==p[k] for k in ('image_id','group','sha256','path','dims')),
                        'Cohort identity')
                _,outputs=restore(j,spec,proc,entry,done['receipts'][j])
                for k in ('dino','reference'):
                    ps[k][uid]=outputs[k]
                v=full_frame(p,raw[i] if role=='exposed' else None)
                ps['11B'][uid]=post(v['box'],*v['adapted_recorded'])
                ps['original'][uid]=post(v['box'],*v['original_recorded'])
                ps['12D'][uid]=post(v['box'],*v['adapted_recorded'],archive[f'{role}_{j}'])
        summary,curves,private[role]=assess(role,rows,ps,fuse,ref[role])
        timing=summary['latency']
        timing.update(_timing(rows,done['receipts'],start,R,read))
        timing['sequential_proxy_s']=sum(timing[k] for k in (
            'phase11b_interforward_mean_s','dino_processing_mean_s','fusion_mean_s'))
        timing['caveat']='Includes historic cache I/O between 11B intents. No live end-to-end timing.'
        summaries[role]=summary
    require(not torch.cuda.is_initialized(),'Unexpected GPU use')
    return summaries,curves,private
