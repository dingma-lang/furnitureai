"""Training-side cache replay only. No dependency on a detector or model loader."""
import sys
from collections import Counter

import numpy as np
import torch
from inventory22 import HERE, ROOT, checked, ensure, read, sha
sys.path.insert(0,str(HERE.parent/'phase10e21-v1'))
from analyze21 import (CLASSES, FLOOR, RUN, area, assign, check_arrays, cxcywh_to_xyxy,
                       from_square, grid, iou, nms)
from scope21 import PROMPTS, WEIGHTS

TEACHER = ROOT/'data/open-images/preparation/phase10e1-v1/teacher-index.json'
INDEX = 'a4f54db76602cac753b119a5c1f7425a26e8692b3d379b6bab9800bf302e6497'
E5 = ROOT/'data/open-images/experiments/phase10e6-training-query-cache-v1'
CUTS = ('0.15','0.10','0.05')


def caches(rows):
    training = {p['image_id']:p for p in rows if p['historical_cohort']=='optimization59'}
    ensure(len(training)==59 and sha(TEACHER)==INDEX,'Teacher index drift')
    index = read(TEACHER)
    binding = checked('binding.json')
    ensure(binding['classes']==CLASSES and binding['prompts']==PROMPTS and
           binding['original_base_sha256']==WEIGHTS,'E5 prompts or initialization')
    for model,records in [('original',index['records']),('E5',checked('raw-complete.json')['records'])]:
        ensure(len(records)==59 and set(training)=={r['image_id'] for r in records},'Cache cohort')
        for r in records:
            p = training[r['image_id']]
            dims = [r['width'],r['height']]
            ensure(r['source_sha256']==p['photo']['image_sha256'] and r['source_group']==p['source_group']
                   and r['historical_partition']=='train' and r['internal_partition']=='optimization'
                   and dims==[p['photo']['width'],p['photo']['height']],'Wrong photo or partition')
            if model=='original':
                ensure(r['base_sha256']==WEIGHTS and r['prompts']==PROMPTS and r['classes']==CLASSES and
                       r['augmentation']=='none' and r['processor_contract_sha256']==index['processor_contract_sha256'],
                       'Teacher contract')
                path,digest = ROOT/r['cache'],r['cache_sha256']
            else:
                ensure(r['binding_sha256']==sha(E5/'binding.json') and r['checkpoint_sha256']==binding['checkpoint_sha256']
                       and r['query_count']==3600 and not r['threshold_filtering_applied_to_raw_cache'],'E5 contract')
                path,digest = E5/r['file'],r['sha256']
            ensure(sha(path)==digest,'Changed query file')
            with np.load(path,allow_pickle=False) as a:
                z,b = torch.from_numpy(a['logits']),torch.from_numpy(a['square_cxcywh'])
                ensure(z.shape==(3600,7) and b.shape==(3600,4) and torch.isfinite(z).all().item()
                       and torch.isfinite(b).all().item(),'Invalid queries')
                scores = z.sigmoid().numpy()
                boxes = from_square(cxcywh_to_xyxy(b),*dims).clamp(0,1).numpy()
                if model=='E5':
                    ensure(np.array_equal(a['query_ids'],np.arange(3600)),'Query order')
                    np.testing.assert_allclose(a['scores'],scores,rtol=1e-6,atol=1e-7)
                    np.testing.assert_allclose(a['original_xyxy_normalized'].clip(0,1),boxes,atol=4e-7)
                    scores = a['scores']
            yield model,p,dims,z,b,boxes,scores,digest
    pre = read(RUN/'preflight.json')
    receipts = read(HERE.parent/'phase10e21-v1/results.json')['receipts']
    ensure(pre['spec']['categories']==CLASSES and pre['spec']['prompts']==PROMPTS and len(receipts)==8,'E21 protocol')
    for r,t in zip(pre['rows'],receipts,strict=True):
        p, = [p for p in rows if p['image_id']==r['image_id']]
        path = RUN/f"{r['number']}.npz"
        ensure(r['number']==t['photo'] and sha(path)==t['query_sha256'] and r['image_id'] not in training
               and r['sha256']==p['photo']['image_sha256'] and r['group']==p['source_group']
               and r['dims']==[p['photo']['width'],p['photo']['height']],'E21 receipt')
        with np.load(path,allow_pickle=False) as stream:
            a = dict(stream)
        z,b = check_arrays(a,r['dims'])
        yield 'original',p,r['dims'],z,b,a['normalized_clipped'],a['scores'],t['query_sha256']


def suppressor(pred,kept,limit=300):
    # Stable descending score, original ascending query order on ties.
    for j,k in enumerate(kept):
        if (-k['score'],k['q'])>=(-pred['score'],pred['q']):
            break
        if j+1==limit:
            return None  # cap reached before candidate was visited
        if k['label']==pred['label'] and iou(k['box'],pred['box'])>.5:
            return k
    return None


def trace(k,raw,kept,before,after):
    events = {}
    for cut in CUTS:
        for threshold in ('0.50','0.75'):
            key = cut+'/'+threshold
            q = before[key].get(k)
            if q is None or k in after[key]:
                continue
            blocker = suppressor(raw[q],kept)
            if blocker is not None:
                events[key] = dict(q=q,by=blocker['q'],mutual=iou(raw[q]['box'],blocker['box']),
                                   same_object_50=after[cut+'/0.50'].get(k)==blocker['q'])
    return events


def analyze_photo(model,p,dims,z,b,boxes,scores,digest):
    targets = [dict(id=a['id'],label=a['suggested_category'],norm=[x/y for x,y in zip(a['box'],dims*2)],
                    new=a['disposition']=='qualified_source_positive_e22')
               for e in p['envelopes'] for a in e['annotations']]
    top = scores.argmax(1)
    best = scores.max(1)
    coords = boxes.tolist()
    raw = {q:dict(q=q,label=CLASSES[top[q]],score=float(best[q]),box=coords[q])
           for q in np.flatnonzero(best>=FLOOR).tolist() if area(coords[q])>0}
    kept = nms(raw.values(),.5,300)
    before = grid([a for a in raw.values() if a['score']>=.05],targets)
    after = grid(kept,targets)
    assigned = assign(z,b,targets,dims)
    ensure(len(set(assigned.values()))==len(targets),'Assignment collision')
    for k,g in enumerate(targets):
        col = CLASSES.index(g['label'])
        overlaps = np.array([iou(q,g['norm']) for q in coords])
        def info(q):
            if q is None:
                return None
            q = int(q)
            return dict(q=q,iou=float(overlaps[q]),winner=CLASSES[top[q]],score=float(scores[q,col]),
                        winning_score=float(best[q]))
        def strongest(selector,values):
            ids = np.flatnonzero(selector)
            return info(ids[values[ids].argmax()]) if len(ids) else None
        good = overlaps>=.5
        correct = top==col
        matches = {key:v.get(k) for key,v in after.items()}
        hit = info(matches['0.15/0.50'])
        main = strongest(good & correct,best)
        target = strongest(good,scores[:,col])
        if hit:
            mechanism = 'hit'
        elif target is None:
            mechanism = 'geometry'
        elif main and main['score']>=.15:
            mechanism = 'postprocess_or_assignment'
        elif target['score']>=.15:
            mechanism = 'lost_class_vote'
        else:
            mechanism = 'low_target_score'
        events = trace(k,raw,kept,before,after)
        for e in events.values():
            e.update(candidate=info(e['q']),retained=info(e['by']))
        yield dict(model=model,photo=p['image_id'],cache_sha256=digest,**g,mechanism=mechanism,
                   geometry=info(overlaps.argmax()),strongest_target=target,
                   strongest_top=strongest(good,best),correct=main,strict=strongest((overlaps>=.75)&correct,best),
                   assigned=info(assigned[k]),detected=hit,pre={key:v.get(k) for key,v in before.items()},
                   post=matches,suppressions=events)


def summary(items):
    def counts(rows):
        return dict(targets=len(rows),photos=len({a['photo'] for a in rows}),
                    iou50=sum(a['detected'] is not None for a in rows),
                    iou75=sum(a['post']['0.15/0.75'] is not None for a in rows),
                    assigned50=sum(a['assigned']['iou']>=.5 for a in rows),
                    mechanism=dict(Counter(a['mechanism'] for a in rows)))
    stats = {}
    for cut in CUTS:
        key = cut+'/0.75'
        strict = [a for a in items if key in a['suppressions']]
        conflicts = [a for a in strict if a['suppressions'][key]['same_object_50']]
        stats[cut] = dict(direct_loss50=sum(cut+'/0.50' in a['suppressions'] for a in items),
                          direct_loss75=len(strict),same_object=[a['id'] for a in conflicts],
                          photos=len({a['photo'] for a in conflicts}),
                          low_score75=sum(a['post'][cut+'/0.50'] is not None and a['strict'] is not None
                                          and a['strict']['score']<float(cut) for a in items))
    return dict(total=counts(items),categories={c:counts([a for a in items if a['label']==c]) for c in CLASSES},
                added=counts([a for a in items if a['new']]),conflicts=stats)


def analyze(rows):
    torch.set_num_threads(1)
    results = {'original':[],'E5':[]}
    for args in caches(rows):
        results[args[0]].extend(analyze_photo(*args))
    for model,items in results.items():
        ensure(len({(a['photo'],a['id']) for a in items})==len(items),'Repeated target')
    report = {model:summary(items) for model,items in results.items()}
    groups = {p['image_id']:p['source_group'] for p in rows}
    for model,items in results.items():
        for cell in report[model]['conflicts'].values():
            cell['groups'] = len({groups[a['photo']] for a in items if a['id'] in cell['same_object']})
    return results,report
