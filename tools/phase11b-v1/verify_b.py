"""Reconcile the single recovery using only stored tensors and CPU arithmetic."""
import os
import random
import sys
from collections import Counter
import numpy as np
import torch
from common_b import (HERE,A,C,CLASSES,OTHER,PREP,PRIOR,RECOVERY as R,usage,
                      scope,read,check,sha,digest,atomic_json)
from capture_b import references,aligned,tensor_pins,request_for,cache_spec
from chair_b import Chair,features,checked,training,coverage,from_square,cxcywh_to_xyxy
from recovery_b import preservation
from evaluate_b import snapshot
from furniture_bench.cache import read_prediction_cache


def verify_run(done, model, rows):
    launch = read(R/'launch.json')
    check(launch['preflight']==preservation() and launch['config']==C, 'Preflight drift')
    check(all(sha(HERE/k)==h for k,h in launch['files'].items()), 'Code drift')
    check(done['frozen']==model['frozen']==read(PRIOR/'complete.json')['frozen'], 'Detector drift')
    t = read(R/'exit.json')
    check(read(R/'status.json')['code']==0 and t['forwards']==t['completed']==87 and
          t['updates']==70 and t['epochs']==len(done['logs'])==5 and t['seconds']<=597.80
          and t['allocated']<=C['max_allocated'] and usage()<=C['max_storage'], 'Recovery budget')
    ids = {p['image_id'] for p in rows}
    check(set(done['snapshots'])==set(done['receipts'])==ids, 'Missing cache entries')
    norms = []
    for i, log in enumerate(done['logs'],1):
        saved = read(R/f'epoch-{i}.json')
        order = [p['image_id'] for p in rows[:55]]
        random.Random(C['seed']+i).shuffle(order)
        check(saved.pop('order')==order and log==saved and log['resources']['updates']==14*i
              and len(log['norms'])==14 and np.isfinite(list(log['loss'].values())).all(), 'Epoch drift')
        norms.extend(log['norms'])
    check(np.isfinite(norms).all() and min(norms)>=0,'Gradient norms')
    endpoint = read(R/'endpoint.json')
    check(endpoint['sha256']==done['checkpoint']==sha(R/'adapter.pt')
          and endpoint['resources']['completed']==55, 'Endpoint lock')
    checkpoint = torch.load(R/'adapter.pt',map_location='cpu',weights_only=True)
    check(checkpoint['config']==C and checkpoint['updates']==70 and
          tensor_pins(checkpoint['adapter'])==endpoint['weights'], 'Endpoint drift')
    net = Chair().eval().requires_grad_(False)
    net.load_state_dict(checkpoint['adapter'],strict=True)
    return net, dict(checkpoint=done['checkpoint'],frozen=done['frozen'],resources=t,
                     allocated_both=usage(),config=launch['preflight']['config_sha256'],
                     base=C['base_sha256'],split=C['split_sha256'],signal=read(R/'signal.json'),
                     gate=read(R/'gate.json'),training=done['logs'],clip_count=sum(n>C['clip'] for n in norms),
                     gradient_range=[min(norms),max(norms)],complete_sha256=sha(R/'complete.json'))


def coverage_counts():
    return {c:dict(n=0, original=[0,0], adapted=[0,0], gained=[0,0], lost=[0,0]) for c in CLASSES}


def tally(counts,p,b,z,y):
    boxes = from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).tolist()
    orig, new = coverage(p,z,boxes), coverage(p,y,boxes)
    for k,g in enumerate(p['targets']):
        item = counts[g['label']]
        item['n'] += 1
        for i in (0,1):
            before,after = k in orig[i], k in new[i]
            item['original'][i] += before
            item['adapted'][i] += after
            item['gained'][i] += after and not before
            item['lost'][i] += before and not after


def verify():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(1)
    rows,dev,raw = scope()
    done, model = read(R/'complete.json'),read(R/'model.json')
    net, report = verify_run(done,model,rows)
    refs = references(rows,dev,raw)
    masks = read(R/'masks.json')
    check(set(masks)=={p['image_id'] for p in rows[:55]},'Mask cohort')
    prior = read(PRIOR/'preflight.json')['matches']
    amp = {r['image_id'] for r in read(PREP/'teacher-index.json')['records']}
    counts = {k:coverage_counts() for k in ('train','diagnostic')}
    deltas, flips, recovered = [], Counter(), []
    panel = read(HERE/'panel-results.json')
    check(panel['checkpoint']==done['checkpoint'],'Metrics binding')
    max_error = 0.
    for i,p in enumerate(rows):
        uid = p['image_id']
        rec = read(R/f'receipts/{i:02}.json')
        intent = read(R/f'intent/{i:02}.json')
        spec = cache_spec(model['pins'],uid in amp,model['text']['text']['sha256'])
        req = request_for(p,spec)
        check(rec==done['receipts'][uid] and intent['key']==rec['key']==req['full_key']
              and intent['photo']==rec['image_id']==uid and intent['resources']['forwards']==i+1
              and rec['raw']==req['inference_key'] and rec['role']==p['role'], 'Receipt drift')
        payload,_ = read_prediction_cache(R/'v2'/'raw'/(rec['raw']+'.json'),req)
        check(digest(payload)==rec['v2'] and sha(R/rec['file'])==rec['sha256'],'Stored payload')
        z,b,h = refs[uid]
        with np.load(R/rec['file'],allow_pickle=False) as s:
            err = aligned(torch.from_numpy(s['logits']),torch.from_numpy(s['square_cxcywh']),refs[uid])
            check(err==rec['max_error'] and h==rec['ref'] and
                  np.array_equal(s['query'],np.arange(3600)), 'Query alignment')
            x = features(z,torch.from_numpy(s['aliases']),torch.from_numpy(s['visual']))
        if i<55:
            check(training(p,z,b,prior[uid])==masks[uid],'Training masks')
        saved = snapshot(done,uid)
        y = torch.from_numpy(saved['logits'])
        check(torch.equal(y[:,OTHER],z[:,OTHER]) and torch.equal(net(z,x,False),z)
              and (y[:,1]-z[:,1]).abs().max()<=1, 'Scope or bound')
        diff = (checked(net,z,x)-y).abs().max().item()
        check(diff<=5e-6 and np.array_equal(saved['labels'],y.argmax(1).numpy())
              and np.allclose(saved['scores'],y.sigmoid().amax(1).numpy(),rtol=0,atol=2e-7),'CPU replay')
        max_error = max(max_error,diff)
        deltas.append((y[:,1]-z[:,1]).numpy())
        if i<68:
            tally(counts[p['role']],p,b,z,y)
            continue
        for q in ((z.argmax(1)!=y.argmax(1)) & (torch.maximum(z,y).amax(1).sigmoid()>=.15)).nonzero().flatten():
            flips[CLASSES[z[q].argmax()]+' to '+CLASSES[y[q].argmax()]] += 1
        for hit in panel['changes']['original']['recovered']:
            if hit['photo']!=digest(uid)[:16]:
                continue
            q, = np.flatnonzero(saved['scores']==hit['score'])
            check(saved['labels'][q]==1,'Recovered Chair')
            terms = [float(x[q,a:c]@net.w[a:c,0]) for a,c in [(0,512),(512,519),(519,528)]]
            recovered.append(dict(gt=hit['gt'],query=int(q),previous=CLASSES[z[q].argmax()],
                                  old_chair=float(z[q,1].sigmoid()),new_chair=hit['score'],
                                  delta=float(y[q,1]-z[q,1]),pre_tanh_visual_native_alias=terms))
    for c,v in counts['diagnostic'].items():
        check(v['original']==read(A/'results.json')['diagnostic'][c]['original'],'Diagnostic control')
    drift = {}
    for name, subset in [('train',deltas[:55]),('diagnostic',deltas[55:68]),('panel',deltas[68:])]:
        d = np.concatenate(subset).astype(float)
        drift[name] = dict(n=len(d),mean=float(d.mean()),mean_abs=float(abs(d).mean()),
                           max_abs=float(abs(d).max()),saturated=int((abs(d)>=.99).sum()))
    check(not torch.cuda.is_initialized(),'CUDA')
    report.update(coverage=counts,drift=drift,panel_competition=dict(flips),recovered=recovered,
                  panel_sha256=sha(HERE/'panel-results.json'),cpu_max_abs_error=max_error,
                  native_max_abs_error=max(r['max_error'] for r in done['receipts'].values()))
    path = HERE/'recovery-results.json'
    if '--publish' in sys.argv:
        atomic_json(path,report,overwrite=False)
    if path.exists():
        check(read(path)==report,'Result drift')
    print('Verified', counts, drift, flips, recovered, max_error)


if __name__=='__main__':
    verify()
