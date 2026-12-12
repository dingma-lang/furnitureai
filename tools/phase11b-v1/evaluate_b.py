"""CPU-only saved-prediction replay using the Phase 11A development protocol."""
import os
import sys
from collections import Counter
import numpy as np
from common_b import (A, HERE, PRIOR, RECOVERY as R, CLASSES, check, scope, metric, read,
                      sha, digest, atomic_json, predictions, baseline_gate)
from evaluate11 import details, final


def snapshot(done, ident):
    rec = done['snapshots'][ident]
    path = R/'final'/rec['file']
    check(sha(path) == rec['sha256'], '11B snapshot mismatch')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def changes(before, after):
    h, f = before
    j, g = after
    shared = sorted(h.keys() & j.keys())
    def labels(d, other):
        # Keep the comparison keys private. Only hashed photo references leave the workspace.
        return [{field: None if field=='box' else value for field,value in d[k].items()}
                for k in sorted(d.keys()-other.keys())]
    return dict(recovered=labels(j,h), lost=labels(h,j), new_fp=labels(g,f), removed_fp=labels(f,g),
                common=len(shared), switched=sum(h[k]['box'] != j[k]['box'] for k in shared),
                up75=sum(h[k]['iou'] < .75 <= j[k]['iou'] for k in shared),
                down75=sum(j[k]['iou'] < .75 <= h[k]['iou'] for k in shared))


def missed(rows, arrays, hits):
    # Inspect the best Chair score among geometrically usable queries, before voting and NMS.
    records = []
    for i, row in enumerate(rows):
        if not row['coverage']['chair']:
            continue
        uid = row['image_id']
        targets = [a for a in row['annotations'] if a['label']=='chair' and not a['ignore']]
        for k, gt in enumerate(targets):
            key = (uid,'chair',k)
            if key in hits['original'] and key in hits['11B']:
                continue
            ids = [q for q,b in enumerate(arrays['original'][i]['boxes'].tolist())
                   if metric.iou(b,gt['box']) >= .5]
            rec = dict(photo=digest(uid)[:16], gt=k, queries=len(ids))
            for model, samples in arrays.items():
                z = samples[i]['logits'][ids].astype(float)
                peak = float(z[:,1].max()) if ids else None
                score = float(1/(1+np.exp(-peak))) if ids else None
                reason = ('hit' if key in hits[model] else 'no_geometry' if not ids
                          else 'below_threshold' if score < .15
                          else 'competition' if not ((z.argmax(1)==1) & (z[:,1]>=np.log(.15/.85))).any()
                          else 'suppression_or_matching')
                rec[model] = dict(outcome=reason, peak=score)
                if model=='original':
                    rec['outside_score_bound'] = bool(ids and peak+1 < np.log(.15/.85))
            records.append(rec)
    return records


def run():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules, 'CPU NumPy only')
    check(read(R/'status.json')['code']==0, 'Incomplete run')
    done, prior = read(R/'complete.json'), read(PRIOR/'complete.json')
    check(sha(R/'adapter.pt')==done['checkpoint']==read(R/'endpoint.json')['sha256'], 'Checkpoint')
    _, dev, raw = scope()
    rows = [metric.scopes(r) for r in dev]
    base = baseline_gate(dev,raw)
    arrays = {'original':raw}
    for label, fetch, info in [('11A',final,prior), ('11B',snapshot,done)]:
        arrays[label] = [dict(a, **fetch(info,r['image_id'])) for a,r in zip(raw,dev,strict=True)]
    report, hits, scored = {}, {}, {}
    historical = read(A/'results.json')
    for model, samples in arrays.items():
        p = predictions(samples,dev)
        m = metric.evaluate(rows,p)
        stats,h,f,z = details(rows,samples,m,p,base['recall'])
        if model!='11B':
            check(stats==historical['original' if model=='original' else 'adapter'], 'Historical replay')
        stats['raw_chair'] = int(((z.argmax(1)==1)&(z[:,1]>=np.log(.15/.85))).sum())
        report[model], hits[model], scored[model] = stats, h, (h,f)
        exact = max((v for v in m['pr_curve'] if v['tp']==base['tp']),
                    key=lambda v:v['precision'],default=None)
        print(model, stats['headline'], 'exact recall',exact,'historical envelope',stats['matched'])
    report['changes'] = {x:changes(scored[x],scored['11B']) for x in ('original','11A')}
    report['chair_misses'] = missed(rows,arrays,hits)
    print('vs original', report['changes']['original'])
    print(Counter(v['11B']['outcome'] for v in report['chair_misses']))
    report['checkpoint'] = done['checkpoint']
    path = HERE/'panel-results.json'
    if '--publish' in sys.argv:
        atomic_json(path,report,overwrite=False)
    if path.exists():
        check(read(path)==report,'Panel report drift')


if __name__=='__main__':
    run()
