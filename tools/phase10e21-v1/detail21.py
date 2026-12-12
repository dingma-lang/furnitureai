"""Additional CPU-only checks for strict-IoU misses and training correspondence."""
import sys
import numpy as np
from analyze21 import (RUN,HERE,CLASSES,THRESHOLDS,IOUS,inputs,read,iou,reason,nms,area,
                       ensure,sha,atomic_json,FLOOR)


def detail():
    report = read(HERE/'results.json')
    output = {}
    for r in inputs():
        path = RUN/f"{r['number']}.npz"
        receipt, = [v for v in report['receipts'] if v['photo']==r['number']]
        ensure(sha(path)==receipt['query_sha256'],'Query drift')
        with np.load(path,allow_pickle=False) as data:
            scores = data['scores']
            boxes = data['normalized_clipped'].tolist()
        top = scores.argmax(1)
        preds = [dict(q=q,score=float(scores[q,c]),label=CLASSES[c],box=b)
                 for q,(b,c) in enumerate(zip(boxes,top)) if scores[q,c]>=FLOOR and area(b)>0]
        kept = nms(preds)
        alive = {p['q'] for p in kept}
        for g in r['targets']:
            item, = [v for v in report['objects'] if v['id']==g['id']]
            truth = [x/y for x,y in zip(g['box'],r['dims']*2)]
            overlaps = [iou(b,truth) for b in boxes]
            category = CLASSES.index(g['label'])
            info = {}
            for j in IOUS:
                geom = [q for q,v in enumerate(overlaps) if v>=j]
                winning = [q for q in geom if top[q]==category]
                q = max(winning,key=lambda k:scores[k,category],default=None)
                best = None
                if q is not None:
                    suppression = next((p for p in kept if p['label']==g['label'] and p['q']!=q
                        and p['score']>=scores[q,category] and iou(p['box'],boxes[q])>.5),None)
                    best = dict(query=q,iou=overlaps[q],score=float(scores[q,category]),kept=q in alive,
                                suppressed_by=suppression['q'] if suppression else None,
                                suppression_iou=iou(suppression['box'],boxes[q]) if suppression else None)
                codes = {}
                for t in THRESHOLDS:
                    qualified = [k for k in winning if float(scores[k,category])>=t]
                    codes[f'{t:.2f}'] = reason(item['grid'][f'{t:.2f}/{j:.2f}'],geom,winning,qualified,
                                              any(k in alive for k in qualified))
                info[f'{j:.2f}'] = dict(best=best,mechanisms=codes)
            output[str(g['id'])]=info
    return output


if __name__=='__main__':
    out = detail()
    path = HERE/'thresholds.json'
    if sys.argv[1:]==['--publish']:
        atomic_json(path,out,overwrite=False)
    ensure(read(path)==out,'Detail replay differs')
    print(out['156540'])
