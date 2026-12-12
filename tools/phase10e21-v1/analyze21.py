"""CPU replay of a closed capture. No model imports or inference entry point."""
import sys
from collections import Counter
import numpy as np
import torch
from PIL import Image,ImageDraw
from scipy.optimize import linear_sum_assignment
from scope21 import (RUN, ROOT, HERE, CLASSES, E20, FLOOR, SCOPE, VRAM, LIMIT, MODEL, PROCESSOR,
                     inputs, fingerprints, specification, contract, canonical, ensure, read, sha, usage)
from furniture_bench.cache import read_prediction_cache
from furniture_bench.persistence import atomic_json
from furniture_bench.geometry import clip_box
sys.path.insert(0,str(HERE.parent/'phase9-v1'))
from fusion import nms,iou,inter,area
sys.path.insert(0,str(HERE.parent/'phase10a-v1'))
from expanded import to_square, from_square, cxcywh_to_xyxy, xyxy_to_cxcywh, giou, SUPPORTED

THRESHOLDS = (.05,.10,.15,.30,.50)
IOUS = (.30,.50,.75)


def grid(kept, targets):
    # Same score order and highest-IoU unused same-class target as historical events().
    cells = {}
    for t in THRESHOLDS:
        for j in IOUS:
            used = {}
            for p in sorted(kept,key=lambda a:-a['score']):
                if p['score']<t:
                    continue
                best,k = max(((iou(p['box'],g['norm']),k) for k,g in enumerate(targets)
                              if k not in used and p['label']==g['label']),default=(0,-1))
                if k>=0 and best>=j:
                    used[k]=p['q']
            cells[f'{t:.2f}/{j:.2f}'] = used
    return cells


def assign(z,boxes,targets,dims):
    # Counterfactual index selection only. Do not call the gated loss.
    native = torch.tensor([CLASSES.index(g['label']) for g in targets])
    gt = to_square(boxes.new_tensor([g['norm'] for g in targets]),*dims)
    cost = -z.sigmoid()[:,native]+5*torch.cdist(boxes,xyxy_to_cxcywh(gt),p=1)+2*(1-giou(cxcywh_to_xyxy(boxes),gt))
    ensure(torch.isfinite(cost).all().item(),'Assignment not finite')
    ii,jj = linear_sum_assignment(cost.numpy())
    return {int(k):int(q) for q,k in zip(ii,jj)}


def reason(hit,geom,winning,qualified,survives):
    if hit is not None:
        return 'hit'
    if not geom:
        return 'A'
    if not winning:
        return 'C'
    if not qualified:
        return 'B'
    return 'E' if survives else 'D'


def check_arrays(a,dims):
    ensure(np.array_equal(a['query'],np.arange(3600)) and a['logits'].shape==a['scores'].shape==(3600,7)
           and all(np.isfinite(v).all() for v in a.values()),'Invalid array')
    z = torch.from_numpy(a['logits'])
    b = torch.from_numpy(a['square_cxcywh'])
    np.testing.assert_allclose(z.sigmoid().numpy(),a['scores'],atol=1e-7,rtol=1e-6)
    corners = cxcywh_to_xyxy(b)
    np.testing.assert_allclose((corners*max(dims)).numpy(),a['raw_pixels'],atol=.0001,rtol=0)
    np.testing.assert_allclose(from_square(corners,*dims).clamp(0,1).numpy(),a['normalized_clipped'],atol=2e-7,rtol=0)
    return z,b


def candidates(a,dims,payload):
    top = a['scores'].argmax(1)
    best = a['scores'].max(1)
    preds = []
    v2 = []
    for q in np.flatnonzero(best>=FLOOR).tolist():
        label = CLASSES[top[q]]
        box = a['normalized_clipped'][q].tolist()
        if area(box)>0:
            preds.append(dict(label=label,box=box,q=q,score=float(best[q])))
        pixel = clip_box(a['raw_pixels'][q].tolist(),*dims)
        if pixel and best[q]>FLOOR:
            v2.append((label,pixel,float(best[q])))
    ensure(len(v2)==len(payload['detections']),'Candidate count drift')
    for (label,box,score),d in zip(v2,payload['detections']):
        ensure(label==d['label'] and abs(score-d['score'])<1e-6 and
               max(abs(x-y) for x,y in zip(box,d['box']))<.0002,'Candidate mismatch')
    return nms(preds,.5,300),top


def analyze(row,a,payload,native):
    dims = row['dims']
    z,b = check_arrays(a,dims)
    kept,top = candidates(a,dims,payload)
    targets = [dict(t,norm=[x/y for x,y in zip(t['box'],dims*2)]) for t in row['targets']]
    cells = grid(kept,targets)
    assigned = assign(z,b,targets,dims)
    ensure(len(set(assigned.values()))==len(targets),'Assignment collision')
    survivors = {p['q'] for p in kept}
    result = []
    for k,g in enumerate(targets):
        label = g['label']
        col = CLASSES.index(label)
        box = g['box']
        overlaps = np.array([iou(q,g['norm']) for q in a['normalized_clipped'].tolist()])
        raw_iou = np.array([iou(q,box) for q in a['raw_pixels'].tolist()])
        def info(q):
            if q is None:
                return None
            q = int(q)
            return dict(q=q,iou=float(overlaps[q]),unclipped_iou=float(raw_iou[q]),predicted=CLASSES[top[q]],
                        correct_score=float(a['scores'][q,col]),scores=a['scores'][q].tolist(),survives=q in survivors)
        def strongest(indices):
            return info(max(indices,key=lambda i:float(a['scores'][i,col]),default=None))
        geom = np.flatnonzero(overlaps>=.5).tolist()
        winning = [q for q in geom if top[q]==col]
        qualified = [q for q in winning if a['scores'][q,col]>=.15]
        matched = {key:value.get(k) for key,value in cells.items()}
        hit = matched['0.15/0.50']
        status = reason(hit,geom,winning,qualified,any(q in survivors for q in qualified))
        q = assigned[k]
        query_box = (a['normalized_clipped'][q]*np.array(dims*2)).tolist()
        hits = [dict(id=r['id'],label=r['label'],iou=iou(query_box,r['box'])) for r in row['protected']
                if inter(query_box,r['box'])>0]
        layer = Image.new('L',tuple(dims))
        for poly in native[g['id']]['segmentation']:
            ImageDraw.Draw(layer).polygon(poly,fill=1)
        raster = np.asarray(layer)
        x,y,X,Y = query_box
        inside = int(raster[int(y):int(np.ceil(Y)),int(x):int(np.ceil(X))].sum())
        mask_recall = inside/int(raster.sum())
        result.append(dict(photo=row['number'],id=g['id'],label=label,native_category_id=g['native_category_id'],
            width=round(box[2]-box[0],2),height=round(box[3]-box[1],2),area_fraction=area(g['norm']),
            flags=g['flags'],best_geometry=info(overlaps.argmax()),max_unclipped_iou=float(raw_iou.max()),
            query_counts={str(j):int((overlaps>=j).sum()) for j in IOUS},
            strongest_correct=strongest(winning),strongest_target_score=strongest(geom),
            strongest_any_overlap=strongest(np.flatnonzero((overlaps>0)&(top==col))),
            detected=info(hit),grid=matched,mechanism=status,assigned=info(q),
            assigned_visible_mask_fraction=mask_recall,assigned_context_intersections=hits,
            annotation_overlaps=g['overlaps'],historical_objective_allows=label in SUPPORTED))
    return result


def replay():
    torch.set_num_threads(1)
    rows=inputs()
    pins=fingerprints()
    pre=read(RUN/'preflight.json')
    done=read(RUN/'complete.json')
    status=read(RUN/'status.json')
    end=read(RUN/'exit.json')
    ensure(done['preflight_sha256']==sha(RUN/'preflight.json') and pre['rows']==rows and pre['pins']==pins and
           pre['spec']==specification(pins) and pre['state']==done['before']==done['after'],'Preservation mismatch')
    ensure(status['code']==0 and status['wall_seconds']<180 and end['seconds']<180 and end['allocated_peak']<VRAM
           and usage()<LIMIT and end['attempted']==end['forwards']==end['completed']==len(done['records'])==8
           and not (end['backwards'] or end['updates']),'Run limits')
    ensure(len(list(RUN.glob('*.npz')))==len(list(RUN.glob('*.intent.json')))==len(list((RUN/'v2/raw').glob('*.json')))==8,
           'Unexpected output inventory')
    native={a['native_annotation']['id']:a['native_annotation'] for p in read(E20/'native-import.json')['photos']
            for e in p['envelopes'] for a in e['annotations'] if a['disposition']=='qualified_source_positive_e20'}
    objects=[]
    receipts=[]
    for i,(row,rec) in enumerate(zip(rows,done['records']),1):
        c=contract(row,pre['spec'])
        path=RUN/f"{row['number']}.npz"
        ensure(rec==read(RUN/f'{i}.receipt.json') and rec['photo']==row['number'] and rec['forwards']==i
               and rec['contract_key']==c['full_key']==read(RUN/f'{i}.intent.json')['key']
               and rec['query_sha256']==sha(path),'Receipt drift')
        payload,_=read_prediction_cache(RUN/'v2/raw'/(c['inference_key']+'.json'),c)
        ensure(canonical(payload)==rec['v2_sha256'],'Changed v2 payload')
        with np.load(path,allow_pickle=False) as stream:
            objects.extend(analyze(row,dict(stream),payload,native))
        receipts.append({k:rec[k] for k in ('photo','contract_key','candidate_count','query_sha256','v2_sha256')})
    ensure(len(objects)==9,'Nine objects required')
    return dict(schema='E21-training-side-coverage-v1',classes=CLASSES,prompts=pre['spec']['prompts'],
                pins=pins,environment=pre['environment'],state=done['before'],processor_inputs=canonical(pre['preprocessing']),
                device=done['device'],gpu=end,wall_seconds=status['wall_seconds'],allocated_private_bytes=usage(),
                detector_seconds=sum(r['last_forward_seconds'] for r in done['records']),receipts=receipts,
                queries=28800,v2_candidates=sum(r['candidate_count'] for r in receipts),
                detected_grid={key:sum(v['grid'][key] is not None for v in objects) for key in objects[0]['grid']},
                mechanisms=dict(Counter(o['mechanism'] for o in objects)),objects=objects)


if __name__=='__main__':
    result=replay()
    output=HERE/'results.json'
    if sys.argv[1:]==['--publish']:
        atomic_json(output,result,overwrite=False)
    ensure(read(output)==result,'Replay changed')
    print(result['detected_grid'],result['mechanisms'])
    for o in result['objects']:
        print(o['id'],o['mechanism'],[(v['q'],round(v['iou'],3),round(v['correct_score'],4),v['predicted'],v['survives'])
              if v else None for v in (o['best_geometry'],o['strongest_correct'],o['detected'],o['assigned'])])
