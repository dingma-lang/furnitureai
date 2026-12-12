"""Count training-side box prefilters only. No mask clearance or pair assignment."""
from panel import R, CUT, identity, metric, scope, snapshot, index_predictions, read, publish, check, sha, np


def opportunities():
    done = identity()
    rows,_,_ = scope()
    masks = read(R/'masks.json')
    objects,queries,photos,groups = set(),set(),set(),set()
    for p in rows:
        if p['role']!='train':
            continue
        uid = p['image_id']
        rec = done['receipts'][uid]
        check(rec['role']=='train' and sha(R/rec['file'])==rec['sha256'],'Training receipt')
        with np.load(R/rec['file'],allow_pickle=False) as s:
            b = s['square_cxcywh']
            corners = np.concatenate([b[:,:2]-b[:,2:]*.5,b[:,:2]+b[:,2:]*.5],1)
            boxes = (corners*max(p['dims'])/np.array(p['dims']*2,np.float32)).clip(0,1)
        _,kept = index_predictions(dict(snapshot(done,uid),boxes=boxes))
        for item in masks[uid]['positive']:
            target = p['targets'][item['object']]
            check(target['label']=='chair','Positive binding')
            g = target['norm']
            if not target['mask'] or metric.iou(boxes[item['q']],g)<.75:
                continue
            for d in kept:
                x = d['box']
                if d['label']=='chair' and d['score']>=CUT and metric.area(x)<.6*metric.area(g) and (
                        metric.iou(x,g)<.5 and metric.inter(x,g)>=.8*metric.area(x)):
                    queries.add((uid,d['q']))
                    objects.add((uid,target['id']))
                    photos.add(uid)
                    groups.add(p['group'])
    return dict(queries=len(queries),objects=len(objects),photos=len(photos),groups=len(groups),
                mask_pixels_and_conflicts_verified=False,pairs_activated=0)


if __name__=='__main__':
    counts = opportunities()
    print(counts)
    publish('geometry-only.json',counts)
