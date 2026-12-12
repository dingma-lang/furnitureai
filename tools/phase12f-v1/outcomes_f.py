"""Post-inference reporting only. No annotation or metric input enters crop selection."""
from collections import Counter, defaultdict
from quality_d import CLASSES, metric, require
from common_b import digest
from reconcile_e import matched_points


def _photo(uid):
    return digest(uid)[:16]


def _band(target):
    area = metric.area(target['box'])
    return 'under_1pct' if area < .01 else '1_to_under_10pct' if area < .10 else '10pct_plus'


def _count(keys):
    return dict(Counter(k[1] for k in keys))


def _known(rows):
    """Preserve the same per-image, per-class target indices as metric.events()."""
    known = {}
    for r in rows:
        for c in CLASSES:
            if r['coverage'][c]:
                source = (a for a in r['annotations'] if not a['ignore'] and a['label']==c)
                for j,g in enumerate(source):
                    known[r['image_id'],c,j] = g
    return known


def _details(rows,pred,known):
    active = {}
    for uid,items in pred.items():
        for p in items:
            if p['score'] >= .15:
                key = uid,p['label'],int(p['q'])
                require(key not in active,'Ambiguous prediction provenance')
                active[key] = p
    hits,high,fp,duplicate = {},set(),set(),set()
    unknown = 0
    for c in CLASSES:
        events,_,missing = metric.events(rows,pred,c,floor=.15)
        unknown += missing
        for e in events:
            uid = e['image_id']
            q = int(pred[uid][e['index']]['q'])
            if e['outcome']=='tp':
                hits[uid,c,e['gt_index']] = q,float(e['iou'])
            else:
                fp.add((uid,c,q))
                if e['duplicate']:
                    duplicate.add((uid,c,q))
        for e in metric.events(rows,pred,c,.75,.15)[0]:
            if e['outcome']=='tp':
                high.add((e['image_id'],c,e['gt_index']))
    matched = {(uid,c,q) for (uid,c,_),(q,_) in hits.items()}
    dup_candidates,fragments = set(),set()
    for key in active.keys()-matched:
        uid,c,_ = key
        box = active[key]['box']
        for target,a in known.items():
            if target[:2] != (uid,c):
                continue
            g = a['box']
            iou = metric.iou(box,g)
            if iou >= .5 and target in hits:
                dup_candidates.add(key)
            if iou < .5 and metric.inter(box,g) >= .8*metric.area(box) and metric.area(box) < .6*metric.area(g):
                fragments.add(key)
    refined={k for k,v in active.items() if 'refinement' in v}
    return dict(hits=hits,high=high,fp=fp,duplicate=duplicate,refined=refined,dup=dup_candidates,frag=fragments,
                partial={k for k in hits if known[k].get('partial')},active=set(active),
                unscored=active.keys()-matched-fp,unknown=unknown)


def _headline(rows,pred,d,known,exposed):
    hits = d['hits']
    out = dict(hits50=len(hits),hits75=len(d['high']),partial_hits=len(d['partial']),
               known_hits=_count(hits),known_hits75=_count(d['high']),known_targets=_count(known),
               detections=len(d['active']),outputs=_count(d['active']),
               unscored=len(d['unscored']),unscored_by_category=_count(d['unscored']),
               crop_detections=sum(k[2]>=3600 for k in d['active']),refinements=len(d['refined']),
               duplicate_candidates=len(d['dup']),fragment_candidates=len(d['frag']),
               mean_iou=sum(v[1] for v in hits.values())/len(hits) if hits else None)
    if exposed:
        m = metric.evaluate(rows,pred)
        require(m['tp']==len(hits) and m['fp']==len(d['fp']),'Operating counts')
        out.update({k:m[k] for k in ('tp','fp','fn','precision','recall','ap50','ap75','categories')})
        out.update(matched=matched_points(m),scored_fragments=len(d['frag'] & d['fp']),
                   duplicate_fp=len(d['duplicate']),unknown_at_cutoff=d['unknown'],
                   ignored_at_cutoff=len(d['unscored'])-d['unknown'])
    return out


def _subset(details,ids):
    return {k:{x for x in details[k] if x[0] in ids} for k in
            ('hits','high','partial','active','dup','frag','fp','unscored')}


def _deltas(before,after,ids,exposed):
    a,b = (_subset(d,ids) for d in (before,after))
    fields = ['hits','high','active','partial','dup','frag','unscored'] + (['fp'] if exposed else [])
    diff=[after['hits'][k][1]-before['hits'][k][1] for k in sorted(a['hits'] & b['hits'])]
    return dict(counts=[[len(v[k]) for k in fields] for v in (a,b)],
                better_iou=sum(d>1e-9 for d in diff),worse_iou=sum(d< -1e-9 for d in diff),
                mean_shared_iou_change=sum(diff)/len(diff) if diff else None,
                new=_count(b['hits']-a['hits']),lost=_count(a['hits']-b['hits']),
                new75=_count(b['high']-a['high']),lost75=_count(a['high']-b['high']))


def _object_events(keys,d):
    return [dict(photo=_photo(uid),label=c,instance=int(i),q=d['hits'][uid,c,i][0],
                 iou=d['hits'][uid,c,i][1],
                 refined=(uid,c,d['hits'][uid,c,i][0]) in d['refined']) for uid,c,i in sorted(keys)]


def _changes(a,b,exposed):
    old,new = a['hits'],b['hits']
    shared = old.keys() & new.keys()
    recovered,lost = new.keys()-old.keys(),old.keys()-new.keys()
    diffs = [new[k][1]-old[k][1] for k in sorted(shared)]
    out = dict(retained=len(shared),new=_count(recovered),lost=_count(lost),
               recovered_objects=_object_events(recovered,b),lost_objects=_object_events(lost,a),
               crop_recoveries=sum(new[k][0]>=3600 for k in recovered),
               refinement_recoveries=sum((k[0],k[1],new[k][0]) in b['refined'] for k in recovered),
               retained_with_crop=sum(new[k][0]>=3600 for k in shared),
               previously_partial_kept=_count(a['partial']&b['partial']),
               partial_lost=_count(a['partial']-b['partial']),partial_new=_count(b['partial']-a['partial']),
               retained75=len(a['high']&b['high']),new75=_count(b['high']-a['high']),
               lost75=_count(a['high']-b['high']),better_iou=sum(d>1e-9 for d in diffs),
               worse_iou=sum(d< -1e-9 for d in diffs),mean_shared_iou_change=sum(diffs)/len(diffs) if diffs else None)
    compare = dict(outputs='active',unscored='unscored',duplicate_candidates='dup',fragment_candidates='frag')
    if exposed:
        compare.update(fp='fp',duplicate_fp='duplicate')
        out['new_scored_fp'] = [dict(photo=_photo(uid),label=c,q=q) for uid,c,q in sorted(b['fp']-a['fp'])]
        out['scored_fragments_added'] = _count((b['fp']&b['frag'])-(a['fp']&a['frag']))
        out['scored_fragments_removed'] = _count((a['fp']&a['frag'])-(b['fp']&b['frag']))
    for label,field in compare.items():
        out[label+'_added'] = _count(b[field]-a[field])
        out[label+'_removed'] = _count(a[field]-b[field])
    return out


def summarize(name,rows,ps):
    """Inputs are normalized scoped rows and already merged, post-NMS predictions.

    Unscored counts include all above-cutoff detections without a scored event.
    Duplicate/fragment candidates are geometric proxies among unmatched boxes.
    Only the exposed panel can support historical scored FP or precision claims.
    """
    require(name in ('train','diagnostic','exposed'),'Unsupported cohort')
    exposed = name=='exposed'
    arms = ('11B','12F') if name=='train' else ('original','11B','12D','12F')
    ids = {r['image_id'] for r in rows}
    require(len(ids)==len(rows)>0 and set(ps)==set(arms) and all(set(p)==ids for p in ps.values()),'Cohort drift')
    if not exposed:
        require(not any(any(r['fp_coverage'].values()) for r in rows),'Partial rows cannot score FPs')
    known = _known(rows)
    details = {k:_details(rows,ps[k],known) for k in arms}
    out = {k:_headline(rows,ps[k],details[k],known,exposed) for k in arms}
    a,b = details['11B'],details['12F']
    out['changes'] = _changes(a,b,exposed)
    if 'original' in details:
        gained = a['hits'].keys()-details['original']['hits'].keys()
        out['changes']['previously_recovered'] = _count(gained)
        out['changes']['previously_recovered_kept'] = _count(gained & b['hits'].keys())
    out['count_order'] = ['hits50','hits75','detections','partial_hits','duplicate_candidates',
                          'fragment_candidates','unscored']+(['fp'] if exposed else [])
    out['pair_order'] = ['11B','12F']
    out['sizes'] = {}
    for band in ('under_1pct','1_to_under_10pct','10pct_plus'):
        sub = {k for k,t in known.items() if _band(t)==band}
        out['sizes'][band] = dict(targets=len(sub),hits50=[len(sub & v['hits'].keys()) for v in (a,b)],
                                  hits75=[len(sub & v['high']) for v in (a,b)],
                                  new=len(sub & (b['hits'].keys()-a['hits'].keys())),
                                  lost=len(sub & (a['hits'].keys()-b['hits'].keys())))
    groups=defaultdict(set)
    out['frames']=[]
    for r in rows:
        uid=r['image_id']
        groups[r['group']].add(uid)
        out['frames'].append(dict(photo=_photo(uid),group=r['group'],**_deltas(a,b,{uid},exposed)))
    out['groups']={g:_deltas(a,b,members,exposed) for g,members in sorted(groups.items())}
    return out
