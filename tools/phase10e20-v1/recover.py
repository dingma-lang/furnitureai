"""Prepare an inactive, additive version. No model or network entry point."""
import argparse
import copy
import csv
import os
import statistics
import tempfile
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

from inspect20 import CLASSES, HERE, PRIVATE, ROOT, OUT, inventory, checked, ensure
from prepare import (CATEGORIES, atomic_json, box_intersection, build, canonical, geometry_issues,
                     sha, validate_source)
from furniture_bench.geometry import iou
from proposals import CACHE, proposal_bundle
from verify20 import DIGEST, PINS, read, verify_images, verify_publisher

DEST = PRIVATE/'prepared-v1'
PARENT = read(HERE.parent/'phase10e18-v1/output-hashes.json')


def reviews():
    with (HERE/'inspection.tsv').open() as stream:
        rows = list(csv.DictReader(stream,delimiter='\t'))
    decisions = {int(r['id']):r for r in rows}
    ensure(len(decisions)==len(rows)==57, 'Inspection duplicate or omission')
    return decisions


def mask(raw, dims):
    if isinstance(raw['segmentation'],dict):
        rle = raw['segmentation']
        counts = rle['counts']
        ensure(rle['size']==list(reversed(dims)) and isinstance(counts,list)
               and all(type(n) is int and n>=0 for n in counts)
               and sum(counts)==dims[0]*dims[1], 'Invalid COCO runs')
        data = np.repeat(np.arange(len(counts))%2==1, counts)
        ensure(data.sum()==raw['area'], 'RLE area differs')
        return data.reshape(rle['size'],order='F')
    layer = Image.new('L',tuple(dims))
    draw = ImageDraw.Draw(layer)
    for poly in raw['segmentation']:
        draw.polygon(poly,fill=1)
    return np.asarray(layer,dtype=bool)


def spatial(photo, a, dims):
    pixels = mask(a['native_annotation'], dims)
    related = []
    for b in photo['context']:
        if b['id']==a['id'] or not (b['protect_furniture'] or b['native_ignored'] or b['uncertain_part']):
            continue
        if not box_intersection(a['box'],b['box']):
            continue
        raw = b['native_annotation']
        frac = None
        if raw.get('segmentation') and (not isinstance(raw['segmentation'],dict) or sum(raw['segmentation']['counts'][1::2])==raw['area']):
            other = mask(raw,dims)
            frac = round(int((pixels & other).sum())/max(1,min(int(pixels.sum()),int(other.sum()))),6)
        related.append(dict(id=b['id'],label=b['native_label'],box_iou=round(iou(a['box'],b['box']),6),
                            raster_intersection_over_smaller=frac))
    return dict(context_overlap=related,
                restricted_hits=[i for i,r in enumerate(photo['restricted']) if box_intersection(a['box'],r['box_pixels'])],
                prior_negative_hits=[r['candidate_id'] for r in photo['prior_local_negative_evidence']
                                     if box_intersection(a['box'],r['box_pixels'])],
                prior_positive_hits=[b['id'] for e in photo['envelopes'] for b in e['annotations']
                                     if box_intersection(a['box'],b['box'])])


def guard(item, source, a):
    ensure(item['status']=='A' and source['cohort'] in ('optimization','inactive_expansion')
           and not source['known_protected'] and not source['matches'], 'Excluded or duplicate')
    ensure(a['disposition']=='historically_masked' and not a['native_ignored'] and not a['mask_checks']
           and not a['active'] and not a['uncertain_part'] and a['native_label']==item['category']
           and a['native_category_id'] in CLASSES and item['id']==a['id'], 'Unqualified source')
    ensure(not any(item[k] for k in ('restricted_hits','prior_negative_hits','prior_positive_hits')),
           'Existing supervision intersection')
    # Only the inspected parent/part relationships can exceed the silhouette overlap limit.
    parts = {'LVIS:156540':('drawer',{156528,156529,156530,156531,156532,156534,156535}),
             'LVIS:999899':('lampshade',{999908}), 'LVIS:999901':('lampshade',{999910})}
    for hit in item['context_overlap']:
        label,ids = parts.get(item['id'],(None,set()))
        ratio = hit['raster_intersection_over_smaller']
        if hit['label']==label and hit['id'] in {f'LVIS:{n}' for n in ids} and ratio is not None and ratio>.85:
            continue
        ensure(ratio is not None and ratio<.05, 'Unresolved overlapping furniture')


def add(photo, a, item, source):
    guard(item, source, a)
    ensure(photo['image_id']==item['image_id'] and photo['photo']['image_sha256']==source['image_sha256']
           and not photo['blocked_group_overlap'], 'Image binding failed')
    ensure(all(a['id']!=x['id'] for e in photo['envelopes'] for x in e['annotations']), 'Duplicate instance')
    flags = item['flags']
    updated = dict(a,suggested_category=item['category'], disposition='qualified_source_positive_e20',
                   prior_disposition=a['disposition'], human_reviewed=False, active=False,
                   assessment=item['reason'], visibility_flags=flags, occluded='occluded' in flags,
                   truncated='truncated' in flags, partially_visible='clear' not in flags,
                   visibility_uncertainty='visible extent only, no visibility fraction inferred')
    # Keep original context and restrictions byte-equivalent. Only the new envelope carries a mapping.
    envelope = next((e for e in photo['envelopes'] if e['source_id']=='LVIS/'+photo['image_id']),None)
    if envelope is None:
        envelope = dict(schema='modern-room-source-annotations-v1',**photo['photo'],source_id='LVIS/'+photo['image_id'],
                        annotation_license=photo['rights']['annotation_license'],source_file_sha256=DIGEST,annotations=[])
        photo['envelopes'].append(envelope)
    envelope['annotations'].append(updated)
    validate_source(envelope, photo['photo'])


def qualify(photos, sources):
    decisions = reviews()
    history = {p['image_id']:p for p in checked('eligibility-manifest.json')['rows']}
    index = {p['image_id']:p for p in photos}
    ledger = []
    pending = []
    for r, target in inventory():
        ident = r['image_id']
        source = sources[ident]
        raw = target['original_annotation']
        k = raw['id']
        x,y,w,h = raw['bbox']
        box = [x,y,x+w,y+h]
        width,height = source['dimensions']
        ensure(0<=x<x+w<=width and 0<=y<y+h<=height and raw['area']>0 and raw['segmentation']
               and not geometry_issues(dict(native_annotation=raw,box=box),width,height), 'Malformed mask')
        old = history.get(ident)
        if old:
            previous, = [v for v in old['annotations'] if v['original_annotation']==raw]
            ensure(previous['ignore'],'Already optimized target')
        item = dict(id='LVIS:'+str(k),image_id=ident,category=target['comparison_group'],
                    native_id=raw['category_id'],box=box,original_sha256=canonical(raw),
                    mask_sha256=canonical(raw['segmentation']),polygons=len(raw['segmentation']),
                    historical_border=target['border_or_truncation'],prior_explicit_ignore=bool(old),
                    cohort=source['cohort'],human_reviewed=False,active=False)
        if source['cohort']=='inner_development':
            ensure(ident not in index and k not in decisions,'Development leak')
            item.update(status='C',flags=['partition_excluded'],reason='Exposed internal development. Integrity checks only.')
        else:
            photo = index[ident]
            a, = [v for v in photo['context'] if v['id']==item['id']]
            ensure(a['native_sha256']==item['original_sha256'] and a['box']==box and a['source_file_sha256']==DIGEST
                   and a['native_label']==item['category'] and source['source_component'] in photo['known_groups']
                   and photo['rights']['evidence_sha256']==source['grant']['evidence_sha256'], 'E18 binding mismatch')
            d = decisions.pop(k)
            ensure(d['status'] in ('A','B','C') and d['assistant_observation'], 'Missing decision')
            item.update(status=d['status'],flags=d['flags'].split(','),reason=d['assistant_observation'],
                        **spatial(photo,a,source['dimensions']))
            if item['status']=='A':
                pending.append((photo,a,item,source))
        ledger.append(item)
    ensure(not decisions and len(ledger)==63, 'Unbound review')
    ensure(len({v['original_sha256'] for v in ledger})==len({v['mask_sha256'] for v in ledger})==63,
           'Repeated source mask')
    for args in pending:
        add(*args)
    return ledger


def positives(rows):
    return [(p,a) for p in rows for e in p['envelopes'] for a in e['annotations']]


def preserve(before, after):
    ensure(len(before)==len(after)==101, 'Changed image inventory')
    for p,q in zip(before,after):
        ensure({k:v for k,v in p.items() if k!='envelopes'}=={k:v for k,v in q.items() if k!='envelopes'}
               and not q['active'] and not q['absent_labels_are_negatives']
               and set(q['coverage'].values())=={'unknown'}, 'Changed protection or identity')
        for e in q['envelopes']:
            validate_source(e,q['photo'])
    current = positives(after)
    keys = {(p['image_id'],a['id']):a for p,a in current}
    ensure(len(keys)==len(current) and all(not a['active'] for p,a in current), 'Duplicate or active')
    ensure(len(positives(before))==184 and all(keys[p['image_id'],a['id']]==a for p,a in positives(before)),
           'Historical positive changed')


def confidence(rows, ledger, proposals):
    """Read every stored E5 query on optimization images. Never use scores in decisions."""
    matches = {}
    for p,a in positives(rows):
        matches[p['image_id'],a['id']] = (a['suggested_category'],a['box'])
    for v in ledger:
        if v['cohort']=='optimization':
            matches[v['image_id'],v['id']] = (v['category'],v['box'])
    scored = {}
    for rec in proposals['source_receipts']:
        path = CACHE/rec['file']
        ensure(sha(path)==rec['sha256'], 'Cache binding changed')
        with np.load(path,allow_pickle=False) as arr:
            boxes = arr['original_xyxy_pixels']
            scores = arr['scores']
        for (image,aid),(label,box) in matches.items():
            if image!=rec['image_id']:
                continue
            wh = np.maximum(0, np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2]))
            intersection = wh.prod(axis=1)
            union = (boxes[:,2:]-boxes[:,:2]).prod(axis=1)+(box[2]-box[0])*(box[3]-box[1])-intersection
            candidates = np.flatnonzero(intersection>=.5*union)
            idx = CATEGORIES.index(label)
            best = int(candidates[np.argmax(scores[candidates,idx])]) if len(candidates) else None
            scored[image,aid] = dict(query=best, score=float(scores[best,idx]) if best is not None else None)
    for v in ledger:
        v['cache'] = scored.get((v['image_id'],v['id']))
    return scored


def hard_negative_screen(rows, proposals):
    # A mismatch is a lead only. Count high Chair proposals wholly inside a recovered non-Chair silhouette.
    leads = []
    by_image = defaultdict(list)
    for d in proposals['proposals']:
        ensure(d['candidate_only'] and not d['active'], 'Active model proposal')
        if d['scores'][CATEGORIES.index('chair')]>=.5:
            by_image[d['image_id']].append(d)
    tested = 0
    for p,a in positives(rows):
        if a['disposition']=='existing_positive':
            continue
        poly = mask(a['native_annotation'], (p['photo']['width'],p['photo']['height']))
        for d in by_image[p['image_id']]:
            tested += 1
            x,y,X,Y = d['box']
            region = poly[int(y):int(np.ceil(Y)),int(x):int(np.ceil(X))]
            if region.size and region.all():
                leads.append([a['id'],d['query']])
    return dict(chair_proposals=sum(map(len,by_image.values())),new_mask_pairs=tested,contained_leads=leads,
                new_trusted_negatives=0,existing_scoped_entries=sum(len(p['prior_local_negative_evidence']) for p in rows))


def describe(pairs, scored):
    def stats(items):
        sizes = Counter()
        available = []
        for p,a in items:
            x,y,X,Y = a['box']
            fraction = (X-x)*(Y-y)/(p['photo']['width']*p['photo']['height'])
            sizes['under_1pct' if fraction<.01 else '1_to_under_10pct' if fraction<.1 else '10pct_plus'] += 1
            key = (p['image_id'],a['id'])
            if key in scored:
                available.append(scored[key]['score'])
        values = [s for s in available if s is not None]
        return dict(boxes=len(items), photos=len({p['image_id'] for p,a in items}),
                    groups=len({p['source_group'] for p,a in items}),
                    masks=sum(bool(a['native_annotation'].get('segmentation')) for p,a in items),
                    size_bins=dict(sizes),cached=len(available),matched=len(values),
                    median_score=round(statistics.median(values),6) if values else None,
                    score_ge_half=sum(s>=.5 for s in values),complete_photos=0)
    result = {c:stats([(p,a) for p,a in pairs if a['suggested_category']==c]) for c in CATEGORIES}
    return dict(result,total=stats(pairs))


def assemble():
    for path,digest in PARENT.items():
        ensure(sha(OUT/path)==digest,'E18 artifact changed')
    native = read(OUT/'native-import.json')
    base = native['photos']
    ensure(build()==base,'E18 scope drift')
    images, counts = verify_images()
    verify_publisher(images)
    photos = copy.deepcopy(base)
    ledger = qualify(photos,images)
    preserve(base,photos)
    prepared = positives(photos)
    added = [(p,a) for p,a in prepared if a['disposition']=='qualified_source_positive_e20']
    ensure({a['id'] for p,a in added}=={v['id'] for v in ledger if v['status']=='A'},'Addition drift')
    drafts = read(OUT/'machine-proposals.json')
    ensure(drafts==proposal_bundle(base) and len(drafts['proposals'])==1344,'Cached proposals changed')
    scored = confidence(photos,ledger,drafts)
    stats = dict(optimization=describe([(p,a) for p,a in positives(base) if a['disposition']=='existing_positive'],scored),
                 e18=describe(positives(base),scored),added=describe(added,scored),prepared=describe(prepared,scored),
                 candidate_photos=len(images),candidate_groups=len({s['source_component'] for s in images.values()}),
                 candidate_cohorts=dict(Counter(s['cohort'] for s in images.values())),
                 duplicate_comparison=counts,signature_matches=sum(bool(s['matches']) for s in images.values()),
                 negative_screen=hard_negative_screen(photos,drafts),
                 restricted_entries=sum(len(p['restricted']) for p in photos),
                 dispositions={c:dict(Counter(v['status'] for v in ledger if v['category']==c)) for c in CLASSES.values()})
    ensure(stats['negative_screen']['existing_scoped_entries']==41 and stats['restricted_entries']==186,'Protection drift')
    inputs = dict(e18=PARENT, screening=PINS, archive_sha256=DIGEST, inspection_sha256=sha(HERE/'inspection.tsv'))
    dataset = dict(schema='inactive-native-room-import-e20-v1',active=False,training_authorized=False,
                   proposals_included=False,absent_labels_are_negatives=False,inputs=inputs,
                   parent_inputs=native['inputs'],photos=photos)
    # Public index has no image contents, private receipts, creator identifiers or contact information.
    public = dict(schema='e20-inactive-delta-v1',active=False,inputs=inputs,summary=stats,
                  additions=[a['id'] for p,a in added],
                  decisions=[{k:v[k] for k in ('id','image_id','category','cohort','status','flags','reason',
                                               'original_sha256','mask_sha256')} for v in ledger])
    return {'native-import.json':dataset,
            'evidence.json':dict(sources=images,decisions=ledger,source_annotation_archive_sha256=DIGEST,
                                 assessment='assistant visual inspection and offline geometry. No human confirmations.'),
            'scores.json':dict(method='E5 maximum same-class score per source box at raw box IoU >= 0.5',
                               checkpoint=drafts['model_sha256'],query_receipts=drafts['source_receipts'],
                               rows=[dict(image_id=i,annotation_id=a,**s) for (i,a),s in sorted(scored.items())]),
            'summary.json':stats}, public


def persist(docs, public, write):
    index = HERE/'manifest.json'
    if write:
        ensure(not DEST.exists() and not index.exists(),'Refuse to replace a completed version')
        PRIVATE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
            stage = Path(tmp)/'stage'
            for name,value in docs.items():
                atomic_json(stage/name,value,overwrite=False)
                ensure(read(stage/name)==value, 'Serialization changed')
            digests = {name:sha(stage/name) for name in docs}
            atomic_json(stage/'checksums.json',digests,overwrite=False)
            os.rename(stage,DEST)
        atomic_json(index,dict(public,private_sha256=digests),overwrite=False)
    checks = read(DEST/'checksums.json')
    ensure(set(checks)==set(docs) and read(index)==dict(public,private_sha256=checks),'Public index differs')
    for name,value in docs.items():
        ensure(sha(DEST/name)==checks[name] and read(DEST/name)==value,'Replay mismatch '+name)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    docs,public = assemble()
    persist(docs,public,args.write)
    print(public['summary']['prepared']['total'])
