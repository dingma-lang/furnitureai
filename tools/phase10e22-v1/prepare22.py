"""Additive offline qualification. Decisions bind to ordered native rows in pinned E20."""
import os
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

from inventory22 import (BASE, HERE, PRIVATE, TABLE, CATEGORIES, atomic_json, bound, box_intersection,
                         candidates, canonical, check_duplicates, compare_native, ensure, geometry_issues,
                         iou, locked, read, sha, validate_source)
from recover import positives

DEST = PRIVATE/'prepared-v1'
NOTES = HERE/'inspection.tsv'
NEW = 'qualified_source_positive_e22'


def decisions(pairs):
    prior = locked()
    status = {v['id']:v['status'] for v in read(BASE/'evidence.json')['decisions']}
    inspections = {}
    for line in NOTES.read_text().splitlines():
        n,code,flags,reason = line.split('\t')
        ensure(int(n) not in inspections and code in 'ABC' and len(code)==1 and reason,'Bad inspection')
        inspections[int(n)] = code,flags,reason
    ensure(len(pairs)==122 and len(inspections)==110,'Inventory changed')
    ledger = []
    for i,(p,a) in enumerate(pairs,1):
        key = a['id']
        if key in prior:
            ensure(i not in inspections,'Prior decision reopened')
            code = status.get(key, 'existing' if i==97 else 'B')
            flags,reason = 'carry',prior[key]
        else:
            code,flags,reason = inspections.pop(i)
        alias = None
        if flags.startswith('alias'):
            j = int(flags[5:])
            other,b = pairs[j-1]
            ensure(code=='C' and j!=i and other is p and box_intersection(a['box'],b['box'])>0,'Bad alias')
            alias = b['id']
        raw = a['native_annotation']
        ensure(canonical(raw)==a['native_sha256'] and not a['active'],'Source drift')
        label = 'table' if a['native_label'] in TABLE else 'cabinet'
        ledger.append(dict(number=i,photo=p['image_id'],id=key,category=label,native=a['native_label'],
                           previous=a['disposition'],review='carry' if key in prior else 'E22',
                           status=code,reason=reason,flags=flags.split(','),alias_of=alias,
                           native_sha256=a['native_sha256'],mask_sha256=canonical(raw['segmentation'])
                           if raw.get('segmentation') else None))
    ensure(not inspections and len({v['id'] for v in ledger})==122,'Unbound inspection')
    return ledger


def append(p,a,v):
    meta = p['photo']
    raw = a['native_annotation']
    ensure(v['status']=='A' and v['review']=='E22' and v['photo']==p['image_id'] and
           v['id']==a['id'] and v['native_sha256']==canonical(raw) and
           not (a['native_ignored'] or a['uncertain_part'] or p['blocked_group_overlap'] or
                p['active'] or a['active'] or v['alias_of'] or raw.get('iscrowd') or
                geometry_issues(a,meta['width'],meta['height'])), 'Unqualified instance')
    ensure(v['flags'] and set(v['flags'])<={'clear','occluded','truncated'} and
           (a['native_label'] in {'Kitchen & dining room table','Nightstand','coffee_table','dining table'}
            if v['category']=='table' else v['category']=='cabinet' and a['native_label']=='Wardrobe'),
           'Unqualified semantics')
    if a['dataset']=='OpenImages':
        ensure(raw['Confidence']=='1' and all(raw[k]=='0' for k in ('IsGroupOf','IsInside','IsDepiction')),
               'Unsupported OI flags')
    else:
        ensure(raw['segmentation'] and canonical(raw['segmentation'])==v['mask_sha256'],'Mask drift')
    for _,old in positives([p]):
        ensure(old['id']!=a['id'] and not (old['suggested_category']==v['category'] and
               iou(a['box'],old['box'])>=.5),'Possible repeat positive')
    sid = a['dataset']+'/'+p['image_id']
    e = next((e for e in p['envelopes'] if e['source_id']==sid),None)
    if e is None:
        e = dict(schema='modern-room-source-annotations-v1',**meta,source_id=sid,
                 annotation_license=p['rights']['annotation_license'],
                 source_file_sha256=a['source_file_sha256'],annotations=[])
        p['envelopes'].append(e)
    ensure(e['source_file_sha256']==a['source_file_sha256'],'Mixed source files')
    flags = v['flags']
    e['annotations'].append(dict(a,suggested_category=v['category'],prior_disposition=a['disposition'],
        disposition=NEW,assessment=v['reason'],human_reviewed=False,active=False,visibility_flags=flags,
        occluded='occluded' in flags,truncated='truncated' in flags,partially_visible='clear' not in flags,
        visibility_uncertainty='visible extent only, no visibility fraction inferred'))
    validate_source(e,meta)


def preserve(before,after):
    stripped = deepcopy(after)
    for p in stripped:
        for e in p['envelopes']:
            validate_source(e,p['photo'])
            e['annotations'] = [a for a in e['annotations'] if a['disposition']!=NEW]
        p['envelopes'] = [e for e in p['envelopes'] if e['annotations']]
    ensure(stripped==before and len(positives(before))==193,'Parent altered')
    ensure(all(not p['active'] and not p['absent_labels_are_negatives'] and not p['blocked_group_overlap']
               and set(p['coverage'].values())=={'unknown'} for p in after),'Unexpected activation or scope')


def stats(items):
    return dict(boxes=len(items),photos=len({p['image_id'] for p,a in items}),
                groups=len({p['source_group'] for p,a in items}),
                masks=sum(bool(a['native_annotation'].get('segmentation')) for p,a in items))


def assemble(parent):
    rows = deepcopy(parent['photos'])
    pairs = candidates(rows)
    ledger = decisions(pairs)
    existing = {a['id'] for p,a in positives(rows)}
    for (p,a),v in zip(pairs,ledger):
        ensure((v['status']=='existing')==(a['id'] in existing),'Previous decision mismatch')
        if v['status']=='A':
            append(p,a,v)
    preserve(parent['photos'],rows)
    items = positives(rows)
    new = [(p,a) for p,a in items if a['disposition']==NEW]
    digest = sha(BASE/'native-import.json')
    doc = dict(parent,schema='E22-inactive-native-import-v1',parent_e20_sha256=digest,
               inspection_sha256=sha(NOTES),photos=rows)
    summary = dict(parent_sha256=digest,inspection_sha256=sha(NOTES),active=False,human_reviewed=False,
        training_authorized=False,inventory=stats(pairs),added=stats(new),total=stats(items),
        decision_counts={c:dict(Counter(v['status'] for v in ledger if v['category']==c))
                         for c in ('table','cabinet')},
        categories={c:stats([(p,a) for p,a in items if a['suggested_category']==c]) for c in CATEGORIES},
        decisions=ledger)
    return doc,summary


def main():
    parent = bound()
    doc,summary = assemble(parent)
    summary['duplicate_registry_size'] = check_duplicates(candidates(parent['photos']))
    summary['source_checks'] = compare_native(parent['photos'])
    from replay22 import analyze
    analysis,report = analyze(doc['photos'])
    summary.update(replay=report)
    files = {'native-import.json':doc,'coverage.json':analysis,'decisions.json':summary['decisions']}
    if sys.argv[1:]==['--publish']:
        ensure(not DEST.exists() and not (HERE/'manifest.json').exists(),'Refusing overwrite')
        PRIVATE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
            stage = Path(tmp)/'stage'
            for name,value in files.items():
                atomic_json(stage/name,value,overwrite=False)
                ensure(read(stage/name)==value,'Round trip changed')
            atomic_json(stage/'checksums.json',{name:sha(stage/name) for name in files},overwrite=False)
            os.rename(stage,DEST)
        atomic_json(HERE/'manifest.json',dict(summary,private_sha256=read(DEST/'checksums.json')),overwrite=False)
    pins = read(DEST/'checksums.json')
    ensure(set(pins)==set(files) and read(HERE/'manifest.json')==dict(summary,private_sha256=pins),'Index mismatch')
    for name,value in files.items():
        ensure(sha(DEST/name)==pins[name] and read(DEST/name)==value,'Replay differs '+name)
    print(summary['total'],summary['added'],summary['decision_counts'],pins)


if __name__=='__main__':
    main()
