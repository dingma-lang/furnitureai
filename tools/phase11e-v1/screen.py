"""Offline Phase 11E screen. Never approves an image, group or training target."""
from collections import Counter
import csv
import json
import math
import sys

from pool import (ROOT, HERE, OUT, CO, LV, PINS, CFILE, LFILE, LIMIT, read, save, sha,
                  digest, ensure, exclusions, source, json_entries, REG, E9)
from discover import readlog

OI = ROOT/'data/open-images/metadata/phase5-v1'
INV_HASH = '29b72b39d53cfc03337bf42983e3f2425a7d52859813b00b09bbf64a225446f2'
RASTER_HASH = '021dbaaa39b398a87a526794913996adc39b0dfb82163f47e13042826cd3c894'
PRIMARY = {('COCO',62), ('LVIS',232)}
KINDS = PRIMARY | {('LVIS',19), ('LVIS',464), ('LVIS',889), ('LVIS',1018), ('LVIS',710)}
ROOM = {'couch','dining table','bed','tv','laptop','refrigerator','oven','microwave','sofa',
        'television_set','curtain','lamp','computer_keyboard','monitor_(computer_equipment) computer_monitor',
        'tablecloth','wall_socket','desk','lampshade','cabinet','cushion'}
OUTSIDE = {'boat','bus','truck','car','surfboard','tennis racket','sports ball','skis','train',
           'beach_umbrella','parking meter','traffic light','motorcycle','snowboard','airplane'}
UNKNOWN = ['occlusion','truncation','group_of','depiction','whole_object','complete_annotation']
BINS = {'armchair':10, 'dining_office_stool':10, 'separated':15, 'challenge':5}


def discovery():
    receipts = list({x['key']:x for x in readlog()}.values())
    ensure(len(receipts)==9 and sum(r['charge'] for r in receipts)<32_000_000,'Discovery budget')
    for r in receipts:
        ensure(r['status']==200 and r['bytes']==(r['length'] if r['method']=='GET' else 0),'Incomplete')
        if r['bytes']:
            ensure(sha(OUT/r['file'])==r['sha256'],'Metadata changed')
    mids = set((OUT/'classes.txt').read_text().splitlines())
    with (OI/'oidv7-class-descriptions-boxable.csv').open() as f:
        cats = {r['DisplayName']:r['LabelName'] for r in csv.DictReader(f)}
    ensure(len(mids)==350 and not mids & {cats['Chair'],cats['Stool']},'Revisit native coverage')
    return dict(requests=receipts, body_bytes=sum(r['bytes'] for r in receipts),
                reserved_including_header_allowances=sum(r['charge'] for r in receipts),
                mask_categories=len(mids),native_masks={
                    k:dict(mid=cats[k],present=cats[k] in mids)
                    for k in ('Chair','Stool','Couch','Loveseat','Studio couch','Sofa bed','Wheelchair')})


def crosswalk(rows):
    photos = {r['source'] for r in rows}
    matches = {}
    for part in ('validation','test'):
        with (OI/f'{part}-images-with-rotation.csv').open() as f:
            for v in csv.DictReader(f):
                key = 'flickr-photo:'+v['OriginalLandingURL'].rstrip('/').split('/')[-1]
                if key in photos:
                    matches.setdefault(key,[]).append(dict(split=part,**{k:v[k] for k in (
                        'ImageID','OriginalLandingURL','Author','AuthorProfileURL','License')}))
    return matches


def checked_rows():
    ensure(sha(OUT/'inventory.json')==INV_HASH,'Unexpected inventory')
    rows = read(OUT/'inventory.json')
    ids,photos = exclusions()
    ensure(len(rows)==len({r['id'] for r in rows})==len({r['source'] for r in rows})==LIMIT,'Scope')
    for r in rows:
        ensure(source(r['asset'])==r['source'] and r['source'] not in photos and
               f"coco2017:{r['id']:012}" not in ids and r['licence_id']==4,'Overlap or source drift')
    defs = read(CO/'category-and-license-definitions.json')
    ensure(defs['source_partitions_agree'] and [x['url'] for x in defs['licenses'] if x['id']==4]
           == ['http://creativecommons.org/licenses/by/2.0/'],'COCO licence')
    ensure(read(LV/'licensing-and-attribution-ledger.json')['annotation_license']
           =='https://creativecommons.org/licenses/by/4.0/','LVIS licence')
    return rows


def issues(r,a):
    if not a['polygon_count'] or a['crowd'] or a['ignore']:
        return ['crowd_ignore_or_no_polygon']
    x,y,w,h = a['xywh']
    W,H = r['dims']
    bbox = [x,y,x+w,y+h]
    pts = a['extent']
    if (not all(map(math.isfinite,bbox+pts+[a['area']])) or not 0<a['area']<=w*h*1.02
        or min(w,h)<=0 or min(x,y,*pts)<0 or x+w>W+.01 or y+h>H+.01 or pts[2]>W or pts[3]>H
        or max(abs(b-p) for b,p in zip(bbox,pts))>2):
        return ['geometry']
    errors = []
    if a['native']=='LVIS' and a['category'] in r['negative']:
        errors.append('negative_conflict')
    if min(x,y,W-x-w,H-y-h)<=1:
        errors.append('edge')
    if min(w,h)<45 or a['area']<1800:
        errors.append('small')
    if a['label'] in ('stool','music_stool'):
        errors.append('seating_purpose_unconfirmed')
    return errors


def intersection(a,b):
    x,y,w,h = a['xywh']
    X,Y,W,H = b['xywh']
    return max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))


def features(r,a):
    labels = set(r['labels']['COCO']+r['labels']['LVIS'])
    seats = [b for b in r['anns'] if b is not a and (b['candidate'] or b['label'] in
             ('deck_chair','highchair','footstool'))]
    area = math.prod(a['xywh'][2:])
    # Do not infer which publisher's boxes denote the same physical chair.
    same = [b for b in seats if b['native']==a['native']]
    return dict(room_context=sorted(labels & ROOM),outside_context=sorted(labels & OUTSIDE),
                sofa=bool(labels & {'sofa','couch'}),person='person' in labels,
                dining_office=bool(labels & {'dining table','laptop','computer_keyboard','desk'}),
                same_source_seats=len(same),other_seat_overlap=max(
                    [intersection(a,b)/area for b in same] or [0]),
                other_publisher_seat_overlap=any(intersection(a,b)>0 for b in seats if b not in same),
                multipart=a['polygon_count']>1,fill=a['area']/area,
                target_nonexhaustive=a['native']=='LVIS' and a['category'] in r['nonexhaustive'],
                relative_mask_area=a['area']/math.prod(r['dims']))


def bins(a,f):
    if not f['room_context'] or f['outside_context'] or f['target_nonexhaustive']:
        return []
    if f['other_seat_overlap']>.35 or f['fill']<.20:
        return []
    if a['category']==19:
        return ['armchair']
    tags=[]
    if f['dining_office']:
        tags.append('dining_office_stool')
    if not (f['person'] or f['multipart'] or f['other_seat_overlap'] or f['other_publisher_seat_overlap']) and f['fill']>=.32:
        tags.append('separated')
    if f['multipart'] or f['other_seat_overlap'] or f['person']:
        tags.append('challenge')
    return tags


def eligible_partition(r,aliases):
    return r['lvis_split'] in ('train',None) and r['source'] not in aliases


def pick(options):
    chosen=[]
    seen=set()
    for tag,n in BINS.items():
        def rank(item):
            f=item['features']
            return (not f['sofa'] if tag=='armchair' else False,
                    not f['multipart'] if tag=='challenge' else False,
                    f['other_publisher_seat_overlap'], -f['relative_mask_area'],
                    -f['fill'],item['id'],item['target']['native'],item['target']['id'])
        count=0
        for item in sorted((x for x in options if tag in x['bins']),key=rank):
            if count==n:
                break
            if item['source'] in seen:
                continue
            chosen.append(dict(item,purpose=tag))
            seen.add(item['source'])
            count+=1
    return chosen


def measure(rows,aliases):
    total=Counter()
    native=Counter()
    flags=Counter()
    options=[]
    for r in rows:
        allowed=eligible_partition(r,aliases)
        total['lvis_validation']+=r['lvis_split']=='val'
        total['oi_external']+=r['source'] in aliases
        total['partition_filter_pass']+=allowed
        seats=[a for a in r['anns'] if a['candidate']]
        masks=[a for a in seats if a['polygon_count'] and not a['crowd'] and not a['ignore']]
        strict=[a for a in masks if (a['native'],a['category']) in PRIMARY]
        total['strict_chair_photos']+=bool(strict)
        total['strict_chair_after_partition']+=allowed and bool(strict)
        total['any_seating_polygon_photos']+=bool(masks)
        total['any_multipart']+=any(a['polygon_count']>1 for a in masks)
        total['crowd_present']+=any(a['crowd'] for a in seats)
        total['any_border_contact']+=any('edge' in issues(r,a) for a in masks)
        total['any_multiseat_same_publisher']+=any(v>1 for v in Counter(a['native'] for a in masks).values())
        total['any_stool']+=any(a['category'] in (710,1018) for a in masks)
        total['any_lvis_nonexhaustive_target']+=any(a['native']=='LVIS' and
            a['category'] in r['nonexhaustive'] for a in masks)
        for k in {a['native'] for a in strict}:
            total[k+'_strict_chair_photos']+=1
        for a in seats:
            ensure((a['native'],a['category']) in KINDS,'Unexpected class')
            errs=issues(r,a)
            flags.update(errs)
            if a in masks:
                native[f"{a['native']}:{a['category']}:{a['label']}"]+=1
            if errs or not allowed:
                continue
            f=features(r,a)
            options.append(dict(id=r['id'],source=r['source'],target=a,features=f,bins=bins(a,f)))
    total['size_geometry_partition_pass_photos']=len({x['id'] for x in options})
    total['any_selection_bin_photos']=len({x['id'] for x in options if x['bins']})
    return dict(photos=dict(total),polygon_rows_by_publisher=dict(native),
                seat_row_flags=dict(flags),unknown_per_photo=UNKNOWN),pick(options)


def raster_check(rows,queue):
    """Read only the pinned local train sources. No images or mask files."""
    sys.path.insert(0,str(HERE.parent/'phase11d-v1'))
    from evidence import polygon_mask
    dims = {r['id']:r['dims'] for r in rows}
    result = {}
    for tag,path in [('COCO',CFILE),('LVIS',LFILE)]:
        targets = {(x['id'],x['target']['id']):x['target'] for x in queue if x['target']['native']==tag}
        for kind,obj in json_entries(path,path.stem if tag=='LVIS' else None):
            if kind!='annotations':
                continue
            key = obj['image_id'],obj['id']
            if key not in targets:
                continue
            a = targets.pop(key)
            ensure(digest(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
                   ==a['sha256'],'Native annotation changed')
            pixels = polygon_mask(obj['segmentation'],dims[key[0]])
            area = int(pixels.sum())
            ensure(0<area and abs(area/a['area']-1)<=.05,'Raster area mismatch')
            result[str(key[0])] = dict(visible_pixels=area,grid_sha256=digest(pixels.tobytes()))
        ensure(not targets,'Missing polygon')
    ensure(len(result)==len(queue),'Target identity collision')
    return result


def preservation(rows):
    sys.path.insert(0,str(HERE.parent/'phase11a-v1'))
    import setup11 as a
    run = ROOT/'data/open-images/experiments/phase11b-recovery-v1'
    previous=read(HERE.parent/'phase11d-v1/qualification.json')
    pins=read(run/'model.json')['pins']
    checks = {ROOT/f:h for f,h in pins['historical'].items()}
    for label in ('model','processor'):
        checks.update({ROOT/'models/owlv2-original-baseline-20261103'/f:h for f,h in pins[label]['files'].items()})
    checks.update({a.RUN/'adapter.pt':'6ac4083887b4dcd136961a8976a53b0aec27a8ba20d7892a9b102fbe20fdcdd5',
        run/'complete.json':'93f251d6e489a5ef317e3130f2a49a280fea05b627b70b34a7a1ca1b4637ebca',
        run/'adapter.pt':previous['checkpoint'],run/'masks.json':previous['masks'],
        HERE.parent/'phase11b-v1/config.json':previous['config'],
        HERE.parent/'phase11a-v1/protocol.json':previous['split'],**a.PINS,**PINS})
    checks.update({ROOT/'data/licensed-rooms/preparation/phase10e18-v1'/f:h
                   for f,h in read(HERE.parent/'phase10e18-v1/output-hashes.json').items()})
    for path,h in checks.items():
        ensure(sha(path)==h,'Historical drift '+path.name)
    ctx=read(a.PREP/'training-context.json')
    admitted=a.dataset(ctx)
    split=a.split(admitted)
    ensure(split==read(a.HERE/'protocol.json'),'Historical admission changed')
    known={p['rights']['source_photo_id'] for p in admitted}|{r['source_photo_id'] for r in ctx['development']}
    ensure(not known.intersection(x['source'] for x in rows),'Training or exposed source')
    ensure(not {p['instance'] for p in previous['rows']}.intersection(
        f"{x['native']}:{x['id']}" for r in rows for x in r['anns']),'Repeated 11D evidence')
    return dict(checked_digests=len(checks),split=previous['split'],adapter=previous['checkpoint'],
                masks=previous['masks'],original=checks[ROOT/'models/owlv2-original-baseline-20261103/model.safetensors'],
                admitted=split['all'],independent_protocol=sha(HERE.parent/'phase11c-v1/independent-pilot.json'))


def budget():
    co = read(ROOT/'data/coco/rights-audits/phase6c-v1/proposed-image-acquisition-v1.json')
    lv = read(ROOT/'data/lvis/image-pilots/phase7-v1/approved-manifest.json')
    return round((co['expected_photo_response_bytes']+lv['expected_photo_body_bytes'])/
                 (co['image_count']+lv['image_count']))


def ledger(rows,aliases,queue,grids):
    sizes=budget()
    by_id={r['id']:r for r in rows}
    reviews=[]
    for x in queue:
        r=by_id[x['id']]
        ensure(eligible_partition(r,aliases) and not issues(r,x['target']) and
               x['purpose'] in bins(x['target'],features(r,x['target'])),'Unsafe metadata selection')
        reviews.append(dict(**x,asset_reference_only=r['asset'],unapproved_object_locator=r['endpoint'],
            allowed_endpoint=None,source_group=None,photographer=None,attribution=None,
            dimensions=r['dims'],lvis_split=r['lvis_split'],grid=grids[str(r['id'])],
            licence_claim='COCO train2017 image.license=4 (CC BY 2.0)',evidence_sha256=PINS[CFILE],
            image_permission_verified=False,active=False,unknown=UNKNOWN,estimated_bytes=sizes))
    return dict(status='rights evidence needed only',schema='11e.1',authorized=False,records=reviews)


def run():
    ensure(sum(p.stat().st_blocks*512 for p in OUT.rglob('*'))<64*2**20,'Storage margin')
    discovery_log=discovery()
    rows=checked_rows()
    verified=preservation(rows)
    aliases=crosswalk(rows)
    stats,queue=measure(rows,aliases)
    # Replay the digest-bound raster measurements only for precisely the same targets.
    path=OUT/'raster.json'
    signature=digest(json.dumps(queue,sort_keys=True).encode())
    if path.exists():
        prior=read(path)
        ensure(signature==prior['queue_sha256'] and sha(path)==RASTER_HASH,'Raster cache drift')
        grids=prior['grids']
    else:
        grids=raster_check(rows,queue)
        save(path,dict(queue_sha256=signature,grids=grids))
        ensure(sha(path)==RASTER_HASH,'Raster replay drift')
    private=ledger(rows,aliases,queue,grids)
    save(OUT/'rights-queue.json',private)
    save(OUT/'crosswalk.json',aliases)
    save(OUT/'rights-status.json',[dict(coco_id=r['id'],asset=r['asset'],source=r['source'],
         lvis_split=r['lvis_split'],oi_matches=aliases.get(r['source'],[]),coco_license_id=4,
         status='unverified' if eligible_partition(r,aliases) else 'excluded_split',
         verified=False,active=False) for r in rows])
    summary=dict(schema='11e.1',candidates=len(rows),distinct_source_photo_ids=len(rows),
        author_crosswalk_excluded=len(aliases),verified_photo_rights=0,verified_independent_groups=0,
        inventory_sha256=INV_HASH,queue_sha256=sha(OUT/'rights-queue.json'),raster_sha256=sha(path),
        sources={str(p.relative_to(ROOT)):sha(p) for p in [*PINS,REG,E9,CO/'category-and-license-definitions.json',
            LV/'licensing-and-attribution-ledger.json',OI/'oidv7-class-descriptions-boxable.csv',
            OI/'validation-images-with-rotation.csv',OI/'test-images-with-rotation.csv']},
        masks=stats,history=verified,discovery=discovery_log,
        rights_review_only=dict(counts=dict(Counter(x['purpose'] for x in queue)),
            estimate_bytes_each=budget(),conditional_total_bytes=budget()*len(queue),
            records=[dict(train2017=x['id'],instance=f"{x['target']['native']}:{x['target']['id']}",
                     label=x['target']['label'],purpose=x['purpose'],visible_pixels=x['grid']['visible_pixels'],
                     cross_source_seat_overlap=x['features']['other_publisher_seat_overlap'],
                     sofa_context=x['features']['sofa']) for x in private['records']]))
    save(HERE/'screening.json',summary)
    save(HERE/'acquisition-manifest.json',dict(schema='11e.1',authorized=False,images=[],
        verified_source_groups=[],photograph_bytes=0,external_mask_bytes=0,
        reason='No independent creator, photograph rights and source-group clearance.'))
    print(len(grids),sha(path),verified)


if __name__=='__main__':
    run()
