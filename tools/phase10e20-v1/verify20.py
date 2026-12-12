"""Reconcile source identity, prior grants, LVIS instances and isolation offline."""
import json
import sys
from collections import Counter
from PIL import Image

from inspect20 import HERE, CLASSES, ROOT, checked, ensure, inventory
from prepare import sha, exclusions
from source_verify import json_entries

sys.path.insert(0, str(HERE.parent/'phase8c-v1'))
from signatures import signature, duplicate

PINS = {
    'data/coco/image-pilots/phase6d-v1/screening-v2.json': 'cb9b56f7d580674742121d9d7a59b14324cbbdd1f6e3720896d3db897e85abab',
    'data/open-images/image-pilots/phase6a-v1/screening-v3.json': 'd7b7c021e37e1bd1df221374e53ee806295adb203faf2e9f49286f9e8adfeb8f',
    'data/lvis/image-pilots/phase7-v1/screening-v2.json': '79bc9b65c7915e795167bbb0234967837332af8f6ecdd6591e1c664db9204079',
    'data/lvis/image-pilots/phase8b-v1/screening-v2.json': '7cdb9e550da7a46a2487e0f82ac3aedea3a4b1335b3d5e35a946dbd1360ed76f',
    'reports/phase10e15-v1/seven-category-annotation-spec.md': '1349e5886b52ac672c2829f3b70f2085346ccc4a1c49102f780d4dd209d5d1a0',
}
ARCHIVE = ROOT/'data/lvis/metadata/phase7-v1/lvis_v1_train.json.zip'
DIGEST = '334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba'


def read(path):
    return json.loads(path.read_bytes())


def grants(m, record):
    grant = m['verified_photo_rights']
    for f in ('evidence', 'rights_record'):
        ensure(sha(ROOT/grant['evidence_file' if f=='evidence' else f]) == grant[f+'_sha256'], 'Changed rights file')
    receipt = read(ROOT/grant['rights_record'])
    ensure(all(receipt[k] == grant[k] and grant[k] for k in
               ('creator','source_url','evidence_sha256','license_url','evidence_checked_utc'))
           and (ROOT/grant['rights_record']).parents[1]/receipt['evidence_file']==ROOT/grant['evidence_file']
           and receipt['source_photo_id']==m['source_photo_id']==record['source_photo_id']
           and grant['source_url'].rstrip('/').split('/')[-1]==record['source_photo_id'].split(':')[1]
           and receipt['coco_image_id']==m['coco_image_id']==m['lvis_image_id']
           and grant['license_url']=='https://creativecommons.org/licenses/by/2.0/'
           and receipt['licensing_status']==m['current_rights_status']=='verified_commercially_compatible'
           and record['rights_status']=='saved_photo_specific_grant_verified_in_preserved_prior_audit'
           and m['annotation_archive_sha256']==DIGEST, 'Photo grant mismatch')
    return grant


def signatures():
    rows = checked('screening.json')['images']
    for path, digest in PINS.items():
        ensure(sha(ROOT/path)==digest, 'Changed source '+path)
        if path.endswith('.json'):
            rows.extend(read(ROOT/path)['images'])
    return [s for s in rows if s.get('sha256')]


def verify_images():
    pairs = inventory()
    records = {r['image_id']:r for r,_ in pairs}
    ensure(Counter(a['native_id'] for _,a in pairs)=={361:41,626:15,181:7},'Inventory mismatch')
    ensure(len({a['original_annotation']['id'] for _,a in pairs})==63, 'Repeated LVIS ID')
    for k in ('source_photo_id','sha256','decoded_pixel_sha256'):
        ensure(len({r[k] for r in records.values()})==len(records),'Repeated '+k)
    registry = signatures()
    eligible = checked('eligibility-manifest.json')
    prior = {r['image_id']:r for r in eligible['rows']}
    full = checked('full-local-native-inventory.json')['photos']
    blocked = exclusions(checked('combined-training-readiness.json')['source_rows'], eligible['rows'], full)
    manifests = {key:checked(key+'/approved-manifest.json')['images'] for key in ('phase7-v1','phase8b-v1')}
    result = {}
    for ident, r in records.items():
        key = 'phase7-v1' if r['source']=='phase7_LVIS' else 'phase8b-v1'
        m, = [m for m in manifests[key] if m['coco_image_id']==int(ident.split(':')[1])]
        s, = [x for x in registry if x['image_id']==ident]
        grant = grants(m,r)
        group = m['identity_decision']['known_source_group']
        ensure(s['source_identity']==r['source_photo_id'] and s['sha256']==r['sha256']
               and s['proposed_split']==m['proposed_partition']==r['split']=='train'
               and not m['identity_decision']['quarantined']
               and s['identity_group']==group==r.get('original_source_group',group), 'Scope/group mismatch')
        history = prior.get(ident)
        if history:
            ensure(history['sha256']==r['sha256'] and history['source_photo_id']==r['source_photo_id'],
                   'History mismatch')
        else:
            ensure(ident in eligible['excluded_no_supported_positive'],'Unknown partition')
        cohort = history['internal_partition'] if history else 'inactive_expansion'
        tokens = {ident,group,r['source_photo_id'],r['known_source_component'],r['sha256'],
                  *m['identity_decision']['creator_aliases']}
        ensure(bool(tokens & blocked)==(cohort=='inner_development'),'Unexpected blocked identity')
        path = ROOT/'data/lvis/image-pilots'/key/s['file']
        ensure(path.name==f"{m['coco_image_id']:012}.jpg" and sha(path)==r['sha256'],'Photograph changed')
        with Image.open(path) as im:
            ensure(im.size==(s['width'],s['height'])==(m['width'],m['height']) and im.getexif().get(274,1)==1,
                   'Frame mismatch')
            sig = signature(im)
        ensure(all(sig[k]==s[k] for k in ('decoded_pixel_sha256','dhash64','phash63'))
               and sig['decoded_pixel_sha256']==r['decoded_pixel_sha256'],'Signature changed')
        hits = []
        for other in registry:
            if ident==other['image_id']:
                continue
            flag = duplicate(s,other)
            if other['source_identity']==r['source_photo_id'] or flag:
                hits.append([other['image_id'],flag or 'shared_source'])
        result[ident] = dict(cohort=cohort, path=str(path.relative_to(ROOT)), image_sha256=r['sha256'],
            dimensions=[m['width'],m['height']], source_photo_id=r['source_photo_id'], grant=grant,
            source_component=r['known_source_component'], acquisition_group=group, source=r['source'],
            asset=m['original_source_asset_url'], matches=hits, known_protected=bool(tokens & blocked),
            physical_capture_group_verified=False)
        for photo,a in pairs:
            if photo['image_id']==ident:
                raw=a['original_annotation']
                ensure(raw in m['original_lvis_furniture_annotations'] and raw['category_id']==a['native_id']
                       and a['comparison_group']==CLASSES[a['native_id']] and raw['image_id']==m['coco_image_id']
                       and a['native_dataset']=='LVIS' and a['has_mask'], 'Acquired annotation differs')
    return result, dict(registry=len(registry), both_signatures=sum(bool(s.get('dhash64') and s.get('phash63')) for s in registry))


def verify_publisher(images):
    ensure(sha(ARCHIVE)==DIGEST,'LVIS changed')
    photos = {int(k.split(':')[1]):v for k,v in images.items()}
    objects = {a['original_annotation']['id']:a['original_annotation'] for _,a in inventory()}
    categories = dict(CLASSES)
    for kind, row in json_entries(ARCHIVE, ARCHIVE.stem):
        if kind not in ('images','annotations','categories'):
            continue
        key = row['id']
        if kind=='images' and key in photos:
            p = photos.pop(key)
            ensure([row['width'],row['height']]==p['dimensions'] and row['flickr_url']==p['asset'],'LVIS image mismatch')
        elif kind=='annotations' and key in objects:
            ensure(row==objects.pop(key),'LVIS changed')
        elif kind=='categories' and key in categories:
            ensure(row['name']==categories.pop(key),'Category mismatch')
    ensure(not (photos or objects or categories),'Incomplete publisher verification')


if __name__=='__main__':
    images,stats = verify_images()
    print(len(images),stats,[p['matches'] for p in images.values() if p['matches']],flush=True)
    verify_publisher(images)
    print('LVIS verified')
