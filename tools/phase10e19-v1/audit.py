"""Offline decision record for the three E18 IDs. No credential or HTTP client."""
import argparse
import collections
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/phase10e18-v1'))
from prepare import OUT, canonical, checked, ensure, sha
from source_verify import json_entries
from furniture_bench.geometry import iou
from furniture_bench.persistence import atomic_json

TARGETS = {
    141346: ('5272477146', 1051, 'table_lamp', [511361, 511362, 511363]),
    28281: ('5187802452', 361, 'desk', [718875, 718876]),
    42492: ('7375922896', 181, 'cabinet', [253001, 253002, 253003, 253004, 253005]),
}
E9 = ROOT / 'reports/phase10e9-v1'
E10 = ROOT / 'reports/phase10e10-v1'
LIMITS = dict(max_ids=3, photo_bodies=0, max_transfer_bytes=2_000_000,
              max_storage_bytes=8*2**20, maximum_evidence_requests_per_id=1, stop_on_restriction=True)
PROPOSAL_HASH = '1cce1b629c911f62d5c93beb7548ffa3fd7e649ae77b0c9312da2d50e6fae0b7'


def read(path):
    return json.loads(path.read_bytes())


def preserved(name):
    rel = 'data/coco/rights-audits/phase10e8-v1/' + name
    path = ROOT / rel
    ensure(sha(path) == read(E9/'artifact-seal.json')['private_files'][rel], 'Saved audit changed: '+name)
    return read(path)


def scope(doc):
    ensure(doc['evidence_limits'] == LIMITS and doc['substitutions'] is False
           and not doc['acquisition_ready_ids'] and doc['subsequent_separate_photo_approval'] is True,
           'Approval bounds differ')
    rows = doc['records']
    ensure([r['image_id'] for r in rows] == [f'coco2017:{i:012}' for i in TARGETS], 'ID list differs')
    for number, row in zip(TARGETS, rows):
        source, _, label, ids = TARGETS[number]
        ensure(row['source_photo_id']=='flickr-photo:'+source and row['source_page']=='https://www.flickr.com/photo.gne?id='+source
               and row['object_url']==f'https://s3.amazonaws.com/images.cocodataset.org/train2017/{number:012}.jpg'
               and row['lvis_counts'][label]==len(ids) and set(ids)<=set(row['lvis_ids']), 'Source or target differs')
    return dict(zip(TARGETS, rows))


def publisher(path, expected_hash):
    ensure(sha(path)==expected_hash, 'Publisher file changed')
    imgs, categories, licences = {}, {}, {}
    instances = {i:{} for i in TARGETS}
    for kind, r in json_entries(path, path.stem if path.suffix=='.zip' else None):
        if kind=='images' and r['id'] in TARGETS:
            ensure(r['id'] not in imgs, 'Duplicate image record')
            imgs[r['id']] = r
        elif kind=='annotations' and r['image_id'] in TARGETS:
            objects = instances[r['image_id']]
            ensure(r['id'] not in objects, 'Duplicate native instance')
            objects[r['id']] = r
        elif kind=='categories':
            categories[r['id']] = r
        elif kind=='licenses':
            licences[r['id']] = r
    ensure(set(imgs)==set(TARGETS), 'Missing source photos')
    return imgs, instances, categories, licences


def xyxy(raw):
    x,y,w,h = raw['bbox']
    return [x,y,x+w,y+h]


def target_geometry(raw, dims):
    w,h = dims
    x,y,right,bottom = xyxy(raw)
    ensure(0<=x<right<=w and 0<=y<bottom<=h and raw['area']>0, 'Invalid native box')
    polygons = raw['segmentation']
    ensure(isinstance(polygons,list) and polygons, 'Missing polygon mask')
    vertices = []
    for poly in polygons:
        ensure(len(poly)>=6 and len(poly)%2==0 and all(math.isfinite(v) for v in poly), 'Malformed polygon')
        points = list(zip(poly[::2],poly[1::2]))
        ensure(all(0<=u<=w and 0<=v<=h for u,v in points), 'Out-of-frame polygon')
        area2 = sum(u*b-v*a for (u,v),(a,b) in zip(points,points[1:]+points[:1]))
        ensure(abs(area2)>1e-9, 'Degenerate polygon')
        vertices.extend(points)
    xs,ys=zip(*vertices)
    delta=max(abs(a-b) for a,b in zip(xyxy(raw),[min(xs),min(ys),max(xs),max(ys)]))
    ensure(delta<=0.02, 'Mask and box extents differ beyond two-decimal rounding')
    return dict(id=raw['id'], bbox_xywh=raw['bbox'], mask_sha256=canonical(polygons),
                polygon_count=len(polygons), annotation_sha256=canonical(raw),
                extent_discrepancy_pixels=round(delta,8))


def distinct(records):
    for field in ('id','bbox_xywh','mask_sha256'):
        ensure(len({canonical(r[field]) for r in records})==len(records), 'Duplicate '+field)


def identity_rows():
    registry = preserved('historical-exclusion-registry.json')
    partitions = collections.defaultdict(set)
    for row in checked('eligibility-manifest.json')['rows']:
        partitions[row['internal_partition']].update((row['image_id'],row['source_photo_id']))
    for row in checked('combined-training-readiness.json')['source_rows']:
        partitions['combined_'+row['split']].update((row['image_id'],row['source_photo_id']))
    for row in checked('proposed-image-acquisition.json')['images']:
        partitions['phase5_'+row['proposed_split']].update((row['image_id'],row['source_identity']))
    for field in ('image_ids','source_photo_ids','previous_attempted_or_paused_ids'):
        partitions[field].update(registry[field])
    return partitions


def verify_history(approved):
    registry = preserved('historical-exclusion-registry.json')
    prior = preserved('identity-audit.json')['records']
    for row in approved.values():
        saved, = [r for r in prior if r['image_id'] == row['image_id']]
        ensure(saved['source_photo_id'] == row['source_photo_id'], 'Identity audit mismatch')
        ensure(not any(saved[k] for k in (
            'flags', 'partition_assigned', 'group_verified', 'known_creator_group_overlap',
            'known_project_source_overlap', 'local_filename_matches', 'metadata_creator_aliases'
        )), 'Reconcile changed identity evidence')
        tokens = {row['image_id'], row['source_photo_id']}
        ensure(tokens.isdisjoint(registry['source_groups']) and
               all(tokens.isdisjoint(ids) for ids in registry['source_group_evidence'].values()),
               'Existing source group requires review')
    credits = read(E9/'annotation-provenance.json')
    for publisher_name in ('LVIS', 'COCO'):
        record = credits[publisher_name]
        ensure(record['license'] == 'https://creativecommons.org/licenses/by/4.0/' and
               sha(ROOT/record['prior_record']) == record['prior_record_sha256'],
               'Annotation provenance changed')


def access_record():
    policy=read(E9/'source-access-evidence.json')
    ensure(sha(ROOT/policy['response_file'])==policy['response_body_sha256'] and
           policy['applicable_rule']=='User-agent: *; Disallow: /','Reassess access evidence')
    api=read(E10/'API-access-assessment.json')['flickr']
    ensure(api['API_key_required'] and api['permission_for_intended_commercial_ML_use_not_established'] is True,
           'Reassess API permission')
    receipts=read(E10/'source-evidence-index.json')['records']
    sdk,=[r for r in receipts if r['url']==api['SDK_evidence']]
    ensure(sha(ROOT/sdk['file'])==sdk['sha256'],'SDK evidence changed')
    return dict(policy_url=policy['policy_URL'], policy_checked=policy['checked_utc'],
                policy_body_sha256=policy['response_body_sha256'], source_page_route='closed',
                api_documentation=sdk['url'], api_documentation_retrieved=sdk['checked_utc'],
                api_documentation_sha256=sdk['sha256'], api_key_required=True, credentials_inspected=False,
                intended_use_permission_documented=False, remote_requests=0,
                reason='No documented permitted API access or independently supplied grant for this scope.')


def decision(r, row, matches):
    ensure(r['image_id']==row['image_id'] and r['source_photo_id']==row['source_photo_id']
           and r['source_resolver_url']==row['source_page'], 'Rights identity mismatch')
    ensure(r['metadata_photo_licence_id'] == 4 and
           r['metadata_photo_licence_URL'] == 'http://creativecommons.org/licenses/by/2.0/'
           and [r['width'], r['height']] == row['dimensions'], 'Reconcile metadata claim')
    ensure(r['rights_status']=='B_unresolved_rights' and r['photograph_license_verified'] is None
           and r['photographer_or_rights_holder_verified'] is None and r['licence_evidence_URL'] is None
           and r['rights_verified_utc'] is None and r['source_group_identity'] == 'unverified'
           and not r['metadata_creator_aliases'] and not r['identity_flags'], 'Reassess changed rights or aliases')
    return dict(status='B', reason='COCO metadata claim only. No creator attribution or independent photo licence evidence.',
                prior_audit_utc=r['audited_utc'], photo_evidence_url=None, photo_evidence_retrieved_utc=None,
                creator_or_rights_holder=None, verified_licence=None, allowed_training_use='unestablished',
                attribution='Unfulfilled. Obtain creator credit, source, licence and notices, and record modifications.',
                known_id_matches=matches, creator_and_capture_independence='unknown', image_content_checked=False,
                visual_suitability='unknown', acquisition_eligible=False, training_admitted=False)


def audit():
    proposal=OUT/'conditional-acquisition.json'
    ensure(sha(proposal)==PROPOSAL_HASH,'Frozen E18 proposal changed')
    approved=scope(read(proposal))
    verify_history(approved)
    access=access_record()
    partitions=identity_rows()
    rights={r['image_id']:r for r in checked('rights-by-ID.json')['records']}
    earlier=preserved('local-candidate-audit.json')
    cache=preserved('LVIS-existing-annotation-audit.json')
    streams=preserved('LVIS-selected-stream-cache.json')
    lvis_source,=[r for r in cache['archives'] if r['path'].endswith('train.json.zip')]
    co,boxes,classes,licences=publisher(ROOT/earlier['source'],earlier['source_sha256'])
    ensure(licences[4]['url'] == 'http://creativecommons.org/licenses/by/2.0/', 'COCO licence mismatch')
    lv,masks,names,_=publisher(ROOT/lvis_source['path'],lvis_source['sha256'])
    records=[]
    for number,row in approved.items():
        ident=row['image_id']
        photo=co[number]
        source,cid,label,target_ids=TARGETS[number]
        old,=[r for r in earlier['records'] if r['image_id']==ident]
        ensure(photo==old['native_image'] and photo['license']==4 and
               photo['flickr_url'].split('/')[-1].split('_')[0]==source and
               photo['coco_url']==f'http://images.cocodataset.org/train2017/{number:012}.jpg'
               and [photo['width'],photo['height']]==row['dimensions'],'COCO identity changed')
        ensure(lv[number]==streams['images'][str(number)] and all(photo[k]==lv[number][k] for k in
               ('id','width','height','license','coco_url','flickr_url')), 'LVIS photo mismatch')
        originals=[a['original_annotation'] for a in old['native_annotations']]
        ensure({a['id']:a for a in originals}==boxes[number], 'COCO instances differ')
        selected=[a for a in cache['annotations'] if a['original_annotation']['image_id']==number]
        items={a['original_annotation']['id']:a for a in selected}
        ensure(len(items)==len(selected), 'Duplicate cached LVIS instance')
        ensure(sorted(items)==sorted(row['lvis_ids']) and all(a['original_annotation']==masks[number][k]
               and names[masks[number][k]['category_id']]['name']==a['native_label'] for k,a in items.items()), 'LVIS cache mismatch')
        ensure(names[cid]['name']==label and sorted(a['id'] for a in masks[number].values() if a['category_id']==cid)==target_ids,
               'Target ID/category mismatch')
        ensure(cid not in lv[number]['neg_category_ids'], 'Contradictory LVIS flags')
        native=[masks[number][k] for k in target_ids]
        geometry=[target_geometry(a,row['dimensions']) for a in native]
        distinct(geometry)
        pairs=[dict(ids=[a['id'],b['id']],bbox_iou=round(iou(xyxy(a),xyxy(b)),6))
               for a,b in itertools.combinations(native,2)]
        matches=sorted(k for k,values in partitions.items() if {ident,row['source_photo_id']} & values)
        furniture=[a for a in originals if a['category_id'] in (62,63,65,67)]
        ensure(sorted(a['id'] for a in furniture)==sorted(row['coco_ids']), 'COCO furniture IDs changed')
        conflicts=[dict(lvis_id=a['id'],coco_id=b['id'],category=classes[b['category_id']]['name'],
                        bbox_iou=round(iou(xyxy(a),xyxy(b)),6)) for a in native for b in furniture if iou(xyxy(a),xyxy(b))>=0.5]
        records.append(dict(coco_image_id=number,source_photo_id=row['source_photo_id'],source_page_unrequested=row['source_page'],
            object_url_unrequested=row['object_url'],native_image=photo,metadata_licence_claim=licences[photo['license']],
            rights=decision(rights[ident],row,matches), native_name=label,native_category_id=cid,
            target_instances=geometry, within_target_pairs=pairs,cross_dataset_iou_ge_half=conflicts,
            lvis_not_exhaustive_category_ids=lv[number]['not_exhaustive_category_ids'],
            lvis_neg_category_ids=lv[number]['neg_category_ids'],native_target_nonexhaustive=cid in lv[number]['not_exhaustive_category_ids'],
            physical_objects_distinct=None,full_project_completeness='unknown',active=False,
            all_coco_instances_reconciled=len(originals),coco_furniture_ids=row['coco_ids'],
            lvis_shortlist_ids=row['lvis_ids']))
    return dict(schema='phase10e19-offline-evidence-v1', proposal_sha256=PROPOSAL_HASH,limits=LIMITS,
                access=access,provider_transfer_bytes=0,photo_bodies=0,model_calls=0,training_updates=0,
                annotation_licence='CC BY 4.0',annotation_frame='original pixel XYWH boxes and XY polygon vertices',
                coco_source=dict(path=earlier['source'],sha256=earlier['source_sha256']),lvis_source=lvis_source,
                registry_token_counts={k:len(v) for k,v in partitions.items()}, records=records,
                acquisition_ready_ids=[],training_labels_added=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true',help='Publish only to a fresh audit path')
    args=parser.parse_args()
    path=HERE/'evidence.json'
    result=audit()
    if args.write:
        ensure(len(json.dumps(result,indent=2).encode())<128*1024,'Unexpected report size')
        atomic_json(path,result,overwrite=False)
    ensure(read(path)==result,'Audit replay differs')
    print('Exact three-ID audit verified')
