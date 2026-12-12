"""Replay existing E5 arrays only. Model candidates and source annotations never share a label store."""
from pathlib import Path

import numpy as np

from prepare import CATEGORIES, ROOT, checked, ensure, sha
from furniture_bench.geometry import clip_box, iou, nms, intersection_area

CACHE = ROOT/'data/open-images/experiments/phase10e6-training-query-cache-v1'


def replay(arrays, p):
    photo=p['photo']
    w,h=photo['width'],photo['height']
    query=arrays['query_ids']; scores=arrays['scores']; boxes=arrays['original_xyxy_pixels']
    ensure(np.array_equal(query,np.arange(3600)) and scores.shape==(3600,7) and boxes.shape==(3600,4),
           'Prediction layout changed')
    ensure(np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1)) and np.isfinite(boxes).all(),'Invalid predictions')
    norm=arrays['original_xyxy_normalized']
    ensure(np.allclose(boxes,norm*[w,h,w,h],rtol=0,atol=1e-7),'Cached pixel coordinate mismatch')
    square=arrays['square_cxcywh'].astype(float)
    restored=np.column_stack((square[:,:2]-square[:,2:]/2,square[:,:2]+square[:,2:]/2))*max(w,h)
    ensure(np.allclose(restored,boxes,rtol=0,atol=1e-7),'Padded-square frame mismatch')
    raw=[]
    for idx in np.flatnonzero(scores.max(axis=1)>=0.5):
        label=CATEGORIES[int(scores[idx].argmax())]
        clipped=clip_box(boxes[idx],w,h)
        if clipped is not None:
            raw.append(dict(query=int(idx),label=label,score=float(scores[idx].max()),box=list(clipped),
                            unclipped_box=boxes[idx].tolist(),scores=scores[idx].tolist()))
    result=nms(raw,.5)
    for a in result:
        a.update(image_id=p['image_id'],image_sha256=photo['image_sha256'],source_group=p['source_group'],
                 candidate_only=True,active=False,score_is_calibrated=False)
        flags=['partial_annotation','unverified_category_and_extent','E5_confidence_inflation']
        if a['unclipped_box']!=a['box']:
            flags.append('clipped_to_original')
        hits=[r['id'] for r in p['context'] if (r['protect_furniture'] or r['native_ignored'] or r['uncertain_part'])
              and iou(a['box'],r['box'])>0]
        if hits:
            flags.append('intersects_native_protected_context')
        else:
            flags.append('no_protected_native_match_unknown')
        if any(intersection_area(a['box'],r['box_pixels']) for r in p['restricted']):
            flags.append('intersects_prior_restricted_region')
        if any(intersection_area(a['box'],r['box_pixels']) for r in p['prior_local_negative_evidence']):
            flags.append('intersects_scoped_Chair_negative_evidence')
        a['protected_native_ids']=hits
        a['uncertainty']=flags
    return result


def proposal_bundle(rows):
    cfg=checked('binding.json')
    ensure(tuple(cfg['classes'])==tuple(CATEGORIES),'Changed prompt category order')
    permitted={p['image_id']:p for p in rows if p['historical_cohort']=='optimization59' and not p['blocked_group_overlap']}
    records=checked('raw-complete.json')['records']
    ensure(len(records)==len(permitted)==59 and {r['image_id'] for r in records}==set(permitted),'Cache partition differs')
    candidates=[];sources=[]
    for receipt in records:
        p=permitted[receipt['image_id']];photo=p['photo']
        ensure(receipt['internal_partition']=='optimization' and receipt['historical_partition']=='train'
               and receipt['source_group']==p['source_group'] and receipt['source_sha256']==photo['image_sha256']
               and [receipt['width'],receipt['height']]==[photo['width'],photo['height']]
               and receipt['checkpoint_sha256']==cfg['checkpoint_sha256']
               and receipt['binding_sha256']==sha(CACHE/'binding.json'),'Cache evidence mismatch')
        path=CACHE/receipt['file']
        ensure(path.parent==CACHE/'queries' and sha(path)==receipt['sha256'],'Cache hash mismatch')
        with np.load(path,allow_pickle=False) as arrays:
            candidates.extend(replay(arrays,p))
        sources.append({k:receipt[k] for k in ('image_id','file','sha256','source_sha256','source_group','precision')})
    return dict(schema='cpu-saved-prediction-proposals-v1',model=cfg['checkpoint'],model_sha256=cfg['checkpoint_sha256'],
                classes=cfg['classes'],prompts=cfg['prompts'],preprocessing=cfg['preprocessing'],score_floor=.5,
                class_aware_nms_iou=.5,activation=False,raw_cache=str(CACHE.relative_to(ROOT)),source_receipts=sources,
                new_model_calls=0,proposals=candidates)


def acquisition():
    # Exact existing IDs selected for a standalone-lamp subtype, desks and cabinetry.
    ids=['coco2017:000000141346','coco2017:000000028281','coco2017:000000042492']
    coco={r['image_id']:r for r in checked('candidate-annotation-inventory.json')['records']}
    lvis={r['image_id']:r for r in checked('LVIS-annotations-by-ID.json')['records']}
    rights={r['image_id']:r for r in checked('rights-by-ID.json')['records']}
    result=[]
    for ident in ids:
        c,l,r=coco[ident],lvis[ident],rights[ident]
        ensure(c['source_photo_id']==l['source_photo_id']==r['source_photo_id']
               and r['rights_status']=='B_unresolved_rights','Reassess changed acquisition evidence')
        result.append(dict(image_id=ident,source_photo_id=c['source_photo_id'],source_page=r['source_resolver_url'],
                           object_url=c['official_image_URL'],dimensions=[c['width'],c['height']],
                           coco_furniture=c['furniture_annotation_support'],coco_ids=c['native_annotation_IDs'],
                           lvis_counts=l['native_instance_counts'],lvis_ids=l['native_annotation_IDs'],
                           rights=r['rights_status'],confirmed_training_boxes=0,creator_group_verified=False,
                           intended_use='training-side only, unassigned',size_estimate=c['estimated_image_bytes']))
    return dict(schema='conditional-three-source-receipts-v1',records=result,acquisition_ready_ids=[],
                current_rights_supported_survivors=0,verified_source_grants_required=3,substitutions=False,
                evidence_stage='Use only independently supplied photo-specific grants or documented provider-permitted access. No scraping, retries of blocked routes or automatic outreach.',
                separate_approval_for_evidence=True,evidence_limits=dict(max_ids=3,photo_bodies=0,max_transfer_bytes=2000000,
                max_storage_bytes=8388608,maximum_evidence_requests_per_id=1,stop_on_restriction=True),
                subsequent_separate_photo_approval=True,photo_limits=dict(max_objects=3,attempts_per_object=1,
                max_bytes_per_object=3145728,cumulative_transfer_cap=10000000,storage_cap=33554432),
                destination='data/licensed-rooms/image-pilots/phase10e18-acquisition-v1/',
                scope='Require eligible provenance, rights to intended use, attribution, source/capture groups disjoint from evaluation, exact survivor IDs, no replacements. Preserve original native annotations. Screen registration/room suitability after acquisition.')
