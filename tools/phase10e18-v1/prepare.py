"""Offline native annotations and separate draft proposals. No detector entry point."""
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools/phase10e15-v1'))
from intake15 import CATEGORIES, FRAME, validate_source
from furniture_bench.persistence import atomic_json
from furniture_bench.geometry import intersection_area as box_intersection

OUT = ROOT / 'data/licensed-rooms/preparation/phase10e18-v1'
SCENE = json.loads((HERE/'scene-inspection.json').read_bytes())['records']
INPUTS = json.loads((HERE/'inputs.json').read_bytes())
STRICT = {
    'OpenImages': {'Chair':'chair', 'Couch':'sofa', 'Bed':'bed', 'Filing cabinet':'cabinet'},
    'LVIS': {'chair':'chair', 'armchair':'chair', 'rocking_chair':'chair', 'sofa':'sofa',
             'bed':'bed', 'coffee_table':'table', 'file_cabinet':'cabinet'},
    'COCO': {'chair':'chair', 'bed':'bed', 'couch':'sofa'},
}


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(suffix):
    path, = [p for p in INPUTS if p.endswith('/'+suffix)]
    raw = (ROOT/path).read_bytes()
    ensure(hashlib.sha256(raw).hexdigest()==INPUTS[path], 'Changed input: '+path)
    return json.loads(raw)


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def token_set(row):
    return {row[k] for k in ('image_id','sha256','source_photo_id','known_source_component','original_source_group') if row.get(k)}


def exclusions(ready, eligibility, photo_rows):
    oi = checked('proposed-image-acquisition.json')['images']
    excluded = set()
    aliases = []
    for r in ready:
        tokens = token_set(r)
        aliases.append(tokens)
        if r['split'] != 'train':
            excluded.update(tokens)
    for r in eligibility:
        if r['internal_partition'] != 'optimization':
            excluded.update((r['sha256'],r['image_id'],r['source_photo_id'],r['identity_group']))
    for suffix in ('acquisition-manifest-v2.json','proposed-image-acquisition-v1.json',
                   'phase7-v1/approved-manifest.json','phase8b-v1/approved-manifest.json'):
        for r in checked(suffix)['images']:
            group={r[k] for k in ('image_id','source_identity','source_photo_id','identity_group','known_source_group') if r.get(k)}
            if 'coco_image_id' in r:
                group.add(f"coco2017:{r['coco_image_id']:012}")
            decision=r.get('identity_decision',{})
            group.update(decision.get('creator_aliases',[]))
            if decision.get('known_source_group'):
                group.add(decision['known_source_group'])
            for k in ('author_profile_url','creator_url'):
                if r.get(k):
                    group.add('flickr-account:'+r[k].rstrip('/').split('/')[-1].lower())
            aliases.append(group)
            if (r.get('proposed_split') or r['proposed_partition'])!='train':
                excluded.update(group)
    for r in oi:
        tokens = {r['image_id'],r['identity_group'],r['source_identity'],
                  'flickr-account:'+r['author_profile_url'].rstrip('/').split('/')[-1].lower()}
        aliases.append(tokens)
        if r['proposed_split'] != 'train':
            excluded.update(tokens)
    for r in checked('screening.json')['images']:
        if r['proposed_split'] != 'train' and r.get('sha256'):
            excluded.add(r['sha256'])
    aliases.extend({p['image_id'],p['source_group'],p['rights']['creator_group'],p['rights']['source_photo_id'],
                    p['sha256']} for p in photo_rows)
    while True:
        before = len(excluded)
        for group in aliases:
            if excluded & group:
                excluded.update(group)
        if len(excluded)==before:
            return excluded


def native_record(p, a):
    """Reconstruct bounds from original coordinate units, leaving native masks intact."""
    raw = a['original_annotation']
    ensure(canonical(raw)==a['original_annotation_sha256'], 'Native row fingerprint changed')
    w,h=p['width'],p['height']
    if a['dataset']=='OpenImages':
        ensure(raw['ImageID']==p['image_id'] and raw['LabelName']==a['native_category_id'], 'OI annotation identity')
        pixels=[float(raw[k])*scale for k,scale in zip(('XMin','YMin','XMax','YMax'),(w,h,w,h))]
    else:
        ensure(p['image_id']==f"coco2017:{raw['image_id']:012}" and raw['category_id']==a['native_category_id']
               and a['annotation_key']==f"{a['dataset']}:{raw['id']}", 'Instance annotation identity')
        x,y,bw,bh=raw['bbox']
        pixels=[x,y,x+bw,y+bh]
    ensure(0<=pixels[0]<pixels[2]<=w and 0<=pixels[1]<pixels[3]<=h,'Native box outside image')
    ensure(all(math.isclose(v,s*b,abs_tol=1e-7,rel_tol=0) for v,s,b in zip(pixels,(w,h,w,h),a['box'])), 'Registration differs')
    return dict(id=a['annotation_key'],box=pixels,native_label=a['native_label'],native_category_id=a['native_category_id'],
                native_annotation=raw,native_sha256=a['original_annotation_sha256'],original_source=a['source'],
                source_file_sha256=a['source_sha256'],dataset=a['dataset'],native_ignored=a['native_ignored'],
                protect_furniture=a['protect_furniture'],uncertain_part=a['part_or_semantics_unresolved'])


def bound_key(dataset, native_id, raw):
    if dataset=='OpenImages':
        if 'box' in raw:
            box=raw['box']
        else:
            box=[float(raw[k]) for k in ('XMin','YMin','XMax','YMax')]
        return dataset,str(native_id),tuple(box)
    return dataset,str(native_id),raw['id']


def geometry_issues(rec,w,h):
    """High-specificity extra-object screen. A withheld source mask is still preserved."""
    seg=rec['native_annotation'].get('segmentation')
    if not seg:
        return []
    if not isinstance(seg,list):
        return ['nonpolygon_mask']
    xs,ys=[],[]
    for poly in seg:
        if len(poly)<6 or len(poly)%2 or not all(math.isfinite(v) for v in poly):
            return ['invalid_polygon']
        xs.extend(poly[::2]);ys.extend(poly[1::2])
    extent=[min(xs),min(ys),max(xs),max(ys)]
    if not (0<=extent[0]<extent[2]<=w and 0<=extent[1]<extent[3]<=h):
        return ['polygon_outside_image']
    return ['mask_box_extent_differs'] if max(abs(a-b) for a,b in zip(extent,rec['box']))>2 else []


def near_object(a,b):
    hit=box_intersection(a,b)
    smaller=min((x[2]-x[0])*(x[3]-x[1]) for x in (a,b))
    return smaller>0 and hit/smaller>=0.30


def prepare_photo(p, hist, old, overlays, restricted, negative, excluded):
    ident=p['image_id']; rights=p['rights']
    ensure(hist['split']=='train' and hist['sha256']==p['sha256']
           and hist['source_photo_id']==rights['source_photo_id'] and rights['image_id']==ident,
           'Source photograph binding failed')
    ensure((hist.get('quarantine_status')=='not_in_prior_prospective_quarantine' or
            hist.get('screening')=='assistant_only_provisional_native_positive')
           and hist['rights_status']=='saved_photo_specific_grant_verified_in_preserved_prior_audit'
           and rights['license_url']=='https://creativecommons.org/licenses/by/2.0/'
           and rights['annotation_license']=='https://creativecommons.org/licenses/by/4.0/'
           and all(rights[k] for k in ('creator','source_url','original_verification_utc')), 'Photo rights outside policy')
    for field in ('evidence','rights_record'):
        filename=rights['evidence_file' if field=='evidence' else field]
        ensure(sha(ROOT/filename)==rights[field+'_sha256'], 'Attribution evidence changed')
    blocked = bool(token_set(hist) & excluded or {rights['creator_group'],p['source_group']} & excluded)
    ensure(not blocked,'Training scope intersects protected identity; stop before opening photo')
    content=(ROOT/p['path']).read_bytes()
    ensure(hashlib.sha256(content).hexdigest()==p['sha256'],'Image SHA mismatch')
    with Image.open(io.BytesIO(content)) as im:
        ensure(im.getexif().get(274,1)==1 and im.size==(p['width'],p['height']), 'EXIF/native frame requires separate registration')
        im.verify()
    accepted={}
    if old:
        ensure(old['internal_partition']=='optimization' and old['sha256']==p['sha256'] and old['identity_group']==p['source_group'],
               'Historical optimizer identity changed')
        accepted={bound_key(a['native_dataset'],a['native_id'],a['original_annotation']):a
                  for a in old['annotations'] if not a['ignore']}
    historical={bound_key(a['native_dataset'],a['native_id'],a['original_annotation']) for a in hist['resolved_targets']}
    seen=set(); rows=[]
    for a in p['annotations']:
        r=native_record(p,a)
        ensure(r['id'] not in seen,'Duplicate native key');seen.add(r['id'])
        k=bound_key(r['dataset'],r['native_category_id'],r['native_annotation'])
        cat=STRICT[r['dataset']].get(r['native_label'])
        r.update(suggested_category=cat,active=False,mask_checks=geometry_issues(r,p['width'],p['height']))
        if k in accepted:
            ensure(cat==accepted[k]['label'] and not r['native_ignored'] and list(accepted[k]['box'])==a['box'],
                   'Historical positive binding differs')
            disposition='existing_positive'
        elif (k in historical or r['id'] in overlays or (r['dataset']=='LVIS' and
                r['native_annotation']['id'] in hist.get('unresolved_native_annotation_ids',[]))):
            disposition='historically_masked'
        elif blocked or not cat or r['native_ignored'] or r['uncertain_part'] or r['mask_checks']:
            disposition='native_context_only'
        else:
            disposition='additional_native_candidate'
        r['disposition']=disposition
        rows.append(r)
    ensure(sum(r['disposition']=='existing_positive' for r in rows)==len(accepted),'Historical positive missing')
    for r in rows:
        if r['disposition']!='additional_native_candidate':
            continue
        # Compare against all other source representations, including simultaneous new rows.
        # No order-dependent winner and no merging of same-scene COCO/LVIS objects.
        aliases=[s['id'] for s in rows if s is not r and (s['protect_furniture'] or s['uncertain_part'] or s['native_ignored'])
                 and near_object(s['box'],r['box'])]
        hits=[x['reason'] for x in restricted if box_intersection(x['box_pixels'],r['box'])>0]
        if r['suggested_category']=='chair' and any(box_intersection(x['box_pixels'],r['box']) for x in negative):
            hits.append('prior scoped Chair-negative region')
        r.update(possible_overlapping_objects=aliases,restricted_intersections=hits)
        if aliases or hits:
            r['disposition']='possible_alias_or_protected'
    scene = {r['annotation_key']:r for r in SCENE if r['image_id']==ident}
    for r in rows:
        review=scene.get(r['id'])
        if review:
            ensure(review['image_sha256']==p['sha256'] and review['native_sha256']==r['native_sha256'],
                   'Scene assessment refers to different pixels or annotation')
            r['assistant_scene_assessment']=review['observation']
            r['human_reviewed']=False
        if r['disposition']=='additional_native_candidate':
            if not review or review['disposition']!='retain_native':
                r['disposition']='withheld_after_scene_inspection'
        elif review:
            ensure(review['disposition']=='keep_masked' and r['disposition']=='historically_masked',
                   'Historical scene-review restriction differs')
    photo=dict(image_sha256=p['sha256'],width=p['width'],height=p['height'],box_frame=FRAME)
    envelopes=[]
    for dataset in sorted(STRICT):
        positives=[r for r in rows if r['dataset']==dataset and r['disposition'] in ('existing_positive','additional_native_candidate') and not blocked]
        if not positives:
            continue
        sources={r['source_file_sha256'] for r in positives}
        ensure(len(sources)==1, 'Mixed source files in envelope')
        envelope=dict(schema='modern-room-source-annotations-v1',**photo,source_id=dataset+'/'+ident,
                      annotation_license=rights['annotation_license'],source_file_sha256=sources.pop(),annotations=positives)
        validate_source(envelope,photo)
        envelopes.append(envelope)
    return dict(image_id=ident,photo=photo,path=p['path'],rights=rights,source_group=p['source_group'],
                known_groups=sorted({hist['known_source_component'],rights['creator_group'],p['source_group']} |
                                    ({hist['original_source_group']} if 'original_source_group' in hist else set())),
                historical_cohort=p['cohort'],blocked_group_overlap=blocked,source_scopes=p['native_source_scopes'],historical_targets=hist['resolved_targets'],
                coverage={c:'unknown' for c in CATEGORIES},restricted=restricted,prior_local_negative_evidence=negative,
                context=rows,envelopes=envelopes,active=False,absent_labels_are_negatives=False)


def build():
    full=checked('full-local-native-inventory.json')
    catalog=checked('combined-training-readiness.json')
    ready=catalog['source_rows']
    old=checked('eligibility-manifest.json')
    optim={r['image_id']:r for r in old['rows'] if r['internal_partition']=='optimization'}
    inactive=set(old['excluded_no_supported_positive'])
    expected=set(optim)|inactive
    ensure(len({p['sha256'] for p in full['photos']})==len(full['photos']) and
           len({p['rights']['source_photo_id'] for p in full['photos']})==len(full['photos']), 'Duplicate photo bytes/source')
    ensure(len(expected)==101 and set(optim).isdisjoint(inactive) and len(full['photos'])==len(expected)
           and {p['image_id'] for p in full['photos']}==expected, 'Source cohort changed')
    hist={r['image_id']:r for r in ready if r['split']=='train'}
    blocked=exclusions(ready,old['rows'],full['photos'])
    sources={s['source']:s['sha256'] for s in full['source_files']}
    for path,h in sources.items():
        ensure(sha(ROOT/path)==h,'Original native source changed')
    overlays={'LVIS:'+str(a['annotation']['id']) for r in checked('existing33-registration-v2.json')['records'] for a in r['annotations']}
    ensure(len(overlays)==33,'Overlay exclusion changed')
    reg={p['image_id']:p for p in checked('registry.json')['photos']}
    negatives=checked('training-evidence-manifest.json')['source_negative_evidence']
    result=[]
    for p in sorted(full['photos'],key=lambda row:row['image_id']):
        ident=p['image_id']
        ensure(all(sources[a['source']]==a['source_sha256'] for a in p['annotations']), 'Native source mismatch')
        if ident in optim:
            ensure(reg[ident]['sha256']==p['sha256'],'Protected registry mismatch')
        result.append(prepare_photo(p,hist[ident],optim.get(ident),overlays,reg.get(ident,{}).get('restricted',[]),
                                    [r for r in negatives if r['image_id']==ident],blocked))
    return result


def summarize(rows):
    counts={}
    for status in ('existing_positive','additional_native_candidate'):
        ann=[(p,a) for p in rows for e in p['envelopes'] for a in e['annotations'] if a['disposition']==status]
        counts[status]=dict(photos=len({p['image_id'] for p,a in ann}),boxes=len(ann),
            per_category={c:dict(photos=len({p['image_id'] for p,a in ann if a['suggested_category']==c}),
                               boxes=sum(a['suggested_category']==c for p,a in ann),
                               masks=sum(bool(a['native_annotation'].get('segmentation')) for p,a in ann if a['suggested_category']==c)) for c in CATEGORIES})
    counts['scope']=dict(photographs=len(rows),known_group_conflicts=sum(p['blocked_group_overlap'] for p in rows),
                         dispositions=dict(Counter(a['disposition'] for p in rows for a in p['context'])),
                         imported_photos=sum(bool(p['envelopes']) for p in rows),
                         active_new_labels=0,complete_photos=0,new_photographs=0)
    return counts


def publish():
    from proposals import proposal_bundle, acquisition
    from source_verify import compare_native
    ensure(not OUT.exists(),'Completed version already exists')
    rows=build()
    native_counts=compare_native(rows)
    proposals=proposal_bundle(rows)
    shortlist=acquisition()
    summary=summarize(rows)
    summary.update(publisher_rows_rechecked=native_counts,cached_model_proposals=len(proposals['proposals']),proposal_photos=len({p['image_id'] for p in proposals['proposals']}))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as folder:
        stage=Path(folder)/'staged'
        for name,doc in [('native-import',dict(schema='inactive-native-room-import-v1',inputs=INPUTS,photos=rows)),
                         ('machine-proposals',proposals),('conditional-acquisition',shortlist),('summary',summary)]:
            atomic_json(stage/(name+'.json'),doc,overwrite=False)
        atomic_json(stage/'checksums.json',{p.name:sha(p) for p in stage.iterdir()},overwrite=False)
        os.rename(stage,OUT)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    publish()
