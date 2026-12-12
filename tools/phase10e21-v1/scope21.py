"""E21 scope. Only the eight training-side files may be opened as images."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'phase10e20-v1'))
from verify20 import read, grants, sha, checked, ensure, exclusions, PINS
from prepare import canonical, geometry_issues
from furniture_bench.data import CATEGORIES
from furniture_bench.persistence import atomic_json
from furniture_bench.cache import file_identity, make_contract
from furniture_bench.cached_pipeline import FRAME

RUN = ROOT/'data/licensed-rooms/diagnostics/phase10e21-v1'
E20 = ROOT/'data/licensed-rooms/preparation/phase10e20-v1/prepared-v1'
BASE = ROOT/'models/owlv2-original-baseline-20261103'
WEIGHTS = 'e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7'
MODEL = {n:BASE/n for n in ('model.safetensors','config.json')}
PROCESSOR = {n:BASE/n for n in ('preprocessor_config.json','tokenizer_config.json','vocab.json',
                              'special_tokens_map.json','added_tokens.json','merges.txt')}
CLASSES = list(CATEGORIES)
PROMPTS = ['a photo of a '+c for c in CLASSES]
SCOPE = {110593:[764252],139503:[814271],254745:[156540],306822:[999899,999901],
         351549:[351748],422792:[854743],489645:[37748],516834:[952952]}
FLOOR = .001
VRAM = 6_979_321_856
LIMIT = 128*2**20


def usage():
    return sum(f.stat().st_blocks*512 for f in [RUN,*RUN.rglob('*')] if f.exists())


def emit(name,data):
    ensure(usage()+2*len(json.dumps(data).encode())+65536<LIMIT,'Output budget')
    atomic_json(RUN/name,data,overwrite=False)


def load_rgb(row):
    raw = (ROOT/row['path']).read_bytes()
    ensure(hashlib.sha256(raw).hexdigest()==row['sha256'],'Photo changed')
    with Image.open(io.BytesIO(raw)) as im:
        ensure(im.getexif().get(274,1)==1 and im.size==tuple(row['dims']), 'Frame changed')
        return im.convert('RGB')


def validate_target(a,v,dims):
    raw = a['native_annotation']
    label = {361:'desk',626:'lamp'}[raw['category_id']]
    x,y,w,h = raw['bbox']
    ensure(a['id']==v['id']=='LVIS:'+str(raw['id']) and a['native_label']==a['suggested_category']==v['category']==label
           and a['native_category_id']==v['native_id']==raw['category_id']
           and a['box']==v['box']==[x,y,x+w,y+h] and w>0 and h>0 and 0<=x<x+w<=dims[0] and 0<=y<y+h<=dims[1]
           and canonical(raw)==a['native_sha256']==v['original_sha256']
           and canonical(raw['segmentation'])==v['mask_sha256'] and raw['segmentation']
           and not geometry_issues(a,*dims) and not (a['active'] or a['native_ignored'] or v['active'])
           and v['status']=='A' and not any(v[k] for k in ('restricted_hits','prior_negative_hits','prior_positive_hits')),
           'Target mismatch')
    return dict(id=raw['id'], label=label, box=a['box'], mask_sha256=v['mask_sha256'],
                native_sha256=a['native_sha256'], native_category_id=raw['category_id'],
                flags=v['flags'], overlaps=v['context_overlap'])


def inputs():
    path = HERE.parent/'phase10e20-v1/manifest.json'
    ensure(sha(path)=='8025f98e2cba9361d4c89b95bec8830aec213e474b0a98097218fc5e40527ff0','E20 index changed')
    index = read(path)
    ensure(not index['active'] and read(E20/'checksums.json')==index['private_sha256'],'E20 contract changed')
    for name,digest in index['private_sha256'].items():
        ensure(sha(E20/name)==digest,'E20 output changed')
    policy = 'reports/phase10e15-v1/seven-category-annotation-spec.md'
    ensure(sha(ROOT/policy)==PINS[policy],'Taxonomy changed')
    native,evidence = read(E20/'native-import.json'),read(E20/'evidence.json')
    ensure(not native['active'] and not native['training_authorized'],'Unexpected activation')
    approved = {v['id']:v for v in evidence['decisions'] if v['status']=='A'}
    ensure(set(approved)==set(index['additions'])=={'LVIS:'+str(a) for ids in SCOPE.values() for a in ids},'Changed scope')
    history = checked('eligibility-manifest.json')
    ready = checked('combined-training-readiness.json')['source_rows']
    blocked = exclusions(ready,history['rows'],checked('full-local-native-inventory.json')['photos'])
    rows = []
    for number, ids in SCOPE.items():
        ident = f'coco2017:{number:012}'
        p, = [v for v in native['photos'] if v['image_id']==ident]
        r, = [v for v in ready if v['image_id']==ident]
        s = evidence['sources'][ident]
        phase = 'phase8b-v1' if number==516834 else 'phase7-v1'
        m, = [v for v in checked(phase+'/approved-manifest.json')['images'] if v['coco_image_id']==number]
        grant = grants(m,r)
        dims = [p['photo']['width'],p['photo']['height']]
        h = p['photo']['image_sha256']
        ensure(r['split']==m['proposed_partition']=='train' and s['cohort']=='inactive_expansion'
               and ident in history['excluded_no_supported_positive'] and not any(v['image_id']==ident for v in history['rows'])
               and not s['known_protected'] and not s['matches'] and not p['blocked_group_overlap']
               and not blocked.intersection([ident,h,s['source_photo_id'],s['acquisition_group'],*p['known_groups']])
               and p['source_group']==s['source_component']==r['known_source_component']
               and r['sha256']==h==s['image_sha256'] and grant==s['grant']
               and p['rights']['evidence_sha256']==grant['evidence_sha256']
               and s['source_photo_id']==r['source_photo_id']==p['rights']['source_photo_id']
               and p['path']==s['path']==f'data/lvis/image-pilots/{phase}/photos/{number:012}.jpg'
               and dims==s['dimensions']==[m['width'],m['height']] and not p['active']
               and set(p['coverage'].values())=={'unknown'} and not p['absent_labels_are_negatives'],'Identity/partition mismatch')
        targets = []
        for e in p['envelopes']:
            for a in e['annotations']:
                ensure(a['disposition']=='qualified_source_positive_e20' and a['native_annotation']['image_id']==number
                       and a['native_annotation'] in m['original_lvis_furniture_annotations']
                       and approved[a['id']]['image_id']==ident,'Native target changed')
                targets.append(validate_target(a,approved[a['id']],dims))
        ensure([a['id'] for a in targets]==ids,'Image target mismatch')
        row = dict(image_id=ident,number=number,path=p['path'],dims=dims,sha256=h,targets=targets,
                   group=p['source_group'],evidence_hash=grant['evidence_sha256'],coverage=p['coverage'],
                   protected=[dict(id=a['id'],box=a['box'],label=a['native_label']) for a in p['context']
                              if a['id'] not in approved and (a['protect_furniture'] or a['native_ignored'] or a['uncertain_part'])],
                   restricted=p['restricted'],context_digest=canonical(p['context']))
        load_rgb(row)
        rows.append(row)
    for key in ('sha256','group','image_id'):
        ensure(len({p[key] for p in rows})==8,'Duplicate '+key)
    return rows


def fingerprints():
    binding = checked('binding.json')
    ensure(binding['classes']==CLASSES and binding['prompts']==PROMPTS and binding['original_base_sha256']==WEIGHTS
           and ROOT/binding['original_base']==BASE,'Baseline changed')
    model,proc = file_identity(MODEL),file_identity(PROCESSOR)
    for n,h in (model['files']|proc['files']).items():
        ensure(h==binding['files'][str((BASE/n).relative_to(ROOT))],'Model/processor mismatch')
    ensure(model['files']['model.safetensors']==WEIGHTS,'Weights mismatch')
    historical = {binding['checkpoint']:binding['checkpoint_sha256'],
        'data/open-images/experiments/phase5c-v1/heads-lr3e-5/checkpoints/step-00028-epoch-003-423df965eed9.pt':'d7c30f22eacd0483062b17f44776ff769f886a5a5f546fbf81e5f3d2b4e877a6',
        'models/siglip2-base-patch16-224-phase2a-v1/model.safetensors':'612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'}
    for n,h in historical.items():
        ensure(sha(ROOT/n)==h,'Historical fingerprint mismatch')
    return dict(model=model,processor=proc,historical=historical)


def specification(pins):
    return dict(model=dict(model_id=str(BASE),checkpoint_sha256=pins['model']['sha256'],
                           processor_sha256=pins['processor']['sha256']),
                categories=CLASSES,prompts=PROMPTS,query_categories=CLASSES,
                settings=dict(candidate_floor=FLOOR,precision='float32',device='cuda:0',batch_size=1),
                preprocessing=dict(box_frame=FRAME,mode='RGB',orientation=1,pad='bottom-right',size=960,use_fast=False))


def contract(row,spec):
    return make_contract(image_id=row['image_id'],image_sha256=row['sha256'],model=spec['model'],
        preprocessing=dict(spec['preprocessing'],dimensions=row['dims']),categories=CLASSES,prompts=PROMPTS,
        inference_settings=spec['settings'],supervision=dict(annotations=row['targets'],ignore_regions=row['restricted'],
        source_group_id=row['group'],completeness=row['coverage'],taxonomy_version='phase10e15-v1',
        context_digest=row['context_digest'],cohort='inactive_expansion'))


if __name__=='__main__':
    print([p['number'] for p in inputs()],fingerprints()['model'])
