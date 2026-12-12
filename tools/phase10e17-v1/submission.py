"""Check future private slot receipts before qualification; never import or activate."""
import argparse
import hashlib
import io
import json
from datetime import date
from pathlib import Path

from PIL import Image, ImageOps
from projects import HERE, REPORT, ROOT, digest, read, require
from intake15 import CATEGORIES, FRAME, SCHEMA, TAXONOMY, text
from intake11 import validate as permission_checks


def exclusions():
    root = ROOT / 'data/open-images/preparation'
    old = read(root / 'phase10e6-v1/independent-exclusion-registry.json')
    context = read(root / 'phase10e1-v1/training-context.json')
    panel = context['development']
    require(len(panel) == 19 and all(r['internal_partition'] == 'inner_development' for r in panel),
            'Exposed panel registry changed')
    rows = panel + [e['row'] for e in context['entries']]
    seeds = read(REPORT / 'image-and-rights-manifest.json')['records']
    return (set(old['image_ids'] + old['source_photo_ids']) | {r[k] for r in rows for k in ('image_id','source_photo_id')} |
            {r['source_id'] for r in seeds},
            set(old['sha256']) | {r['sha256'] for r in rows + seeds},
            set(old['source_groups']) | {r['identity_group'] for r in rows} | {r['source_group_id'] for r in seeds})


def groups(record):
    return {record['creator_id'], record['source_group_id'], record['capture_group_id'], *record['room_group_ids']}


def check(receipt, image, grant, others, blocked):
    slots = {s['slot']: s['purpose'] for s in read(HERE / 'slots.json')['slots']}
    require(receipt.get('slot') in slots and slots[receipt['slot']] == receipt.get('purpose'), 'Slot/purpose mismatch')
    require(receipt.get('schema') == SCHEMA and receipt.get('taxonomy_version') == TAXONOMY, 'Wrong receipt version')
    for k in ('photo_ids','room_group_ids'):
        require(isinstance(receipt.get(k), list) and receipt[k] and all(text(x) for x in receipt[k]), 'Missing '+k)
    require(len(receipt['photo_ids']) == 1, 'One source per receipt')
    for k in ('creator_id','source_group_id','capture_group_id','source','credit','permission_evidence'):
        require(text(receipt.get(k)), 'Missing '+k)
    require(all(not g.lower().startswith(('unknown','pending','unresolved')) for g in groups(receipt)), 'Unresolved source group')
    require(isinstance(receipt.get('scopes'),dict), 'Missing permission scopes')
    errors = permission_checks(receipt)['errors']
    require(not errors, ', '.join(errors))
    require(date.fromisoformat(receipt['permission_date']).isoformat() == receipt['permission_date'], 'Invalid consent date')
    require(receipt.get('orientation_explicitly_checked') is True, 'Missing orientation review')
    require(receipt.get('annotations_active') is False and receipt.get('training_authorized') is False, 'Activation prohibited')
    require(receipt.get('annotations') == [] and
            receipt.get('class_completeness') == {c:{'status':'unknown'} for c in CATEGORIES}, 'Use a permission-only receipt')
    if receipt['purpose'] == 'independent_evaluation':
        require(receipt.get('exposure_status') == 'not_model_exposed_attested', 'Missing unexposed attestation')
    require(0 < grant.stat().st_size <= 2*2**20 and digest(grant) == receipt.get('permission_evidence_sha256'),
            'Permission evidence bytes differ')
    require(0 < image.stat().st_size <= 12*2**20, 'Pilot image exceeds 12 MiB or is empty')
    payload = image.read_bytes()
    photo = receipt['photo']
    require(hashlib.sha256(payload).hexdigest() == photo.get('image_sha256') and len(payload) == photo.get('bytes'),
            'Photograph bytes differ')
    with Image.open(io.BytesIO(payload)) as im:
        require(im.format in ('JPEG','PNG','WEBP') and not getattr(im,'is_animated',False), 'Only still JPEG/PNG/WebP')
        im.verify()
    with Image.open(io.BytesIO(payload)) as im:
        require(ImageOps.exif_transpose(im).size == (photo['width'],photo['height']) and photo['box_frame'] == FRAME,
                'Oriented coordinate frame differs')
    ids, hashes, historical_groups = blocked
    require(not ids.intersection(receipt['photo_ids']) and photo['image_sha256'] not in hashes
            and not groups(receipt).intersection(historical_groups), 'Historical image or source overlap')
    # Check the whole supplied registry, including transitive creator/room/session connections.
    all_rows = [receipt, *others]
    seen_ids, seen_hashes, seen_slots = set(), set(), set()
    for r in all_rows:
        require(not seen_ids.intersection(r['photo_ids']) and r['photo']['image_sha256'] not in seen_hashes
                and r['slot'] not in seen_slots, 'Duplicate photograph or occupied slot')
        seen_ids.update(r['photo_ids']); seen_hashes.add(r['photo']['image_sha256']); seen_slots.add(r['slot'])
    connected = groups(receipt)
    while True:
        size = len(connected)
        for r in all_rows:
            if connected.intersection(groups(r)):
                require(r['purpose'] == receipt['purpose'], 'Connected creator, room or session spans partitions')
                if r is not receipt and receipt['purpose'] == 'independent_evaluation':
                    raise ValueError('Evaluation slots require separate components')
                connected.update(groups(r))
        if size == len(connected):
            break
    require(not connected.intersection(historical_groups), 'Connected group overlaps historical material')
    return dict(metadata_and_file_checks='pass', evidence_contents_require_rights_review=True,
                near_duplicate_and_physical_room_review_required=True, admission='pending', active=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('receipt', 'image', 'permission', 'registry'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    require(args.registry.is_dir(), 'Provide the private registry of all earlier slot receipts')
    previous = [read(f) for f in sorted(args.registry.glob('*.json')) if f.resolve()!=args.receipt.resolve()]
    print(json.dumps(check(read(args.receipt), args.image, args.permission, previous, exclusions()), indent=2))
