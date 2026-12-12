"""Immutable project identities and private, append-only draft revisions."""
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E15 = ROOT / 'tools/phase10e15-v1'
sys.path.insert(0, str(E15))
from intake15 import CATEGORIES, FRAME, TAXONOMY, box_valid, text, validate_source
from furniture_bench.persistence import atomic_json

PILOT = ROOT / 'data/licensed-rooms/image-pilots/modern-room-screening-v1'
DRAFTS = ROOT / 'data/licensed-rooms/private-intake/phase10e17-v1'
REPORT = ROOT / 'reports/phase10e16-v1'
TITLES = {'195256255': 'Lake-view living room', '178637758': 'Winnipeg living room'}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_projects():
    manifest = read(REPORT / 'image-and-rights-manifest.json')['records']
    projects = {}
    for item in manifest:
        number = item['source_id'].split(':')[1]
        original = PILOT / 'images' / (number + '.jpg')
        if digest(original) != item['sha256']:
            raise ValueError('Photograph checksum mismatch: ' + number)
        if number not in TITLES:
            continue
        intake = read(PILOT / 'intake' / (number + '.json'))
        photo = intake['photo']
        if (photo['image_sha256'] != item['sha256'] or
                [photo['width'], photo['height']] != item['dimensions'] or
                intake['photo_ids'] != [item['source_id']] or intake['annotations']):
            raise ValueError('Review seed differs from E16')
        projects[number] = dict(title=TITLES[number], file=original, preview=PILOT / 'previews' / (number + '.jpg'), photo=photo,
                                source_id=item['source_id'], rights=item['rights'],
                                evidence_sha256=intake['permission_evidence_sha256'],
                                observations=intake['assistant_visual_screening'],
                                source_group=item['source_group_id'], purpose='training_inspection',
                                taxonomy=TAXONOMY, source_annotations=intake['source_annotations'])
    return projects


def identity(project):
    return {key: project[key] for key in ('photo', 'source_id', 'source_group', 'purpose',
                                         'taxonomy', 'evidence_sha256', 'source_annotations')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_review(item):
    if not all(text(item.get(k)) for k in ('evidence', 'reviewer', 'reviewed_at')):
        return False
    try:
        return date.fromisoformat(item['reviewed_at']).isoformat() == item['reviewed_at']
    except ValueError:
        return False


def validate(project, draft):
    require(isinstance(draft, dict) and set(draft) == {
        'schema', 'identity', 'revision', 'annotations', 'completeness', 'active',
    }, 'Unexpected draft fields')
    require(draft['schema'] == 'modern-room-review-draft-v1' and
            draft['active'] is False, 'Only inactive drafts may be saved')
    require(draft['identity'] == identity(project), 'Photo, source or annotation identity differs')
    require(type(draft['revision']) is int and draft['revision'] >= 0, 'Invalid parent revision')
    rows = draft['annotations']
    require(isinstance(rows, list) and len(rows) <= 1000, 'Invalid annotation list')
    native = project['source_annotations']
    originals = {} if native is None else {a['id']: a for a in validate_source(native, project['photo'])}
    seen = set()
    for a in rows:
        require(isinstance(a, dict) and text(a.get('id')) and a['id'] not in seen, 'Invalid object ID')
        seen.add(a['id'])
        require(box_valid(a.get('box'), project['photo']['width'], project['photo']['height']), 'Invalid box extent')
        require(a.get('category') in (None, *CATEGORIES), 'Invalid category')
        decision = a.get('decision')
        require(decision in ('proposal', 'ignored', 'rejected', 'confirmed'), 'Invalid decision')
        require(a.get('explicit_human_confirmation') is (decision == 'confirmed'), 'Confirmation mismatch')
        if decision != 'proposal':
            require(valid_review(a), 'Reviewer, date and specific evidence required')
        if decision == 'confirmed':
            require(a.get('category') in CATEGORIES, 'Confirmed object requires a category')
        if a.get('origin') == 'source_proposal':
            original = originals.get(a['id'])
            require(original and a.get('native_annotation') == original['native_annotation']
                    and a.get('native_label') == original['native_label']
                    and a.get('source_file_sha256') == native['source_file_sha256'], 'Native object provenance differs')
        else:
            require(a.get('origin') == 'manual_proposal' and a['id'] not in originals, 'Invalid annotation origin')
    states = draft['completeness']
    require(isinstance(states, dict) and set(states) == set(CATEGORIES), 'Review states required for all seven categories')
    for category, item in states.items():
        require(isinstance(item, dict) and item.get('status') in ('unknown', 'partial', 'complete'), 'Invalid review state')
        if item['status'] != 'unknown':
            require(valid_review(item), 'Reviewer, date and category evidence required for ' + category)
        if item['status'] == 'complete':
            require(not any(a['decision'] in ('proposal', 'ignored') and a['category'] in (category, None)
                            for a in rows), 'Resolve uncertainty or mark partial for ' + category)


def latest(directory):
    versions = sorted(p for p in directory.glob('draft-*.json') if re.fullmatch(r'draft-\d{8}\.json', p.name))
    return read(versions[-1]) if versions else None


def save(directory, project, draft):
    validate(project, draft)
    previous = latest(directory)
    parent = previous['revision'] if previous else 0
    if draft['revision'] != parent:
        raise FileExistsError('Draft changed in another tab. Reload the latest revision.')
    new = dict(draft, revision=parent + 1)
    # A concurrent writer of the same revision loses the exclusive publication.
    atomic_json(directory / f'draft-{parent + 1:08}.json', new, overwrite=False)
    return new['revision']
