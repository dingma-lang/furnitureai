"""Read-only historical seals and reconstruction of the 12D optimization rows.

The 12D diagnostic payloads are hashed as opaque files. Never call 12D baseline()
or endpoint() here because those also evaluate held-out data.
"""
import numpy as np
import torch

from evidence_c import load_real, preserve, R, anchor, snapshot, digest
from common_b import predictions, metric
from quality_d import DIR as D, OUT as PRIVATE, CFG, inputs, adjust, post, sha, read, require
from targets_d import extract, records, summary, restrictions

RESULTS_SHA = '6538e3ee1eb86e386578336f71191e5b1316984e8582a9f3dffaec264e578ff1'
PRIVATE_SHA = 'ecf38c4964cc5ea11d0b28b458968e46f17e38c3ce0be53d1ce78ef96e5c60ae'


def seals():
    """Includes previous checkpoint identities and all private 12A through 12D seals."""
    require(sha(D/'results.json') == RESULTS_SHA, 'Phase 12D report drift')
    public = read(D/'results.json')
    tree = {str(p.relative_to(PRIVATE)): sha(p) for p in sorted(PRIVATE.rglob('*')) if p.is_file()}
    require(digest(tree) == PRIVATE_SHA, 'Phase 12D private tree drift')
    require(all(tree[k] == v for k, v in public['receipts'].items()), 'Phase 12D receipts')
    gate = read(PRIVATE/'gate.json')
    intent = read(PRIVATE/'intent.json')
    replay = read(PRIVATE/'replay.json')
    prior = read(D.parent/'phase12c-v1/results.json')
    history = preserve()
    require(history == prior['history'] == gate['history'] == public['preservation']['history']
            and sha(PRIVATE.parent/'phase12c-v1/evidence.json') == prior['audit_sha256'], 'Prior artifacts')
    require(gate['passed'] and gate['counts'] == [204, 160, 186, 41] and intent['plan'] == CFG
            and gate['config'] == sha(D/'config.json') and intent['gate'] == tree['gate.json']
            and all(sha(D/k) == h for k, h in gate['code'].items())
            and intent['code'] == sha(D/'train_d.py') and replay['code'] == sha(D/'replay_d.py'),
            'Phase 12D code and scope')
    require(tree['quality.pt'] == replay['model'] == public['training']['checkpoint']
            and tree['qualities.npz'] == replay['predictions'] and tree['diagnostic.json'] == replay['diagnostic']
            and tree['train.npz'] == gate['tensors'] and tree['instances.json'] == gate['instances'],
            'Phase 12D model or data')
    return dict(history=history, phase12d=PRIVATE_SHA, phase12d_files=len(tree),
                checkpoint12d=tree['quality.pt'], tensors=gate['tensors'], instances=gate['instances'])


def check_scores(boxes, saved, p):
    scores, labels = saved['scores'], saved['labels']
    original = predictions([dict(boxes=boxes, scores=scores, labels=labels)], [p])[p['image_id']]
    disabled = post(boxes, scores, labels)
    require(post(boxes, scores, labels, np.full(len(scores), .5)) == disabled and
            [{k: v for k, v in d.items() if k != 'q'} for d in disabled] == original,
            'Disabled or neutral scores changed 11B')
    for value, factor in [(0., .75), (1., 1.25)]:
        expected = np.where(labels < 2, np.minimum(1., scores.astype(float)*factor), scores)
        require(np.array_equal(adjust(scores, labels, np.full(len(scores), value)), expected),
                'Invalid category or multiplier scope')


def verify():
    """Return a stable JSON-compatible receipt. All per-query work uses train rows only."""
    require(not torch.cuda.is_initialized(), 'CPU verification only')
    receipt = seals()
    require(all(not p.requires_grad for p in anchor().parameters()), '11B must stay frozen')
    done = read(R/'complete.json')
    rebuilt, keys, features, targets = [], [], [], []
    photos, groups = set(), set()
    for p, z, _, y, boxes, _, _ in load_real():
        uid = p['image_id']
        require(p['role'] == 'train' and uid not in photos, 'Out-of-scope or duplicate photo')
        photos.add(uid)
        groups.add(p['group'])
        saved = snapshot(done, uid)
        check_scores(boxes, saved, p)
        with np.load(R/done['receipts'][uid]['file'], allow_pickle=False) as cache:
            x = inputs(cache['visual'], boxes, z, saved['scores'])
        obs = extract(p, boxes, z, y, 'train')
        rebuilt.extend(obs)
        native = {g['id']: g for g in p['targets']}
        for a, r in records(obs):
            q = r['q']
            g = native[a['object']]
            box = boxes[q]*np.array(p['dims']*2)
            require(all(metric.inter(box, region) == 0 for region in restrictions(p, g))
                    and abs(metric.iou(box, g['box']) - r['iou']) < 1e-10
                    and r['coverage'] >= CFG['min_mask_coverage'] and r['other_iou'] < .25,
                    'Protected overlap or target mismatch')
            keys.append((a['group'], a['photo'], a['object'], str(q)))
            features.append(x[q].numpy())
            targets.append(r['iou'])
    stats = summary(rebuilt)
    require(len(photos) == 55 and len(groups) == 52 and rebuilt == read(PRIVATE/'instances.json')
            and stats == read(PRIVATE/'gate.json')['stats'] and stats['instances'] == 22
            and stats['groups'] == 16 and len(set(keys)) == len(keys) == 164,
            'Training population, masks, or selection changed')
    with np.load(PRIVATE/'train.npz', allow_pickle=False) as batch:
        require(np.array_equal(batch['keys'], keys) and np.array_equal(batch['x'], features)
                and np.array_equal(batch['y'], targets), '12D row or feature drift')
    require(not torch.cuda.is_initialized(), 'Unexpected GPU use')
    return dict(receipt, training=stats, train_photos=len(photos), train_groups=len(groups),
                keys_sha256=digest(keys), neutral_and_disabled=True)


if __name__ == '__main__':
    print(verify())
