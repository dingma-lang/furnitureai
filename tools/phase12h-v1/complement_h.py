"""Retrospective diagnostics on scoped reference targets. No inference or fusion.

The active oracle preserves each detector's assigned categories and cutoff.
The raw oracles allow perfect selection of the source class, respectively with
or without its own minimum score. These are one-to-one coverage bounds only.
"""
from collections import Counter

import numpy as np

from match_g import maximum, overlaps
from outcomes_f import CLASSES, _known, _details, _count, _photo, require


ARMS = ('11B', 'dino')
CUT = .15
BANDS = {'50': .50, '75': .75}
MODES = ('active', 'raw_source_score', 'raw_geometry')


def _identity(key):
    uid, label, i = key
    return [_photo(uid), label, int(i)]


def _partition(known, a, b):
    buckets = {'both': a & b, '11B_only': a - b, 'dino_only': b - a, 'neither': set(known) - (a | b)}
    require(a | b <= set(known), 'Match outside annotation scope')
    return dict(counts={k: len(v) for k, v in buckets.items()},
                by_class={k: _count(v) for k, v in buckets.items()},
                objects={k: [_identity(x) for x in sorted(v)] for k, v in buckets.items()})


def _localization(a, b):
    def stats(keys):
        changes = [b[k][1] - a[k][1] for k in keys]
        return dict(n=len(keys), mean_delta=sum(changes)/len(keys) if changes else None,
                    better=sum(v > 1e-9 for v in changes), worse=sum(v < -1e-9 for v in changes))

    keys = sorted(a.keys() & b.keys())
    return dict(stats(keys), by_class={c: stats([k for k in keys if k[1] == c]) for c in CLASSES})


def _edges(boxes, admissible, capacity):
    # Capacity keys are shared across both detectors on this photo only.
    # Identical coordinates (including copies with different labels) get one slot.
    edges = []
    for row in admissible:
        candidates = set()
        for j in np.flatnonzero(row):
            candidates.add(capacity.setdefault(tuple(boxes[j]), len(capacity)))
        edges.append(sorted(candidates))
    return edges


def _ceilings(views):
    capacity = {}
    a, b = [_edges(boxes, mask, capacity) for boxes, mask in views]
    union = [x + y for x, y in zip(a, b, strict=True)]
    return {'11B': len(maximum(a)), 'dino': len(maximum(b)), 'union': len(maximum(union))}


def _diagnose(key, i, cls, raw_iou, scores, ambiguous, other_hit):
    """Describe a .50 miss based on raw independent scores, before any calibration."""
    geometry = raw_iou[i] >= .50
    row = dict(object=_identity(key), other_hit=other_hit, max_iou=float(raw_iou[i].max(initial=0)))
    if not geometry.any():
        return dict(row, reason='geometry')
    q = int(np.argmax(np.where(geometry, scores[:, cls], -1)))
    source = scores[q, cls]
    possible = geometry & (scores[:, cls] >= CUT)
    competing = scores.copy()
    competing[:, cls] = -1
    rival = competing.max(1)
    margin = scores[:, cls] - rival
    if not possible.any():
        reason = 'below_score'
    elif (possible & ~ambiguous & (margin > 0)).any():
        reason = 'filter_or_assignment'
    elif (possible & (ambiguous | (margin == 0))).any():
        reason = 'ambiguous'
    else:
        reason = 'competition'
    # A rival can also be a nearby real object. Record ambiguity, never make
    # a negative label from a losing score or an unmatched prediction.
    rivals = np.flatnonzero(competing[q] == rival[q])
    return dict(row, reason=reason, source=float(source), rival_score=float(rival[q]),
                rival=CLASSES[rivals[0]] if len(rivals) == 1 else 'tie',
                query_iou=float(raw_iou[i, q]), multi_target=int((raw_iou[:, q] >= .50).sum()) > 1)


def _miss_summary(cases):
    return dict(counts=dict(Counter(v['reason'] for v in cases)),
                recovered_by_other=dict(Counter(v['reason'] for v in cases if v['other_hit'])),
                competition=dict(Counter(v['object'][1] + '->' + v['rival'] for v in cases
                                         if v['reason'] == 'competition')), objects=cases)


def compare(rows, ps, raw):
    """Summarize each historical cohort separately at the common cutoff."""
    ids = {r['image_id'] for r in rows}
    require(len(rows) == len(ids) > 0 and all(set(ps[k]) == set(raw[k]) == ids for k in ARMS),
            'Complement scope')
    known = _known(rows)
    details = {arm: _details(rows, ps[arm], known) for arm in ARMS}
    a, b = (details[arm]['hits'] for arm in ARMS)
    partitions = {band: _partition(known, *(set(details[k][name]) for k in ARMS))
                  for band, name in [('50', 'hits'), ('75', 'high')]}
    ceilings = {band: {mode: Counter() for mode in MODES} for band in BANDS}
    misses = {arm: [] for arm in ARMS}
    for uid in sorted(ids):
        keys = sorted(k for k in known if k[0] == uid)
        truth = [known[k]['box'] for k in keys]
        cls = np.asarray([CLASSES.index(k[1]) for k in keys], dtype=int)
        masks = {band: {mode: [] for mode in MODES} for band in BANDS}
        for arm in ARMS:
            data = raw[arm][uid]
            boxes = np.asarray(data['boxes'])
            scores = np.asarray(data['scores'], dtype=float)
            ambiguous = np.asarray(data.get('ambiguous', np.zeros(len(boxes), bool)))
            require(scores.shape == (len(boxes), len(CLASSES)) and np.isfinite(scores).all()
                    and ((scores >= 0) & (scores <= 1)).all() and ambiguous.dtype.kind == 'b'
                    and ambiguous.shape == (len(boxes),), 'Raw score schema')
            raw_iou = overlaps(truth, boxes)
            active = [d for d in ps[arm][uid] if d['score'] >= CUT]
            kept = [d['box'] for d in active]
            labels = np.asarray([CLASSES.index(d['label']) for d in active], dtype=int)
            kept_iou = overlaps(truth, kept)
            for band, threshold in BANDS.items():
                strict = (kept_iou >= threshold) & (cls[:, None] == labels)
                masks[band]['active'].append((kept, strict))
                enough = raw_iou >= threshold
                masks[band]['raw_source_score'].append((boxes, enough & (scores[:, cls].T >= CUT)))
                masks[band]['raw_geometry'].append((boxes, enough))
            for i, key in enumerate(keys):
                if key not in details[arm]['hits']:
                    misses[arm].append(_diagnose(key, i, cls[i], raw_iou, scores, ambiguous,
                                                 key in (b if arm == '11B' else a)))
        for band, modes in masks.items():
            for mode, views in modes.items():
                ceilings[band][mode].update(_ceilings(views))
    return dict(targets=len(known), target_counts=_count(known), overlap=partitions,
                oracle={b: {k: dict(v) for k, v in modes.items()} for b, modes in ceilings.items()},
                shared_iou=_localization(a, b), misses={k: _miss_summary(v) for k, v in misses.items()})
