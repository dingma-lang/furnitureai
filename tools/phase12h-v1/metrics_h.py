"""Retrospective CPU reporting on the two exposed Phase 12H cohorts.

Call after mapping and postprocessing. Each query has one resolved category.
The reference arm already passed its native thresholds, so it is an operating
point only. All other arms retain the low-score tail for PR calculations.
"""
from collections import defaultdict
import re

from outcomes_f import (_known, _details, _headline, _changes, _deltas, _photo,
                        metric, CLASSES, require)
from reconcile_e import matched_points

ARMS = ('original', '11B', '12D', 'dino', 'reference')
PANEL = ('sofa', 'chair', 'bed')
PRECISIONS = (60, 65, 70, 80)


def recall_at_precision(curve):
    """Highest observed recall meeting the lower bound. Keep score ties intact."""
    result = {}
    for percent in PRECISIONS:
        eligible = (p for p in curve
                    if 100*p['tp'] >= percent*(p['tp']+p['fp']))
        result[str(percent)] = max(eligible, default=None,
                                   key=lambda p: (p['tp'], -p['fp'], p['threshold']))
    return result


def _curves(rows, pred, headline):
    """All distinct attainable scored-event thresholds in the historical scope."""
    result = {}
    for threshold, key in ((.5, '50'), (.75, '75')):
        events = []
        total = 0
        by_class = {}
        for c in PANEL:
            scored, n, _ = metric.events(rows, pred, c, threshold, .001)
            events.extend(scored)
            total += n
            by_class[c] = metric.curve(scored, n)
        require(total == 61, 'Exposed denominator drift')
        by_class['all'] = metric.curve(events, total)
        result[key] = by_class
    pooled = result['50']['all']
    counts = [(p['tp'], p['fp']) for p in pooled if p['threshold'] >= .15]
    require((counts[-1] if counts else (0, 0)) == (headline['tp'], headline['fp']),
            'Operating counts disagree with pooled curve')
    check = matched_points(dict(tp=headline['tp'], fn=headline['fn'], pr_curve=pooled))
    require(check == headline['matched'], 'Historical matched-recall drift')
    return result


def _native_scores(out, details):
    """Only fixed-point measurements for the prefiltered native arm."""
    def count(hit_count, false_count, total):
        return dict(tp=hit_count, fp=false_count, fn=total-hit_count,
                    precision=hit_count/(hit_count+false_count) if hit_count+false_count else None,
                    recall=hit_count/total if total else None)
    out.update(count(out['hits50'], len(details['fp']), sum(out['known_targets'].values())))
    out.update(scored_fragments=len(details['frag'] & details['fp']),
               duplicate_fp=len(details['duplicate']), unknown_at_cutoff=details['unknown'],
               ignored_at_cutoff=out['unscored']-details['unknown'])
    out['categories'] = {}
    for c in PANEL:
        hits = [v[1] for k,v in details['hits'].items() if k[1] == c]
        cat = count(len(hits), sum(k[1] == c for k in details['fp']),
                    out['known_targets'].get(c, 0))
        cat.update(duplicate_fp=sum(k[1] == c for k in details['duplicate']),
                   mean_matched_iou=sum(hits)/len(hits) if hits else None)
        out['categories'][c] = cat


def _compare(rows, before, after, exposed):
    # Object-level comparisons use the stable source target keys. Numeric query
    # IDs are local to each detector and cannot identify the same output or FP.
    changes = _changes(before, after, False)
    changes = {k:v for k,v in changes.items() if not k.endswith(('_added', '_removed'))
               and k not in ('crop_recoveries','refinement_recoveries','retained_with_crop')}
    groups = defaultdict(set)
    frames = []
    for row in rows:
        uid = row['image_id']
        group = row['group']
        groups[group].add(uid)
        frames.append(dict(photo=_photo(uid), group=group,
                           **_deltas(before, after, {uid}, exposed)))
    return dict(changes=changes, frames=frames,
                groups={g:_deltas(before, after, ids, exposed)
                        for g,ids in sorted(groups.items())})


def measure(cohort, rows, ps):
    """Return (summary, curves). Source-group IDs must already be pseudonymous."""
    require(cohort in ('diagnostic','exposed'), 'Cohort not permitted')
    exposed = cohort == 'exposed'
    ids = {r['image_id'] for r in rows}
    require(len(rows) == len(ids) == (19 if exposed else 13) and set(ps) == set(ARMS)
            and all(set(p) == ids for p in ps.values()), 'Cohort drift')
    for r in rows:
        require(re.fullmatch('[0-9a-f]{16}',r['group']), 'Expected hashed group')
        for c in CLASSES:
            allowed = c in PANEL if exposed else True
            require(not r['coverage'][c] or allowed, 'Unsupported evaluation label')
            require(not r['fp_coverage'][c] or (exposed and r['coverage'][c]),
                    'Unsupported negative scope')
    known = _known(rows)
    if exposed:
        require(len(known) == 61, 'Wrong exposed denominator')
    summary = dict(cohort=cohort, photos=len(ids), targets=len(known), arms={},
                   count_order=['hits50','hits75','detections','partial_hits','duplicate_candidates',
                                'fragment_candidates','unscored'] + (['fp'] if exposed else []))
    details, curves = {}, {}
    for name in ARMS:
        fixed = name == 'reference'
        pred = ps[name]
        for items in pred.values():
            require(len(items) == len({int(p['q']) for p in items}), 'Repeated query')
            if fixed:
                require(all(p['score'] >= .15 for p in items), 'Reference not prefiltered')
        d = _details(rows,pred,known)
        details[name] = d
        out = _headline(rows,pred,d,known,exposed and not fixed)
        if exposed:
            if fixed:
                _native_scores(out,d)
            else:
                curves[name] = _curves(rows,pred,out)
                out['recall_at_precision'] = recall_at_precision(curves[name]['50']['all'])
            require(out['tp']+out['fp']+out['unscored'] == out['detections'],
                    'Scored and unscored accounting')
        else:
            require(not d['fp'] and out['hits50']+out['unscored'] == out['detections'],
                    'Diagnostic cohort has no verified background')
        summary['arms'][name] = out
    summary['vs_11B'] = {k:_compare(rows,details['11B'],v,exposed)
                         for k,v in details.items() if k != '11B'}
    return summary, curves
