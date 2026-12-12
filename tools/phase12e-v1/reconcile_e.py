"""Read-only exposed-panel replay. No detector calls, head fitting, or diagnostic scoring."""
from pathlib import Path
import numpy as np

from quality_d import OUT as D, post, metric, read, write, require, sha
from binding import R
from setup11 import inputs, envelope
from evaluate_b import snapshot

DIR = Path(__file__).resolve().parent
PINS = {
    'phase11b-v1/panel-results.json': 'a07fe37b556bc372bbd876596912171d904f05c92ccc0218b81bdd3ddb0aa85d',
    'phase11c-v1/development.json': '48aa37a7675ba839071407fcddf7f6ce9e64d935272a736cd6203f472f7883dc',
    'phase12d-v1/results.json': '6538e3ee1eb86e386578336f71191e5b1316984e8582a9f3dffaec264e578ff1',
}


def matched_points(measured):
    """Two count-based targets on the 61-positive panel. None means unreachable."""
    total = measured['tp'] + measured['fn']
    require(total == 61, 'Wrong recall denominator')
    curve = measured['pr_curve']
    require(all(v['recall'] == v['tp']/total and v['precision'] == v['tp']/(v['tp']+v['fp'])
                for v in curve), 'Unexpected curve definition')
    result = {}
    for count in (42, 45):
        exact = max((v for v in curve if v['tp'] == count),
                    key=lambda v: v['precision'], default=None)
        result[f'{count}/61'] = dict(exact=exact, envelope=envelope(measured, count/total))
    return result


def replay():
    for name, seal in PINS.items():
        require(sha(DIR.parent/name) == seal, 'Historical report changed')
    b, c, d = (read(DIR.parent/name) for name in PINS)
    require(sha(R/'complete.json') == d['preservation']['history']['semantic']
            and sha(D/'replay.json') == d['receipts']['replay.json'], 'Snapshot metadata drift')
    marker = read(D/'replay.json')
    require(sha(D/'qualities.npz') == marker['predictions']
            and marker['code'] == sha(DIR.parent/'phase12d-v1/replay_d.py'), 'Quality archive drift')

    _, dev, raw = inputs()
    done = read(R/'complete.json')
    rows = [metric.scopes(r) for r in dev]
    require(len(rows) == len({r['image_id'] for r in rows}) == 19, 'Panel identity')
    predictions = {arm: {} for arm in ('original', '11B', '12D')}
    # 12D replay enumerated the exposed entries at archive offsets 13 through 31.
    # Access only those named arrays. No held-out diagnostic entries are loaded.
    with np.load(D/'qualities.npz', allow_pickle=False) as arrays:
        for i, (p, original) in enumerate(zip(rows, raw, strict=True), start=13):
            uid = p['image_id']
            require(done['receipts'][uid]['role'] == 'panel', 'Unexpected cohort')
            base = snapshot(done, uid)
            box = original['boxes']
            predictions['original'][uid] = post(box, original['scores'], original['labels'])
            predictions['11B'][uid] = post(box, base['scores'], base['labels'])
            predictions['12D'][uid] = post(box, base['scores'], base['labels'], arrays[f'exposed_{i}'])

    results = {}
    for arm, pred in predictions.items():
        m = metric.evaluate(rows, pred)
        fixed = {k: m[k] for k in ('tp', 'fp', 'fn', 'precision', 'recall', 'ap50', 'ap75')}
        points = matched_points(m)
        if arm != '12D':
            exact = c['original' if arm == 'original' else 'adapter']['exact_precision']
            require(fixed == b[arm]['headline'] and points['42/61']['exact']['precision'] == exact
                    and points['42/61']['envelope'] == b[arm]['matched'], '11B or 11C metric drift')
        prev = d['comparisons']['exposed'][arm]
        require(all(v == prev[k] for k, v in fixed.items())
                and prev['categories'] == m['categories']
                and points['45/61']['envelope'] == prev['matched'], '12D metric drift')
        # Independently check the inclusive score cutoffs against the stored matched events.
        for pair in points.values():
            for v in pair.values():
                if v is None:
                    continue
                ev = [e for label in metric.CLASSES
                      for e in metric.events(rows, pred, label, floor=v['threshold'])[0]]
                require(sum(e['outcome'] == 'tp' for e in ev) == v['tp']
                        and len(ev) == v['tp'] + v['fp'], 'Unattainable operating point')
        results[arm] = dict(fixed=fixed, matched=points)
    return dict(cohort='historical exposed panel', photos=19, positives=61, cutoff=.15,
                score_floor=.001, nms=.5, cap=300, match_iou=.5, historical=PINS, arms=results)


if __name__ == '__main__':
    path = DIR/'recall.json'
    result = replay()
    if path.exists():
        require(result == read(path), 'Published recall drift')
    else:
        write(path, result)
    print(result['arms'])
