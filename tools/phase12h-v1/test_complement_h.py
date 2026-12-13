"""Only artificial labels, scores and boxes. No live detector is involved."""
import json
import unittest
import numpy as np

from complement_h import ARMS, CLASSES, compare


A = [.0, .0, .4, .4]
B = [.6, .6, 1., 1.]
C = [.0, .6, .4, 1.]
D = [.6, .0, 1., .4]


def frame(targets, uid='private_name'):
    return dict(image_id=uid, coverage=dict.fromkeys(CLASSES, True),
                fp_coverage=dict.fromkeys(CLASSES, False),
                annotations=[dict(label=label, box=box, ignore=False) for label, box in targets])


def fixture(uid, arm_data):
    ps, raw = {}, {}
    for name, items in zip(ARMS, arm_data, strict=True):
        ps[name] = {uid: []}
        boxes = [box for box, _ in items]
        values = np.zeros((len(boxes), len(CLASSES)))
        for q, (box, scores) in enumerate(items):
            for key, value in scores.items():
                values[q, CLASSES.index(key)] = value
            label = max(scores, key=scores.get)
            ps[name][uid].append(dict(label=label, score=scores[label], box=box, q=q))
        raw[name] = {uid: dict(boxes=np.array(boxes).reshape(-1,4), scores=values)}
    return ps, raw


class Complement(unittest.TestCase):
    def test_four_partitions(self):
        row = frame([('chair', A), ('chair', B), ('sofa', C), ('desk', D)])
        ps, raw = fixture(row['image_id'], [
            [(A, dict(chair=.2)), (B, dict(chair=.15)), (C, dict(chair=.3, sofa=.24))],
            [([0., 0., .20, .4], dict(chair=.8)), (B, dict(chair=.149)), (C, dict(sofa=.5))]])
        out = compare([row], ps, raw)
        self.assertNotIn('private_name',json.dumps(out,allow_nan=False))
        self.assertEqual(out['overlap']['50']['counts'],dict.fromkeys(['both','11B_only','dino_only','neither'],1))
        self.assertEqual(out['overlap']['75']['counts']['both'],0)
        self.assertEqual(out['shared_iou']['worse'],1)
        self.assertEqual(out['oracle']['50']['active'],{'11B':2,'dino':2,'union':3})
        self.assertEqual(out['oracle']['75']['raw_geometry']['union'],3)
        self.assertEqual(out['misses']['11B']['competition'],{'sofa->chair':1})
        self.assertEqual(out['misses']['dino']['counts'],{'below_score':1,'geometry':1})
        self.assertEqual(out['misses']['dino']['recovered_by_other'],{'below_score':1})

    def test_assignment_and_exact_capacity(self):
        row=frame([('chair',A), ('desk',A)])
        ps,raw=fixture(row['image_id'],[[(A,dict(chair=.8))],[(A,dict(desk=.9))]])
        out=compare([row],ps,raw)
        self.assertEqual(out['overlap']['50']['counts']['neither'],0)
        # The union of hit IDs is distinct from an assignable union of proposals.
        self.assertEqual(out['oracle']['50']['active']['union'],1)
        self.assertEqual(out['oracle']['50']['raw_geometry']['union'],1)

    def test_partial_overlap_reassignment(self):
        row=frame([('chair',A),('chair',[.10,0,.5,.4])])
        ps,raw=fixture(row['image_id'],[[(A,dict(chair=.7))],[([0,0,.22,.4],dict(chair=.7))]])
        out=compare([row],ps,raw)
        self.assertEqual(out['overlap']['50']['counts']['both'],1)
        self.assertEqual(out['oracle']['50']['active']['union'],2)
        self.assertEqual(out['oracle']['75']['active']['union'],1)

    def test_ties_and_partial_scope(self):
        row=frame([('chair',A),('bed',B),('table',C),('lamp',D)])
        row['coverage']['bed']=False
        row['annotations'][2]['ignore']=True
        ps,raw=fixture(row['image_id'],[[],[(A,dict(sofa=.6,chair=.6)),(D,dict(lamp=.3))]])
        ps['dino'][row['image_id']]=[]
        out=compare([row],ps,raw)
        self.assertEqual(out['targets'],2)
        self.assertEqual(out['misses']['dino']['counts'],dict(ambiguous=1,filter_or_assignment=1))
        self.assertEqual(out['oracle']['50']['raw_source_score']['union'],2)
        self.assertEqual(out['oracle']['50']['active']['union'],0)
        self.assertNotIn('precision',json.dumps(out))

    def test_no_targets(self):
        row=frame([])
        ps,raw=fixture(row['image_id'],[[],[(B,dict(chair=.22))]])
        out=compare([row],ps,raw)
        self.assertEqual(out['targets'],0)
        self.assertEqual(out['oracle']['50']['active']['union'],0)
        self.assertIsNone(out['shared_iou']['mean_delta'])

    def test_scope_and_finiteness(self):
        row=frame([('chair',B)])
        ps,raw=fixture(row['image_id'],[[],[(B,dict(chair=.9))]])
        self.assertRaises(ValueError,compare,[row,row],ps,raw)
        raw['dino'][row['image_id']]['scores'][0,1]=np.nan
        self.assertRaises(ValueError,compare,[row],ps,raw)
