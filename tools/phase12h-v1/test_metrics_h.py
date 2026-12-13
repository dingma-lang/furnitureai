"""Synthetic fixtures only, including the historical three-class denominator."""
import json
import unittest

from metrics_h import ARMS, CLASSES, PANEL, measure, recall_at_precision

A = [.05,.05,.23,.23]
B = [.30,.05,.48,.23]
C = [.55,.05,.73,.23]
D = [.78,.05,.96,.23]
E = [.05,.55,.23,.73]


def predict(q, box, label='chair', score=.8):
    return dict(q=q, label=label, score=score, box=box)


def synthetic(exposed):
    rows = []
    ps = {k:{} for k in ARMS}
    for i in range(19 if exposed else 13):
        uid = f'private-image-{i}'
        kinds = [('chair',A),('sofa',B),('bed',C)]
        if i < 4:
            kinds.append(('chair' if exposed else 'desk',D))
        r = dict(image_id=uid, group=f'{i//2:016x}',
                 coverage={c:(not exposed or c in PANEL) for c in CLASSES},
                 fp_coverage={c:(exposed and c in PANEL) for c in CLASSES},
                 annotations=[dict(box=b, label=c, ignore=False, partial=b==A) for c,b in kinds])
        rows.append(r)
        for key,pred in ps.items():
            pred[uid] = [predict(j, box, c) for j,(c,box) in enumerate(kinds)]
    return rows,ps


class Rates(unittest.TestCase):
    def test_no_precision_interpolation(self):
        def point(tp,fp):
            return dict(tp=tp,fp=fp,threshold=1-(tp+fp)/100,
                        precision=tp/(tp+fp), recall=tp/61)
        pr = [point(7,3),point(13,7),point(13,8),point(18,12),point(20,15)]
        self.assertEqual(list(recall_at_precision(pr).values()),[pr[3],pr[1],pr[0],None])
        self.assertEqual(list(recall_at_precision([]).values()),[None]*4)

    def test_exposed_pr_and_native_scope(self):
        rows,ps = synthetic(True)
        # All true positives tie. There is no threshold giving exactly 42 or 45.
        uid = rows[0]['image_id']
        for k in ('reference','dino'):
            ps[k][uid].extend([predict(4,A,score=.7),predict(5,[.05,.05,.11,.11],score=.6),
                               predict(6,E,label='desk')])
        ps['dino'][uid].append(predict(7,E,score=.12))
        rows[1]['annotations'].append(dict(box=E,label='chair',ignore=True))
        ps['dino'][rows[1]['image_id']].append(predict(4,E,score=.5))
        summary,curves = measure('exposed',rows,ps)
        out = summary['arms']['dino']
        self.assertEqual((out['tp'],out['fp'],out['fn']), (61,2,0))
        self.assertEqual(out['duplicate_fp'],1)
        self.assertEqual(out['scored_fragments'],1)
        self.assertEqual(out['unscored'],2)
        self.assertEqual(out['ignored_at_cutoff'],1)
        self.assertEqual(out['unknown_at_cutoff'],1)
        self.assertEqual(out['recall_at_precision']['80']['recall'],1.)
        self.assertIsNone(out['matched']['45/61']['exact'])
        self.assertEqual(out['matched']['42/61']['envelope']['tp'],61)
        self.assertEqual([p['fp'] for p in curves['dino']['50']['all']],[0,1,2,3])
        self.assertEqual(curves['dino']['75']['chair'][-1]['tp'],23)
        self.assertNotIn('reference',curves)
        native = summary['arms']['reference']
        self.assertNotIn('ap50',native)
        self.assertNotIn('matched',native)
        self.assertEqual(native['precision'],61/63)
        self.assertEqual(native['categories']['chair']['fp'],2)
        self.assertNotIn('private-image',json.dumps(summary,allow_nan=False))

    def test_diagnostic_known_only(self):
        rows,ps = synthetic(False)
        uid = rows[0]['image_id']
        ps['11B'][uid].pop()
        ps['dino'][uid][0]=predict(0,E)
        out,curves = measure('diagnostic',rows,ps)
        self.assertEqual(curves,{})
        self.assertNotIn('precision',json.dumps(out,allow_nan=False))
        self.assertNotIn('fp',json.dumps(out))
        self.assertEqual(out['arms']['dino']['unscored'],1)
        comp = out['vs_11B']['dino']
        self.assertEqual(comp['changes']['new'],dict(desk=1))
        self.assertEqual(comp['changes']['partial_lost'],dict(chair=1))
        self.assertEqual(comp['groups']['0'*16]['lost'],dict(chair=1))
        self.assertEqual(comp['frames'][0]['new'],dict(desk=1))
        self.assertNotIn('outputs_added',comp['changes'])
        self.assertNotIn('private-image',json.dumps(comp))

    def test_reject_unscoped_arms(self):
        for case in ('membership','background','duplicates','reference','group'):
            rows,ps = synthetic(False)
            uid = rows[0]['image_id']
            if case=='membership':
                del ps['original'][uid]
            elif case=='background':
                rows[0]['fp_coverage']['chair']=True
            elif case=='duplicates':
                ps['dino'][uid].append(predict(0,E))
            elif case=='reference':
                ps['reference'][uid].append(predict(4,E,score=.1))
            else:
                rows[0]['group']='private-group'
            with self.assertRaises(ValueError):
                measure('diagnostic',rows,ps)

    def test_reject_unavailable_cohorts_and_classes(self):
        rows,ps = synthetic(True)
        with self.assertRaises(ValueError):
            measure('reserved',rows,ps)
        rows[0]['coverage']['lamp']=True
        with self.assertRaises(ValueError):
            measure('exposed',rows,ps)
