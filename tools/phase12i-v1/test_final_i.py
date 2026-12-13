"""Exercise the gated comparison using only synthetic predictions and objects."""
import json
from pathlib import Path
import unittest

from final_i import _timing, _validate, active_oracle, assess
from fusion_i import fuse
from test_metrics_h import synthetic, predict, A, B, D, E, measure


class FinalComparison(unittest.TestCase):
    def test_exposed_refinement_addition_and_separate_fp_accounting(self):
        rows,ps = synthetic(True)
        uid = rows[0]['image_id']
        ps['11B'][uid][0]['box'] = [.08,.05,.26,.23]  # .714 IoU
        ps['11B'][uid].pop()  # distinct chair D missed
        ps['reference'][uid].append(predict(4,E,score=.65))
        other = rows[1]['image_id']
        ps['reference'][other].append(predict(4,E,'desk',.7))
        baseline,_ = measure('exposed',rows,ps)
        summary,curves,private = assess('exposed',rows,ps,fuse,baseline)
        out = summary['arms']['12I']
        self.assertEqual((out['tp'],out['fp'],out['fn'],out['unscored']), (61,1,0,1))
        self.assertEqual(out['hits75'],61)
        self.assertEqual(out['additions'],3)
        diff = summary['vs_11B']['12I']
        self.assertEqual(diff['changes']['new'],{'chair':1})
        self.assertEqual(diff['changes']['addition_recoveries'],1)
        self.assertEqual(diff['changes']['scored_fp_on_additions'],{'chair':1})
        self.assertEqual(diff['changes']['unscored_additions'],{'desk':1})
        self.assertEqual(diff['groups'][rows[0]['group']]['better_iou'],1)
        self.assertEqual(summary['active_oracle']['75'],dict(union=61,reference=61,**{'11B':59}))
        self.assertEqual(curves['12I']['50']['all'][-1]['fp'],1)
        self.assertNotIn('private-image',json.dumps([summary,curves],allow_nan=False))
        self.assertEqual(private[0]['image_id'],uid)
        self.assertEqual(private[0]['fused'][0]['refinement'],0)
        self.assertEqual(ps['11B'][uid][0]['box'][0],.08)

    def test_diagnostic_preserves_partial_and_unscored(self):
        rows,ps = synthetic(False)
        uid = rows[0]['image_id']
        ps['reference'][uid].append(predict(4,E,score=.65))
        baseline,_ = measure('diagnostic',rows,ps)
        summary,curves,_ = assess('diagnostic',rows,ps,fuse,baseline)
        self.assertEqual(curves,{})
        self.assertNotIn('precision',json.dumps(summary,allow_nan=False))
        self.assertNotIn('fp',json.dumps(summary))
        self.assertEqual(summary['arms']['12I']['unscored'],1)
        self.assertEqual(summary['vs_11B']['12I']['changes']['previously_partial_kept'],{'chair':13})

    def test_stops_before_fusion_on_control_drift(self):
        rows,ps = synthetic(False)
        baseline,_ = measure('diagnostic',rows,ps)
        baseline['arms']['reference']['hits50']+=1
        with self.assertRaisesRegex(ValueError,'control drift'):
            assess('diagnostic',rows,ps,lambda *args:self.fail(),baseline)

    def test_union_capacity_and_cutoff(self):
        rows,_ = synthetic(True)
        row = rows[0]
        uid = row['image_id']
        row['annotations'][1]['box']=A
        first = {uid:[predict(2,A),predict(3,D,score=.14)]}
        second = {uid:[predict(9,A,'sofa')]}
        self.assertEqual(active_oracle([row],first,second)['50']['union'],1)
        self.assertEqual(active_oracle([row],first,{uid:[]})['50']['reference'],0)

    def test_query_provenance(self):
        primary = [predict(0,A)]
        secondary = [predict(0,B)]
        for bad in ([],[predict(0,E)],[predict(0,A,score=.2)],
                    [predict(0,A),predict(3600,E)],
                    [dict(predict(0,B),refinement=0),predict(3600,B)]):
            with self.assertRaises(ValueError):
                _validate(primary,secondary,bad)

    def test_latency_uses_corresponding_receipts(self):
        rows = [{'image_id':'a'},{'image_id':'b'}]
        intents = {'68.json':dict(photo='a',resources=dict(forwards=69,seconds=12.)),
                   '69.json':dict(photo='b',resources=dict(forwards=70,seconds=12.5))}
        receipts = [{}]*13+[{'processing_s':.1},{'processing_s':.3}]
        out = _timing(rows,receipts,13,Path('.'),lambda path:intents[path.name])
        self.assertEqual(out['phase11b_interforward_mean_s'],.5)
        self.assertEqual(out['dino_processing_mean_s'],.2)
        with self.assertRaises(ValueError):
            _timing(rows[::-1],receipts,13,Path('.'),lambda path:intents[path.name])
