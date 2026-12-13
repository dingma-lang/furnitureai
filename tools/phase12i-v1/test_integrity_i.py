"""Read-only checks requiring the original local Phase 12H and 12I receipts."""
import unittest
import torch
from collections import Counter
from prepare_i import (DIR,OUT,PRIOR,DEST,CFG,train,identity,history,usage,read,sha,
                       processor,phrases,partitions)
from pilot_i import receipts,restore
from final_i import _validate
from cache_g import full_frame
from quality_d import post
from report_h import curve_bytes
from measure_d import annotation
from metrics_h import _curves
from outcomes_f import _known,_details,_headline


class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.doc,cls.lock,cls.done,cls.end=receipts()
        cls.pilot=read(DIR/'pilot.json')
        cls.result=read(DIR/'results.json')
        cls.local=read(OUT/'pilot-decisions.json')
        cls.final=read(OUT/'final-decisions.json')

    def test_frozen_state_and_limits(self):
        self.assertEqual(self.lock['history'],history())
        self.assertEqual(self.done['state_hash'],self.lock['history']['state'])
        self.assertEqual(self.end,self.pilot['resources'])
        self.assertEqual(len(list(DEST.glob('intent-*.json'))),55)
        self.assertEqual(len(list(DEST.glob('*.npz'))),55)
        self.assertLess(usage(),CFG['disk'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_authorization_chain(self):
        proof=self.pilot['proof']
        self.assertEqual(proof,read(OUT/'pilot-intent.json'))
        for k,path in [('lock',OUT),('intent',OUT),('done',DEST),('exit',DEST)]:
            self.assertEqual(proof[k],sha(path/(k+'.json')))
        self.assertEqual(self.pilot['decisions'],sha(OUT/'pilot-decisions.json'))
        self.assertTrue(self.pilot['gate']['passed'])
        self.assertEqual(read(OUT/'evaluation-intent.json'),dict(pilot=sha(DIR/'pilot.json'),proof=proof))
        self.assertEqual(self.result['pilot'],sha(DIR/'pilot.json'))
        self.assertEqual(self.result['decisions'],sha(OUT/'final-decisions.json'))
        self.assertEqual(self.result['curves'],sha(DIR/'precision-recall.csv'))
        for name in ('pilot.json','results.json'):
            self.assertEqual(sha(OUT/name),sha(DIR/name))

    def test_all_training_caches_and_attribution(self):
        proc=processor()
        spec=phrases(proc)
        self.assertEqual(spec,read(PRIOR/'lock.json')['phrases'])
        actions=Counter()
        for i,(p,row,rec,d) in enumerate(zip(train(),self.doc['rows'],self.done['records'],self.local,strict=True)):
            self.assertEqual(identity(p),{k:v for k,v in row.items() if k!='preprocessing'})
            self.assertEqual(d['image_id'],p['image_id'])
            secondary=restore(i,proc,spec,row,rec)
            v=full_frame(p)
            _validate(post(v['box'],*v['adapted_recorded']),secondary,d['fused'])
            self.assertCountEqual([x['q'] for x in secondary],[e['secondary'] for e in d['events']])
            actions.update(e['action'] for e in d['events'])
        self.assertEqual(dict(actions),self.pilot['actions'])
        self.assertEqual(sum(actions.values()),self.pilot['arms']['reference']['detections'])
        self.assertEqual(actions['added'],self.pilot['arms']['12I']['additions'])
        self.assertEqual(actions['refined'],self.pilot['arms']['12I']['refinements'])

    def test_cached_output_metrics(self):
        parts,_=partitions()
        groups={p['group'] for p in train()}
        for role,n in [('train',55),('diagnostic',13),('exposed',19)]:
            pilot=role=='train'
            exposed=role=='exposed'
            scope=self.pilot if pilot else self.result[role]
            saved=self.local if pilot else self.final[role]
            self.assertEqual(len(saved),n)
            if not pilot:
                extra={p['group'] for p in parts[role]}
                self.assertFalse(groups & extra)
                groups.update(extra)
            rows=[annotation('exposed' if exposed else 'diagnostic',p) for p in parts[role]]
            pred={d['image_id']:d['fused'] for d in saved}
            self.assertEqual(set(pred),{r['image_id'] for r in rows})
            known=_known(rows)
            details=_details(rows,pred,known)
            summary=_headline(rows,pred,details,known,exposed)
            summary['additions']=summary.pop('crop_detections')
            for k,v in summary.items():
                self.assertEqual(v,scope['arms']['12I'][k])
            if not exposed:
                self.assertNotIn('precision',scope['arms']['12I'])
                self.assertFalse(details['fp'])
            else:
                curves=_curves(rows,pred,summary)
                self.assertEqual(curve_bytes({'12I':curves}),(DIR/'precision-recall.csv').read_bytes())
            diff=scope['vs_11B'] if pilot else scope['vs_11B']['12I']
            self.assertEqual(sum(g['counts'][1][0] for g in diff['groups'].values()),summary['hits50'])
            self.assertEqual(len(diff['frames']),n)
        self.assertEqual(len(groups),84)

    def test_opportunity_trace(self):
        from attribution_i import trace
        audit=trace()
        self.assertEqual(audit,read(DIR/'attribution.json'))
        for role,info in audit.items():
            arms=self.result[role]['arms']
            self.assertEqual(sum(info['first_actions'].values()),arms['reference']['detections'])
            self.assertEqual(info['first_actions']['refined'],arms['12I']['refinements'])
            self.assertEqual(info['first_actions']['added'],arms['12I']['additions'])
