"""Read-only CPU verification of provenance, native postprocessing and historical replay."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from acquire_h import DIR,OUT,INDEX,HASH,read,sha
from report_h import DEST,receipts,files,results,preservation
from map_h import processor,PLAN
from cache_g import control


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.doc,cls.config,cls.done,cls.state=receipts()
        cls.report=read(DIR/'results.json')

    def test_transfer_and_history(self):
        files()
        pub=read(DIR/'provenance.json')
        self.assertEqual(sha(OUT/'index.json'),INDEX)
        self.assertEqual(pub['transfers'][-1]['sha256'],HASH)
        self.assertEqual(pub['transferred'],sum(h['body'] for r in pub['transfers'] for h in r['requests']))
        self.assertEqual(self.report['history'],preservation())
        self.assertEqual(self.report['controls'],control())
        self.assertLess(self.report['allocated'],PLAN['disk'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_budget_and_identity(self):
        items=self.doc['rows']
        self.assertEqual([i['cohort'] for i in items],['diagnostic']*13+['exposed']*19)
        self.assertEqual(len({r['group'] for r in items}),32)
        self.assertEqual(len({r['sha256'] for r in items}),32)
        self.assertEqual(len(list(DEST.glob('intent-*.json'))),32)
        self.assertEqual(len(list(DEST.glob('*.npz'))),32)
        for i,item in enumerate(items):
            intent=read(DEST/f'intent-{i:02}.json')
            self.assertEqual(intent['source'],item['sha256'])
            self.assertEqual(intent['inputs'],self.done['inputs'])
            self.assertEqual(intent['state']['forwards'],i)
            self.assertEqual(intent['state']['completed'],i)
            self.assertEqual(self.done['receipts'][i]['input_digest'],intent['inputs'])
        self.assertEqual(self.report['stats'],self.state)
        self.assertEqual(self.report['config'],self.config)

    def test_native_and_card(self):
        p=processor()
        for i,r in enumerate(self.doc['rows']):
            with np.load(DEST/f'{i:02}.npz',allow_pickle=False) as f:
                prob=f['prob']
                ids=torch.from_numpy(f['ids'])[None]
                logits=torch.from_numpy(f['logits'])[None]
                cx=torch.from_numpy(f['cxcywh'])[None]
                out=SimpleNamespace(logits=logits,pred_boxes=cx)
                self.assertEqual(logits.shape,(1,900,256))
                self.assertTrue(torch.isfinite(logits[:,:,:ids.shape[-1]]).all())
                self.assertTrue(torch.isneginf(logits[:,:,ids.shape[-1]:]).all())
                for box,text in [(.25,.25),(.40,.30)]:
                    values=p.post_process_grounded_object_detection(out,input_ids=ids,threshold=box,
                        text_threshold=text,target_sizes=[tuple(reversed(r['dims']))])[0]
                    keep=prob.max(1)>box
                    np.testing.assert_allclose(values['boxes'].numpy(),f['pixels_unclipped'][keep],rtol=0,atol=.002)
                    np.testing.assert_array_equal(values['scores'].numpy(),prob.max(1)[keep])
                    self.assertEqual(len(values['text_labels']),int(keep.sum()))

    def test_complete_replay(self):
        replay,curve=results()
        replay['curves']=sha(DIR/'precision-recall.csv')
        self.assertEqual(curve,(DIR/'precision-recall.csv').read_bytes())
        self.assertEqual(self.report,replay)
        for cohort in ('diagnostic','exposed'):
            data=replay[cohort]
            for b in ('50','75'):
                counts=data['complement']['overlap'][b]['counts']
                self.assertEqual(sum(counts.values()),data['targets'])
                self.assertGreaterEqual(data['complement']['oracle'][b]['active']['union'],
                                        data['targets']-counts['neither'])
            for k,d in data['arms'].items():
                if cohort=='diagnostic':
                    self.assertNotIn('precision',d)
                else:
                    self.assertEqual(d['tp']+d['fn'],61)
                    self.assertEqual(d['tp']+d['fp']+d['unscored'],d['detections'])
