"""CPU checks. RecordedRun requires the private pilot and historical fixtures."""
import unittest
from PIL import Image
from collections import Counter
import numpy as np
import torch
from common12b import DIR,OUT,CACHE,PLAN,read,sha,history,disk
from verify_b12 import validate_all,summarize
from qualify_b import DIMS,pixels,reasons,dedup,enough,anchor,load_cache,stats
from publish_b import manifest,sofa_transitions


class Rules(unittest.TestCase):
    def test_pixel_endpoints(self):
        w=np.array([[0,0,3,3],[0,0,0,0],[1,1,2,2],[1,0,3,2]])
        np.testing.assert_array_equal(pixels(np.eye(3,dtype=bool),w),[3,0,1,1])
        np.testing.assert_allclose(stats(w,w[0])[0],[1,0,1/9,4/9])

    def test_protections(self):
        a=dict(truncated=False,occluded_pixels=0)
        p=dict(whole=0,score=.15,winner=True,inside=.8,dominant=.6,other=False,assigned=False,gap=0)
        self.assertEqual(reasons(a,p),[])
        for k,v in dict(truncated=True,occluded_pixels=1).items():
            self.assertIn('protected',reasons({**a,k:v},p))
        for k,v in dict(whole=None,score=.149,winner=False,inside=.799,dominant=.59,
                        other=True,assigned=True,gap=.25).items():
            self.assertTrue(reasons(a,{**p,k:v}),k)

    def test_repeat_and_leakage(self):
        data=[dict(role='train',i=i,family=i//4,chairs=[dict(id=3,active_parts=[
            dict(blockers=[],score=.21,object=3)])],negatives=[]) for i in range(48)]
        pairs,_=dedup(data)
        self.assertEqual(len(pairs),12)
        self.assertFalse(enough(pairs[:5]))
        self.assertFalse(enough([dict(p,family=i%2) for i,p in enumerate(pairs)]))
        self.assertTrue(enough(pairs[:6]))
        data[-1]['role']='diagnostic'
        with self.assertRaisesRegex(ValueError,'Training isolation'):
            dedup(data)


class RecordedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=validate_all()
        cls.m=read(DIR/'metrics.json')

    def test_scene_provenance(self):
        self.assertEqual(manifest(self.rows,read(OUT/'render.json')),read(DIR/'scenes.json'))
        for k,s in [('train',self.rows[:48]),('diagnostic',self.rows[48:])]:
            self.assertEqual(summarize(s),self.m['quality'][k])
        for x in read(OUT/'registration.json')['clipped_native_overrides']:
            a=self.rows[x['scene']]['objects'][x['instance']-1]
            self.assertTrue(a['truncated'] and a['id']!=3)
            self.assertEqual(x['native_pixels']-sum(x['native_occluders'].values()),a['visible_pixels'])

    def test_cache_and_initial_equivalence(self):
        net=anchor()
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        for i in range(64):
            z,x,y,b=load_cache(i,net)
            self.assertEqual(len(b),3600)
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.equal(z[:,[0,2,3,4,5,6]],y[:,[0,2,3,4,5,6]]))
            self.assertLessEqual((y-z).abs().max().item(),1.000001)

    def test_resources_and_seals(self):
        for k,v in self.m['seals'].items():
            self.assertEqual(sha(OUT/k),v)
        pre=read(OUT/'preflight.json')
        self.assertEqual(pre['capture'],sha(DIR/'capture12b.py'))
        self.assertEqual(pre['experiment'],sha(DIR/'plan.json'))
        g=read(CACHE/'exit.json')
        self.assertEqual((g['completed'],g['forwards'],g['updates']),(64,64,0))
        self.assertLess(g['seconds'],PLAN['max_seconds'])
        self.assertLess(g['allocated'],PLAN['max_vram'])
        self.assertLess(disk(),PLAN['max_bytes'])

    def test_historical_artifacts(self):
        self.assertEqual(history(),read(OUT/'prior.json'))

    def test_evidence_stop(self):
        q=read(OUT/'qualification.json')
        for k,records in q['records'].items():
            self.assertEqual(dedup(records),([],[]))
        self.assertFalse(q['passed'])
        self.assertEqual(self.m['decision']['adapter'],PLAN['adapter'])
        self.assertEqual(self.m['decision']['updates'],0)
        self.assertFalse(list(OUT.rglob('*.pt')))
        self.assertEqual(self.m['comparison']['attribution']['counts']['above_cut'],0)

    def test_whole_score_ceiling(self):
        # Optimistic bound before class competition and NMS, using every precise unique query.
        counts=Counter()
        records=read(OUT/'qualification.json')['records']['11B']
        for i,r in enumerate(records):
            with np.load(CACHE/f'{i:02}.npz') as f:
                z=f['logits']
                boxes=f['boxes'].astype(float)*DIMS
            windows=np.ceil(boxes-.5).astype(int)
            ids=np.asarray(Image.open(OUT/f'rooms/{i:02}/instances.png'))
            objects=self.rows[i]['objects']
            for a in r['chairs']:
                if a['status']!='low_score':
                    continue
                j=a['id']
                mask=ids==j
                valid=stats(boxes,objects[j-1]['visible_xyxy'])[0]>=.75
                valid&=pixels(mask,windows)>=mask.sum()*.85
                for other in objects:
                    if other['label']=='chair' and other['id']!=j:
                        valid&=pixels(ids==other['id'],windows)==0
                reachable=z[valid,1].max()+1>=np.log(.15/.85)
                counts[a['hit'] is not None,bool(reachable)]+=1
        self.assertEqual(counts,{(True,False):18,(False,False):4,(True,True):1})

    def test_diagnostic_linkage(self):
        c=self.m['comparison']
        self.assertEqual(sofa_transitions(self.rows),self.m['diagnostic_sofa_losses'])
        for key,n in [('new_synthetic',16),('old_synthetic',8)]:
            self.assertEqual(len(c[key]['frames']),n)
            for k in ('original','11B'):
                np.testing.assert_array_equal(np.sum([s['counts'][k] for s in c[key]['frames']],axis=0),
                    [c[key][k][m] for m in ('tp','fp','fn','detections')])
        self.assertEqual(len(c['real_diagnostic']['groups']),13)
        self.assertEqual(len(c['exposed']['groups']),19)


if __name__=='__main__':
    unittest.main()
