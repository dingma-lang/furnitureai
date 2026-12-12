import unittest
import torch
import numpy as np
from quality_d import *
from targets_d import pick,sufficient,restrictions,records,summary
from train_d import weights
from common_b import scope, predictions
from evaluate_b import snapshot
from binding import R


class Checks(unittest.TestCase):
    def test_nms(self):
        boxes=np.repeat([[0.,0.,1.,1.]],5,axis=0)
        scores=[.16,.13,.2,.2,.2]
        labels=[1,1,0,2,3]
        p=post(boxes,scores,labels,[0,1,0,1,0])
        self.assertEqual({a['q'] for a in p},{1,2,3,4})
        self.assertGreater(p[2]['score'],.15)
        self.assertEqual(adjust(scores,labels,[.5]*5).tolist(),scores)
        self.assertEqual(adjust([.9],[0],[1])[0],1.)
        self.assertEqual(len(post(boxes[:1],[.0009],[0],[1])),1)
        self.assertRaises(ValueError,adjust,[1],[1],[1.1])

    def test_group_weights(self):
        keys=[('a','1','x'),('a','1','x'),('a','2','y'),('b','9','z')]
        np.testing.assert_allclose(weights(keys),[.25,.25,.5,1.])

    def test_protection(self):
        g=dict(id=1,box=[0,0,10,10])
        p=dict(dims=[10,10],restricted=[dict(reason='known Chair/seating-positive region',box_pixels=g['box']),
               dict(reason='ignored or restricted native region',box_pixels=g['box'])],legacy=[],context=[])
        self.assertEqual(list(restrictions(p,g)),[g['box']])
        self.assertEqual(pick([0,1,2],np.array([[0,0,1,1],[0,0,1,1],[0,0,.6,1]]),[.2,.3,.1]),[1,2])

    def test_features(self):
        x=inputs(torch.zeros(2,512),np.ones((2,4)),torch.zeros(2,7),[.2,.3])
        self.assertEqual(x.shape,(2,526))
        self.assertTrue(torch.equal(Quality()(x),torch.full((2,),.5)))

    def test_instance_gate(self):
        data=read(OUT/'instances.json')
        d=summary(data)
        self.assertTrue(sufficient(d))
        for field in ('instances','groups','high','moderate','sd'):
            self.assertFalse(sufficient(dict(d,**{field:0})))
        for a,r in records(data):
            self.assertTrue(.4<=r['iou']<=1 and .55<=r['coverage']<=1 and r['other_iou']<.25)

    def test_panel_neutral_and_disabled(self):
        _,rows,raw=scope()
        done=read(R/'complete.json')
        for row,a in zip(rows,raw,strict=True):
            uid=row['image_id']
            scores=snapshot(done,uid)
            before=predictions([dict(a,**scores)],[row])[uid]
            for q in (None,np.full(3600,.5)):
                after=post(a['boxes'],scores['scores'],scores['labels'],q)
                for p in after:
                    p.pop('q')
                self.assertEqual(before,after)


class Completed(unittest.TestCase):
    def test_model_and_replay_integrity(self):
        from replay_d import endpoint
        net=endpoint()
        results=read(DIR/'results.json')
        self.assertEqual(results['training']['checkpoint'],sha(OUT/'quality.pt'))
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        for name,h in results['receipts'].items():
            self.assertEqual(sha(OUT/name),h)
        with np.load(OUT/'train.npz',allow_pickle=False) as data, np.load(OUT/'qualities.npz',allow_pickle=False) as q:
            self.assertEqual(len(q.files),57)
            for k in q.files:
                self.assertTrue(np.all((0<=q[k])&(q[k]<=1)))
                if k!='train':
                    self.assertEqual(q[k].shape,(3600,))
            np.testing.assert_array_equal(q['train'],net(torch.from_numpy(data['x'])).numpy())
        self.assertFalse(torch.cuda.is_initialized())

    def test_partition_and_geometry(self):
        from targets_d import registration
        rows=scope()[0][:68]
        ids=set()
        for role,filename in [('train','instances.json'),('diagnostic','diagnostic.json')]:
            items=read(OUT/filename)
            groups={a['group'] for a in items}
            self.assertFalse(ids&groups)
            ids.update(groups)
            from common_b import digest
            source={digest(p['image_id'])[:16]:p for p in rows if p['role']==role}
            for a in items:
                p=source[a['photo']]
                self.assertEqual(a['group'],digest(p['group'])[:16])
                if not a['selected']:
                    continue
                g,=[t for t in p['targets'] if t['id']==a['object']]
                mask=registration(p,g)
                rec=read(R/'complete.json')['receipts'][p['image_id']]
                from chair_b import from_square,cxcywh_to_xyxy
                with np.load(R/rec['file'],allow_pickle=False) as cache:
                    b=torch.from_numpy(cache['square_cxcywh'])
                    boxes=from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).numpy().astype(float)
                prev=[]
                for r in a['candidates']:
                    box=boxes[r['q']]*np.array(p['dims']*2)
                    self.assertAlmostEqual(metric.iou(box,g['box']),r['iou'])
                    x,y,u,v=np.ceil(box-.5).astype(int)
                    self.assertAlmostEqual(mask[y:v,x:u].sum()/mask.sum(),r['coverage'])
                    self.assertTrue(all(metric.inter(box,restricted)==0 for restricted in restrictions(p,g)))
                    if r['q'] in a['selected']:
                        self.assertTrue(all(metric.iou(box,b)<.95 for b in prev))
                        prev.append(box)

    def test_budgets_and_groups(self):
        d=read(DIR/'results.json')
        self.assertEqual(d['exit']['updates'],70)
        self.assertEqual(d['exit']['forwards'],0)
        self.assertLess(d['exit']['seconds'],180)
        self.assertLess(d['exit']['allocated'],CFG['max_allocated'])
        self.assertLess(allocated(),CFG['max_private_bytes'])
        ids=sorted({a['group'] for a in read(OUT/'instances.json') if a['selected']})
        for i in range(1,6):
            epoch=read(OUT/f'epoch-{i}.json')
            self.assertEqual(sorted(epoch['groups']),ids)
            self.assertEqual(epoch['updates'],14*i)
            self.assertTrue(np.isfinite(epoch['norms']).all())

    def test_historical_metrics(self):
        from measure_d import measure
        import unittest.mock
        with unittest.mock.patch('measure_d.write') as save:
            measure()
        save.assert_called_once_with(DIR/'results.json',read(DIR/'results.json'))
