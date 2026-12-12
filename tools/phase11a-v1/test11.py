import unittest
from train11 import *
from setup11 import baseline_gate
from adapter11 import neg_indices


class Gates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        ctx,cls.dev,cls.raw=inputs()
        cls.rows=dataset(ctx)
        cls.info=split(cls.rows)
        cls.cached=available(cls.rows)

    def test_baseline(self):
        a=baseline_gate(self.dev,self.raw)
        self.assertEqual([a[k] for k in ['tp','fp','fn']],[42,25,19])

    def test_groups(self):
        self.assertEqual(self.info,read(HERE/'protocol.json'))
        self.assertFalse(self.info['diagnostic']['classes'].get('cabinet'))
        self.assertEqual(len(self.info['excluded']),6)
        self.assertEqual(self.info['all']['boxes'],204)
        self.assertEqual(self.info['all']['negatives'],41)
        self.assertTrue(all(a['id'] not in self.info['excluded'] for p in self.rows for a in p['targets']))

    def test_leak(self):
        p=next(p for p in self.rows if p['role']=='diagnostic')
        with self.assertRaises(ValueError):
            targets(p,*self.cached[p['image_id']][:2])

    def test_bound(self):
        z=torch.randn(3600,7,requires_grad=True)
        x=features(z,torch.rand(3600,4,requires_grad=True))
        net=Residual()
        self.assertFalse(x.requires_grad)
        self.assertTrue(torch.equal(z,net(z,x)))
        with torch.no_grad():
            net.out.weight.normal_(0,100)
        y=checked_out(net,z,x)
        self.assertTrue(torch.equal(net(z,x,False),z))
        y[:,0].sum().backward()
        self.assertIsNone(z.grad)
        finite(net)

    def test_negative(self):
        p=next(p for p in self.rows if p['prior_local_negative_evidence'])
        r=p['prior_local_negative_evidence'][0]
        v=np.array([r['box_pixels']],dtype=float)
        self.assertFalse(neg_indices(dict(p,restricted=[r]),v))
        self.assertFalse(neg_indices(dict(p,prior_local_negative_evidence=[]),v))
        with self.assertRaises(ValueError):
            neg_indices(dict(p,prior_local_negative_evidence=[dict(r,category='bed')]),v)

    def test_matches(self):
        cats=set()
        for p in self.rows:
            if p['role']!='train' or p['image_id'] not in self.cached:
                continue
            z,b,_=self.cached[p['image_id']]
            t=targets(p,z,b)
            cats.update(CLASSES[c] for q,c in t['pos'])
            self.assertFalse(set(t['negative'])&{q for q,c in t['pos']})
            for hi,lo,c,j,k in t['rank']:
                self.assertTrue(hi!=lo and j>=.75 and k>=.5 and j-k>=.1)
            for q,c,r in t['competition']:
                self.assertTrue(c!=r and [q,c] in t['pos'])
        self.assertEqual(cats,set(CLASSES))

    def test_relative(self):
        z=torch.zeros(4,7,requires_grad=True)
        t=dict(pos=[],competition=[],rank=[[0,1,2,.91,.61]],negative={2:'source'})
        loss(z,z.detach(),t)[0].backward()
        self.assertLess(z.grad[0,2],0)
        self.assertAlmostEqual(float(z.grad[0,2]+z.grad[1,2]),0)
        self.assertGreater(z.grad[2,1],0)
        self.assertEqual(int(z.grad.count_nonzero()),3)

    def test_trainable(self):
        net=Residual()
        self.assertEqual(sum(p.numel() for p in net.parameters()),864)
        parameters(net,torch.optim.AdamW(net.parameters()))
        with self.assertRaises(ValueError):
            parameters(net,torch.optim.AdamW(net.out.parameters()))
