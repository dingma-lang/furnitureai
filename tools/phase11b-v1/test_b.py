import unittest
import torch
import numpy as np
from common_b import scope,read,PRIOR,C,OTHER,baseline_gate
from chair_b import Chair,checked,features,signals,training,loss,auc
from capture_b import references,aligned
from train_b import isolate


class TestScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows,cls.dev,cls.raw=scope()
        cls.refs=references(cls.rows,cls.dev,cls.raw)
        cls.t=read(PRIOR/'preflight.json')['matches']

    def test_identity(self):
        self.assertEqual(len(self.refs),87)
        self.assertEqual([sum(p['role']==r for p in self.rows) for r in ('train','diagnostic','panel')],[55,13,19])
        self.assertEqual(baseline_gate(self.dev,self.raw)['tp'],42)
        self.assertEqual(len(set(C['chair_only'])),9)
        self.assertFalse(any(k in s for s in C['chair_only'] for k in ('sofa','ottoman','footstool','step stool')))

    def test_supervision(self):
        m=[training(p,*self.refs[p['image_id']][:2],self.t[p['image_id']]) for p in self.rows[:55]]
        self.assertEqual([sum(len(t[k]) for t in m) for k in ('positive','rank','competition','negative')],[84,6,58,262])
        for t in m:
            self.assertFalse({x['q'] for x in t['positive']}&set(map(int,t['negative'])))
            self.assertTrue(all(c==1 or r==1 for _,c,r in t['competition']))

    def test_partition(self):
        for p in (self.rows[55],self.rows[-1]):
            with self.assertRaises(ValueError):
                training(p,*self.refs[p['image_id']][:2],{})

    def test_geometry(self):
        z,b,h=next(iter(self.refs.values()))
        self.assertEqual(aligned(z,b,(z,b)),0)
        with self.assertRaises(ValueError):
            aligned(z,b.roll(1,0),(z,b))
        with self.assertRaises(ValueError):
            aligned(z+.001,b,(z,b))

    def test_adapter(self):
        z=torch.randn(3600,7)
        x=features(z,torch.randn(3600,9),torch.randn(3600,512))
        net=Chair()
        isolate(net,torch.optim.AdamW(net.parameters()))
        self.assertTrue(torch.equal(z,net(z,x)))
        with torch.no_grad():
            net.w.normal_(0,10)
        out=checked(net,z,x)
        self.assertTrue(torch.equal(out[:,OTHER],z[:,OTHER]))
        self.assertTrue(torch.equal(net(z,x,False),z))
        self.assertTrue(torch.equal(net(z,torch.zeros_like(x)),z))

    def test_loss(self):
        z=torch.zeros(6,7)
        out=z.clone().requires_grad_()
        t=dict(positive=[dict(q=0,miss=True)],negative={'1':'region'},competition=[[2,0,1]],rank=[[3,4,1,.8,.6]])
        loss(out,z,t)[0].backward()
        self.assertEqual(out.grad[:,1].sign().tolist(),[-1,1,1,-1,1,0])
        self.assertEqual(out.grad[5].count_nonzero(),0)

    def test_no_signal(self):
        self.assertEqual(auc([0,0],[0]),.5)
        z=torch.zeros(4,7)
        t=dict(positive=[dict(q=0,miss=True,occluded=False)],negative={'1':'region'},competition=[[2,0,1]],rank=[])
        r=signals([dict(image_id='x',role='train',context=[],group='g')],{'x':(z,torch.zeros(4,9),[])},{'x':t})
        self.assertFalse(r['passed'])

    def test_all_contracts(self):
        from common_b import RUN,PREP
        from capture_b import request_for,cache_spec
        from furniture_bench.cache import validate_contract
        model=read(RUN/'model.json')
        amp={r['image_id'] for r in read(PREP/'teacher-index.json')['records']}
        keys=set()
        for p in self.rows:
            spec=cache_spec(model['pins'],p['image_id'] in amp,model['text']['text']['sha256'])
            r=request_for(p,spec)
            self.assertEqual(validate_contract(r),r)
            self.assertEqual(r['inference']['settings'],spec['settings'])
            self.assertEqual(r['inference']['settings']['chair_aliases'],C['chair_only'])
            self.assertEqual(r['inference']['prompts'],C['original_prompts'])
            self.assertEqual(r['supervision']['cohort'],p['role'])
            self.assertEqual(r['supervision']['source_group_id'],p['group'])
            if p['role']=='panel':
                self.assertEqual(r['supervision']['annotations'],[])
            keys.add(r['inference_key'])
        self.assertEqual(len(keys),87)

    def test_contract_drift(self):
        from common_b import RUN
        from capture_b import request_for,cache_spec
        from furniture_bench.cache import validate_contract
        model=read(RUN/'model.json')
        spec=cache_spec(model['pins'],False,model['text']['text']['sha256'])
        a=request_for(self.rows[0],spec)
        spec['settings']['chair_aliases']=list(reversed(C['chair_only']))
        b=request_for(self.rows[0],spec)
        self.assertNotEqual(a['inference_key'],b['inference_key'])
        b['inference']['settings']['precision']='changed'
        with self.assertRaises(ValueError):
            validate_contract(b)

    def test_v2_round_trip(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from common_b import RUN,sha
        from capture_b import CandidateCache,Owlv2Detector,BASE,MODEL,PROCESSOR,cache_spec,request_for
        model=read(RUN/'model.json')
        spec=cache_spec(model['pins'],True,model['text']['text']['sha256'])
        class Fixture(Owlv2Detector):
            calls=0
            def detect(self,image):
                self.calls+=1
                self.last_candidates=[dict(label='chair',score=.25,box=[2.,1.,9.,10.])]
        detector=Fixture(str(BASE),'cuda',threshold=.001,nms_iou=.5,categories=spec['categories'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            image=Image.new('RGB',(12,12))
            image.save(root/'fixture.png')
            row=dict(role='train',image_id='fixture',group='synthetic',dims=[12,12],sha256=sha(root/'fixture.png'))
            request=request_for(row,spec)
            cache=CandidateCache(root/'v2',detector,spec,MODEL,PROCESSOR)
            payload=cache.predict(image,request)
            self.assertEqual(cache.read(request),payload)
            self.assertEqual(cache.predict(image,request),payload)
            self.assertEqual(detector.calls,1)
