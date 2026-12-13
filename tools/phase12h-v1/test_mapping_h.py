import unittest
import numpy as np
import torch
from PIL import Image
from map_h import processor,phrases,decode,boxes_xyxy,mapping,native_mask,postprocess
from acquire_h import check_url,HUB,API


class Mapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=processor()
        cls.spec=phrases(cls.p)
        cls.lookup={v['text']:v['indices'] for v in cls.spec['spans']}

    def test_official_hosts(self):
        check_url(HUB+'x',API)
        for url in ('http://huggingface.co/a','https://huggingface.co.evil.example/x',
                    'https://a@huggingface.co/x','https://127.0.0.1/x'):
            with self.assertRaises(ValueError):
                check_url(url,API)

    def test_offsets_and_padding(self):
        self.assertEqual(len(self.spec['ids']),44)
        for dims in [(603,381),(411,853),(301,301)]:
            bat=self.p(images=Image.new('RGB',dims),text=self.spec['prompt'],return_tensors='pt')
            self.assertEqual(bat.input_ids.tolist(),[self.spec['ids']])
            self.assertTrue(bat.pixel_mask.all())
            _,_,h,w=bat.pixel_values.shape
            self.assertAlmostEqual(w/h,dims[0]/dims[1],delta=.01)

    def test_aliases_and_guards(self):
        sample=np.zeros((9,256),np.float32)
        for i,w in enumerate(['bar stool','seating stool','chair','chair','desk','cabinet','couch','lamp','armchair']):
            sample[i,self.lookup[w]]=.38
        sample[1,self.lookup['seating stool'][0]]=0
        for i,w in [(2,'step stool'),(3,'footstool'),(4,'table'),(5,'cabinet door'),(6,'ottoman')]:
            sample[i,self.lookup[w]]=.55
        result=mapping(sample,self.spec)
        self.assertTrue(result['unresolved'][1:7].all())
        self.assertEqual(result['winner'][[0,7,8]].tolist(),[1,6,1])
        self.assertEqual(np.flatnonzero(native_mask(sample,self.spec,.25,.25)[0]).tolist(),[0,7,8])

    def test_coordinates(self):
        cx=np.array([[.5,.5,.8,.4],[.02,.05,.2,.5],[.1,.5,0,.3]])
        b,pixels,ok=boxes_xyxy(cx,[700,500])
        np.testing.assert_allclose(pixels[0],[70,150,630,350])
        self.assertTrue((b[1,:2]==0).all())
        self.assertEqual(ok.tolist(),[True,True,False])
        with self.assertRaises(ValueError):
            boxes_xyxy(np.array([[.5,.5,np.nan,.4]]),[2,3])

    def test_native_and_historical(self):
        ids=torch.tensor([self.spec['ids']])
        z=torch.full((1,4,256),float('-inf'))
        z[0,:,:ids.shape[1]]=-15.
        for i,name in enumerate(['lamp','bar stool','desk','table']):
            z[0,i,self.lookup[name]]=torch.logit(torch.tensor([.4,.17,.12,.30][i]))
        cx=torch.tensor([[.25,.5,.4,.4]]*4)
        arrays,labels,err=decode(self.p,self.spec,ids,z,cx,[700,415])
        self.assertLess(err,.002)
        self.assertEqual(labels,['lamp','table'])
        pred,counts=postprocess(arrays,self.spec)
        self.assertEqual(counts['mapped_at_cut'],3)
        self.assertEqual(len(pred['reference']),2)
        self.assertEqual(len(pred['dino']),4)
        for col,value in [(3,float('-inf')),(5,float('nan')),(220,0.)]:
            corrupt=z.clone()
            corrupt[0,0,col]=value
            with self.assertRaises(ValueError):
                decode(self.p,self.spec,ids,corrupt,cx,[700,415])
