import copy
import unittest
from unittest.mock import patch

import numpy as np

from prepare import canonical, exclusions, geometry_issues, native_record, near_object
from proposals import replay


def source():
    raw=dict(id=17,image_id=20,category_id=63,bbox=[1.5,3,10,7],
             segmentation=[[1.5,3,11.5,3,11.5,10,1.5,10]])
    return (dict(image_id='coco2017:000000000020',width=100,height=20),
            dict(dataset='COCO',native_category_id=63,annotation_key='COCO:17',native_label='couch',
                 original_annotation=raw,original_annotation_sha256=canonical(raw),
                 box=[.015,.15,.115,.5],source='fixture',source_sha256='0'*64,
                 native_ignored=False,protect_furniture=True,part_or_semantics_unresolved=False))


class NativeTests(unittest.TestCase):
    def test_native_xywh_and_mask_unchanged(self):
        p,a=source();before=copy.deepcopy(a)
        r=native_record(p,a)
        self.assertEqual(r['box'],[1.5,3,11.5,10])
        self.assertEqual(r['native_annotation']['segmentation'],before['original_annotation']['segmentation'])
        self.assertEqual(geometry_issues(r,100,20),[])
        self.assertEqual(a,before)

    def test_native_normalized_xyxy(self):
        p,a=source()
        raw=dict(ImageID=p['image_id'],LabelName='/fixture',XMin='.1',YMin='.25',XMax='.5',YMax='1')
        a.update(dataset='OpenImages',native_category_id='/fixture',original_annotation=raw,
                 original_annotation_sha256=canonical(raw),box=[.1,.25,.5,1])
        self.assertEqual(native_record(p,a)['box'],[10,5,50,20])

    def test_wrong_photo_native_digest_and_registration_fail(self):
        p,a=source()
        with self.assertRaisesRegex(ValueError,'identity'):
            native_record(dict(p,image_id='other'),a)
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            native_record(p,dict(a,original_annotation_sha256='9'*64))
        with self.assertRaisesRegex(ValueError,'Registration'):
            native_record(p,dict(a,box=[0,.15,.115,.5]))

    def test_geometry_quarantines_outside_odd_or_displaced_masks(self):
        p,a=source();r=native_record(p,a)
        for polygon in ([1,-1,11,3,11,9],[1,3,11,3,11,9,3],[51,3,61,3,61,10]):
            r['native_annotation']['segmentation']=[polygon]
            self.assertTrue(geometry_issues(r,100,20))

    def test_alias_check_is_symmetric_and_conservative_for_containment(self):
        a=[0,0,100,100];b=[60,50,70,55]
        self.assertTrue(near_object(a,b));self.assertTrue(near_object(b,a))
        self.assertFalse(near_object(a,[100,100,110,110]))

    def test_transitive_capture_aliases_block_training(self):
        def data(suffix):
            return {'proposed-image-acquisition.json':{'images':[]},'screening.json':{'images':[]}}.get(suffix,{'images':[]})
        ready=[dict(image_id='val',split='development',known_source_component='source1'),
               dict(image_id='train2',split='train',known_source_component='source2',original_source_group='source3'),
               dict(image_id='train1',split='train',known_source_component='source1',original_source_group='source2')]
        with patch('prepare.checked',side_effect=data):
            self.assertTrue({'train2','source3'}<=exclusions(ready,[],[]))

    def test_cache_uncertainty_and_padded_frame(self):
        p=dict(image_id='fixture',photo=dict(width=100,height=50,image_sha256='x'),source_group='g',
               context=[],restricted=[],prior_local_negative_evidence=[])
        square=np.zeros((3600,4),dtype=np.float32);square[3]=[.5,.25,.5,.25]
        scores=np.zeros((3600,7),dtype=np.float32);scores[3,1]=.8
        pixels=np.zeros((3600,4));pixels[3]=[25,12.5,75,37.5]
        z=dict(query_ids=np.arange(3600),scores=scores,square_cxcywh=square,original_xyxy_pixels=pixels,
               original_xyxy_normalized=pixels/[100,50,100,50])
        row,=replay(z,p)
        self.assertEqual(row['query'],3);self.assertEqual(row['box'],pixels[3].tolist())
        self.assertFalse(row['active']);self.assertFalse(row['score_is_calibrated'])
        self.assertIn('no_protected_native_match_unknown',row['uncertainty'])
        z['original_xyxy_normalized']=pixels/100
        with self.assertRaisesRegex(ValueError,'coordinate'):
            replay(z,p)


if __name__=='__main__':
    unittest.main()
