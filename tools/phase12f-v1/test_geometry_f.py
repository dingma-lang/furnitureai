"""CPU-only mapping fixtures, including the pinned image preprocessor. No model calls."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from geometry_f import load_photo, map_boxes


class Geometry(unittest.TestCase):
    def test_round_trip_odd_frames(self):
        rng = np.random.default_rng(120601)
        for dims, crop in [
            ((1027, 611), (81, 79, 602, 314)),
            ((547, 911), (9, 171, 222, 834)),
            ((517, 517), (0, 0, 517, 517)),
        ]:
            x, y, r, b = crop
            span = np.array([r-x, b-y])
            low = np.floor(rng.random((100, 2)) * (span-1))
            high = low + 1 + np.floor(rng.random((100, 2)) * (span-low-1))
            resize = 960/max(span)
            model = np.column_stack(((high+low)/2, high-low)) * resize
            boxes, valid, _ = map_boxes(model/960, crop, dims)
            np.testing.assert_allclose(boxes*(dims*2), np.column_stack((low,high))+[x,y,x,y],
                                       rtol=0, atol=1e-10)
            self.assertTrue(valid.all())
            self.assertEqual(boxes.dtype, np.float64)

    def test_padding_clipping_and_ids(self):
        # A portrait crop occupies the left half of the padded model frame.
        raw = [[.75,.5,.25,.25], [.5,.5,.5,.75], [.25,.5,0,.5], [.25,.5,.25,.25]]
        boxes, valid, clearance = map_boxes(raw, (30,50,130,250), (200,300))
        np.testing.assert_array_equal(valid, [False,True,False,True])
        np.testing.assert_allclose(boxes[[1,3]]*[200,300,200,300], [[80,75,130,225],[55,125,105,175]])
        np.testing.assert_array_equal(clearance[[1,3]], [0,25])
        # In landscape orientation the same padding is below the crop.
        raw = [[.5,.75,.25,.25], [.5,.5,.75,.5]]
        _, valid, clearance = map_boxes(raw, (20,50,220,150), (300,300))
        np.testing.assert_array_equal(valid, [False,True])
        np.testing.assert_array_equal(clearance, [0,0])

    def test_original_edges_are_protected(self):
        raw = np.array([[0.,0.,.5,.5],[1.,1.,.5,.5]])
        full, valid, distance = map_boxes(raw, (0,0,200,200), (200,200))
        np.testing.assert_allclose(full, [[0,0,.25,.25],[.75,.75,1,1]])
        np.testing.assert_array_equal(distance,[1e9,1e9])
        self.assertTrue(valid.all())
        _, _, distance = map_boxes(raw, (0,0,200,200), (400,400))
        np.testing.assert_array_equal(distance,[150,0])

    def test_reject_invalid(self):
        for crop in [(-1,0,20,20), (12,1,12,20), (0,0,20,31), (0.1,1,12,20)]:
            with self.assertRaises(ValueError):
                map_boxes(np.zeros((1,4)),crop,(30,30))
        for raw in [[np.nan,.4,.2,.2], [.25,.5,-.1,.2], [1.01,.5,.2,.2], [0,0]]:
            with self.assertRaises(ValueError):
                map_boxes([raw],(0,0,20,20),(30,30))

    def test_bytes_size_and_exif(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'fixture.png'
            image = Image.new('L',(25,41),65)
            for orientation in (None,1,2,6):
                exif = Image.Exif()
                if orientation:
                    exif[274] = orientation
                image.save(path,exif=exif)
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if orientation in (None,1):
                    rgb = load_photo(path,sha,[25,41])
                    self.assertEqual(rgb.getpixel((0,0)),(65,65,65))
                else:
                    self.assertRaises(ValueError,load_photo,path,sha,[25,41])
                self.assertRaises(ValueError,load_photo,path,sha,[41,25])
                self.assertRaises(ValueError,load_photo,path,'0'*64,[25,41])

    def test_native_preprocessing_and_inverse(self):
        from transformers import Owlv2Processor
        base = Path(__file__).resolve().parents[2]/'models/owlv2-original-baseline-20261103'
        proc = Owlv2Processor.from_pretrained(str(base),local_files_only=True,use_fast=False)
        for w,h in ((120,60),(60,120)):
            # A bright 30x20 rectangle on black, placed at a known native pixel offset.
            src = Image.new('RGB',(320,240))
            src.paste('white',(85,65,115,85))
            region = (75,50,75+w,50+h)
            pixels = proc(images=src.crop(region),return_tensors='np')['pixel_values']
            self.assertEqual(pixels.shape,(1,3,960,960))
            norm = proc.image_processor
            red = pixels[0,0]*norm.image_std[0]+norm.image_mean[0]
            self.assertAlmostEqual(float(red[850,850]),.5,places=5)
            self.assertLess(float(red[10,10]),.01)
            y,x = np.nonzero(red>.75)
            xyxy = [x.min(),y.min(),x.max()+1,y.max()+1]
            # Bilinear filter transition is symmetric around the true box edges.
            np.testing.assert_allclose(xyxy,[80,120,320,280],atol=2)
            left,top,right,bottom = xyxy
            raw = np.array([[(left+right)/2,(top+bottom)/2,right-left,bottom-top]])/960
            boxes, valid, _ = map_boxes(raw,region,src.size)
            self.assertTrue(valid[0])
            np.testing.assert_allclose(boxes[0]*[320,240,320,240],[85,65,115,85],atol=.25)
