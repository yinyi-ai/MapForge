"""Repeatable watermark checks with known clean RGB and a split grid row."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from wmtsdl import wm_restore, mosaic, grid, capabilities


def fixture():
    y,x=np.indices((128,128))
    stroke=(x>13)&(x<115)&(abs(y+x-128)<13)&((x%8<2)|(y%9<2))
    opacity=stroke*.22
    clean,marked=[],[]
    for j in range(12):
        rgb=np.stack([60+x//9,70+y//12,95+x//20],-1)+j*3
        if j%3==0:
            rgb[:,60:69]+=90
        clean.append(rgb.astype(np.uint8))
        marked.append(np.rint(rgb+(255-rgb)*opacity[:,:,None]).astype(np.uint8))
    return np.stack(clean),np.stack(marked),stroke


class RestoreTest(unittest.TestCase):
    def test_restores_texture_without_copying_adjacent_pixels(self):
        clean,marked,stroke=fixture()
        model=wm_restore.estimate([wm_restore.luma(marked),wm_restore.luma(clean)],log=lambda _:None)
        result=marked.copy()
        for img in result:
            self.assertTrue(model.apply(img))
        a=np.abs(clean.astype(float)-marked)[:,stroke].mean()
        b=np.abs(clean.astype(float)-result)[:,stroke].mean()
        self.assertLess(b,a*.25)
        np.testing.assert_array_equal(result[:,:,:8],clean[:,:,:8])
        for im in (clean[0],np.full_like(clean[0],255)):
            copy=im.copy()
            self.assertFalse(model.apply(copy))
            np.testing.assert_array_equal(im,copy)

    def test_flat_or_unconfirmed_skips(self):
        with self.assertRaises(RuntimeError):
            wm_restore.locate(np.zeros((1024,512),np.float32))
        clean,marked,_=fixture()
        group=wm_restore.luma(marked)
        for pair in ([group,group],[group[:4],[]]):
            with self.assertRaises(RuntimeError):
                wm_restore.estimate(pair,log=lambda _:None)

    def test_bigtiff_crossing_band_boundary(self):
        # Eight columns, two full rows plus half cells at both image edges.
        clean,marked,stroke=fixture()
        image=np.full((3072,4096,3),90,np.uint8)
        for b in (1,2):
            for k in range(b%2,8,2):
                y,x=b*1024-64,k*512+170
                image[y:y+128,x:x+128]=marked[k]
        cfg,_=wm_restore.train(lambda a,b:image[a:b],4096,3072,log=lambda _:None)
        self.assertLess(cfg[1],0)
        reference=image.copy()
        self.assertEqual(wm_restore.restore_strip(reference,0,cfg),8)
        def rows(directory,g,c0,c1,r0,r1,**kw):
            return image[r0*256:r1*256].astype(np.float32),0
        with tempfile.TemporaryDirectory() as tmp,patch.object(mosaic,"_assemble_rows",rows):
            dest=str(Path(tmp)/"test.tif")
            result=mosaic.mosaic_stream(tmp,capabilities.make_xyz_info('test'),
                    grid.Grid('merc',16),0,15,0,11,dest,do_watermark=True,log=lambda _:None)
            self.assertEqual(result["wm_done"],8)
            with Image.open(dest) as im:
                np.testing.assert_array_equal(np.asarray(im),reference)
