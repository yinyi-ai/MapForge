"""Repeatable watermark checks with known clean RGB and a split grid row."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from wmtsdl import wm_restore, mosaic, grid, capabilities


def fixture(opacity=.22, texture=0):
    y,x=np.indices((128,128))
    stroke=(x>13)&(x<115)&(abs(y+x-128)<13)&((x%8<2)|(y%9<2))
    opacity=stroke*opacity
    clean,marked=[],[]
    for j in range(12):
        rgb=np.stack([60+x//9,70+y//12,95+x//20],-1)+j*3
        if texture:
            grain=((x*13+y*7+j*17)%23-11)*texture
            rgb=rgb+grain[:,:,None]*np.array([1.,.75,.45])
        rgb=np.clip(rgb,0,255)
        if j%3==0:
            rgb[:,60:69]+=90
        rgb=np.clip(rgb,0,255)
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

    def test_opacity_and_texture_regression_cases(self):
        # Cover faint and strong translucent marks on both smooth and textured
        # backgrounds. Each synthetic scene has paired clean reference pixels.
        for opacity,texture in ((.12,0),(.22,2),(.38,3)):
            with self.subTest(opacity=opacity,texture=texture):
                clean,marked,stroke=fixture(opacity,texture)
                model=wm_restore.estimate([wm_restore.luma(marked),wm_restore.luma(clean)],
                                          log=lambda _:None)
                result=marked.copy()
                applied=[model.apply(img) for img in result]
                self.assertTrue(any(applied))
                before=np.abs(clean.astype(float)-marked)[:,stroke].mean()
                after=np.abs(clean.astype(float)-result)[:,stroke].mean()
                self.assertLess(after,before*.55)

    def test_uncertain_cells_are_reported_and_left_unchanged(self):
        clean,marked,_=fixture()
        model=wm_restore.estimate([wm_restore.luma(marked),wm_restore.luma(clean)],log=lambda _:None)
        report={"counts":{},"samples":[]}
        unmarked=clean[0].copy()
        original=unmarked.copy()
        self.assertFalse(model.apply(unmarked,diagnostics=report,location=(256,1024)))
        np.testing.assert_array_equal(unmarked,original)
        opaque=np.full_like(clean[0],255)
        opaque_original=opaque.copy()
        self.assertFalse(model.apply(opaque,diagnostics=report,location=(768,2048)))
        np.testing.assert_array_equal(opaque,opaque_original)
        self.assertGreater(sum(report["counts"].values()),0)
        message=wm_restore.review_message(report)
        self.assertIn("已保留原像素",message)
        self.assertIn("(256,1024)",message)
        self.assertIn("(768,2048)",message)
        strip_report={"counts":{},"samples":[]}
        strip=clean[0].copy()
        self.assertEqual(wm_restore.restore_strip(strip,0,(0,0,128,128,model),
                                                  diagnostics=strip_report),0)
        self.assertGreater(sum(strip_report["counts"].values()),0)

    def test_nonrepeatable_strokes_are_rejected(self):
        # Independent bright specks have no shared phase or glyph template.
        rng=np.random.default_rng(12)
        samples=[]
        for _ in range(12):
            a=np.full((128,128),96,np.uint8)
            for _ in range(45):
                yy,xx=rng.integers(2,126,size=2)
                a[yy:yy+2,xx:xx+2]=230
            samples.append(a.astype(np.float32))
        with self.assertRaises(RuntimeError):
            wm_restore.estimate([np.stack(samples),[]],log=lambda _:None)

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
        report={"counts":{},"samples":[]}
        self.assertEqual(wm_restore.restore_strip(reference,0,cfg,diagnostics=report),8)
        def rows(directory,g,c0,c1,r0,r1,**kw):
            return image[r0*256:r1*256].astype(np.float32),0
        with tempfile.TemporaryDirectory() as tmp,patch.object(mosaic,"_assemble_rows",rows):
            dest=str(Path(tmp)/"test.tif")
            result=mosaic.mosaic_stream(tmp,capabilities.make_xyz_info('test'),
                    grid.Grid('merc',16),0,15,0,11,dest,do_watermark=True,log=lambda _:None)
            self.assertEqual(result["wm_done"],8)
            with Image.open(dest) as im:
                np.testing.assert_array_equal(np.asarray(im),reference)
