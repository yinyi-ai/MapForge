"""Offline multi-scale building-change regressions."""
import threading
import unittest
import numpy as np

from test_change import detect
from wmtsdl import change


def district():
    a=np.full((603,251,4),[49,55,66,255],np.uint8)
    b=np.full_like(a,[166,155,145,255])
    rng=np.random.default_rng(19)
    for row in range(404,570,18):
        for col in range(25,218,34):
            a[row:row+9,col:col+22,:3]=rng.integers(100,161,(9,22,1))
    return a,b


def halls():
    rng=np.random.default_rng(25)
    a=np.full((370,600,4),[129,102,78,255],np.uint8)
    b=a.copy()
    b[20:350,20:582,:3]=[178,155,132]
    for col,tint in zip([70,240,410],[(76,120,192),(139,152,169),(159,167,176)]):
        b[45:329,col:col+120,:3]=tint
        b[183:189,col:col+120,:3]=[100,116,121]
    for img in (a,b):
        noise=rng.integers(-7,8,img[:,:,:3].shape,dtype=np.int16)
        img[:,:,:3]=img[:,:,:3]+noise
    return a,b


class DistrictTest(unittest.TestCase):
    def test_dense_rows_across_strip(self):
        a,b=district()
        for first,second,tag in ((a,b,2),(b,a,1)):
            labels,stats=detect(first,second)
            self.assertGreater(stats['block_roofs'],30)
            self.assertTrue(np.all(labels[408:571:18,35:218:34]==tag))
            self.assertFalse(labels[417:578:18,35:218:34].any())
            self.assertEqual(stats['pixels'],np.count_nonzero(labels))
        self.assertFalse(detect(a,b,minimum=300)[1]['pixels'])

    def test_missing_and_unchanged(self):
        a,b=district()
        b[495:535,:,3]=0
        labels,_=detect(a,b)
        self.assertTrue(np.all(labels[495:535]==255))
        self.assertFalse(np.any(labels[490:495]==2))
        self.assertFalse(detect(a,a)[1]['pixels'])

    def test_metal_and_service_gaps(self):
        a,b=halls()
        for first,second,tag in ((a,b,1),(b,a,2)):
            labels,stats=detect(first,second)
            self.assertGreater(stats['metal_roofs'],0)
            for col in (70,240,410):
                self.assertGreater((labels[45:329,col:col+120]==tag).mean(),.90)
            self.assertFalse(labels[:,204:218].any())
            self.assertFalse(labels[:,375:394].any())
        # The high-contrast blue hall still qualifies in the primary pass.
        strict,stats=detect(a,b,threshold=90)
        self.assertFalse(stats['metal_roofs'])
        self.assertFalse(strict[:,220:].any())
        self.assertGreater((strict[45:329,70:190]==1).mean(),.90)

    def test_repaint(self):
        a,b=halls()
        for col in (70,240,410):
            a[45:329,col:col+120,:3]=[190,189,190]
        self.assertFalse(detect(a,b)[1]['pixels'])

    def test_cancel_and_progress(self):
        a,b=district()
        cfg=change.options()
        evidence=change.patch(a,b,cfg)
        cancel=threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            change.block_roofs(evidence,2,cancel,2,30,84)
        report=[]
        change.clean(evidence,cfg,progress=report.append)
        self.assertEqual(report,sorted(report))
        self.assertEqual(report[-1],len(a))
