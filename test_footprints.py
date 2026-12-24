"""Offline tests for footprint geometry and separation."""
import unittest
import numpy as np
from wmtsdl import change,footprints


def scene():
    a=np.full((155,196,4),[181,170,159,255],np.uint8)
    b=a.copy()
    y,x=np.indices(a.shape[:2])
    u=(x-95)*.96+(y-75)*.28
    v=(y-75)*.96-(x-95)*.28
    roof=(abs(u)<53)&(abs(v)<28)
    b[roof,:3]=238
    return a,b,roof,u,v


def refit(labels,evidence,tag=1):
    result=labels.copy()
    def draw(obj):
        fit=footprints.refine(labels,evidence[:,:,2:],tag,obj)
        if fit is None:return
        roi,mask,seed=fit
        result[roi][seed]=0
        result[roi][mask]=tag
    change.scan(labels,None,0,None,None,visit=draw,target=tag)
    return result


class GeometryTests(unittest.TestCase):
    def test_sloping_sides_and_internal_gaps(self):
        a,b,roof,u,v=scene()
        seed=roof&~((abs(u)<11)&(abs(v)<16))&((abs(u)+abs(v))<69)
        for before,after,tag in [(a,b,1),(b,a,2)]:
            e=change.patch(before,after,change.options())
            result=refit(seed.astype(np.uint8)*tag,e,tag)==tag
            self.assertGreater((result&roof).sum()/(result|roof).sum(),.93)
            self.assertFalse(result[35,135])

    def test_respect_nodata_and_opposite_change(self):
        a,b,roof,u,v=scene()
        e=change.patch(a,b,change.options())
        for value in (2,255):
            labels=roof.astype(np.uint8)
            labels[75,95]=value
            self.assertEqual(refit(labels,e)[75,95],value)

    def test_setbacks(self):
        y,x=np.indices((160,210))
        roof=(y<142)&(x>20)&(x<183)&(y>20+26*(x>70)+28*(x>130))
        seed=roof.copy()
        seed[85:90,75:79]=False
        result=footprints.stepped(seed,x,y)
        self.assertTrue(result[87,76])
        self.assertFalse(result[32,90])
        self.assertFalse(result[63,152])

    def test_no_join_across_lane(self):
        a,b,roof,u,v=scene()
        roof &= abs(v)>3
        b[~roof]=a[~roof]
        e=change.patch(a,b,change.options())
        labels=refit(roof.astype(np.uint8),e)
        self.assertFalse(labels[abs(v)<1].any())
