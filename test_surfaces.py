"""Portable regression tests for the additional paired roof passes."""
import unittest

import numpy as np
from test_change import detect
def site(ground,roof,shadow=True):
 a=np.full((128,160,4),[*ground,255],np.uint8)
 b=a.copy()
 if shadow:b[32:82,34:118,:3]=66
 b[32:76,34:112,:3]=roof
 return a,b

class SurfaceTest(unittest.TestCase):
    def test_slate_on_light_soil_in_both_directions(self):
        a,b=site((200,190,175),(136,144,163))
        for before,after,tag in [(a,b,1),(b,a,2)]:
            labels,stats=detect(before,after)
            self.assertEqual(stats['surface_roofs'],1)
            self.assertEqual(labels[45,60],tag)
            self.assertFalse(np.any(labels==3-tag))

    def test_repainted_roof(self):
        _,a=site((200,190,175),(136,144,163))
        _,b=site((200,190,175),(68,119,167))
        labels,stats=detect(a,b)
        self.assertEqual(stats['surface_roofs'],0)
        self.assertFalse(np.any(labels))

    def test_minimum_area(self):
        a,b=site((200,190,175),125)
        _,stats=detect(a,b,minimum=5000)
        self.assertEqual(stats['surface_roofs'],0)
