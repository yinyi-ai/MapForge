"""Regression tests for local instance inference and streamed export."""
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from wmtsdl import capabilities,change,grid,instances,production,roofnet,samples


def scene():
    a=np.full((256,512,4),[160,143,115,255],np.uint8)
    b=a.copy()
    for im,x in ((a,45),(b,220),(b,332)):
        im[70:152,x:x+70,:3]=65
        im[80:152,x:x+70,:3]=223
    a[194:220,55:95,3]=0
    b[194:220,55:95,:3]=250
    return a,b


class InstanceTest(unittest.TestCase):
    def test_network_direction(self):
        a,b=scene()
        x,y,ok=change.align(a,b)
        p=roofnet.probabilities(x,y,ok)
        np.testing.assert_array_equal(p[:,:,0],roofnet.probabilities(y,x,ok)[:,:,1])
        self.assertTrue(np.any(p[:,:,0]>155))
        self.assertEqual(int(p[201,70,0]),255)
        self.assertFalse(roofnet.probabilities(x,x,np.ones_like(ok)).any())

    def test_preview_and_export(self):
        a,b=scene()
        params={'engine':'instance','details':'1','opaque':'1'}
        frame=io.BytesIO()
        Image.fromarray(np.vstack([a,b])).save(frame,'PNG')
        data,stats=change.preview(frame.getvalue(),params)
        self.assertEqual(stats['objects'],dict(roof_gain=2,roof_loss=1))
        self.assertEqual(len(stats['instances']),3)
        json.dumps(stats)
        for i,item in enumerate(stats['instances']):samples.vertices(item,512,256,i)
        result=np.asarray(Image.open(io.BytesIO(data)))
        self.assertEqual(result[201,70,3],0)
        self.assertEqual(result[101,257,3],255)
        self.assertEqual(result[101,315,3],0)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,im in [('a',a),('b',b)]:
                for x in range(2):
                    folder=root/name/'16'/str(x)
                    folder.mkdir(parents=True)
                    Image.fromarray(im[:,x*256:(x+1)*256]).save(folder/'0.png')
            task=SimpleNamespace(cancel=threading.Event(),set=lambda **kw:None,log=lambda msg:None)
            dst=root/'change.tif'
            summary=production.difference(root/'a',root/'b',dst,capabilities.make_xyz_info('test'),
                          grid.Grid('merc',16),(0,1,0,0),[],None,params,task)
            self.assertEqual(summary['objects'],stats['objects'])
            with Image.open(dst) as im:np.testing.assert_array_equal(np.asarray(im),result[:,:,:3])

    def test_marker_separation_and_minimum(self):
        e=np.zeros((120,160,6),np.uint8)
        e[30:80,30:75,0]=249
        e[30:80,75:80,0]=121
        e[30:80,80:125,0]=249
        e[30:80,30:125,4:]=240
        prior=np.zeros(e.shape[:2],np.uint8)
        prior[12:14,12:14]=1
        details=[]
        st=instances.segment(e,change.options(),instances=details,prior=prior)
        self.assertEqual(st['from_network'],2)
        self.assertEqual(st['pixels'],np.count_nonzero(e[:,:,0]))
        self.assertEqual([x['id'] for x in details],[1,2])
        self.assertFalse(e[12,12,0])

    def test_no_change_and_cancel(self):
        a,_=scene()
        cfg=change.options({'engine':'instance'})
        e=change.patch(a,a,cfg)
        self.assertEqual(e.shape[-1],8)
        self.assertEqual(change.clean(e,cfg)['retained'],0)
        stop=threading.Event();stop.set()
        with self.assertRaises(InterruptedError):change.clean(e,cfg,cancel=stop)
        with self.assertRaises(ValueError):change.options({'engine':'unknown'})


    def test_recheck_symmetric_and_complete_strip(self):
        from wmtsdl.verification import rejection
        mask=np.zeros((80,110),bool)
        mask[34:46,24:86]=True
        for tag,key in ((1,4),(2,2)):
            e=np.zeros((80,110,6),np.uint8)
            roof=e[:,:,key:key+2]
            other=e[:,:,6-key:8-key]
            # Dark neighbourhood replaced by a bright surface.
            roof[:]=[165,20]
            roof[mask]=[255,255]
            args=(e,mask,0,0,tag,'from_network')
            self.assertEqual(rejection(*args),'shadow_reversal')
            other[:]=[165,20]
            self.assertIsNone(rejection(*args))
            # The same elongated footprint without changed edges.
            other[mask]=[255,255]
            self.assertEqual(rejection(*args),'open_strip')
            e[:,:,0][~mask]=255
            self.assertIsNone(rejection(*args))

    def test_isolated_fragment_and_group(self):
        for tag in (1,2):
            e=np.zeros((90,100,6),np.uint8)
            e[0,:,0]=255
            prior=np.zeros(e.shape[:2],np.uint8)
            prior[30:55,30:39]=tag
            prior[46:55,30:55]=tag
            boxes,items=[],[]
            st=instances.segment(e,change.options(),prior=prior,boxes=boxes,instances=items)
            self.assertEqual(st['filter_reasons'],{'weak_fragment':1})
            self.assertFalse(boxes or items or st['retained'] or st['pixels'])
            self.assertFalse(e[1:,:,0].any())
            self.assertTrue((e[0,:,0]==255).all())
            prior[30:50,60:80]=tag
            st=instances.segment(e,change.options(),prior=prior)
            self.assertEqual(st['retained'],2)
            np.testing.assert_array_equal(e[1:,:,0],prior[1:])
