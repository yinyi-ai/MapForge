"""Regression cases for MapForge's building-change screen, runnable without network access."""
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request
from types import SimpleNamespace

import numpy as np
from PIL import Image,ImageDraw

from wmtsdl import change, capabilities, grid, production, webui


def pair():
    a=np.empty((512,768,4),np.uint8)
    a[:]=(61,118,55,255)
    b=a.copy()
    b[40:150,40:290,:3]=(204,169,72)   # yellow crop
    b[80:103,502:523,:3]=205            # roof across 512
    a[220:246,138:169,:3]=210           # roof loss
    a[290:465,355:560,:3]=(163,109,81)  # exposed soil
    b[180:183,420:423,:3]=220
    b[300:320,20:92,3]=0
    rng=np.random.default_rng(3)
    b[rng.integers(0,512,1800),rng.integers(0,768,1800),:3]=242
    return a,b


def detect(a,b,**kw):
    cfg=change.options(kw)
    labels=change.patch(a,b,cfg)
    stats=change.clean(labels,cfg)
    return labels[:,:,0],stats


def shape_pair():
    # Different orientations, returns, curves and roof materials.
    a=np.full((510,760,4),[66,110,63,255],np.uint8)
    b=a.copy()
    truth=np.zeros(a.shape[:2],np.uint8)
    for i in range(6):
        im=Image.new('L',(96,96))
        canvas=ImageDraw.Draw(im)
        if i==0:canvas.rectangle((18,31,78,65),1)
        if i==1:canvas.polygon([(20,20),(38,20),(38,55),(74,55),(74,74),(20,74)],1)
        if i==2:canvas.polygon([(18,20),(34,20),(34,57),(63,57),(63,20),(79,20),(79,74),(18,74)],1)
        if i==3:canvas.ellipse((24,24,72,72),1)
        if i==4:canvas.ellipse((12,30,84,66),1)
        if i==5:canvas.polygon([(12,34),(35,34),(35,17),(62,17),(62,34),(83,34),(83,68),(12,68)],1)
        for j,col in enumerate([(211,211,211),(69,71,78),(58,111,175),(163,65,54)]):
            region=np.s_[j*125:j*125+96,i*125:i*125+96]
            hit=np.asarray(im.rotate([0,26,46,72][j]))>0
            (a if (i+j)%2 else b)[region][hit,:3]=col
            truth[region][hit]=1+(i+j)%2
    return a,b,truth

class ChangeTest(unittest.TestCase):
    def test_footprints(self):
        a,b,truth=shape_pair()
        for x,y,ref in [(a,b,truth),(b,a,np.where(truth,3-truth,0))]:
            lab,stats=detect(x,y)
            self.assertEqual(stats['objects'],{'roof_gain':12,'roof_loss':12})
            for j in range(4):
                for i in range(6):
                    window=np.s_[j*125:j*125+96,i*125:i*125+96]
                    target=ref[window]
                    overlap=np.count_nonzero((lab[window]==target)&(target>0))
                    union=np.count_nonzero((lab[window]>0)|(target>0))
                    self.assertGreater(overlap/union,.78,(i,j,stats))

    def test_unchanged_outline(self):
        a,b,truth=shape_pair()
        for other in (np.roll(a,(3,-4),(0,1)),np.where((truth==2)[:,:,None],[233,205,190,255],a).astype(np.uint8)):
            self.assertEqual(detect(a,other)[1]['retained'],0)

    def test_exclusions(self):
        a=np.full((240,320,4),[64,114,56,255],np.uint8)
        b=a.copy()
        b[24:35,10:300,:3]=188  # road
        b[65:98,28:70,:3]=(191,158,85)  # wheat
        b[130:200,125:263,:3]=(161,106,74)  # exposed soil
        b[115:155,38:65,:3]=218
        a[98:163,22:79,3]=0
        self.assertEqual(detect(a,b)[1]['retained'],0)
        self.assertEqual(detect(b,a)[1]['retained'],0)

    def test_seasons_and_objects(self):
        a,b=pair()
        labels,stats=detect(a,b)
        self.assertEqual(stats['retained'],2,stats)
        self.assertEqual(labels[90,511],1)
        self.assertEqual(labels[232,149],2)
        self.assertEqual(labels[405,450],0)
        self.assertEqual(labels[310,50],255)
        self.assertFalse(labels[40:150,40:290].any())
        self.assertEqual(set(np.unique(labels)),{0,1,2,255})
        self.assertEqual(detect(b,a)[0][90,511],2)
        self.assertEqual(detect(b,a)[1]['retained'],2)
        self.assertEqual(detect(a,b,minimum=1200)[1]['retained'],0)

    def test_registration_and_color(self):
        a,b=pair()
        self.assertFalse(detect(a,a)[1]['pixels'])
        tint=np.clip(a.astype(int)+[16,-6,19,0],0,255).astype(np.uint8)
        self.assertFalse(detect(a,tint)[1]['pixels'])
        self.assertFalse(detect(a,np.roll(a,1,axis=0))[1]['pixels'])
        cfg=change.options()
        np.testing.assert_array_equal(change.patch(a,b,cfg),change.votes(a,b,cfg))

    def test_season_palette(self):
        a=np.full((90,96,4),[69,110,65,255],np.uint8)
        for col in [(194,160,77),(143,142,72),(183,162,127),(151,155,151),(130,149,112)]:
            b=np.full_like(a,(*col,255))
            self.assertEqual(detect(a,b)[1]['retained'],0,col)
            self.assertEqual(detect(b,a)[1]['retained'],0,col)
        b=np.full_like(a,(169,130,114,255))
        self.assertEqual(detect(b,a)[0][41,54],0)

    def test_blue_grey_background(self):
        a=np.full((96,96,4),[132,148,164,255],np.uint8)
        b=a.copy()
        b[24:36,41:55,:3]=211
        self.assertEqual(detect(a,b)[0][31,47],1)
        self.assertEqual(detect(b,a)[0][31,47],2)

    def test_crossing_both_seams(self):
        a=np.full((620,620,4),[68,137,60,255],np.uint8)
        b=a.copy()
        b[495:524,498:536,:3]=203
        lab,stats=detect(a,b)
        self.assertEqual(stats['retained'],1)
        self.assertEqual(lab[512,512],1)
        self.assertTrue(np.all(lab[504:520,505:531]==1))

    def test_truncated_and_missing_roofs(self):
        a=np.full((140,140,4),[66,100,62,255],np.uint8)
        b=a.copy()
        b[30:62,:40,:3]=210
        b[80:110,50:80,:3]=212
        b[80:110,80:,3]=0
        self.assertEqual(detect(a,b)[1]['retained'],0)
        self.assertEqual(detect(b,a)[1]['retained'],0)

    def test_shadow_preserves_texture(self):
        rng=np.random.default_rng(95)
        a=np.full((160,180,4),255,np.uint8)
        a[:,:,:3]=rng.integers(115,193,(160,180,1),dtype=np.uint8)
        b=a.copy()
        b[28:90,65:144,:3]=a[28:90,65:144,:3]*.55
        self.assertEqual(detect(a,b)[1]['retained'],0)
        self.assertEqual(detect(b,a)[1]['retained'],0)
        b[28:90,65:144,:3]=70
        self.assertEqual(detect(a,b)[1]['objects']['roof_gain'],1)

    def test_small_roof_and_pale_roof(self):
        a=np.full((140,190,4),[68,113,55,255],np.uint8)
        b=a.copy()
        b[21:28,42:49,:3]=215
        b[55:96,69:120,:3]=(201,216,207)
        self.assertEqual(detect(a,b)[1]['objects']['roof_gain'],2)
        self.assertEqual(detect(b,a)[1]['objects']['roof_loss'],2)

    def test_linked_roofs_on_cleared_block(self):
        a=np.full((301,620,4),[40,48,66,255],np.uint8)
        b=a.copy()
        a[85:117,463:553,:3]=146
        a[138:170,463:553,:3]=146
        a[116:140,517:523,:3]=146
        b[31:267,375:599,:3]=[166,140,132]
        for first,second,tag in [(a,b,2),(b,a,1)]:
            marks,stats=detect(first,second)
            self.assertEqual(stats['separate'],2)
            self.assertEqual(stats['retained'],2)
            self.assertEqual(marks[99,512],tag)
            self.assertEqual(marks[152,512],tag)
            self.assertFalse(marks[127,520])

    def test_industrial_roofs_without_dark_shadows(self):
        # Narrow service links join long pale halls over light ground.
        a=np.full((530,740,4),[188,161,134,255],np.uint8)
        b=a.copy()
        b[30:500,100:181,:3]=(208,228,236)
        b[30:500,223:317,:3]=(207,226,235)
        b[251:263,181:223,:3]=(211,229,236)
        b[48:490,449:545,:3]=(213,227,235)
        b[65:452,583:658,:3]=(201,226,235)
        for x,y,tag in [(a,b,1),(b,a,2)]:
            labels,stats=detect(x,y)
            for col in [139,260,512,620]:
                self.assertGreater(np.mean(labels[80:445,col]==tag),.9)
            self.assertFalse(labels[254,200])
            self.assertTrue(stats['light_roofs']>0)
        c=a.copy()
        c[30:500,100:181,:3]=(95,105,121)
        d=c.copy()
        d[30:500,100:181,:3]=(208,228,236)
        self.assertEqual(detect(c,d)[1]['retained'],0)
        a[15:510,82:677,3]=0
        self.assertEqual(detect(a,b)[1]['retained'],0)

    def test_api(self):
        a,b=pair()
        buf=io.BytesIO()
        Image.fromarray(np.vstack([a,b])).save(buf,'PNG')
        with webui.serve(port=0) as srv:
            worker=threading.Thread(target=srv.serve_forever,daemon=True)
            worker.start()
            try:
                def request(data,token):
                    return urllib.request.urlopen(urllib.request.Request(
                        'http://127.0.0.1:%s/api/change?minimum=24'%srv.server_port,
                        data,{'X-Token':token,'Content-Type':'image/png'}),timeout=10)
                with request(buf.getvalue(),webui.TOKEN) as response:
                    self.assertEqual(response.headers['X-Objects'],'2')
                    self.assertEqual(json.loads(response.headers['X-Review-Boxes']),[[1,502,80,523,103],[2,138,220,169,246]])
                    result=np.asarray(Image.open(io.BytesIO(response.read())))
                    self.assertEqual(result[90,511,3],146)
                    self.assertFalse(result[310,50,3])
                for data,token,code in [(b'bad',webui.TOKEN,400),(b'bad','wrong',403)]:
                    with self.assertRaises(urllib.error.HTTPError) as err:request(data,token)
                    self.assertEqual(err.exception.code,code)
            finally:
                srv.shutdown()
                worker.join()

    def test_geotiff(self):
        a,b=pair()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for p,frame in zip(['a','b'],[a,b]):
                for x in range(3):
                    folder=root/p/'16'/str(x)
                    folder.mkdir(parents=True)
                    for y in range(2):
                        Image.fromarray(frame[y*256:y*256+256,x*256:x*256+256]).save(folder/f'{y}.png')
            task=SimpleNamespace(cancel=threading.Event(),set=lambda **kw:None,log=lambda msg:None)
            dst=root/'change.tif'
            def export(polygons=None,allow=None):
                return production.difference(root/'a',root/'b',dst,capabilities.make_xyz_info('test'),
                    grid.Grid('merc',16),(0,2,0,1),polygons or [],allow,{},task)
            stats=export()
            self.assertEqual(stats['retained'],2)
            with Image.open(dst) as im:
                np.testing.assert_array_equal(np.asarray(im),change.PALETTE[detect(a,b)[0]])
            # Geographic mask with a hole and an unselected column.
            g=grid.Grid('merc',16)
            def lonlat(x,y):
                return grid.merc_to_lonlat(g.ox+x*g.span/256,g.oy-y*g.span/256)
            def box(l,t,r,b):
                return [lonlat(x,y) for x,y in [(l,t),(r,t),(r,b),(l,b),(l,t)]]
            export([[box(20,20,715,485),box(50,55,130,130)]],{(x,y) for x in (0,1) for y in (0,1)})
            with Image.open(dst) as im:
                self.assertEqual(im.getpixel((85,72)),(255,255,255))
                self.assertEqual(im.getpixel((560,72)),(255,255,255))
                self.assertEqual(im.getpixel((140,234)),tuple(change.COLORS[2]))
            (root/'b/16/2/1.png').unlink()
            self.assertLess(export()['valid'],stats['valid'])
            with Image.open(dst) as im:self.assertEqual(im.getpixel((735,485)),(255,255,255))
            previous=dst.read_bytes()
            task.cancel.set()
            with self.assertRaises(InterruptedError):export()
            self.assertEqual(previous,dst.read_bytes())
            self.assertFalse(list(root.glob('*.part.tif')))


if __name__=='__main__':
    unittest.main()
