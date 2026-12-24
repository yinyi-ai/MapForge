"""Offline checks for paired annotations and their HTTP handler."""
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from wmtsdl import samples, webui


def image(color, gap=False):
    frame=Image.new("RGBA",(64,48),color)
    if gap:frame.putpixel((20,24),(0,0,0,0))
    f=io.BytesIO()
    frame.save(f,"PNG")
    return base64.b64encode(f.getvalue()).decode()


class SampleTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=patch.object(samples,"ROOT",Path(tmp.name)/"samples")
        root.start()
        self.addCleanup(root.stop)
        self.data=dict(action="save",images=[image("grey"),image("white")],
            meta=dict(zoom=16,x=8388608,y=8388608,
                      A=dict(provider="fj",time="2025",tk="excluded"),
                      B=dict(time="2026",custom_url="excluded")),
            boxes=[{"class":"loss","xyxy":[10,10,30,31]}])

    def request(self,data,token=webui.TOKEN):
        h=object.__new__(webui.Handler)
        raw=json.dumps(data).encode()
        h.rfile=io.BytesIO(raw)
        h.headers={"X-Token":token,"Content-Length":str(len(raw))}
        h.path="/api/samples"
        result=[]
        h._send=lambda code,body,*args:result.extend([code,json.loads(body)])
        h.do_POST()
        return result

    def test_save_and_resume(self):
        status,first=self.request(self.data)
        self.assertEqual(status,200)
        self.assertEqual(len(samples.handle(dict(action="list"))["rows"]),1)
        loaded=samples.handle(dict(action="load",id=first["id"]))
        self.assertNotIn("excluded",json.dumps(loaded))
        self.assertEqual(loaded["boxes"][0]["xyxy"],[10,10,30,31])
        self.assertGreater(loaded["boxes"][0]["bbox_lonlat"][0],0)
        self.assertLess(loaded["boxes"][0]["bbox_lonlat"][1],0)
        self.assertEqual(samples.decode(loaded["images"][0]),samples.decode(self.data["images"][0]))
        loaded.update(action="save",boxes=[{"class":"unchanged","xyxy":[0,0,15,12]}])
        self.assertEqual(self.request(loaded)[0],200)
        self.assertEqual(self.request(loaded)[0],400)
        stored=samples.read_record(samples.ROOT/first["id"])
        self.assertEqual(stored["boxes"][0]["class"],"unchanged")

    def test_invalid(self):
        for bad in [dict(id="../invalid"),dict(boxes=[]),dict(images=[image("grey")]*2),
                    dict(images=[image("grey",True),image("white")]),
                    dict(boxes=[dict(xyxy=[0,0,70,48],**{"class":"gain"})]),
                    dict(boxes=self.data["boxes"]*2)]:
            self.assertEqual(self.request({**self.data,**bad})[0],400)
        self.assertFalse(samples.ROOT.exists())

    def test_auth(self):
        self.assertEqual(self.request(self.data,"wrong")[0],403)
        self.assertFalse(samples.ROOT.exists())

    def test_demo(self):
        # Source checkouts omit third-party imagery. Exercise the same API
        # with a small, local fixture.
        demo=self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(samples,"DEMO",Path(demo)))
        self.assertFalse(samples.handle(dict(action="list"))["hasDemo"])
        meta=dict(grid="geographic",zoom=18,step=360/(256*2**18),
                  west=119.31149125,north=26.09608,A={},B={})
        (Path(demo)/"labels.json").write_text(json.dumps(dict(demo=True,meta=meta,boxes=[])),encoding="utf8")
        for name,raw in zip("AB",self.data["images"]):
            (Path(demo)/(name+".png")).write_bytes(base64.b64decode(raw))
        self.assertTrue(samples.handle(dict(action="list"))["hasDemo"])
        d=samples.handle(dict(action="load"))
        self.assertTrue(d["demo"])
        self.assertEqual(len(d["images"]),2)
        res=samples.handle(dict(action="save",demo=True,boxes=self.data["boxes"]))
        doc=samples.read_record(samples.ROOT/res["id"])
        self.assertEqual(doc["meta"]["grid"],"geographic")
        self.assertAlmostEqual(doc["boxes"][0]["bbox_lonlat"][0],119.311545,places=4)


    def test_polygon_roundtrip(self):
        pts=[[2,2],[48,2],[48,10],[12,10],[12,42],[2,42]]
        # Missing pixel is inside the extent, but outside the L-shaped polygon.
        data=dict(self.data,boxes=[dict(polygon=pts,**{"class":"loss"})],
                  images=[image("grey",True),image("white")])
        status,out=self.request(data)
        self.assertEqual(status,200,out)
        saved=samples.read_record(samples.ROOT/out["id"])
        self.assertEqual(saved["version"],2)
        obj=saved["boxes"][0]
        self.assertEqual(obj["polygon"],pts)
        self.assertEqual(obj["xyxy"],[2,2,48,42])
        self.assertEqual(len(obj["polygon_lonlat"]),6)
        self.assertEqual(obj["polygon_lonlat"][3], samples.corner(saved["meta"],12,10))
        self.assertEqual(self.request({**data,"boxes":[*data["boxes"],{"polygon":pts[::-1],"class":"gain"}]})[0],400)

    def test_reject_invalid_polygons(self):
        for pts in ([[1,2],[10,2]],[[2,2],[20,2],[30,2]],[[0,0],[35,30],[30,0],[0,35]],
                    [[1,3],[2,3],[2,4]],[[2,2],[2,80],[10,20]],[[0,0],[32,0],[32,40],[0,40]]):
            data=dict(self.data,boxes=[{"class":"loss","polygon":pts}],
                      images=[image("grey",True),image("white")])
            self.assertEqual(self.request(data)[0],400,pts)

    def test_old_rectangles(self):
        status,out=self.request(self.data)
        self.assertEqual(status,200)
        saved=samples.read_record(samples.ROOT/out["id"])
        self.assertEqual(saved["boxes"][0]["polygon"],[[10,10],[30,10],[30,31],[10,31]])
