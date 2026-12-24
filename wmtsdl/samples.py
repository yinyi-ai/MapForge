"""Local, paired image samples. All coordinates refer to unmarked PNGs."""
import base64
import io
import json
import math
from pathlib import Path
import re
import secrets
import tempfile
import threading
from datetime import datetime

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2] / "建筑训练样本"
DEMO = Path(__file__).resolve().parent / "web" / "fuzhou"
LOCK = threading.Lock()
CATEGORIES = {"gain":"新增", "loss":"消亡", "unchanged":"无变化", "ignore":"不确定"}


def decode(value):
    raw = base64.b64decode(value, validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "PNG" or im.width * im.height > 5_000_000 or im.is_animated:
            raise ValueError("请使用不超过 500 万像素的 PNG")
        return im.convert("RGBA")


def metadata(info, w, h):
    z,x,y = (info.get(k) for k in ("zoom","x","y"))
    if not all(type(i) is int for i in (z,x,y)) or not 2 <= z <= 18:
        raise ValueError("地图层级或位置无效")
    world = 256 << z
    if not (-w < x < world and -h < y < world):
        raise ValueError("超出地图范围")
    # Only fixed provider fields are persisted. No URL, token or proxy.
    def side(name):
        value = info[name]
        def safe(k):
            s = str(value.get(k) or "")
            return s if re.fullmatch(r"[\w. :+/-]{0,100}",s) and "://" not in s else ""
        return {k:safe(k) for k in ("provider","dataset","layer","time")}
    return dict(grid="WebMercatorXYZ", zoom=z, x=x, y=y, A=side("A"), B=side("B"))


def corner(meta,x,y):
    if meta["grid"]=="geographic":
        return [meta["west"]+x*meta["step"],meta["north"]-y*meta["step"]]
    n=256 << meta["zoom"]
    return [360*(meta["x"]+x)/n-180,
            math.degrees(math.atan(math.sinh(math.pi*(1-2*(meta["y"]+y)/n))))]


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def intersects(a,b,c,d):
    for k in (0,1):
        if max(a[k],b[k])<min(c[k],d[k]) or max(c[k],d[k])<min(a[k],b[k]):
            return False
    return cross(a,b,c)*cross(a,b,d)<=0 and cross(c,d,a)*cross(c,d,b)<=0


def vertices(item,w,h,i):
    # Original rectangle samples are valid four-vertex polygons.
    if "polygon" not in item:
        x,y,r,b=item["xyxy"]
        raw=[[x,y],[r,y],[r,b],[x,b]]
    else:
        raw=item["polygon"]
    if not isinstance(raw,list) or not 3<=len(raw)<=513:
        raise ValueError(f"第 {i} 个面需要 3 至 512 个顶点")
    pts=[]
    for pt in raw:
        if not isinstance(pt,list) or len(pt)!=2 or any(type(v) is not int for v in pt):
            raise ValueError(f"第 {i} 个面的顶点无效")
        x,y=pt
        if not (0<=x<=w and 0<=y<=h):
            raise ValueError(f"第 {i} 个面超出范围")
        pts.append((x,y))
    if pts[0]==pts[-1]:pts.pop()
    if not 3<=len(pts)<=512 or len(set(pts))!=len(pts):
        raise ValueError(f"第 {i} 个面的顶点不足或重复")
    edges=list(zip(pts,pts[1:]+pts[:1]))
    for j,(a,b) in enumerate(edges):
        c=pts[j-1]
        if cross(c,a,b)==0 and sum((a[k]-c[k])*(b[k]-a[k]) for k in (0,1))<0:
            raise ValueError(f"第 {i} 个面出现折返")
        for k in range(j+2,len(edges)):
            if j==0 and k==len(edges)-1:continue
            if intersects(a,b,*edges[k]):
                raise ValueError(f"第 {i} 个面的边线交叉")
    if abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in edges))<16:
        raise ValueError(f"第 {i} 个面不足 8 平方像素")
    return pts


def annotations(boxes,images,meta):
    if not isinstance(boxes,list) or not 1<=len(boxes)<=3000:
        raise ValueError("每个视野请保留 1 至 3000 个面")
    w,h=images[0].size
    result=[]
    seen=set()
    alpha=[im.getchannel("A") for im in images if im.getextrema()[3][0]==0]
    for i,item in enumerate(boxes,1):
        kind=item["class"]
        if kind not in CATEGORIES:raise ValueError(f"第 {i} 个面的类别有误")
        pts=vertices(item,w,h,i)
        # Normalize the starting vertex and winding for duplicate detection only.
        j=pts.index(min(pts))
        loop=pts[j:]+pts[:j]
        key=tuple(min(loop,loop[:1]+loop[:0:-1]))
        if key in seen:raise ValueError(f"第 {i} 个面已重复标注")
        seen.add(key)
        xs,ys=zip(*pts)
        x,y,r,b=min(xs),min(ys),max(xs),max(ys)
        if alpha:
            mask=Image.new("1",(r-x,b-y))
            ImageDraw.Draw(mask).polygon([(u-x,v-y) for u,v in pts],fill=1)
            if any(ch.crop((x,y,r,b)).histogram(mask)[0] for ch in alpha):
                raise ValueError(f"第 {i} 个面内有缺片，请移除或重画")
        west,north=corner(meta,x,y)
        east,south=corner(meta,r,b)
        result.append({"class":kind,"polygon":[list(p) for p in pts],
                       "polygon_lonlat":[corner(meta,*p) for p in pts],
                       "xyxy":[x,y,r,b],"bbox_lonlat":[west,south,east,north]})
    return result


def read_record(folder):
    return json.loads((folder/"labels.json").read_text(encoding="utf8"))


def handle(body):
    action=body.get("action")
    if action=="list":
        rows=[]
        for p in ROOT.glob("*/labels.json"):
            if not re.fullmatch("[0-9a-f]{24}",p.parent.name):continue
            try:
                d=read_record(p.parent)
                rows.append(dict(id=p.parent.name,date=d["updated"],count=len(d["boxes"]),
                                 meta=d["meta"],w=d["width"],h=d["height"]))
            except (OSError,ValueError,KeyError,TypeError):
                continue
        has_demo=all((DEMO/name).is_file() for name in ("A.png","B.png","labels.json"))
        return dict(rows=sorted(rows,key=lambda v:v["date"],reverse=True),path=str(ROOT),hasDemo=has_demo)
    ident=body.get("id")
    if ident and not re.fullmatch("[0-9a-f]{24}",ident):
        raise ValueError("样本编号有误")
    folder=ROOT/(ident or secrets.token_hex(12))
    if action=="load":
        src=folder if ident else DEMO
        d=read_record(src)
        d["images"]=[base64.b64encode((src/f"{k}.png").read_bytes()).decode() for k in "AB"]
        return d
    if action!="save":
        raise ValueError("未知操作")
    with LOCK:
        if ident:
            old=read_record(folder)
            if body.get("revision")!=old["revision"]:
                raise ValueError("该视野已在其他窗口更新，请重新打开")
            images=[decode_file(folder/f"{s}.png") for s in "AB"]
            meta=old["meta"]
        elif body.get("demo"):
            meta=read_record(DEMO)["meta"]
            images=[decode_file(DEMO/f"{s}.png") for s in "AB"]
        else:
            a,b=body["images"]
            images=[decode(a),decode(b)]
            meta=metadata(body["meta"],*images[0].size)
        w,h=images[0].size
        if images[1].size!=(w,h) or images[0]==images[1]:
            raise ValueError("请确保 A、B 尺寸一致且影像内容不同")
        boxes=annotations(body["boxes"],images,meta)
        d=dict(id=folder.name,revision=secrets.token_hex(8),updated=datetime.now().isoformat(timespec="seconds"),
               version=2,width=w,height=h,meta=meta,classes=CATEGORIES,boxes=boxes,
               format="polygon: pixel vertices, implicit closure; xyxy: bounding box, right/bottom exclusive",exhaustive=False)
        ROOT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            tmp=Path(temp)/"sample"
            tmp.mkdir()
            doc=tmp/"labels.json"
            doc.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf8")
            if ident:
                doc.replace(folder/"labels.json")
            else:
                for key,im in zip("AB",images):
                    im.save(tmp/f"{key}.png",compress_level=2)
                tmp.rename(folder)
        return dict(id=d["id"],revision=d["revision"],path=str(ROOT))


def decode_file(path):
    with Image.open(path) as im:
        return im.convert("RGBA")
