"""Production helpers: bounded work, quality checks, georeferencing and reprojection."""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape
from urllib.parse import urlparse

def fingerprint(parts):
    return hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()[:20]

def safe_name(value):
    name=re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', str(value or '')).strip(' .')[:85].rstrip(' .')
    if re.match(r'^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)',name,re.I):
        name='_'+name
    return name or '成果_'+time.strftime('%Y%m%d_%H%M%S')

class Control:
    def __init__(self):
        self.stop=threading.Event()
        self.gate=threading.Event()
        self.gate.set()
    def is_set(self):
        self.gate.wait()
        return self.stop.is_set()
    def set(self):
        self.stop.set()
        self.gate.set()
    def clear(self):
        self.stop.clear()
        self.gate.set()

class Rect:
    def __init__(self,a,b,c,h):
        self.x=range(a,b+1)
        self.y=range(c,h+1)
    def __len__(self):
        return len(self.x)*len(self.y)
    def __iter__(self):
        return ((x,y) for y in self.y for x in self.x)

class Quality:
    def __init__(self,folder,task,provider,dataset,info,tv,cfg,sig):
        self.task=task
        self.path=folder/'质检报告.json'
        self.problems=[]
        self.valid=self.missing=self.blank=self.main_missing=self.downloaded=self.complete=self.ov_missing=0
        self.base=dict(provider=provider,dataset=dataset,layer=info.layer,time=tv,
            source=urlparse(cfg.get('custom_url') or '').hostname or provider,
            grid=info.tilematrixset,source_crs=info.supported_crs,
            source_id=sig,created=time.strftime('%Y-%m-%d %H:%M:%S'),level=task.meta['level'],
            options={k:cfg.get(k) for k in ('bbox','format','balance','overlay','watermark','target','clip','min_level')})
    def plan(self,n):
        self.total=n
    def download(self,d,jobs,root,g,overlay):
        label="注记" if overlay else "底图"
        self.task.log(f'{label} L{g.L} · {len(jobs):,} 张')
        def progress(i,t,ok,skip,fail):
            self.task.set(cur=i if overlay else i+self.complete,total=t if overlay else self.total,
                meta=dict(self.task.meta,bytes=self.downloaded+d.transferred))
        def run(js,callback):
            result=d.run(js,str(root),g.L,progress=callback,cancel=self.task.cancel)
            if self.task.cancel.is_set():
                raise InterruptedError
            self.downloaded+=d.transferred
            return result[-1],list(d.blank)
        failed,blank=run(jobs,progress)
        if failed:
            self.task.log(f'补片 · {len(failed):,} 张')
            failed,more=run([xy for xy,_ in failed],None)
            blank.extend(more)
        if overlay:
            blank=[]
            self.ov_missing+=len(failed)
        else:
            self.blank+=len(blank)
            self.missing+=len(failed)
            self.complete+=len(jobs)
            self.valid+=len(jobs)-len(failed)-len(blank)
            if g.L==self.task.meta['level']:
                self.main_missing=len(failed)
        for kind,points in [('缺失',[xy for xy,_ in failed]),('疑似空白',blank)]:
            for x,y in points:
                self.problems.append(dict(level=g.L,col=x,row=y,layer=label,reason=kind,bbox=g.tile_bounds(x,y)))
        if failed:
            self.task.log('失败原因 · '+str(failed[0][1]).split('：')[0][:45])
        self.task.log(f'{label} L{g.L} · 缺失 {len(failed)} · 疑似空白 {len(blank)}')
    def save(self, files=()):
        stats=dict(total=self.total,valid=self.valid,missing=self.missing,blank=self.blank,
            overlay_missing=self.ov_missing,bytes=self.downloaded,coverage=round(100*self.valid/self.total,3))
        tmp = self.path.with_suffix(".json.part")
        try:
            with tmp.open("w",encoding="utf8") as output:
                json.dump(dict(self.base,**stats,issues=self.problems),output,ensure_ascii=False,indent=2)
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
        self.task.set(files=[str(f) for f in (*files,self.path)],
                      meta=dict(self.task.meta,quality=stats,issues=self.problems[:800],bytes=self.downloaded))

def sidecar(tif,w,h,x,y,res,wkt):
    vrt=tif.with_suffix('.vrt')
    rect=f'xOff="0" yOff="0" xSize="{w}" ySize="{h}"'
    text=f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><SRS>{escape(wkt)}</SRS><GeoTransform>{x},{res},0,{y},0,{-res}</GeoTransform>'
    for band in range(1,4):
        text+=f'<VRTRasterBand dataType="Byte" band="{band}"><SimpleSource><SourceFilename relativeToVRT="1">{escape(tif.name)}</SourceFilename><SourceBand>{band}</SourceBand><SrcRect {rect}/><DstRect {rect}/></SimpleSource></VRTRasterBand>'
    vrt.write_text(text+'</VRTDataset>','utf8')
    return vrt

def projection(value):
    text=str(value).strip().upper().removeprefix('EPSG:')
    if re.fullmatch(r'\d{3,6}',text):
        return 'EPSG:'+text
    if text.startswith('CM:'):
        cm=float(text[3:])
        if -180<=cm<=180:
            return f'+proj=tmerc +lat_0=0 +lon_0={cm} +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m +no_defs +type=crs'
    raise ValueError('请输入正确的 EPSG 代码或中央子午线')

def gdal_dir():
    locations=[Path(os.environ.get('MAPFORGE_GDAL') or Path(__file__).resolve().parents[2]/'gdal'),
               Path(r'C:\Program Files\DASPATIAL\DasViewer'),Path(r'C:\Program Files\DPC-XGD\DPS')]
    for folder in locations:
        for f in ['gdal304.dll','gdal.dll','gdal307.dll','gdal309.dll','gdal310.dll','gdal311.dll','gdal312.dll']:
            if (folder/f).is_file():
                return folder/f
    return None

def convert(src,dest,target,task=None,vector=False):
    dll=gdal_dir()
    if not dll:
        raise ValueError('未检测到 GDAL，请设置 MAPFORGE_GDAL 目录，或使用源坐标系')
    args=[sys.executable,'-E','-s','-B',str(Path(__file__).with_name('warp.py')),
          str(dll),str(src),str(dest),target,'vector' if vector else 'raster']
    with subprocess.Popen(args,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as p:
        while p.poll() is None:
            if task and task.cancel.is_set():
                p.terminate()
                p.wait()
                raise InterruptedError
            time.sleep(.2)
        if p.returncode or not Path(dest).is_file():
            raise ValueError('坐标转换失败，请核对 EPSG、投影文件及 GDAL 环境')

def warp(src,dest,target,task):
    temp=dest.with_suffix('.part.tif')
    try:
        convert(src,temp,projection(target),task)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)

def read_features(body):
    """Preserve feature boundaries, interior rings and attribute values."""
    import base64,tempfile
    from . import vectorio as vec
    suffix=Path(body["name"]).suffix.lower()
    if suffix not in {".shp",".json",".geojson",".dxf"}:
        raise ValueError('支持 SHP、GeoJSON 和 DXF')
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/('input'+suffix)
        src.write_bytes(base64.b64decode(body['b64'],validate=True))
        warn=''
        if suffix=='.shp':
            for ext,data in body.get('sidecars',{}).items():
                if ext in ['.shx','.dbf','.prj','.cpg']:
                    src.with_suffix(ext).write_bytes(base64.b64decode(data,validate=True))
            if gdal_dir() and src.with_suffix('.prj').exists():
                dest=Path(tmp)/'features.geojson'
                convert(src,dest,'EPSG:4326',vector=True)
                src=dest
                suffix='.geojson'
        result=[]
        def add(polys,props):
            rings=[ring for poly in polys for ring in poly]
            if not rings:return
            flat=[[pt[:2] for pt in ring] for ring in rings if ring]
            if not flat:return
            flat,note=vec._reproject_rings(flat,'')
            nonlocal warn
            if note:warn=note
            it=iter(flat)
            shapes=[[next(it) for ring in poly if ring] for poly in polys]
            result.append(dict(bbox=list(vec.Scope(flat).bbox),polygons=shapes,attributes=props or {}))
        def geom(g,props):
            if not g:return
            t=g.get('type')
            coords=g.get('coordinates')
            if t=='Polygon':add([coords],props)
            elif t=='MultiPolygon':add(coords,props)
            elif t=='GeometryCollection':
                for item in g['geometries']:geom(item,props)
        if suffix in ('.geojson','.json'):
            data=json.loads(src.read_text('utf-8-sig'))
            if data.get('type')=='FeatureCollection':
                for feature in data['features']:geom(feature.get('geometry'),feature.get('properties'))
            elif data.get('type')=='Feature':geom(data.get('geometry'),data.get('properties'))
            else:geom(data,{})
        if not result:
            sc=vec.read_scope(str(src))
            warn=sc.warning
            polygons=[]
            def area(r):
                return abs(sum(p[0]*q[1]-p[1]*q[0] for p,q in zip(r,r[1:]+r[:1])))
            def inside(p,r):
                x,y=p[:2]
                return sum(1 for a,b in zip(r,r[1:]+r[:1]) if (a[1]>y)!=(b[1]>y)
                    and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])%2
            for ring in sorted(sc.rings,key=area,reverse=True):
                parent=next((p for p in reversed(polygons) if inside(ring[0],p[0]) and not any(inside(ring[0],h) for h in p[1:])),None)
                if parent is not None:parent.append(ring)
                else:polygons.append([ring])
            result.append(dict(bbox=list(sc.bbox),polygons=polygons,attributes={}))
        polygons=[p for feature in result for p in feature['polygons']]
        bbox=list(vec.Scope([r for p in polygons for r in p]).bbox)
        return dict(ok=True,name=Path(body['name']).name,features=result,bbox=bbox,polygons=polygons,warning=warn)

def difference(prev,cur,dst,info,g,bounds,polygons,allowed,settings,task):
    """Overlapping windows, global object filtering and transactional GeoTIFF output."""
    import tempfile
    from functools import lru_cache
    import numpy as np
    from PIL import Image
    from . import mosaic,geotiff,regions,change
    cfg=change.options(settings if isinstance(settings,dict) else {'threshold':settings})
    x0,x1,y0,y1=bounds
    ts=g.ts
    W,H=(x1-x0+1)*ts,(y1-y0+1)*ts
    ox,oy,*_=mosaic._georef(g,x0,y0,0,0)
    polys=regions.polygons_to_pixels(polygons,g,x0,y0)
    temp=dst.with_suffix('.part.tif')
    if cfg['engine']=='instance':task.log('AI 实例分割 · 本机 CPU，逐块推理并跨块合并')
    task.log('核对建筑轮廓，筛查新增与消亡。白色为无数据或范围外')
    task.set(stage='export',cur=0,total=3*H)
    @lru_cache(maxsize=48)
    def read(root,x,y):
        if allowed is not None and (x,y) not in allowed:return None
        path=mosaic._tile_path(root,g.L,x,y)
        if not path:return None
        try:
            with Image.open(path) as im:
                if im.size!=(ts,ts):return None
                rgba=np.asarray(im.convert('RGBA'))
                if not rgba[:,:,3].any() or not rgba[:,:,:3].any() or np.all(rgba[:,:,:3]==255):
                    return None
                return rgba
        except (OSError,ValueError):return None

    def window(root,l,t,r,b):
        arr=np.zeros((b-t,r-l,4),np.uint8)
        for j in range(t//ts,(b-1)//ts+1):
            for i in range(l//ts,(r-1)//ts+1):
                tile=read(root,x0+i,y0+j)
                if tile is None:continue
                x,y=i*ts,j*ts
                a,c=max(x,l),min(x+ts,r)
                d,e=max(y,t),min(y+ts,b)
                arr[d-t:e-t,a-l:c-l]=tile[d-y:e-y,a-x:c-x]
        return arr

    step,pad=change.BLOCK,change.HALO
    rows=max(1,min(64,4_000_000//W))
    def process(mask):
        for y in range(0,H,step):
            yend=min(y+step,H)
            for x in range(0,W,step):
                if task.cancel.is_set():raise InterruptedError
                xend=min(x+step,W)
                l,t=max(0,x-pad),max(0,y-pad)
                rect=(l,t,min(W,xend+pad),min(H,yend+pad))
                block=change.votes(window(prev,*rect),window(cur,*rect),cfg)
                mask[y:yend,x:xend]=block[y-t:yend-t,x-l:xend-l]
            if polys:
                for pos in range(y,yend,rows):
                    regions.clip_strip(mask[pos:min(pos+rows,yend)],polys,pos,fill_color=255)
            task.set(cur=yend)
        read.cache_clear()
        stats=change.clean(mask,cfg,task.cancel,lambda pos:task.set(cur=H+pos))
        if not stats['valid']:raise ValueError('两期影像没有可比像素，请检查前期任务和覆盖范围')
        with geotiff.BigTiffStreamWriter(str(temp),W,H,ox,oy,g.span/ts,mosaic._wkt_for(info),rows) as writer:
            for pos in range(0,H,rows):
                if task.cancel.is_set():raise InterruptedError
                writer.write_strip(change.PALETTE[mask[pos:pos+rows,:,0]].tobytes())
                task.set(cur=2*H+min(pos+rows,H))
        return dict(stats,settings=cfg)
    try:
        import shutil
        if shutil.disk_usage(dst.parent).free<W*H*change.channels(cfg):
            raise ValueError('建筑检测暂存空间不足，请更换磁盘或缩小范围')
        with tempfile.TemporaryDirectory(dir=dst.parent) as folder:
            mask=np.memmap(Path(folder)/'mask',dtype=np.uint8,mode='w+',shape=(H,W,change.channels(cfg)))
            try:
                stats=process(mask)
            finally:
                mask._mmap.close()
        if task.cancel.is_set():raise InterruptedError
        temp.replace(dst)
        if stats.get('filtered'):
            task.log(f"双期复核过滤 {stats['filtered']:,} 个疑似误报")
        task.log(f"保留 {stats['retained']:,} 个候选图斑，疑似新增 {stats['objects']['roof_gain']:,} 处，疑似消亡 {stats['objects']['roof_loss']:,} 处，候选面积占可比区 {100*stats['pixels']/stats['valid']:.2f}%")
        return stats
    finally:
        read.cache_clear()
        temp.unlink(missing_ok=True)
