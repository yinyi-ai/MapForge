# -*- coding: utf-8 -*-
"""中国省市县行政区划查询、边界获取与瓦片/像素裁剪。"""
import json
import hashlib
import os
import time

import numpy as np
try:
    import requests
except ImportError:
    from pip._vendor import requests
from PIL import Image, ImageDraw, ImageFilter

from . import grid as gridmod

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".wmtsdl", "regions")
CACHE_TTL = 86400 * 30
DATAV_BASE = "https://geo.datav.aliyun.com/areas_v3/bound"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _cache_file(name):
    return os.path.join(CACHE_DIR, name)


def _fetch_json(url, cache_name, timeout=15, proxy=None):
    if proxy:
        cache_name = hashlib.sha256(proxy.encode()).hexdigest()[:16] + "_" + cache_name
    cp = _cache_file(cache_name)
    if os.path.exists(cp):
        try:
            if time.time() - os.path.getmtime(cp) < CACHE_TTL:
                with open(cp, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
    r = requests.get(url, headers=HEADERS, timeout=timeout,
                     proxies={"http":proxy,"https":proxy} if proxy else None)
    r.raise_for_status()
    data = r.json()
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass
    return data


def _geometry_to_polygons(geom):
    if not geom:
        return []
    t = geom.get("type")
    c = geom.get("coordinates") or []
    if t == "Polygon":
        return [c]
    if t == "MultiPolygon":
        return c
    return []


def _bbox_from_polygons(polys):
    xs = [pt[0] for poly in polys for ring in poly for pt in ring]
    ys = [pt[1] for poly in polys for ring in poly for pt in ring]
    if not xs:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def list_children(adcode="100000", proxy=None):
    code = str(adcode or "100000").strip()
    try:
        gj = _fetch_json("%s/%s_full.json" % (DATAV_BASE, code), "%s_full.json" % code, proxy=proxy)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return []
        raise
    items = []
    for ft in gj.get("features") or []:
        pr = ft.get("properties") or {}
        name = (pr.get("name") or "").strip()
        sub_code = str(pr.get("adcode") or "").strip()
        if not name or not sub_code or sub_code == code:
            continue
        items.append({
            "adcode": sub_code,
            "name": name,
            "level": pr.get("level") or "",
            "children_num": int(pr.get("childrenNum") or 0),
        })
    return items


def get_region_scope(adcode, proxy=None):
    code = str(adcode).strip()
    gj = _fetch_json("%s/%s.json" % (DATAV_BASE, code), "%s.json" % code, proxy=proxy)
    fts = gj.get("features") or ([gj] if gj.get("geometry") else [])
    polys = []
    name = code
    for ft in fts:
        pr = ft.get("properties") or {}
        if pr.get("name"):
            name = pr["name"]
        polys.extend(_geometry_to_polygons(ft.get("geometry")))
    bbox = _bbox_from_polygons(polys)
    if not bbox:
        raise ValueError("未解析到该行政区的有效边界坐标")
    return {"adcode": code, "name": name, "bbox": bbox, "polygons": polys}


def search_tianditu(keyword, tk, proxy=None):
    if not tk:
        raise ValueError("使用关键词查找行政区划需要先填写天地图密钥 (tk)")
    url = "https://api.tianditu.gov.cn/administrative"
    post_str = json.dumps({
        "searchWord": keyword.strip(),
        "searchType": "1",
        "needSubInfo": "false",
        "needAll": "false",
        "needPolygon": "true",
        "needPre": "true",
    }, ensure_ascii=False)
    r = requests.get(url, params={"postStr": post_str, "tk": tk}, timeout=15,
                     proxies={"http":proxy,"https":proxy} if proxy else None)
    r.raise_for_status()
    res = r.json()
    items = res.get("data") or []
    if not items:
        raise ValueError("未找到匹配行政区：%s" % keyword)
    item = items[0]
    polys = []
    for pt_blk in item.get("points") or []:
        reg = (pt_blk.get("region") or "").strip()
        if not reg:
            continue
        ring = []
        for seg in reg.split(","):
            xy = seg.strip().split()
            if len(xy) >= 2:
                try:
                    ring.append([float(xy[0]), float(xy[1])])
                except ValueError:
                    pass
        if len(ring) >= 3:
            polys.append([ring])
    bbox = _bbox_from_polygons(polys)
    if not bbox and item.get("bound"):
        vals = [float(x) for x in item["bound"].split(",")]
        if len(vals) >= 4:
            bbox = [min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])]
    if not bbox:
        raise ValueError("该行政区未返回边界数据：%s" % keyword)
    return {
        "adcode": str(item.get("cityCode") or ""),
        "name": item.get("name") or keyword,
        "bbox": bbox,
        "polygons": polys,
    }


def polygons_to_pixels(polygons, grid, c0, r0):
    out = []
    ox, oy, span, ts = grid.ox, grid.oy, grid.span, grid.ts
    bx, by = c0 * ts, r0 * ts
    for poly in polygons or []:
        rings_px = []
        for ring in poly:
            pts = []
            for pt in ring:
                lon, lat = pt[0], pt[1]
                if grid.kind == gridmod.MERC:
                    x, y = gridmod.lonlat_to_merc(lon, lat)
                else:
                    x, y = lon, lat
                pts.append(((x - ox) / span * ts - bx, (oy - y) / span * ts - by))
            if len(pts) >= 3:
                rings_px.append(pts)
        if rings_px:
            out.append(rings_px)
    return out


def _union_mask(size, polygons, scale=1, y_off=0):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for poly in polygons:
        # Round in band coordinates before translating to a local mask.
        outer = [(int(x/scale), int((y-y_off)/scale)) for x, y in poly[0]]
        if len(poly) == 1:
            draw.polygon(outer, fill=255)
            continue
        xs, ys = zip(*outer)
        left, top = max(0, min(xs)), max(0, min(ys))
        right, bottom = min(size[0], max(xs)+1), min(size[1], max(ys)+1)
        if left >= right or top >= bottom:
            continue
        # Paste only visible pixels. A hole must never erase another feature.
        layer = Image.new("L", (right-left, bottom-top), 0)
        local = ImageDraw.Draw(layer)
        local.polygon([(x-left, y-top) for x, y in outer], fill=255)
        for ring in poly[1:]:
            local.polygon([(int(x/scale)-left, int((y-y_off)/scale)-top)
                           for x, y in ring], fill=0)
        mask.paste(255, (left, top, right, bottom), layer)
    return mask


class MaskTiles:
    """Keep a single byte per tile for counting, iteration and membership."""
    def __init__(self, mask, c0, r0):
        self.mask = mask
        self.c0, self.r0 = c0, r0
        self.size = int(np.count_nonzero(mask))

    def __len__(self):
        return self.size

    def __contains__(self, point):
        col, row = point
        x, y = col-self.c0, row-self.r0
        h, w = self.mask.shape
        return 0 <= x < w and 0 <= y < h and bool(self.mask[y,x])

    def __iter__(self):
        for y, row in enumerate(self.mask, self.r0):
            for x in np.flatnonzero(row):
                yield self.c0+int(x), y


def filter_tiles(grid, c0, c1, r0, r1, polygons):
    cols = c1 - c0 + 1
    rows = r1 - r0 + 1
    px_polys = polygons_to_pixels(polygons, grid, c0, r0)
    if not px_polys:
        return MaskTiles(np.ones((rows,cols),dtype=bool),c0,r0)
    mask_im = _union_mask((cols,rows),px_polys,scale=grid.ts)
    mask_im = mask_im.filter(ImageFilter.MaxFilter(3))
    m = np.asarray(mask_im) > 0
    if not m.any():
        m.fill(True)
    return MaskTiles(m,c0,r0)


def strip_mask(w, h, px_polygons, y_off):
    """Visible pixels in a band of the source grid, including polygon holes."""
    mask_im = _union_mask((w,h),px_polygons,y_off=y_off)
    return np.asarray(mask_im) != 0


def clip_strip(u8_strip, px_polygons, y_off, fill_color=(255, 255, 255)):
    if not px_polygons:
        return u8_strip
    h, w = u8_strip.shape[:2]
    m = ~strip_mask(w,h,px_polygons,y_off)
    if m.any():
        u8_strip[m] = fill_color
    return u8_strip
