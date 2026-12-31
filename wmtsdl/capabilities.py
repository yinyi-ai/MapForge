# -*- coding: utf-8 -*-
"""WMTS 能力文档解析：层级、CRS、时相（TIME）、图层格式。

不写死任何服务方的层级编号或矩阵名 —— 全部从 GetCapabilities 读，
所以 1~18 级的全国服务、7~18 级的省域服务都能自适应。
"""
import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET

try:
    import requests
except ImportError:
    from pip._vendor import requests

from . import grid as gridmod
from .custom import HEADER_AUTH, auth_options

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".wmtsdl", "caps")
CACHE_TTL = 86400  # 一天


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _children(elem, name):
    return [c for c in list(elem) if _local(c.tag) == name]


def _first(elem, name):
    for c in list(elem):
        if _local(c.tag) == name:
            return c
    return None


def _text(elem, name, default=""):
    c = _first(elem, name)
    return (c.text or "").strip() if c is not None and c.text else default


class ServiceInfo:
    """某一服务某一图层的可用能力。"""

    def __init__(self):
        self.layer = ""
        self.title = ""
        self.formats = []
        self.styles = []
        self.time_values = []       # 形如 "2026-10-31 00:00:00"
        self.tilematrixset = ""
        self.supported_crs = ""
        self.crs_kind = gridmod.GEO
        self.levels = {}            # {L: {"id":..,"mw":..,"mh":..,"tw":..,"th":..,"sd":..}}
        self.layers = []
        self.wgs84_bbox = None
        self.tile_size = 256
        self.is_xyz = False
        self.xyz_url = ""
        self.source = ""            # 原始 XML（调试用）

    @property
    def level_list(self):
        return sorted(self.levels)

    def matrix_id(self, level):
        return (self.levels.get(level) or {}).get("id") or str(level)

    def matrix_id_map(self):
        return {L: self.matrix_id(L) for L in self.levels}

    def grid(self, level):
        ts = self.levels[level]["tw"]
        return gridmod.Grid(self.crs_kind, level, ts)

    def summary(self):
        lines = [
            "图层: %s" % self.layer,
            "格式: %s" % ", ".join(self.formats),
            "坐标系: %s (%s)" % (self.supported_crs, "经纬度" if self.crs_kind == gridmod.GEO else "墨卡托"),
            "矩阵集: %s" % self.tilematrixset,
            "层级: L%d ~ L%d 共 %d 级" % (min(self.levels), max(self.levels), len(self.levels)),
        ]
        if self.time_values:
            lines.append("时相: %d 期，最新 %s" % (len(self.time_values), self.time_values[0]))
        else:
            lines.append("时相: 无（仅当前一期）")
        return "\n".join(lines)


def _cache_path(url, layer):
    h = hashlib.md5(("%s|%s" % (url.rstrip("?"), layer or "")).encode("utf-8")).hexdigest()[:16]
    return os.path.join(CACHE_DIR, h + ".json")


def make_xyz_info(url, min_l=1, max_l=18, fmt="png", title="XYZ 切片"):
    info = ServiceInfo()
    info.is_xyz = True
    info.xyz_url = url
    info.layer = title
    info.title = title
    info.formats = ["image/" + (fmt or "png")]
    info.styles = ["default"]
    info.tilematrixset = "EPSG:3857"
    info.supported_crs = "EPSG:3857"
    info.crs_kind = gridmod.MERC
    info.tile_size = 256
    info.levels = {L: {"id": str(L), "mw": 2 ** L, "mh": 2 ** L, "tw": 256, "th": 256, "sd": 0.0} for L in range(int(min_l), int(max_l) + 1)}
    return info

def fetch_capabilities(url, layer="", tk=None, tk_param="tk", timeout=30, use_cache=True, refresh=False, proxy=None):
    """获取并解析能力文档。返回 ServiceInfo。"""
    cp = _cache_path(url, (layer or "") + "|proxy=" + proxy if proxy else layer)
    use_cache = use_cache and not tk and "?" not in url
    if use_cache and not refresh and os.path.exists(cp):
        try:
            if time.time() - os.path.getmtime(cp) < CACHE_TTL:
                with open(cp, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("xml"):
                    return parse_capabilities(cached["xml"], layer)
        except Exception:
            pass

    params = {"SERVICE": "WMTS", "VERSION": "1.0.0", "REQUEST": "GetCapabilities"}
    if tk and tk_param and tk_param not in HEADER_AUTH:
        params[tk_param] = tk
    px = {"http": proxy, "https": proxy} if proxy else None
    r = requests.get(url, params=params, timeout=timeout, proxies=px, **auth_options(tk_param, tk))
    if r.is_redirect:
        raise ValueError("图源发生重定向，请填写认证服务的最终地址")
    if r.status_code in (401, 403):
        raise ValueError("HTTP %d 无权限，请检查密钥、认证方式和图层授权" % r.status_code)
    r.raise_for_status()
    xml = r.text
    info = parse_capabilities(xml, layer)
    if not use_cache:
        return info

    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump({"xml": xml, "ts": time.time()}, f, ensure_ascii=False)
    except Exception:
        pass
    return info


def parse_capabilities(xml_text, want_layer=None):
    root = ET.fromstring(xml_text)

    # ---- 收集 TileMatrixSet ----
    sets = {}
    for ts in root.iter():
        if _local(ts.tag) != "TileMatrixSet":
            continue
        ident = _first(ts, "Identifier")
        tms = _children(ts, "TileMatrix")
        if ident is None or not tms:
            continue        # Layer/TileMatrixSetLink 里的同名占位节点，跳过
        sid = (ident.text or "").strip()
        crs = _text(ts, "SupportedCRS")
        levels = {}
        tile_size = 256
        for tm in tms:
            lid = _text(tm, "Identifier")
            m = re.search(r"(\d+)$", lid)
            if not m:
                continue
            L = int(m.group(1))
            try:
                tw = int(_text(tm, "TileWidth", "256"))
                th = int(_text(tm, "TileHeight", "256"))
                mw = int(_text(tm, "MatrixWidth", "0"))
                mh = int(_text(tm, "MatrixHeight", "0"))
                sd = float(_text(tm, "ScaleDenominator", "0") or 0)
            except ValueError:
                continue
            levels[L] = {"id": lid, "mw": mw, "mh": mh, "tw": tw, "th": th, "sd": sd}
            tile_size = tw
        if levels:
            sets[sid] = {"crs": crs, "levels": levels, "tile": tile_size}

    if not sets:
        raise ValueError("能力文档里找不到可用的 TileMatrixSet")

    # ---- 收集 Layer ----
    all_layers = []
    seen_layers = set()
    chosen = None
    fallback = None
    for lay in root.iter():
        if _local(lay.tag) != "Layer":
            continue
        ident = _first(lay, "Identifier")
        if ident is None or not ident.text:
            continue
        lid = ident.text.strip()
        links = []
        for lk in lay:
            if _local(lk.tag) == "TileMatrixSetLink":
                inner = _first(lk, "TileMatrixSet")
                if inner is not None and inner.text:
                    links.append(inner.text.strip())
        if not links:
            continue
        link = next((x for x in links if x in sets), links[0])
        if lid not in seen_layers:
            seen_layers.add(lid)
            all_layers.append({"id": lid, "title": _text(lay, "Title", lid)})
        item = {"elem": lay, "id": lid, "tms": link}
        if fallback is None:
            fallback = item
        if want_layer and (lid == want_layer or link == want_layer):
            chosen = item
    if chosen is None:
        chosen = fallback
    if chosen is None:
        raise ValueError("能力文档里找不到可用的图层（Layer/TileMatrixSetLink）")

    lay = chosen["elem"]
    link = chosen["tms"]
    if link not in sets:
        # 链接名对不上时取第一个矩阵集
        link = next(iter(sets))
    s = sets[link]

    info = ServiceInfo()
    info.layer = chosen["id"]
    bounds = _first(lay, "WGS84BoundingBox")
    if bounds is not None:
        try:
            w, s_lat = map(float, _text(bounds, "LowerCorner", "").split())
            e, n = map(float, _text(bounds, "UpperCorner", "").split())
            if -180 <= w < e <= 180 and -90 <= s_lat < n <= 90:
                info.wgs84_bbox = [w, s_lat, e, n]
        except ValueError:
            pass
    info.title = _text(lay, "Title", chosen["id"])
    info.layers = all_layers
    info.formats = [t.text.strip() for t in _children(lay, "Format") if t.text]
    info.styles = []
    for st in _children(lay, "Style"):
        sid = _text(st, "Identifier")
        if sid:
            info.styles.append(sid)
    info.time_values = []
    for dim in _children(lay, "Dimension"):
        if _text(dim, "Identifier").upper() == "TIME":
            info.time_values = [v.text.strip() for v in _children(dim, "Value") if v.text]
            break
    info.tilematrixset = link
    info.supported_crs = s["crs"]
    info.levels = s["levels"]
    info.tile_size = s["tile"]
    info.crs_kind = gridmod.crs_kind(s["crs"], info.levels.get(min(info.levels), {}).get("mw"), min(info.levels))
    info.source = xml_text
    return info


def pick_format(info, prefer_image=True):
    """从图层支持的格式里挑一个用于请求的值"""
    for f in info.formats:
        if prefer_image and str(f).lower() in ("tiles", "image/tile", "image/jpeg", "image/png"):
            return f
    return info.formats[0] if info.formats else "tiles"
