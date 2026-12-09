# -*- coding: utf-8 -*-
"""矢量范围读取：GeoJSON / Shapefile / DXF，纯标准库实现，不引入额外依赖。

DWG 是闭源二进制格式，纯 Python 无法解析 —— 会给出明确提示（另存为 DXF 即可）。
Shapefile 若为投影坐标（如 CGCS2000 3度带），自动按带号反算经纬度。
"""
import json
import math
import os
import re
import struct


class VectorError(Exception):
    pass


class Scope:
    """一个范围：外包矩形 + 可选的多边形环（经纬度）。"""

    def __init__(self, rings=None, source=""):
        self.rings = rings or []      # [[(lon,lat),...], ...]
        self.source = source
        self.warning = ""

    @property
    def bbox(self):
        if not self.rings:
            return None
        xs = [p[0] for r in self.rings for p in r]
        ys = [p[1] for r in self.rings for p in r]
        return min(xs), min(ys), max(xs), max(ys)

    def __repr__(self):
        b = self.bbox
        if not b:
            return "<Scope 空>"
        return "<Scope %.6f,%.6f,%.6f,%.6f %d环>" % (b[0], b[1], b[2], b[3], len(self.rings))


# ----------------------------------------------------------------- 投影反算
_ELLIPSOIDS = {
    "CGCS2000": (6378137.0, 1 / 298.257222101),
    "XIAN80": (6378140.0, 1 / 298.257),
    "BEIJING54": (6378245.0, 1 / 298.3),
    "WGS84": (6378137.0, 1 / 298.257223563),
}


def _tm_inverse(E, N, lon0_deg, a, f):
    """高斯-克吕格（横轴墨卡托）反算，返回 (lon, lat) 度。

    东坐标若带带号前缀（如 40xxxxxx），这里自动剥掉。中国 3 度带东坐标
    实际范围是 33 万 ~ 67 万，永远小于 1e6，所以 >=1e6 必为带号前缀。
    """
    if E >= 1_000_000:
        E = E - int(E // 1_000_000) * 1_000_000
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 1.0
    x = E - 500000.0
    M = N / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    C1 = ep2 * math.cos(phi1) ** 2
    T1 = math.tan(phi1) ** 2
    s = math.sin(phi1)
    N1 = a / math.sqrt(1 - e2 * s * s)
    R1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    D = x / (N1 * k0)
    lat = phi1 - (N1 * math.tan(phi1) / R1) * (
        D ** 2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = (D
           - (1 + 2 * T1 + C1) * D ** 3 / 6
           + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) \
        / math.cos(phi1)
    return math.degrees(lon + math.radians(lon0_deg)), math.degrees(lat)


def _guess_ellipsoid(prj_text):
    t = (prj_text or "").upper()
    if "CGCS2000" in t or "CHINA_2000" in t or "4490" in t or "4547" in t or "4513" in t:
        return "CGCS2000"
    if "XIAN" in t or "IAG" in t:
        return "XIAN80"
    if "BEIJING" in t or "KRASS" in t:
        return "BEIJING54"
    return "CGCS2000"


def _guess_cm(prj_text, east, north):
    """判断中央子午线：优先看 prj 名称里的带号/中央子午线，其次看东坐标带号前缀。

    中国高斯投影带号范围：
        3 度带  25 ~ 45   中央子午线 = 带号 x 3
        6 度带  13 ~ 23   中央子午线 = 带号 x 6 - 3
    """
    t = (prj_text or "").upper()
    # 形如 CM_117 / CM 117E —— 直接就是中央子午线
    m = re.search(r"CM[_\s]*(\d{2,3})", t)
    if m:
        v = float(m.group(1))
        if 70.0 <= v <= 140.0:
            return v
    # 形如 ..._Zone_40 / ..._GK_Zone_19
    m = re.search(r"ZONE[_\s]*(\d{1,2})", t)
    if m:
        n = int(m.group(1))
        if 25 <= n <= 45:
            return n * 3.0
        if 13 <= n <= 23:
            return n * 6.0 - 3.0
    if east is None:
        return None
    if east >= 1_000_000:                    # 东坐标带带号前缀
        zone = int(east // 1_000_000)
        if 25 <= zone <= 45:
            return zone * 3.0
        if 13 <= zone <= 23:
            return zone * 6.0 - 3.0
    return None


def _reproject_rings(rings, prj_text):
    """把投影坐标环换算成经纬度；已是经纬度则原样返回。"""
    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    if not xs:
        return rings, ""
    if abs(xs[0]) <= 180 and abs(ys[0]) <= 90 \
            and max(abs(v) for v in xs) <= 180 and max(abs(v) for v in ys) <= 90:
        return rings, ""                      # 已经是经纬度

    ell = _guess_ellipsoid(prj_text)
    a, f = _ELLIPSOIDS[ell]
    east0 = sum(xs) / len(xs)
    cm = _guess_cm(prj_text, east0, sum(ys) / len(ys))
    if cm is None:
        raise VectorError(
            "这份数据是投影坐标，但看不出属于哪个投影带，无法换算经纬度。\n"
            "（不带带号的东坐标无法反推带号，猜错会偏 300 公里，所以不做猜测）\n\n"
            "三个办法任选其一：\n"
            "  1. 在 ArcGIS/QGIS 里导出为 WGS84 或 CGCS2000 经纬度（推荐）；\n"
            "  2. 导出时把东坐标带上带号（如 40xxxxxx）；\n"
            "  3. 同时提供 .prj 文件（Shapefile 自带）。")
    warn = "已按 %s 高斯投影反算经纬度（中央子午线 %g°E），请核对落点" % (ell, cm)
    out = []
    for ring in rings:
        nr = []
        for x, y in ring:
            lon, lat = _tm_inverse(x, y, cm, a, f)
            nr.append((lon, lat))
        out.append(nr)
    return out, warn




# ----------------------------------------------------------------- GeoJSON
def _read_geojson(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    rings = []

    def add_geom(g):
        if not g:
            return
        t = g.get("type")
        c = g.get("coordinates")
        if t == "Point":
            rings.append([tuple(c)])
        elif t in ("LineString", "MultiPoint"):
            rings.append([tuple(p) for p in c])
        elif t in ("Polygon", "MultiLineString"):
            for r in c:
                rings.append([tuple(p) for p in r])
        elif t == "MultiPolygon":
            for poly in c:
                for r in poly:
                    rings.append([tuple(p) for p in r])
        elif t == "GeometryCollection":
            for sub in g.get("geometries", []):
                add_geom(sub)

    if data.get("type") == "FeatureCollection":
        for ft in data.get("features", []):
            add_geom(ft.get("geometry"))
    elif data.get("type") == "Feature":
        add_geom(data.get("geometry"))
    else:
        add_geom(data)
    return rings, ""


# ----------------------------------------------------------------- Shapefile
def _read_shp(path):
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 100:
        raise VectorError("SHP 文件不完整")
    code = struct.unpack(">i", buf[0:4])[0]
    if code != 9994:
        raise VectorError("不是有效的 Shapefile（文件码 %d）" % code)
    shape_type = struct.unpack("<i", buf[32:36])[0]
    pos = 100
    rings = []
    n = len(buf)
    while pos + 8 <= n:
        _num, clen = struct.unpack(">ii", buf[pos:pos + 8])
        pos += 8
        cend = pos + clen * 2
        if cend > n:
            break
        st = struct.unpack("<i", buf[pos:pos + 4])[0]
        if st in (5, 15, 25):          # Polygon / PolygonZ / PolygonM
            q = pos + 4
            _bbox = struct.unpack("<4d", buf[q:q + 32]); q += 32
            nparts, npoints = struct.unpack("<ii", buf[q:q + 8]); q += 8
            parts = list(struct.unpack("<%di" % nparts, buf[q:q + 4 * nparts])); q += 4 * nparts
            pts = struct.unpack("<%dd" % (npoints * 2), buf[q:q + 16 * npoints])
            parts.append(npoints)
            for i in range(nparts):
                s, e = parts[i], parts[i + 1]
                ring = [(pts[2 * j], pts[2 * j + 1]) for j in range(s, e)]
                if ring:
                    rings.append(ring)
        elif st in (3, 13, 23):        # PolyLine
            q = pos + 4
            _bbox = struct.unpack("<4d", buf[q:q + 32]); q += 32
            nparts, npoints = struct.unpack("<ii", buf[q:q + 8]); q += 8
            parts = list(struct.unpack("<%di" % nparts, buf[q:q + 4 * nparts])); q += 4 * nparts
            pts = struct.unpack("<%dd" % (npoints * 2), buf[q:q + 16 * npoints])
            parts.append(npoints)
            for i in range(nparts):
                s, e = parts[i], parts[i + 1]
                ring = [(pts[2 * j], pts[2 * j + 1]) for j in range(s, e)]
                if ring:
                    rings.append(ring)
        elif st in (1, 11, 21):        # Point
            x, y = struct.unpack("<2d", buf[pos + 4:pos + 20])
            rings.append([(x, y)])
        pos = cend

    prj = ""
    p = os.path.splitext(path)[0] + ".prj"
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                prj = f.read()
        except Exception:
            prj = ""
    return rings, prj


# ----------------------------------------------------------------- DXF
def _dxf_pairs(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    for i in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[i].strip())
        except ValueError:
            continue
        yield code, lines[i + 1].strip()


def _read_dxf(path):
    rings = []
    cur = []            # 当前多段线的点
    in_entity = False
    typ = ""
    pending = None
    mode = None          # "lwpoly" / "polyline" / "line"
    in_entities = False
    for code, val in _dxf_pairs(path):
        if code == 2 and val == "ENTITIES":
            in_entities = True
            continue
        if code == 0:
            in_entities = in_entities or True
            if mode == "lwpoly" and len(cur) >= 2:
                rings.append(cur)
            elif mode == "line" and len(cur) >= 2:
                rings.append(cur)
            cur = []
            typ = val.upper()
            mode = None
            if typ == "LWPOLYLINE":
                mode = "lwpoly"
            elif typ == "POLYLINE":
                mode = "polyline"
            elif typ == "LINE":
                mode = "line"
            elif typ == "VERTEX":
                mode = "vertex"
            elif typ in ("ENDSEC", "EOF"):
                break
            continue
        if mode == "lwpoly":
            if code == 10:
                pending = (val, None)
            elif code == 20 and pending is not None:
                try:
                    cur.append((float(pending[0]), float(val)))
                except ValueError:
                    pass
                pending = None
        elif mode in ("vertex",):
            if code == 10:
                pending = (val, None)
            elif code == 20 and pending is not None:
                try:
                    cur.append((float(pending[0]), float(val)))
                except ValueError:
                    pass
                pending = None
        elif mode == "line":
            if code == 10:
                pending = (val, None)
            elif code == 20 and pending is not None:
                try:
                    cur.append((float(pending[0]), float(val)))
                except ValueError:
                    pass
                pending = None
            elif code == 11:
                pending = (val, None)
            elif code == 21 and pending is not None:
                try:
                    cur.append((float(pending[0]), float(val)))
                except ValueError:
                    pass
                pending = None
    if mode in ("lwpoly", "line") and len(cur) >= 2:
        rings.append(cur)
    return rings, ""


# ----------------------------------------------------------------- 统一入口
SUPPORTED = (".geojson", ".json", ".shp", ".dxf")


def read_scope(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dwg":
        raise VectorError(
            "DWG 是闭源二进制格式，无法直接读取。\n"
            "请在 AutoCAD 里输入 DXFOUT 另存为 .dxf（或装 ODA File Converter 后用它转换）。\n"
            "也支持 .shp / .geojson。")
    if ext not in SUPPORTED:
        raise VectorError("不支持的格式 %s，可用：%s" % (ext, "、".join(SUPPORTED)))

    if ext in (".geojson", ".json"):
        rings, prj = _read_geojson(path)
    elif ext == ".shp":
        rings, prj = _read_shp(path)
    elif ext == ".dxf":
        rings, prj = _read_dxf(path)
    else:
        rings, prj = [], ""

    if not rings:
        raise VectorError("文件里没读到任何点/线/面，请检查图层是否为空")

    rings = [r for r in rings if len(r) >= 1]
    rings, warn = _reproject_rings(rings, prj)
    sc = Scope(rings, source=path)
    sc.warning = warn
    return sc
