# -*- coding: utf-8 -*-
"""瓦片网格计算：支持 EPSG:4490/4326(经纬度) 与 EPSG:3857(墨卡托) 两套切片方案。

关键点：不依赖 ScaleDenominator 反推跨度（服务方的比例尺与真实网格常有偏差，
按比例尺算会累积出几十公里的偏移）。这里直接按全球金字塔的解析式取跨度：

    经纬度网格： span = 360 / 2^L         原点 (-180, +90)
    墨卡托网格： span = 40075016.68557849 / 2^L   原点 (-20037508.34, +20037508.34) 米

这样对任何遵循 WMTS 标准全球金字塔的服务都成立。
"""
import math
from bisect import bisect_right
from collections import Counter, defaultdict

GEO = "geo"
MERC = "merc"

WORLD_M = 40075016.68557849
HALF_M = WORLD_M / 2.0


def crs_kind(supported_crs, matrix_width=None, level=None):
    """判定切片方案属于经纬度还是墨卡托。"""
    s = (supported_crs or "").upper()
    if "900913" in s or "3857" in s or "102100" in s:
        return MERC
    if "4490" in s or "4326" in s or "CRS84" in s:
        return GEO
    # 兜底：用某层的矩阵宽度反推。全球经纬度网格 L 级宽度为 2^L
    if matrix_width and level:
        if abs(matrix_width - 2 ** level) < 1e-6:
            return GEO
        if abs(matrix_width - 2 ** level) < 1e-6 * 2 ** level:
            return MERC
    return GEO


def lonlat_to_merc(lon, lat):
    """经纬度 -> 球面墨卡托米坐标"""
    lat = max(min(lat, 85.05112878), -85.05112878)
    x = math.radians(lon) * 6378137.0
    y = math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0)) * 6378137.0
    return x, y


def merc_to_lonlat(x, y):
    lon = math.degrees(x / 6378137.0)
    lat = math.degrees(2.0 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2.0)
    return lon, lat


class Grid:
    """某一层级的瓦片网格。"""

    def __init__(self, kind, level, tile_size=256):
        self.kind = kind
        self.L = level
        self.ts = tile_size
        if kind == GEO:
            self.span = 360.0 / (2 ** level)
            self.ox, self.oy = -180.0, 90.0
        else:
            self.span = WORLD_M / (2 ** level)
            self.ox, self.oy = -HALF_M, HALF_M

    # ---------- 坐标换算 ----------
    def _axis(self, lon, lat):
        """返回该网格系下的 (x, y)，y 轴向下为正的差值由调用方处理"""
        if self.kind == GEO:
            return lon, lat
        return lonlat_to_merc(lon, lat)

    def tile_of(self, lon, lat):
        x, y = self._axis(lon, lat)
        col = int(math.floor((x - self.ox) / self.span))
        row = int(math.floor((self.oy - y) / self.span))
        return col, row

    def tile_bounds(self, col, row):
        """瓦片四至，返回 (west, south, east, north)，经纬度"""
        x0 = self.ox + col * self.span
        y1 = self.oy - row * self.span          # 北边界
        x1 = x0 + self.span
        y0 = y1 - self.span                     # 南边界
        if self.kind == GEO:
            return x0, y0, x1, y1
        w, n = merc_to_lonlat(x0, y1)
        e, s = merc_to_lonlat(x1, y0)
        return w, s, e, n

    def bbox_to_tiles(self, w, s, e, n):
        """经纬度范围 -> 瓦片行列范围（含端点）"""
        c0, r0 = self.tile_of(w, n)     # 左上角
        c1, r1 = self.tile_of(e, s)     # 右下角
        # 东/南边界正好落在网格线时回退一格，避免多下一列/行
        if c1 > c0 and self._on_grid_x(e):
            c1 -= 1
        if r1 > r0 and self._on_grid_y(s):
            r1 -= 1
        return c0, c1, r0, r1

    def _on_grid_x(self, lon):
        x, _ = self._axis(lon, 0)
        return abs(((x - self.ox) / self.span) % 1.0) < 1e-9

    def _on_grid_y(self, lat):
        _, y = self._axis(0, lat)
        return abs(((self.oy - y) / self.span) % 1.0) < 1e-9

    def res_deg(self):
        """每像素经度差（度）。墨卡托网格返回换算到赤道的等效值"""
        return self.span / self.ts

    def res_m(self, lat=0.0):
        """每像素地面距离（米），按给定纬度折算"""
        if self.kind == MERC:
            return (self.span / self.ts) * math.cos(math.radians(lat))
        return (self.span / self.ts) * 111194.87428468118


class TileSelection:
    """Disjoint row bands of inclusive column intervals, reusable across passes."""
    def __init__(self, grid, picked):
        events = defaultdict(list)
        for z, x, y in picked:
            if not all(type(v) is int for v in (z,x,y)) or not 0 <= z <= 30 or not (
                    0 <= x < 1 << z and 0 <= y < 1 << z):
                raise ValueError("选片坐标无效，请重新选择")
            shift = grid.L-z
            if shift >= 0:
                left, right = x << shift, ((x+1) << shift)-1
            else:
                left = right = x >> -shift
            if grid.kind == MERC:
                if shift >= 0:
                    top, bottom = y << shift, ((y+1) << shift)-1
                else:
                    top = bottom = y >> -shift
            else:
                # Compute shared edges from the same row index. In particular,
                # the equator must be exactly zero on both sides of a seam.
                def row_edge(row):
                    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2*row/(1 << z)))))
                    return (90-lat)/grid.span
                top = math.floor(row_edge(y))
                bottom = math.ceil(row_edge(y+1))-1
            events[top].append(((left,right),1))
            events[bottom+1].append(((left,right),-1))
        if not events:
            raise ValueError("未选中有效瓦片")
        active = Counter()
        self.bands = []
        self.size = 0
        rows = sorted(events)
        for top, stop in zip(rows,rows[1:]):
            for interval, delta in events[top]:
                active[interval] += delta
                if not active[interval]:
                    del active[interval]
            if not active:
                continue
            spans = []
            for a,b in sorted(active):
                if spans and a <= spans[-1][1]+1:
                    spans[-1] = (spans[-1][0],max(b,spans[-1][1]))
                else:
                    spans.append((a,b))
            self.size += (stop-top)*sum(b-a+1 for a,b in spans)
            self.bands.append((top,stop,spans))
        self.starts = [top for top,_,_ in self.bands]
        self.bounds = (min(s[0][0] for _,_,s in self.bands),
                       max(s[-1][1] for _,_,s in self.bands), rows[0], rows[-1]-1)

    def __len__(self):
        return self.size

    def __iter__(self):
        for top,stop,spans in self.bands:
            for row in range(top,stop):
                for left,right in spans:
                    for col in range(left,right+1):
                        yield col,row

    def __contains__(self, point):
        col,row = point
        i = bisect_right(self.starts,row)-1
        if i < 0:
            return False
        _,stop,spans = self.bands[i]
        j = bisect_right(spans,(col,math.inf))-1
        return row < stop and j >= 0 and col <= spans[j][1]


def pretty_res(grid, lat):
    m = grid.res_m(lat)
    if m >= 1000:
        return "%.1f 公里/像素" % (m / 1000.0)
    if m >= 1:
        return "%.2f 米/像素" % m
    return "%.1f 厘米/像素" % (m * 100.0)
