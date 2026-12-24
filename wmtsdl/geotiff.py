# -*- coding: utf-8 -*-
"""GeoTIFF 输出：把地理参考内嵌进 TIFF，拖进 GIS 直接定位。

支持常规 Pillow GeoTIFF 输出，以及无像素尺寸限制的流式 BigTIFF 输出。
"""
import os
import re
import struct
import zlib

from PIL import Image, TiffImagePlugin

Image.MAX_IMAGE_PIXELS = None

GT_MODEL_PROJECTED = 1
GT_MODEL_GEOGRAPHIC = 2
GT_RASTER_PIXEL_IS_AREA = 1


def epsg_from_wkt(wkt):
    m = re.search(r"""AUTHORITY\[["']EPSG["']\s*,\s*["'](\d+)["']\]""", wkt or "", re.I)
    if m:
        return int(m.group(1))
    if "3857" in (wkt or ""):
        return 3857
    if "4326" in (wkt or ""):
        return 4326
    return 4490


def _geokey(epsg):
    if epsg == 3857:
        keys = [
            (1024, 0, 1, GT_MODEL_PROJECTED),
            (1025, 0, 1, GT_RASTER_PIXEL_IS_AREA),
            (3072, 0, 1, 3857),
        ]
    else:
        keys = [
            (1024, 0, 1, GT_MODEL_GEOGRAPHIC),
            (1025, 0, 1, GT_RASTER_PIXEL_IS_AREA),
            (2048, 0, 1, epsg),
        ]
    out = [1, 1, 0, len(keys)]
    for k in keys:
        out.extend(k)
    return tuple(out)


class BigTiffStreamWriter:
    """纯标准库流式 BigTIFF GeoTIFF 写入器（DEFLATE 压缩，无 65535px 与 4GB 限制）。"""

    def __init__(self, dst, width, height, x0, y0, res, wkt, rows_per_strip=256):
        self.dst = dst
        self.w = int(width)
        self.h = int(height)
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.res = float(res)
        self.wkt = wkt
        self.rps = int(rows_per_strip)
        self.offsets = []
        self.counts = []
        os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
        self.f = open(dst, "wb")
        self.f.write(struct.pack("<2sHHHQ", b"II", 43, 8, 0, 0))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def write_strip(self, raw_rgb_bytes):
        comp = zlib.compress(raw_rgb_bytes, 1)
        off = self.f.tell()
        self.f.write(comp)
        self.offsets.append(off)
        self.counts.append(len(comp))

    def _write_block(self, data):
        off = self.f.tell()
        self.f.write(data)
        return off

    def close(self):
        if self.f is None:
            return
        try:
            n = len(self.offsets)
            if n == 0:
                return
            off_offsets = self._write_block(struct.pack("<%dQ" % n, *self.offsets)) if n > 1 else None
            off_counts = self._write_block(struct.pack("<%dQ" % n, *self.counts)) if n > 1 else None
            off_scale = self._write_block(struct.pack("<3d", self.res, self.res, 0.0))
            off_tie = self._write_block(struct.pack("<6d", 0.0, 0.0, 0.0, self.x0, self.y0, 0.0))
            gk = _geokey(epsg_from_wkt(self.wkt))
            off_gk = self._write_block(struct.pack("<%dH" % len(gk), *gk))

            pad = (-self.f.tell()) & 7
            if pad:
                self.f.write(b"\x00" * pad)
            ifd_off = self.f.tell()

            entries = [
                (256, 4, 1, struct.pack("<I4x", self.w)),
                (257, 4, 1, struct.pack("<I4x", self.h)),
                (258, 3, 3, struct.pack("<HHH2x", 8, 8, 8)),
                (259, 3, 1, struct.pack("<H6x", 8)),
                (262, 3, 1, struct.pack("<H6x", 2)),
                (273, 16, n, struct.pack("<Q", self.offsets[0] if n == 1 else off_offsets)),
                (277, 3, 1, struct.pack("<H6x", 3)),
                (278, 4, 1, struct.pack("<I4x", self.rps)),
                (279, 16, n, struct.pack("<Q", self.counts[0] if n == 1 else off_counts)),
                (284, 3, 1, struct.pack("<H6x", 1)),
                (33550, 12, 3, struct.pack("<Q", off_scale)),
                (33922, 12, 6, struct.pack("<Q", off_tie)),
                (34735, 3, len(gk), struct.pack("<Q", off_gk)),
            ]
            self.f.write(struct.pack("<Q", len(entries)))
            for tag, typ, cnt, val8 in entries:
                self.f.write(struct.pack("<HHQ8s", tag, typ, cnt, val8))
            self.f.write(struct.pack("<Q", 0))
            self.f.seek(8)
            self.f.write(struct.pack("<Q", ifd_off))
        finally:
            self.f.close()
            self.f = None


def save(im, dst, x0, y0, res, wkt, compression="tiff_adobe_deflate", bigtiff=False):
    if isinstance(im, str):
        im = Image.open(im)
    im = im.convert("RGB")
    epsg = epsg_from_wkt(wkt)
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (res, res, 0.0)
    ifd.tagtype[33550] = 12
    ifd[33922] = (0.0, 0.0, 0.0, x0, y0, 0.0)
    ifd.tagtype[33922] = 12
    ifd[34735] = _geokey(epsg)
    ifd.tagtype[34735] = 3

    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    kw = dict(tiffinfo=ifd, compression=compression)
    if bigtiff:
        try:
            im.save(dst, bigtiff=True, **kw)
            return {"path": dst, "size": im.size, "epsg": epsg, "origin": (x0, y0), "res": res}
        except TypeError:
            pass
    im.save(dst, **kw)
    return {"path": dst, "size": im.size, "epsg": epsg, "origin": (x0, y0), "res": res}


def from_jpg(jpg, dst, jgw=None, prj=None, **kw):
    base = os.path.splitext(jpg)[0]
    jgw = jgw or base + ".jgw"
    prj = prj or base + ".prj"
    if not os.path.exists(jgw):
        raise FileNotFoundError("缺少世界文件: " + jgw)
    with open(jgw, encoding="ascii") as f:
        vals = [float(v) for v in f.read().split()]
    rx, _, _, ry, cx, cy = vals[:6]
    res = abs(rx)
    x0, y0 = cx - res / 2.0, cy + res / 2.0
    wkt = ""
    if os.path.exists(prj):
        with open(prj, encoding="utf-8") as f:
            wkt = f.read()
    return save(jpg, dst, x0, y0, res, wkt, **kw)


def read_info(path):
    im = Image.open(path)
    t = im.tag_v2
    scale = t.get(33550)
    tie = t.get(33922)
    geokey = t.get(34735)
    epsg = None
    if geokey and len(geokey) >= 4:
        n = geokey[3]
        for i in range(n):
            k, _, _, v = geokey[4 + i * 4: 8 + i * 4]
            if k in (2048, 3072):
                epsg = v
    if not scale or not tie:
        return None
    return {"size": im.size, "res": scale[0], "origin": (tie[3], tie[4]), "epsg": epsg, "compression": t.get(259)}


def _cli():
    import argparse
    p = argparse.ArgumentParser(description="JPEG+.jgw/.prj → GeoTIFF")
    p.add_argument("src", help="输入 jpg/png")
    p.add_argument("dst", help="输出 tif")
    p.add_argument("--bigtiff", action="store_true")
    a = p.parse_args()
    r = from_jpg(a.src, a.dst, bigtiff=a.bigtiff)
    print("输出", r)


if __name__ == "__main__":
    _cli()
