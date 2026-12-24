# -*- coding: utf-8 -*-
"""瓦片拼接与地理参考输出（支持普通成图、流式匀色/去水印 BigTIFF、注记叠加与边界裁剪）。"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import grid as gridmod

Image.MAX_IMAGE_PIXELS = None

WKT_4490 = ('GEOGCS["China Geodetic Coordinate System 2000",'
            'DATUM["China_2000",SPHEROID["CGCS2000",6378137,298.257222101]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
            'AUTHORITY["EPSG","4490"]]')
WKT_4326 = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
            'AUTHORITY["EPSG","4326"]]')
WKT_3857 = ('PROJCS["WGS 84 / Pseudo-Mercator",'
            'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],'
            'PARAMETER["scale_factor",1],PARAMETER["false_easting",0],'
            'PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","3857"]]')

JPEG_LIMIT = 65500


def _wkt_for(info):
    s = (getattr(info, "supported_crs", "") or "").upper()
    if "4326" in s:
        return WKT_4326
    if "3857" in s or "900913" in s:
        return WKT_3857
    return WKT_4490


def _tile_path(out_dir, level, col, row):
    for ext in ("jpg", "png", "img"):
        p = os.path.join(out_dir, str(level), str(col), "%d.%s" % (row, ext))
        if os.path.exists(p):
            return p
    return None


def _georef(grid, c0, r0, px_w, px_h):
    x0 = grid.ox + c0 * grid.span
    y0 = grid.oy - r0 * grid.span
    return x0, y0, px_w, px_h


def _paste_tile(canvas, path, pos):
    with Image.open(path) as tile_im:
        if tile_im.mode == "RGB":
            canvas.paste(tile_im, pos)
        elif tile_im.mode in ("RGBA", "LA") or (tile_im.mode == "P" and "transparency" in tile_im.info):
            rgba = tile_im.convert("RGBA")
            canvas.paste(rgba, pos, mask=rgba.split()[-1])
        else:
            canvas.paste(tile_im.convert("RGB"), pos)


def _load_tile_for_paste(path):
    with Image.open(path) as tile_im:
        if tile_im.mode == "RGB":
            return tile_im.copy(), None
        if tile_im.mode in ("RGBA", "LA") or (tile_im.mode == "P" and "transparency" in tile_im.info):
            rgba = tile_im.convert("RGBA")
            return rgba, rgba.split()[-1]
        return tile_im.convert("RGB"), None


def _assemble_rows(out_dir, grid, c0, c1, r_start, r_end, allow_tiles=None, raw=False):
    ts = grid.ts
    cols = c1 - c0 + 1
    W = cols * ts
    H = (r_end - r_start) * ts
    band = Image.new("RGB", (W, H), (255, 255, 255))
    miss = 0
    items = []
    for ri, r in enumerate(range(r_start, r_end)):
        for ci, c in enumerate(range(c0, c1 + 1)):
            if allow_tiles is not None and (c, r) not in allow_tiles:
                continue
            p = _tile_path(out_dir, grid.L, c, r)
            if not p:
                miss += 1
            else:
                items.append((p, ci * ts, ri * ts))
    if len(items) >= 16:
        def _dec(it):
            p, x, y = it
            try:
                im, m = _load_tile_for_paste(p)
                return True, im, m, x, y
            except Exception:
                return False, None, None, x, y
        with ThreadPoolExecutor(max_workers=min(8, len(items))) as ex:
            for ok, im, m, x, y in ex.map(_dec, items):
                if ok:
                    band.paste(im, (x, y), mask=m) if m is not None else band.paste(im, (x, y))
                else:
                    miss += 1
    else:
        for p, x, y in items:
            try:
                _paste_tile(band, p, (x, y))
            except Exception:
                miss += 1
    return np.asarray(band, dtype=np.uint8 if raw else np.float32), miss


def _luma(arr_f32):
    return 0.299 * arr_f32[:, :, 0] + 0.587 * arr_f32[:, :, 1] + 0.114 * arr_f32[:, :, 2]


def apply_overlay(src, overlay_dir, grid, c0, c1, r0, r1, dst, quality=92, allow_tiles=None):
    """把透明注记瓦片叠合到底图上。"""
    im = Image.open(src).convert("RGB") if isinstance(src, str) else src.convert("RGB")
    ts = grid.ts
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if allow_tiles is not None and (c, r) not in allow_tiles:
                continue
            p = _tile_path(overlay_dir, grid.L, c, r)
            if p:
                try:
                    _paste_tile(im, p, ((c - c0) * ts, (r - r0) * ts))
                except Exception:
                    pass
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    im.save(dst, quality=quality)
    return dst


def clip_image(src, grid, c0, c1, r0, r1, polygons, dst, quality=92, strip=1024):
    """按行政区/矢量多边形对成图外围留白裁剪。"""
    from . import regions
    im = Image.open(src).convert("RGB") if isinstance(src, str) else src.convert("RGB")
    W, H = im.size
    px_polys = regions.polygons_to_pixels(polygons, grid, c0, r0)
    if not px_polys:
        if isinstance(src, str) and os.path.abspath(src) != os.path.abspath(dst):
            im.save(dst, quality=quality)
        return dst
    out = Image.new("RGB", (W, H), (255, 255, 255))
    for y0 in range(0, H, strip):
        y1 = min(H, y0 + strip)
        arr = np.asarray(im.crop((0, y0, W, y1)), dtype=np.uint8).copy()
        regions.clip_strip(arr, px_polys, y0)
        out.paste(Image.fromarray(arr), (0, y0))
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    out.save(dst, quality=quality)
    return dst


def build_vrt(out_dir, info, grid, c0, c1, r0, r1, dst_vrt, allow_tiles=None):
    ts = grid.ts
    W = (c1 - c0 + 1) * ts
    H = (r1 - r0 + 1) * ts
    x0, y0, _, _ = _georef(grid, c0, r0, 0, 0)
    res = grid.span / ts
    wkt = _wkt_for(info)

    os.makedirs(os.path.dirname(os.path.abspath(dst_vrt)) or ".", exist_ok=True)
    parts = ['<VRTDataset rasterXSize="%d" rasterYSize="%d">' % (W, H),
             '<SRS>%s</SRS>' % wkt,
             '<GeoTransform>%r, %r, 0.0, %r, 0.0, %r</GeoTransform>' % (x0, res, y0, -res)]
    tiles = []
    for c in range(c0, c1 + 1):
        for r in range(r0, r1 + 1):
            if allow_tiles is not None and (c, r) not in allow_tiles:
                continue
            p = _tile_path(out_dir, grid.L, c, r)
            if p:
                rel = os.path.relpath(p, os.path.dirname(dst_vrt)).replace("\\", "/")
                tiles.append((c, r, rel))
    for band, color in ((1, "Red"), (2, "Green"), (3, "Blue")):
        parts.append('<VRTRasterBand dataType="Byte" band="%d"><ColorInterp>%s</ColorInterp>' % (band, color))
        for c, r, rel in tiles:
            parts.append(
                '<SimpleSource><SourceFilename relativeToVRT="1">%s</SourceFilename>'
                '<SourceBand>%d</SourceBand>'
                '<SrcRect xOff="0" yOff="0" xSize="%d" ySize="%d"/>'
                '<DstRect xOff="%d" yOff="%d" xSize="%d" ySize="%d"/></SimpleSource>'
                % (rel, band, ts, ts, (c - c0) * ts, (r - r0) * ts, ts, ts))
        parts.append('</VRTRasterBand>')
    parts.append('</VRTDataset>')
    with open(dst_vrt, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return {"path": dst_vrt, "size": (W, H), "tiles": len(tiles), "kind": "vrt"}


def mosaic_stream(out_dir, info, grid, c0, c1, r0, r1, dst_tif,
                  dst_vrt=None, preview_jpg=None,
                  do_balance=False, do_watermark=False,
                  overlay_dir=None, clip_polygons=None, allow_tiles=None,
                  progress=None, stage_cb=None, cancel=None, log=print, raw_preview=None):
    from . import balance as bal
    from . import geotiff
    from . import regions
    from . import watermark_auto as wma

    ts = grid.ts
    cols = c1 - c0 + 1
    rows = r1 - r0 + 1
    W = cols * ts
    H = rows * ts
    x0, y0, _, _ = _georef(grid, c0, r0, 0, 0)
    res = grid.span / ts
    wkt = _wkt_for(info)
    total = cols * rows
    px_polys = regions.polygons_to_pixels(clip_polygons, grid, c0, r0) if clip_polygons else None

    bal_field = None
    if do_balance:
        if stage_cb:
            stage_cb("balance", 0, 0)
        log("[匀色] 流式扫描统计中 (%dx%d)…" % (W, H))
        block = 512
        bw = max(1, (W + block - 1) // block)
        bh = max(1, (H + block - 1) // block)
        mean = np.zeros((bh, bw, 3), dtype=np.float32)
        std = np.zeros((bh, bw, 3), dtype=np.float32)
        for j in range(bh):
            if cancel is not None and cancel.is_set():
                return {"kind": "cancelled", "size": (W, H)}
            y0_b = j * block
            y1_b = min(H, (j + 1) * block)
            ra = r0 + y0_b // ts
            rb = min(r1 + 1, r0 + (y1_b + ts - 1) // ts)
            arr_b, _ = _assemble_rows(out_dir, grid, c0, c1, ra, rb, allow_tiles=allow_tiles)
            sy0 = y0_b - (ra - r0) * ts
            sub_b = arr_b[sy0:sy0 + (y1_b - y0_b)]
            for i in range(bw):
                seg = sub_b[::2, i * block:min(W, (i + 1) * block):2]
                if seg.size:
                    mean[j, i] = seg.mean(axis=(0, 1))
                    std[j, i] = seg.std(axis=(0, 1))
            if stage_cb:
                stage_cb("balance", j + 1, bh)
        bal_field = bal.compute_field(mean, std, sigma=2.0, strength=0.8, protect=True, log=log)

    wm_cfg = None
    if do_watermark:
        if stage_cb:
            stage_cb("watermark", 0, 0)
        try:
            dx, dy = 512, 1024
            n_bands = H // dy
            Wc = (W // dx) * dx
            if n_bands == 0 or Wc == 0:
                raise ValueError("图像小于一个水印周期 (%dx%d)" % (dx, dy))
            cells_per_band = W // dx
            if n_bands <= 12:
                sample_bands = list(range(n_bands))
            else:
                need_b = min(n_bands, max(10, (24 + cells_per_band - 1) // max(1, cells_per_band)))
                step_b = max(1, n_bands // need_b)
                sample_bands = list(range(0, n_bands, step_b))[:need_b]
            log("[水印] 流式抽样 %d/%d 个条带检测水印…" % (len(sample_bands), n_bands))
            fold_acc = np.zeros((dy, dx), dtype=np.float32)
            for idx_b, b in enumerate(sample_bands, 1):
                if cancel is not None and cancel.is_set():
                    return {"kind": "cancelled", "size": (W, H)}
                y0_b = b * dy
                ra = r0 + y0_b // ts
                rb = min(r1 + 1, r0 + (y0_b + dy + ts - 1) // ts)
                arr_b, _ = _assemble_rows(out_dir, grid, c0, c1, ra, rb, allow_tiles=allow_tiles)
                sy0 = y0_b - (ra - r0) * ts
                arr_b = arr_b[sy0:sy0 + dy]
                if bal_field is not None:
                    arr_b = bal.apply_strip(arr_b, bal_field[0], bal_field[1], W, H, y0_b, y0_b + dy)
                th_b = wma.tophat(_luma(arr_b))
                fold_acc += th_b[:, :Wc].reshape(dy, Wc // dx, dx).mean(axis=1)
                if stage_cb:
                    stage_cb("watermark", idx_b, len(sample_bands) * 2)
            fd = fold_acc / len(sample_bands)
            x, y, w, h, loc_info = wma.locate(fd, drop=8.0)
            log("[水印] 自动定位 (%d,%d) 尺寸 %dx%d，热像素 %d" % (x, y, w, h, loc_info[2]))

            acc = [np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)]
            cnt = [0, 0]
            for idx_b, b in enumerate(sample_bands, 1):
                if cancel is not None and cancel.is_set():
                    return {"kind": "cancelled", "size": (W, H)}
                Y = b * dy + y
                sy0_img, sy1_img = max(0, Y - 4), min(H, Y + h + 4)
                ra = r0 + sy0_img // ts
                rb = min(r1 + 1, r0 + (sy1_img + ts - 1) // ts)
                arr_s, _ = _assemble_rows(out_dir, grid, c0, c1, ra, rb, allow_tiles=allow_tiles)
                off_s = sy0_img - (ra - r0) * ts
                arr_s = arr_s[off_s:off_s + (sy1_img - sy0_img)]
                if bal_field is not None:
                    arr_s = bal.apply_strip(arr_s, bal_field[0], bal_field[1], W, H, sy0_img, sy1_img)
                th_s = wma.tophat(_luma(arr_s))
                th_box = th_s[Y - sy0_img:Y - sy0_img + h]
                k = 0
                while x + k * dx + w <= W:
                    p_idx = (k + b) % 2
                    acc[p_idx] += th_box[:, x + k * dx:x + k * dx + w]
                    cnt[p_idx] += 1
                    k += 1
                if stage_cb:
                    stage_cb("watermark", len(sample_bands) + idx_b, len(sample_bands) * 2)
            parity, wm_mask = wma.select_parity_and_mask(acc[0], cnt[0], acc[1], cnt[1], w, h, log=log)
            wm_cfg = (x, y, w, h, dx, dy, parity, wm_mask)
        except Exception as e:
            log("[水印] 跳过：%s" % e)
            wm_cfg = None

    if stage_cb:
        stage_cb("mosaic", 0, total)
    prev_im = None
    if preview_jpg:
        scale = min(1.0, 1200.0 / max(W, H))
        pw, ph = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        prev_im = Image.new("RGB", (pw, ph), (255, 255, 255))

    if raw_preview:
        original = Image.new("RGB",prev_im.size,"white")
        # Sample a small preview directly from cached source tiles.
        for ri,r in enumerate(range(r0,r1+1)):
            if cancel is not None and cancel.is_set():raise InterruptedError
            t,b=round(ri*ph/rows),round((ri+1)*ph/rows)
            if t==b: continue
            for ci,c in enumerate(range(c0,c1+1)):
                if allow_tiles is not None and (c,r) not in allow_tiles:continue
                l,right=round(ci*pw/cols),round((ci+1)*pw/cols)
                if l==right:continue
                path=_tile_path(out_dir,grid.L,c,r)
                if path:
                    with Image.open(path) as im:
                        im.draft('RGB',(right-l,b-t))
                        original.paste(im.convert("RGB").resize((right-l,b-t),Image.BILINEAR),(l,t))
        original.save(raw_preview,quality=85)

    def _emit_row(tw, ri_abs, arr_row_f32):
        u8 = arr_row_f32 if arr_row_f32.dtype == np.uint8 else np.clip(arr_row_f32, 0, 255).astype(np.uint8)
        row_im = Image.fromarray(u8)
        if overlay_dir:
            r_abs = r0 + ri_abs
            for ci, c in enumerate(range(c0, c1 + 1)):
                if allow_tiles is not None and (c, r_abs) not in allow_tiles:
                    continue
                ov_p = _tile_path(overlay_dir, grid.L, c, r_abs)
                if ov_p:
                    try:
                        _paste_tile(row_im, ov_p, (ci * ts, 0))
                    except Exception:
                        pass
            u8 = np.asarray(row_im, dtype=np.uint8)
        if px_polys:
            u8 = regions.clip_strip(u8.copy(), px_polys, ri_abs * ts)
            row_im = Image.fromarray(u8)
        tw.write_strip(u8.tobytes())
        if prev_im is not None:
            pw, ph = prev_im.size
            py0 = int(round(ri_abs * ts * ph / H))
            py1 = min(ph, max(py0 + 1, int(round((ri_abs + 1) * ts * ph / H))))
            if py1 > py0:
                prev_im.paste(row_im.resize((pw, py1 - py0), Image.BILINEAR), (0, py0))

    miss = 0
    done_tiles = 0
    done_wm = 0
    try:
        with geotiff.BigTiffStreamWriter(dst_tif, W, H, x0, y0, res, wkt, rows_per_strip=ts) as tw:
            if wm_cfg is None:
                for ri, r in enumerate(range(r0, r1 + 1)):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError()
                    arr_r, m_r = _assemble_rows(out_dir, grid, c0, c1, r, r + 1, allow_tiles=allow_tiles, raw=bal_field is None)
                    miss += m_r
                    if bal_field is not None:
                        y0_r = ri * ts
                        arr_r = bal.apply_strip(arr_r, bal_field[0], bal_field[1], W, H, y0_r, y0_r + ts)
                    _emit_row(tw, ri, arr_r)
                    done_tiles += cols
                    if progress:
                        progress(done_tiles, total)
            else:
                x, y, w, h, dx, dy, parity, wm_mask = wm_cfg
                rows_per_band = max(1, dy // ts)
                pad_ctx = 32
                prev_tail = None
                for r_start in range(r0, r1 + 1, rows_per_band):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError()
                    r_end = min(r1 + 1, r_start + rows_per_band)
                    ri0 = r_start - r0
                    y_b0 = ri0 * ts
                    y_b1 = (r_end - r0) * ts
                    need_bot = (y + h + 28 > dy) and (r_end <= r1)
                    arr_main, m_main = _assemble_rows(out_dir, grid, c0, c1, r_start, r_end, allow_tiles=allow_tiles)
                    miss += m_main
                    if need_bot:
                        arr_bot, _ = _assemble_rows(out_dir, grid, c0, c1, r_end, r_end + 1, allow_tiles=allow_tiles)
                        arr_fetch = np.concatenate([arr_main, arr_bot], axis=0)
                    else:
                        arr_fetch = arr_main
                    if bal_field is not None:
                        arr_fetch = bal.apply_strip(arr_fetch, bal_field[0], bal_field[1], W, H, y_b0, y_b0 + arr_fetch.shape[0])
                    if prev_tail is not None:
                        ext0 = y_b0 - prev_tail.shape[0]
                        work_band = np.concatenate([prev_tail, arr_fetch], axis=0)
                    else:
                        ext0 = y_b0
                        work_band = arr_fetch
                    rep, was_cancel = wma.repair_band(work_band, y_b0, ext0, x, y, w, h, W, H, dx, dy, parity, wm_mask, pad=28, cancel=cancel)
                    if was_cancel:
                        raise InterruptedError()
                    done_wm += rep
                    out_band = work_band[y_b0 - ext0:y_b1 - ext0]
                    prev_tail = out_band[-pad_ctx:].copy() if out_band.shape[0] >= pad_ctx else out_band.copy()
                    for local_r in range(r_end - r_start):
                        _emit_row(tw, ri0 + local_r, out_band[local_r * ts:(local_r + 1) * ts])
                        done_tiles += cols
                        if progress:
                            progress(done_tiles, total)
                log("[水印] 流式并行去水印完成 %d 处" % done_wm)
    except InterruptedError:
        try:
            if os.path.exists(dst_tif):
                os.remove(dst_tif)
        except OSError:
            pass
        return {"kind": "cancelled", "size": (W, H)}

    if prev_im is not None:
        os.makedirs(os.path.dirname(os.path.abspath(preview_jpg)) or ".", exist_ok=True)
        prev_im.save(preview_jpg, quality=85)
    if dst_vrt:
        build_vrt(out_dir, info, grid, c0, c1, r0, r1, dst_vrt, allow_tiles=allow_tiles)

    return {"path": dst_tif, "size": (W, H), "missing": miss, "kind": "bigtiff", "tiles": total - miss, "wm_done": done_wm}


def mosaic(out_dir, info, grid, c0, c1, r0, r1, dst, quality=92, progress=None, tif=None, allow_tiles=None):
    ts = grid.ts
    W = (c1 - c0 + 1) * ts
    H = (r1 - r0 + 1) * ts

    if W > JPEG_LIMIT or H > JPEG_LIMIT:
        vrt = os.path.splitext(dst)[0] + ".vrt"
        res = build_vrt(out_dir, info, grid, c0, c1, r0, r1, vrt, allow_tiles=allow_tiles)
        res["note"] = ("尺寸 %dx%d 超过单张 JPEG 上限，已生成 VRT。" % (W, H))
        return res

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    miss = 0
    total = (c1 - c0 + 1) * (r1 - r0 + 1)
    n = 0
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            n += 1
            if allow_tiles is not None and (c, r) not in allow_tiles:
                continue
            p = _tile_path(out_dir, grid.L, c, r)
            if not p:
                miss += 1
            else:
                try:
                    _paste_tile(canvas, p, ((c - c0) * ts, (r - r0) * ts))
                except Exception:
                    miss += 1
            if progress and n % 200 == 0:
                progress(n, total)
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    canvas.save(dst, quality=quality)

    base = os.path.splitext(dst)[0]
    x0, y0, _, _ = _georef(grid, c0, r0, 0, 0)
    res = grid.span / ts
    with open(base + ".jgw", "w", encoding="ascii") as f:
        f.write("%r\n0.0\n0.0\n%r\n%r\n%r\n" % (res, -res, x0 + res / 2.0, y0 - res / 2.0))
    with open(base + ".prj", "w", encoding="utf-8") as f:
        f.write(_wkt_for(info))
    res_out = {"path": dst, "size": (W, H), "missing": miss, "kind": "image", "tiles": total - miss}
    if tif:
        from . import geotiff
        res_out["tif"] = geotiff.save(canvas, tif, x0, y0, res, _wkt_for(info))
    return res_out


def bbox_of(grid, c0, c1, r0, r1):
    w, s, _, _ = grid.tile_bounds(c0, r1)
    _, _, e, n = grid.tile_bounds(c1, r0)
    return w, s, e, n
