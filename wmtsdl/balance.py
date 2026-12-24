# -*- coding: utf-8 -*-
"""匀光匀色（radiometric balancing）：支持常规全图与低内存流式条带模式。"""

import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

FLAT_STD_RATIO = 0.35
GAIN_MIN, GAIN_MAX = 0.80, 1.25


def _gauss_kernel(sigma):
    radius = max(1, int(round(sigma * 2.5)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    return k / k.sum(), radius


def _gauss_blur(mat, sigma):
    if sigma <= 0:
        return mat.copy()
    k, r = _gauss_kernel(sigma)
    out = np.pad(mat, r, mode="edge")
    tmp = np.zeros_like(out)
    for i, w in enumerate(k):
        tmp += w * np.roll(out, i - r, axis=1)
    res = np.zeros_like(tmp)
    for i, w in enumerate(k):
        res += w * np.roll(tmp, i - r, axis=0)
    return res[r:-r, r:-r]


class _Stats(object):
    def __init__(self, mean, std, valid):
        self.mean = mean
        self.std = std
        self.valid = valid

    def __repr__(self):
        return "<Stats %dx%d valid=%d>" % (self.mean.shape[0], self.mean.shape[1], int(self.valid.sum()))


def valid_mask_from_std(std):
    avg = std.mean(axis=2)
    med = np.median(avg[avg > 0]) if (avg > 0).any() else 0.0
    return avg > med * FLAT_STD_RATIO if med > 0 else np.ones_like(avg, dtype=bool)


def block_stats(img, block=512, sample_stride=1):
    if isinstance(img, str):
        img = Image.open(img)
    img = img.convert("RGB")
    W, H = img.size
    bw = max(1, (W + block - 1) // block)
    bh = max(1, (H + block - 1) // block)
    mean = np.zeros((bh, bw, 3), dtype=np.float32)
    std = np.zeros((bh, bw, 3), dtype=np.float32)

    for j in range(bh):
        for i in range(bw):
            box = (i * block, j * block, min(W, (i + 1) * block), min(H, (j + 1) * block))
            a = np.asarray(img.crop(box), dtype=np.float32)
            if sample_stride > 1:
                a = a[::sample_stride, ::sample_stride]
            if a.size == 0:
                continue
            mean[j, i] = a.mean(axis=(0, 1))
            std[j, i] = a.std(axis=(0, 1))

    return _Stats(mean, std, valid_mask_from_std(std))


def _fill_invalid(field, valid):
    if valid.all() or not valid.any():
        return field
    out = field.copy()
    fill = field[valid].reshape(-1, field.shape[2]).mean(axis=0)
    for c in range(field.shape[2]):
        out[:, :, c] = np.where(valid, field[:, :, c], fill[c])
    return out


def _gain_offset(src_stats, target_mean, target_std, valid, protect=True):
    m = src_stats.mean
    s = src_stats.std
    if protect:
        m = _fill_invalid(m, valid)
        s = _fill_invalid(s, valid)
    g = np.ones_like(m)
    ok = s > 1e-3
    g[ok] = target_std[ok] / s[ok]
    g = np.clip(g, GAIN_MIN, GAIN_MAX)
    o = target_mean - g * m
    return g, o


def compute_field(mean, std, sigma=2.0, strength=0.8, protect=True, log=print):
    """由分块 (mean, std) 统计直接计算增益/偏移场 (g, o)，供流式大图模式使用。"""
    valid = valid_mask_from_std(std)
    log("[匀色] 块 %dx%d，有效块 %d/%d" % (mean.shape[1], mean.shape[0], int(valid.sum()), valid.size))
    if mean.shape[0] * mean.shape[1] < 4 or int(valid.sum()) < 4:
        log("[匀色] ⚠ 有效块过少（%dx%d），已跳过" % (mean.shape[1], mean.shape[0]))
        return None
    st = _Stats(mean, std, valid)
    # Downweight low-texture water and avoid borrowing statistics across
    # strong spectral boundaries. Weighted first and second moments avoid
    # propagating empty white border blocks into valid cells.
    colour = mean / np.maximum(mean.sum(axis=2,keepdims=True),1)
    water=(colour[:,:,2]>colour[:,:,0]+.025)&(std.mean(axis=2)<20)
    valid &= (mean.min(axis=2)<252)&(mean.max(axis=2)>3)
    tm,ts=mean.copy(),std.copy()
    for mask in (valid&water,valid&~water):
        if not mask.any():continue
        w=mask.astype(np.float32)
        norm=np.maximum(_gauss_blur(w,sigma),1e-6)
        for ch in range(3):
            for source,dest in ((mean,tm),(std,ts)):
                local=_gauss_blur(w*source[:,:,ch],sigma)/norm
                dest[:,:,ch][mask]=local[mask]
    g,o=_gain_offset(st,tm,ts,valid,protect=False)
    alpha=np.where(water,0.40,1.0)*valid*strength
    g=1.+(g-1.)*alpha[:,:,None]
    o=np.clip(o,-32,32)*alpha[:,:,None]
    g,o=g.astype(np.float32),o.astype(np.float32)
    log("[匀色] 低纹理水域候选 %d 块，分区平滑" % int(water.sum()))
    log("[匀色] 增益范围 %.3f~%.3f，强度 %.2f" % (g.min(), g.max(), strength))
    return g, o


def _interp_strip(grid, W, H, y0, y1):
    bh, bw, _ = grid.shape
    ys = np.arange(y0, y1, dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)

    fy = np.clip((ys + 0.5) * bh / H - 0.5, 0.0, max(0, bh - 1))
    iy0 = np.floor(fy).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, bh - 1)
    wy = (fy - iy0).astype(np.float32)[:, None, None]

    fx = np.clip((xs + 0.5) * bw / W - 0.5, 0.0, max(0, bw - 1))
    ix0 = np.floor(fx).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, bw - 1)
    wx = (fx - ix0).astype(np.float32)[None, :, None]

    row_i = grid[iy0] * (1.0 - wy) + grid[iy1] * wy
    return row_i[:, ix0, :] * (1.0 - wx) + row_i[:, ix1, :] * wx


def apply_strip(arr_f32, g, o, W, H, y0, y1):
    out = np.empty_like(arr_f32,dtype=np.float32)
    step = max(1, 400000 // W)
    for a in range(y0,y1,step):
        b=min(y1,a+step)
        block=arr_f32[a-y0:b-y0]
        Gs=_interp_strip(g,W,H,a,b)
        Os=_interp_strip(o,W,H,a,b)
        corrected=np.clip(block*Gs+Os,0,255)
        corrected[np.all(block==255,axis=2)]=255
        out[a-y0:b-y0]=corrected
    return out


def balance_image(src, dst, block=512, sigma=2.0, strength=0.8,
                  ref=None, protect=True, strip=1024, jpeg_quality=92,
                  tif=None, tif_wkt=None, tif_origin=None, tif_res=None,
                  log=print, cancel=None):
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert("RGB")
    W, H = im.size
    log("[匀色] 图像 %d x %d，分块 %d" % (W, H, block))

    stride = 1 if W * H <= 40_000_000 else 2
    st = block_stats(im, block, sample_stride=stride)
    log("[匀色] 块 %dx%d，有效块 %d/%d" % (st.mean.shape[1], st.mean.shape[0], int(st.valid.sum()), st.valid.size))

    if st.mean.shape[0] * st.mean.shape[1] < 4 or int(st.valid.sum()) < 4:
        log("[匀色] ⚠ 图像相对分块过小（%dx%d 块），无需匀色，已跳过。" % (st.mean.shape[1], st.mean.shape[0]))
        try:
            if isinstance(dst, str) and (not isinstance(src, str) or os.path.abspath(str(dst)) != os.path.abspath(str(src))):
                if str(dst).lower().endswith((".jpg", ".jpeg")):
                    im.save(dst, quality=jpeg_quality, subsampling=0)
                else:
                    im.save(dst)
        except Exception:
            pass
        return {"size": (W, H), "spread_before": 0.0, "spread_after": 0.0, "gain_min": 1.0, "gain_max": 1.0, "ref": False, "skipped": True}

    if ref:
        ref_st = block_stats(ref, block, sample_stride=stride)
        tm = np.zeros_like(st.mean)
        ts = np.zeros_like(st.std)
        for c in range(3):
            tm[:, :, c] = np.asarray(Image.fromarray(ref_st.mean[:, :, c].astype(np.float32)).resize((st.mean.shape[1], st.mean.shape[0]), Image.BILINEAR), dtype=np.float32)
            ts[:, :, c] = np.asarray(Image.fromarray(ref_st.std[:, :, c].astype(np.float32)).resize((st.mean.shape[1], st.mean.shape[0]), Image.BILINEAR), dtype=np.float32)
        log("[匀色] 使用参考模板: %s" % (ref if isinstance(ref, str) else "<image>"))
    else:
        tm = np.stack([_gauss_blur(st.mean[:, :, c], sigma) for c in range(3)], axis=2)
        ts = np.stack([_gauss_blur(st.std[:, :, c], sigma) for c in range(3)], axis=2)
        log("[匀色] 使用自低频趋势作为模板 (sigma=%.1f 块)" % sigma)

    g, o = _gain_offset(st, tm, ts, st.valid, protect=protect)
    if strength < 1.0:
        g = 1.0 + (g - 1.0) * strength
        o = o * strength
    log("[匀色] 增益范围 %.3f~%.3f，强度 %.2f" % (g.min(), g.max(), strength))

    out = Image.new("RGB", (W, H))
    for y0 in range(0, H, strip):
        if cancel is not None and cancel.is_set():
            return {"size": (W, H), "cancelled": True}
        y1 = min(H, y0 + strip)
        a = np.asarray(im.crop((0, y0, W, y1)), dtype=np.float32)
        b = apply_strip(a, g, o, W, H, y0, y1)
        out.paste(Image.fromarray(b.astype(np.uint8)), (0, y0))

    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    if dst.lower().endswith((".jpg", ".jpeg")):
        out.save(dst, quality=jpeg_quality, subsampling=0)
    else:
        out.save(dst)

    if tif:
        from . import geotiff
        wkt, origin, res = tif_wkt, tif_origin, tif_res
        if (origin is None or wkt is None) and isinstance(src, str):
            base = os.path.splitext(src)[0]
            jgw, prj = base + ".jgw", base + ".prj"
            if os.path.exists(jgw):
                with open(jgw, encoding="ascii") as f:
                    v = [float(x) for x in f.read().split()]
                res = res or abs(v[0])
                origin = origin or (v[4] - abs(v[0]) / 2.0, v[5] + abs(v[0]) / 2.0)
            if wkt is None and os.path.exists(prj):
                with open(prj, encoding="utf-8") as f:
                    wkt = f.read()
        if origin and res and wkt:
            geotiff.save(out, tif, origin[0], origin[1], res, wkt)
        else:
            out.save(tif, compression="tiff_jpeg")

    after = block_stats(out, block, sample_stride=stride)
    before_spread = float(st.mean[st.valid].std())
    after_spread = float(after.mean[st.valid].std())
    log("[匀色] 块均值离散度 %.2f -> %.2f（降低 %.0f%%）" % (
        before_spread, after_spread, (1 - after_spread / before_spread) * 100 if before_spread else 0))

    return {"size": (W, H), "spread_before": before_spread, "spread_after": after_spread,
            "gain_min": float(g.min()), "gain_max": float(g.max()), "ref": bool(ref)}
