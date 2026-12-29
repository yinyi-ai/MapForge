# -*- coding: utf-8 -*-
"""规则网格半透明水印：全自动检测与去除（透明度估计与流式分带校正）。"""

import os
import shutil

import numpy as np
from PIL import Image, ImageFilter

from . import wm_restore
from .wm_restore import locate  # re-export for existing callers

Image.MAX_IMAGE_PIXELS = None


def tophat(gray, k=3):
    if not isinstance(gray, Image.Image):
        gray = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    a = np.asarray(gray, dtype=np.float32)
    op = np.asarray(gray.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k)), dtype=np.float32)
    return np.clip(a - op, 0, None)


def _dilate(m, k=1):
    o = m.copy()
    for _ in range(k):
        t = o.copy()
        t[1:, :] |= o[:-1, :]
        t[:-1, :] |= o[1:, :]
        t[:, 1:] |= o[:, :-1]
        t[:, :-1] |= o[:, 1:]
        o = t
    return o


def fold(th, dx=512, dy=1024):
    H, W = th.shape
    Hc, Wc = (H // dy) * dy, (W // dx) * dx
    if Hc == 0 or Wc == 0:
        raise ValueError("图像小于一个水印周期 (%dx%d)" % (dx, dy))
    return th[:Hc, :Wc].reshape(H // dy, dy, W // dx, dx).mean(axis=(0, 2))


def _hyst(avg, lo, hi, rounds=24):
    coarse = avg > lo
    cur = avg > hi
    if not cur.any():
        return coarse
    for _ in range(rounds):
        nxt = _dilate(cur, 1) & coarse
        if nxt.sum() == cur.sum():
            break
        cur = nxt
    return cur


def remove(src, dst, dx=512, dy=1024, drop=8.0, thr=None, grow=1,
           patch=9, search=48, step=2, pad=28, tmp=None, log=print,
           debug=None, tif=None, progress=None, cancel=None, workers=None):
    """Correct translucent repeating marks. Legacy patch options are accepted."""
    with Image.open(src) as source:
        im = source.convert("RGB")
    W, H = im.size
    def read(start, stop):
        return np.asarray(im.crop((0,start,W,stop)))
    try:
        cfg, folded = wm_restore.train(read,W,H,dx,dy,drop,thr,grow,log,cancel)
        x,y,dx,dy,model = cfg
        h,w = model.alpha.shape
        if debug:
            os.makedirs(debug,exist_ok=True)
            Image.fromarray(np.clip(folded*8,0,255).astype(np.uint8)).save(os.path.join(debug,"folded.png"))
            Image.fromarray((model.alpha*255).astype(np.uint8)).save(os.path.join(debug,"alpha.png"))
        arr = np.array(im)
        im.close()
        diagnostics={"counts":{},"samples":[]}
        done = wm_restore.restore_strip(arr,0,cfg,cancel,progress,diagnostics=diagnostics)
    except InterruptedError:
        return {"done":0,"cancelled":True}
    total_boxes = sum(1 for j in range((H-1-y)//dy+1)
                      for i in range((j+model.phase)%2,(W-1-x)//dx+1,2))
    out_im = Image.fromarray(arr)
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    out_im.save(dst, quality=96, subsampling=0)

    if isinstance(src, str):
        src_base, dst_base = os.path.splitext(src)[0], os.path.splitext(dst)[0]
        for aux in (".jgw", ".prj"):
            sa, da = src_base + aux, dst_base + aux
            if os.path.exists(sa) and os.path.abspath(sa) != os.path.abspath(da):
                try:
                    shutil.copyfile(sa, da)
                except OSError:
                    pass

    if tif:
        from . import geotiff
        try:
            geotiff.from_jpg(dst, tif)
        except Exception as e:
            log("[水印] TIFF 输出失败：%s" % e)
    log("[水印] 完成 %d 处 → %s" % (done, dst))
    review=wm_restore.review_message(diagnostics)
    if review:
        log(review)
    return {"boxes": total_boxes, "done": done, "mask": int(np.count_nonzero(model.alpha)),
            "located": (x, y, w, h), "review": diagnostics}


def _cli():
    import argparse
    p = argparse.ArgumentParser(description="规则网格水印全自动去除")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--dx", type=int, default=512)
    p.add_argument("--dy", type=int, default=1024)
    p.add_argument("--drop", type=float, default=8.0)
    p.add_argument("--thr", type=float, default=None, help="掩膜阈值，默认自动")
    p.add_argument("--debug", default=None)
    p.add_argument("--tif", default=None, help="同时输出 GeoTIFF")
    a = p.parse_args()
    remove(a.src, a.dst, dx=a.dx, dy=a.dy, drop=a.drop, thr=a.thr, debug=a.debug, tif=a.tif)


if __name__ == "__main__":
    _cli()
