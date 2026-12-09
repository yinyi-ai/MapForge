# -*- coding: utf-8 -*-
"""规则网格半透明水印：全自动检测与去除（支持多核并行 + 流式分带模式）。"""

import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageFilter

from . import inpaint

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


def locate(folded, drop=8.0, box_size=(120, 110)):
    H, W = folded.shape
    hot = folded > drop
    if not hot.any():
        hot = folded > np.percentile(folded, 99.5)
    ys, xs = np.nonzero(hot)
    bx0 = int(xs.min())
    by0 = int(ys.min())
    w, h = box_size
    x = max(0, min(W - w, bx0 - 10))
    y = max(0, min(H - h, by0 - 12))
    return x, y, w, h, (bx0, by0, len(xs))


def grid_boxes(x0, y0, w, h, W, H, dx=512, dy=1024, parity=0):
    out = []
    m = 0
    while y0 + m * dy < H:
        k = 0
        while x0 + k * dx < W:
            if (k + m) % 2 == parity:
                x, y = x0 + k * dx, y0 + m * dy
                if x >= 0 and y >= 0:
                    out.append((x, y))
            k += 1
        m += 1
    return out


def parity_score(th, x0, y0, w, h, dx, dy, W, H, parity):
    acc = np.zeros((h, w), np.float32)
    n = 0
    m = 0
    while y0 + m * dy < H:
        k = 0
        while x0 + k * dx < W:
            if (k + m) % 2 == parity:
                x, y = x0 + k * dx, y0 + m * dy
                if x >= 0 and y >= 0 and x + w <= W and y + h <= H:
                    acc += th[y:y + h, x:x + w]
                    n += 1
            k += 1
        m += 1
    if n < 6:
        return None
    return float(np.percentile(acc / n, 99.9))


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


def _mask_from_avg(avg, thr=None, grow=1):
    if thr is None:
        bg = float(np.median(avg))
        top = float(np.percentile(avg, 99.9))
        if top - bg < 1.0:
            return np.zeros(avg.shape, bool)
        m = _hyst(avg, bg + 0.05 * (top - bg), bg + 0.35 * (top - bg))
    else:
        m = avg > thr
    return _dilate(m, grow)


def build_mask(th, boxes, w, h, thr=None, grow=1):
    acc = np.zeros((h, w), np.float32)
    n = 0
    H, W = th.shape
    for x, y in boxes:
        if x < 0 or y < 0 or x + w > W or y + h > H:
            continue
        acc += th[y:y + h, x:x + w]
        n += 1
    avg = acc / max(1, n)
    return _mask_from_avg(avg, thr=thr, grow=grow), avg, n


def select_parity_and_mask(acc0, n0, acc1, n1, w, h, thr=None, grow=1, log=print):
    """由奇偶两套累计顶帽选出真水印相位并生成笔画掩膜（供流式模式复用）。"""
    sc = [
        float(np.percentile(acc0 / n0, 99.9)) if n0 >= 6 else None,
        float(np.percentile(acc1 / n1, 99.9)) if n1 >= 6 else None,
    ]
    valid = [s for s in sc if s is not None]
    if not valid:
        raise RuntimeError("影像太小，不足 6 个水印周期，无法可靠检测，已跳过。")
    best = int(np.argmax([s if s is not None else -1 for s in sc]))
    weak = sc[1 - best] if sc[1 - best] is not None else 0.0
    strong = sc[best]
    log("[水印] 相位 parity=%d，信号 %.1f（对侧 %.1f）" % (best, strong, weak))
    if strong < 15.0 or strong < weak * 2.0:
        raise RuntimeError("未检测到可靠水印（信号 %.1f，对侧 %.1f），已跳过。" % (strong, weak))

    avg = (acc0 / n0) if best == 0 else (acc1 / n1)
    n_cnt = n0 if best == 0 else n1
    mask = _mask_from_avg(avg, thr=thr, grow=grow)
    cover = float(mask.sum()) / float(w * h)
    core = float(avg[mask].mean()) if mask.any() else 0.0
    bg = float(np.median(avg))
    log("[水印] 样本 %d 处，掩膜 %d 像素（占框 %.0f%%），笔画对比 %.2f" % (n_cnt, int(mask.sum()), cover * 100, core - bg))
    if not mask.any() or cover > 0.45 or core - bg < 2.0:
        raise RuntimeError("水印掩膜不可靠（占框 %.0f%%、对比 %.2f），已跳过。" % (cover * 100, core - bg))
    return best, mask


def _repair_tasks(arr, tasks, w, h, mask, patch, search, step, pad, workers=None, cancel=None, on_done=None):
    """并行修补一组互不重叠的水印框 tasks: [(X, Y, ya, yb, xa, xb), ...]"""
    lock = threading.Lock()
    done = 0

    def one(item):
        if cancel is not None and cancel.is_set():
            return False
        X, Y, ya, yb, xa, xb = item
        m = np.zeros((yb - ya, xb - xa), dtype=bool)
        sy0, sx0 = Y - ya, X - xa
        mh = min(h, (yb - ya) - sy0)
        mw = min(w, (xb - xa) - sx0)
        if mh <= 0 or mw <= 0:
            return False
        m[sy0:sy0 + mh, sx0:sx0 + mw] = mask[:mh, :mw]
        sub = arr[ya:yb, xa:xb].copy()
        inpaint.fill_array(sub, m, patch=patch, search=search, step=step, pad=pad, log=lambda _: None, in_place=True)
        with lock:
            arr[ya:yb, xa:xb] = sub
        return True

    n_workers = workers or min(8, max(2, (os.cpu_count() or 4)))
    if n_workers <= 1 or len(tasks) <= 2:
        for idx, it in enumerate(tasks, 1):
            if cancel is not None and cancel.is_set():
                return done, True
            if one(it):
                done += 1
            if on_done:
                on_done(idx)
        return done, False

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(one, it) for it in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            if cancel is not None and cancel.is_set():
                for f in futs:
                    f.cancel()
                return done, True
            if fut.result():
                done += 1
            if on_done:
                on_done(idx)
    return done, False


def repair_band(arr_band, band_y0, ext0, x, y, w, h, W, H, dx, dy, parity, mask,
                patch=9, search=48, step=2, pad=28, workers=None, cancel=None):
    """对单个 1024px 高度的条带缓冲区并行修补当前排所有水印。"""
    m_row = band_y0 // dy
    Y = band_y0 + y
    if Y >= H:
        return 0, False
    ctx = max(pad, 24)
    bh = arr_band.shape[0]
    tasks = []
    k = 0
    while x + k * dx < W:
        if (k + m_row) % 2 == parity:
            X = x + k * dx
            xa, ya_img = max(0, X - ctx), max(ext0, Y - ctx)
            xb, yb_img = min(W, X + w + ctx), min(ext0 + bh, Y + h + ctx)
            if xb - xa >= 40 and yb_img - ya_img >= 40:
                tasks.append((X, Y - ext0, ya_img - ext0, yb_img - ext0, xa, xb))
        k += 1
    if not tasks:
        return 0, False
    n_w = 1 if (dx * 2 <= w + 2 * ctx + 4) else workers
    return _repair_tasks(arr_band, tasks, w, h, mask, patch, search, step, pad, workers=n_w, cancel=cancel)


def remove(src, dst, dx=512, dy=1024, drop=8.0, thr=None, grow=1,
           patch=9, search=48, step=2, pad=28, tmp=None, log=print,
           debug=None, tif=None, progress=None, cancel=None, workers=None):
    """端到端全自动去水印（多核并行，纯内存修补）。"""
    im = Image.open(src).convert("RGB")
    W, H = im.size
    th = tophat(im.convert("L"))

    fd = fold(th, dx, dy)
    x, y, w, h, info = locate(fd, drop)
    log("[水印] 自动定位 (%d,%d) 尺寸 %dx%d，热像素 %d，中心 %s" % (x, y, w, h, info[2], info[:2]))
    if debug:
        os.makedirs(debug, exist_ok=True)
        Image.fromarray(np.clip(fd * 8, 0, 255).astype(np.uint8)).save(os.path.join(debug, "folded.png"))

    sc = [parity_score(th, x, y, w, h, dx, dy, W, H, p) for p in (0, 1)]
    valid = [s for s in sc if s is not None]
    if not valid:
        raise RuntimeError("影像太小，不足 6 个水印周期，无法可靠检测，已跳过。")
    best = int(np.argmax([s if s is not None else -1 for s in sc]))
    weak = sc[1 - best] if sc[1 - best] is not None else 0.0
    strong = sc[best]
    log("[水印] 相位 parity=%d，信号 %.1f（对侧 %.1f）" % (best, strong, weak))
    if strong < 15.0 or strong < weak * 2.0:
        raise RuntimeError("未检测到可靠水印（信号 %.1f，对侧 %.1f），已跳过。" % (strong, weak))

    boxes = grid_boxes(x, y, w, h, W, H, dx, dy, best)
    mask, avg, n = build_mask(th, boxes, w, h, thr, grow)

    cover = float(mask.sum()) / float(w * h)
    core = float(avg[mask].mean()) if mask.any() else 0.0
    bg = float(np.median(avg))
    log("[水印] 网格 %d 处，完整 %d 处，掩膜 %d 像素（占框 %.0f%%），笔画对比 %.2f" %
        (len(boxes), n, int(mask.sum()), cover * 100, core - bg))
    if not mask.any() or cover > 0.45 or core - bg < 2.0:
        raise RuntimeError("水印掩膜不可靠（占框 %.0f%%、对比 %.2f），已跳过。" % (cover * 100, core - bg))

    arr = np.asarray(im, dtype=np.float32).copy()
    ctx = max(pad, 24)
    tasks = []
    for X, Y in boxes:
        xa, ya = max(0, X - ctx), max(0, Y - ctx)
        xb, yb = min(W, X + w + ctx), min(H, Y + h + ctx)
        if xb - xa >= 40 and yb - ya >= 40:
            tasks.append((X, Y, ya, yb, xa, xb))

    total_boxes = len(tasks)
    n_w = 1 if (dx <= w + 2 * ctx + 4 or dy <= h + 2 * ctx + 4) else workers

    def _on_done(idx):
        if progress:
            progress(idx, total_boxes)
        if idx % 25 == 0:
            log("[水印] %d/%d" % (idx, total_boxes))

    done, cancelled = _repair_tasks(arr, tasks, w, h, mask, patch, search, step, pad,
                                    workers=n_w, cancel=cancel, on_done=_on_done)
    if cancelled:
        log("[水印] 已取消（%d/%d）" % (done, total_boxes))
        return {"boxes": total_boxes, "done": done, "cancelled": True}

    out_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    out_im.save(dst, quality=93, subsampling=0)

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
    return {"boxes": total_boxes, "done": done, "mask": int(mask.sum()), "located": (x, y, w, h)}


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
