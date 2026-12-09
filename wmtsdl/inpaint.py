# -*- coding: utf-8 -*-
"""基于样本的图像修复（向量化块匹配 + 保护白色建筑顶棚 + 内存直通接口）。"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def _detect_blank_white(region):
    pure = (region >= 252).all(axis=2)
    if not pure.any():
        return np.zeros(region.shape[:2], dtype=bool)
    pad = np.pad(pure, 7, mode='edge')
    return sliding_window_view(pad, (15, 15)).all(axis=(-2, -1))


def _best_match(region, known, py, px, mask, patch, search, step=1, sample_ok=None):
    h, w = mask.shape
    r = patch // 2
    y0, y1 = py - r, py + r + 1
    x0, x1 = px - r, px + r + 1
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        return None
    tp = region[y0:y1, x0:x1]
    tk = known[y0:y1, x0:x1]
    if tk.sum() < 4:
        return None

    sy0 = max(r, py - search)
    sy1 = min(h - r, py + search + 1)
    sx0 = max(r, px - search)
    sx1 = min(w - r, px + search + 1)
    if sy1 - sy0 < 1 or sx1 - sx0 < 1:
        return None

    pools = [sample_ok, known] if sample_ok is not None else [known]
    reg_sub = region[sy0 - r:sy1 + r, sx0 - r:sx1 + r]
    win_reg = sliding_window_view(reg_sub, (patch, patch, 3))[::step, ::step, 0]
    tp_k = tp[tk]

    for pool in pools:
        pool_sub = pool[sy0 - r:sy1 + r, sx0 - r:sx1 + r]
        win_ok = sliding_window_view(pool_sub, (patch, patch))[::step, ::step]
        valid = win_ok.all(axis=(-2, -1))
        if not valid.any():
            continue
        cand = win_reg[valid][:, tk]
        diff = np.abs(cand - tp_k[None, :, :]).mean(axis=(1, 2))
        idx = int(np.argmin(diff))
        vy, vx = np.nonzero(valid)
        return float(diff[idx]), sy0 + int(vy[idx]) * step, sx0 + int(vx[idx]) * step
    return None


def fill_array(arr, mask, patch=9, search=64, pad=48, step=1, log=print, in_place=False):
    if not in_place:
        arr = arr.astype(np.float32, copy=True)
    H, W = arr.shape[:2]
    mask = mask.astype(bool)
    if mask.shape != (H, W):
        raise ValueError('mask 尺寸与图像不符')
    r = patch // 2
    total = int(mask.sum())
    if total == 0:
        return arr, {'filled': 0, 'rounds': 0}

    log('[修复] 待填 %d 像素，patch=%d，搜索半径 %d' % (total, patch, search))
    ys, xs = np.nonzero(mask)
    Y0, Y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    X0, X1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    region = arr[Y0:Y1, X0:X1].copy()
    rm = mask[Y0:Y1, X0:X1].copy()
    known = ~rm
    gh, gw = rm.shape
    sample_ok = known & (~_detect_blank_white(region))

    rounds = 0
    while rm.any():
        rounds += 1
        nb = np.zeros_like(rm)
        nb[1:, :] |= ~rm[:-1, :]
        nb[:-1, :] |= ~rm[1:, :]
        nb[:, 1:] |= ~rm[:, :-1]
        nb[:, :-1] |= ~rm[:, 1:]
        cand = rm & nb
        if not cand.any():
            break
        cy, cx = np.nonzero(cand)
        k_pad = np.pad(known.astype(np.int32), 1, mode='constant', constant_values=0)
        kn = (k_pad[cy, cx] + k_pad[cy, cx + 1] + k_pad[cy, cx + 2]
              + k_pad[cy + 1, cx] + k_pad[cy + 1, cx + 1] + k_pad[cy + 1, cx + 2]
              + k_pad[cy + 2, cx] + k_pad[cy + 2, cx + 1] + k_pad[cy + 2, cx + 2])
        i = int(np.argmax(kn))
        py, px = int(cy[i]), int(cx[i])

        best = _best_match(region, known, py, px, rm, patch, search, step, sample_ok=sample_ok)
        y0, y1 = py - r, py + r + 1
        x0, x1 = px - r, px + r + 1
        ty0, ty1 = max(0, y0), min(gh, y1)
        tx0, tx1 = max(0, x0), min(gw, x1)
        if ty1 <= ty0 or tx1 <= tx0:
            rm[py, px] = False
            known[py, px] = True
            continue
        sub_m = rm[ty0:ty1, tx0:tx1]
        if not sub_m.any():
            rm[ty0:ty1, tx0:tx1] = False
            continue
        if best is None:
            ya, yb = max(0, py - patch), min(gh, py + patch + 1)
            xa, xb = max(0, px - patch), min(gw, px + patch + 1)
            ka = sample_ok[ya:yb, xa:xb]
            if not ka.any():
                ka = known[ya:yb, xa:xb]
            if ka.sum() > 0:
                region[ty0:ty1, tx0:tx1][sub_m] = region[ya:yb, xa:xb][ka].mean(axis=0)
            known[ty0:ty1, tx0:tx1][sub_m] = True
            rm[ty0:ty1, tx0:tx1] = False
            continue
        _, yy, xx = best
        src_patch = region[yy - r + (ty0 - y0):yy - r + (ty1 - y0),
                           xx - r + (tx0 - x0):xx - r + (tx1 - x0)]
        region[ty0:ty1, tx0:tx1][sub_m] = src_patch[sub_m]
        known[ty0:ty1, tx0:tx1][sub_m] = True
        rm[ty0:ty1, tx0:tx1] = False
        if rounds % 200 == 0:
            log('[修复]   已填 %d 轮，剩余 %d 像素' % (rounds, int(rm.sum())))

    arr[Y0:Y1, X0:X1] = region
    return arr, {'filled': total, 'rounds': rounds}


def fill(src, dst, mask, patch=9, search=64, pad=48, step=1, log=print):
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert('RGB')
    arr = np.asarray(im, dtype=np.float32)
    mask = mask.astype(bool)
    if not mask.any():
        im.save(dst, quality=93, subsampling=0)
        return {'filled': 0}
    res_arr, info = fill_array(arr, mask, patch=patch, search=search, pad=pad, step=step, log=log)
    Image.fromarray(np.clip(res_arr, 0, 255).astype(np.uint8)).save(dst, quality=93, subsampling=0)
    log('[修复] 完成，%d 轮，输出 %s' % (info['rounds'], dst))
    return info
