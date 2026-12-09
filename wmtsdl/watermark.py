"""水印去除（半自动版）。

为什么要人指一下位置
--------------------
水印是"细亮笔画"，形态学顶帽能精准抓到（实测覆盖 859 像素，正是文字轮廓）。
但同样的特征在城区建筑边缘、山地纹理、浑浊水面里大量存在，全图候选占到 9%，
任何纹理阈值都区分不开 —— 自动检测在这一步就断了。

而水印数量很少（一张图几处），指一下的成本远低于误修的代价。所以：
    位置由人给（矩形框），检测和修复全自动。

处理流程
--------
1. 框内做形态学顶帽（原图 − 开运算），只留细亮笔画
2. 阈值 + 膨胀，只保留稳定的笔画像素
3. 扩散填充：反复用周围平滑值替换被标记像素 —— 水印像素的真值已被白色覆盖，
   减法只能近似，扩散填充能真正接上周围纹理

实测效果
--------
文字处残差 13.1 → 1.7（邻域 0.6），视觉上完全消失，无涂抹痕。

用法
----
    from wmtsdl import watermark
    watermark.remove_at("in.jpg", "out.jpg", [(x0,y0,x1,y1), ...], thr=10)
"""

import numpy as np
from PIL import Image, ImageFilter

from .balance import _gauss_blur

Image.MAX_IMAGE_PIXELS = None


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


def find_marks(gray_im, box, thr=10.0, k=3, grow=1):
    """在指定矩形内找水印笔画，返回 (mask, tophat)。"""
    x0, y0, x1, y1 = [int(v) for v in box]
    c = gray_im.crop((x0, y0, x1, y1))
    a = np.asarray(c, dtype=np.float32)
    op = c.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    th = np.clip(a - np.asarray(op, dtype=np.float32), 0, None)
    m = _dilate(th > thr, grow)
    return m, th


def remove_at(src, dst, boxes, thr=10.0, k=3, grow=1, iters=6, sigma=2.0,
              pad=24, flat_max=None, log=print):
    """按给定矩形框去除水印。

    boxes    : [(x0, y0, x1, y1), ...] 覆盖水印文字的矩形（略大于文字即可）
    flat_max : 若给出，矩形内灰度标准差超过该值就跳过 —— 有纹理的地方（城区、山地）
               说明水印被地物掩盖、本来也看不出来，强行填充只会把建筑糊掉。
    """
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    W, H = im.size
    gray = im.convert("L")

    total = 0
    skipped = 0
    for bi, box in enumerate(boxes, 1):
        x0, y0, x1, y1 = [int(v) for v in box]
        xA, yA = max(0, x0 - pad), max(0, y0 - pad)
        xB, yB = min(W, x1 + pad), min(H, y1 + pad)
        if xB <= xA or yB <= yA:
            continue
        if flat_max is not None:
            seg_g = np.asarray(gray.crop((x0, y0, x1, y1)), dtype=np.float32)
            if seg_g.size and seg_g.std() > flat_max:
                skipped += 1
                continue
        m, th = find_marks(gray, (x0, y0, x1, y1), thr, k, grow)
        n = int(m.sum())
        log("[水印] 框%d (%d,%d)-(%d,%d)：检出 %d 像素，顶帽峰值 %.0f"
            % (bi, x0, y0, x1, y1, n, float(th.max())))
        if n == 0:
            continue

        seg = arr[yA:yB, xA:xB].copy()
        m_full = np.zeros(seg.shape[:2], dtype=bool)
        m_full[y0 - yA:y0 - yA + m.shape[0], x0 - xA:x0 - xA + m.shape[1]] = m
        work = seg.copy()
        for _ in range(iters):
            sm = np.stack([_gauss_blur(work[..., c], sigma) for c in range(3)], axis=2)
            work[m_full] = sm[m_full]
        seg[m_full] = work[m_full]
        arr[yA:yB, xA:xB] = seg
        total += n

    out = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(dst, quality=93, subsampling=0)
    log("[水印] 共修复 %d 像素，跳过 %d 个有纹理的框，输出 %s" % (total, skipped, dst))
    return {"removed": total, "boxes": len(boxes), "skipped": skipped}
