"""自动匀色 v2：低纹理区整体拉平，高纹理区保持原样。

思路
----
分幅色块只在大片均匀区（海面、裸地、云影）显形 —— 那里没有地物纹理遮挡，
20 灰阶的色差一眼看出。城区、山林有密集纹理，色差被淹没，本来也不需要动。

而分幅块尺寸可达数公里，比任何局部窗口都大，所以"逐块校正"或"中值去台阶"都失效
（窗口内块占比过半，中位数被块本身主导）。

可行路径只剩一条：**在低纹理区把所有像素拉平到同一个色调统计**。
海面本来就该均匀，拉平不会失真；陆地区域用掩膜挡住，一点不动。

算法
----
1. ds 倍降采样，算局部标准差（纹理密度）
2. 低于阈值的像素标为"平坦区"
3. 平坦区内整体统计 mean/std 作为目标
4. 平坦区内按 bs 分块，每块配平到该目标（块内只统计平坦像素）
5. gain/offset 双线性上采样，平坦区外强制为恒等（1 / 0），自然过渡

用法
----
    from wmtsdl import autobalance
    autobalance.flat_balance("in.jpg", "out.jpg", flat_pct=25, bs=64, strength=0.9)
"""

import os

import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

Image.MAX_IMAGE_PIXELS = None


def _texture(g, win=5):
    pad = np.pad(g, win // 2, mode="edge")
    w = sliding_window_view(pad, (win, win))
    return w.std(axis=(-1, -2))


def flat_balance(src, dst, ds=16, flat_pct=25.0, bs=64,
                 strength=0.9, log=print):
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert("RGB")
    W, H = im.size
    cw, ch = max(16, W // ds), max(16, H // ds)

    c_rgb = np.asarray(im.resize((cw, ch), Image.BOX), dtype=np.float32)
    c_g = c_rgb.mean(axis=2)
    sd = _texture(c_g, 5)
    thr = np.percentile(sd, flat_pct)
    flat = sd <= thr
    log("[匀色] 粗图 %dx%d  平坦区阈值 std<=%.2f  占比 %.1f%%"
        % (cw, ch, thr, 100 * flat.mean()))
    if flat.mean() < 0.03:
        log("[匀色] 平坦区太少，跳过")
        im.save(dst, quality=93, subsampling=0)
        return {"changed": False, "flat": 0.0}

    px = c_rgb.reshape(-1, 3)
    fm = flat.ravel()
    tgt_m = px[fm].mean(axis=0)
    tgt_s = px[fm].std(axis=0)
    log("[匀色] 平坦区目标 均值 %s 标准差 %s" % (np.round(tgt_m, 1), np.round(tgt_s, 1)))

    # 平坦区内分块配平
    gain = np.ones((ch, cw, 3), dtype=np.float32)
    offs = np.zeros((ch, cw, 3), dtype=np.float32)
    nb = 0
    for j in range(0, ch, bs):
        for i in range(0, cw, bs):
            msk = flat[j:j + bs, i:i + bs]
            if msk.sum() < max(16, (bs * bs) // 8):
                continue
            seg = c_rgb[j:j + bs, i:i + bs][msk]
            m = seg.mean(axis=0)
            s = seg.std(axis=0)
            g = np.clip(tgt_s / np.maximum(s, 2.0), 0.75, 1.35)
            g = 1.0 + (g - 1.0) * strength
            o = (tgt_m - g * m) * strength if strength < 1 else (tgt_m - g * m)
            gain[j:j + bs, i:i + bs] = g
            offs[j:j + bs, i:i + bs] = tgt_m - g * m
            nb += 1
    log("[匀色] 参与配平的块 %d 个  增益 %.3f~%.3f"
        % (nb, float(gain.min()), float(gain.max())))

    # 平坦区外强制恒等，避免改陆地
    outside = ~flat
    gain[outside] = 1.0
    offs[outside] = 0.0

    G = np.zeros((H, W, 3), dtype=np.float32)
    O = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        G[:, :, c] = np.asarray(Image.fromarray(gain[:, :, c]).resize((W, H), Image.BILINEAR),
                                dtype=np.float32)
        O[:, :, c] = np.asarray(Image.fromarray(offs[:, :, c]).resize((W, H), Image.BILINEAR),
                                dtype=np.float32)

    a = np.asarray(im, dtype=np.float32)
    out = np.clip(a * G + O, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(dst, quality=93, subsampling=0)
    log("[匀色] 输出 %s" % dst)
    return {"changed": True, "flat": float(flat.mean()), "blocks": nb,
            "gain": (float(gain.min()), float(gain.max()))}
