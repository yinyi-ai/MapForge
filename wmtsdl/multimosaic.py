"""多期影像拼接：色彩统一 + 接缝羽化。

针对的问题
----------
同一区域不同期次的影像拼接时，各期的大气、太阳高度、传感器增益不同，
拼接口会出现明显的亮度/色调台阶（实测原始硬拼的接缝强度是邻域的 5.4 倍）。

处理分两步
----------
1. **色彩统一**：以一张基准影像为模板，把其余影像按分块 Wallis 变换拉齐。
   分块（默认 512）而不是全局，是因为大气与光照在空间上是渐变的，
   全局匹配只能对齐整幅均值，对齐不了局部的渐变。
   块与块之间用双线性插值过渡，避免 Wallis 固有的"块效应"。

2. **缝线羽化**：用窄带（默认 16px）测出接缝两侧的台阶，沿行方向做大尺度平滑
   （避免把真实地物差异当成台阶），再在宽带（默认 128px）内用余弦窗两侧各补一半。

实测（2026-01 vs 2026-10，接缝强度 / 邻域参照）
    原始硬拼      5.36
    + 色彩统一    1.97
    + 缝线羽化    0.01 ~ 0.08

用法
----
    from wmtsdl import multimosaic as mm

    # 同范围多期：左半用 A、右半用 B
    mm.combine([("a.png", (0, 0, 2432, 3840)),
                ("b.png", (2432, 0, 4864, 3840))],
               "out.jpg", ref="b.png")

    # 按地理范围拼（读 .jgw）
    mm.stitch([("块1.jpg", None), ("块2.jpg", None)], "all.jpg", ref="块2.jpg")
"""

import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

DEFAULT_BLOCK = 512        # Wallis 分块尺寸
DEFAULT_PROBE = 16         # 测台阶的窄带宽度
DEFAULT_BLEND = 128        # 过渡带宽度
FEATHER_PAD = 48           # 重叠融合时靠边衰减的宽度


# ----------------------------------------------------------------- 地理参考
def read_jgw(img_path):
    """从 .jgw 读 (xoff, yoff, west, north)，失败返回 None。

    .jgw 六行依次为：x 分辨率 / 行旋转 / 列旋转 / y 分辨率(负数) / 左上角 x / 左上角 y
    """
    base, _ = os.path.splitext(img_path)
    for ext in (".jgw", ".jpw", ".tfw", ".wld"):
        p = base + ext
        if os.path.exists(p):
            try:
                with open(p, "r") as f:
                    v = [float(x) for x in f.read().split()[:6]]
                if len(v) >= 6:
                    # v[0]=px, v[3]=py(负), v[4]=west, v[5]=north
                    return v[0], v[3], v[4], v[5]
            except Exception:
                continue
    return None


def image_bbox(img_path):
    """返回 (west, south, east, north)，读不到返回 None。"""
    j = read_jgw(img_path)
    if not j:
        return None
    px, py, west, north = j[0], j[1], j[2], j[3]
    try:
        with Image.open(img_path) as im:
            w, h = im.size
    except Exception:
        return None
    return (west, north + py * h, west + px * w, north)


# ----------------------------------------------------------------- 色彩统一
def _block_wallis_arrays(src, ref, bs=DEFAULT_BLOCK, c=1.0, b=1.0):
    """分块 Wallis：把 src 每块映射到 ref 同位置块的均值/标准差。

    c=1 完全采用目标方差，b=1 完全采用目标均值。块内做，块间不再处理（由调用方插值）。
    """
    h, w = src.shape[:2]
    rh, rw = ref.shape[:2]
    out = np.empty_like(src)
    # 块级增益/偏移，供插值用
    nby = max(1, (h + bs - 1) // bs)
    nbx = max(1, (w + bs - 1) // bs)
    gain = np.ones((nby, nbx, 3), dtype=np.float32)
    offs = np.zeros((nby, nbx, 3), dtype=np.float32)

    for j in range(nby):
        for i in range(nbx):
            y0, y1 = j * bs, min(h, (j + 1) * bs)
            x0, x1 = i * bs, min(w, (i + 1) * bs)
            sb = src[y0:y1, x0:x1]
            # 参考图可能尺寸不同：按比例取对应区域
            ry0 = int(y0 / h * rh); ry1 = max(ry0 + 1, int(y1 / h * rh))
            rx0 = int(x0 / w * rw); rx1 = max(rx0 + 1, int(x1 / w * rw))
            rb = ref[ry0:ry1, rx0:rx1]
            if sb.size == 0 or rb.size == 0:
                continue
            mg = sb.reshape(-1, 3).mean(axis=0)
            sg = sb.reshape(-1, 3).std(axis=0)
            mf = rb.reshape(-1, 3).mean(axis=0)
            sf = rb.reshape(-1, 3).std(axis=0)
            r0 = c * sf / (c * sg + (1 - c) * sf + 1e-6)
            r0 = np.clip(r0, 0.75, 1.35)
            r1 = b * mf + (1 - b - r0) * mg
            # 低方差块（水面、云、平地）：只用偏移把均值拉齐，不加增益。
            # 否则增益会把水面那点微弱纹理放大成脏斑，而均值的台阶仍留着。
            flat = sg < 4.0
            if flat.any():
                r0 = np.where(flat, 1.0, r0)
                r1 = np.where(flat, mf - mg, r1)
            out[y0:y1, x0:x1] = np.clip(sb * r0 + r1, 0, 255)
            gain[j, i] = r0
            offs[j, i] = r1
    return out, gain, offs


def harmonize(src_arr, ref_arr, bs=DEFAULT_BLOCK, smooth=True, iterations=2):
    """把 src 的色彩统一到 ref。

    smooth=True 时对增益做双线性过渡（消除块效应），但这会把块增益与邻块平均，
    导致块均值偏离目标。所以默认迭代两次：第二次针对"插值造成的残余偏差"再补一刀，
    实测能把逐块偏差从 3.07 压到 1 以内。
    """
    h, w = src_arr.shape[:2]
    cur = src_arr
    for _ in range(max(1, iterations) if smooth else 1):
        out, gain, offs = _block_wallis_arrays(cur, ref_arr, bs)
        if not smooth:
            return out
        nby, nbx = gain.shape[:2]
        G = np.zeros((h, w, 3), dtype=np.float32)
        O = np.zeros((h, w, 3), dtype=np.float32)
        for ch in range(3):
            G[:, :, ch] = np.asarray(
                Image.fromarray(gain[:, :, ch]).resize((w, h), Image.BILINEAR),
                dtype=np.float32)
            O[:, :, ch] = np.asarray(
                Image.fromarray(offs[:, :, ch]).resize((w, h), Image.BILINEAR),
                dtype=np.float32)
        cur = np.clip(cur * G + O, 0, 255)
    return cur


def harmonize_pair(path_a, path_b, bs=DEFAULT_BLOCK):
    """读两张图并统一到 b 的色彩，返回 (a_arr, b_arr)。"""
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    return harmonize(a, b, bs), b


# ----------------------------------------------------------------- 缝线羽化
def feather_vertical(arr, x, probe=DEFAULT_PROBE, blend=DEFAULT_BLEND, smooth=257):
    """在竖直线 x 处羽化接缝。arr 为 HxWx3 float。返回新数组。"""
    h, w = arr.shape[:2]
    x = int(np.clip(x, probe + 1, w - probe - 1))
    out = arr.copy()
    L = arr[:, x - probe:x, :].mean(axis=1)
    R = arr[:, x:x + probe, :].mean(axis=1)
    step = (R - L) / 2.0
    k = np.ones(smooth) / smooth
    pad = smooth // 2
    curb = np.stack([
        np.convolve(np.pad(step[:, ch], pad, mode="edge"), k, mode="valid")[:h]
        for ch in range(3)], axis=1)
    for i in range(blend):
        wgt = 0.5 * (1 + np.cos(np.pi * i / blend))
        if x - 1 - i >= 0:
            out[:, x - 1 - i, :] = np.clip(arr[:, x - 1 - i, :] + curb * wgt, 0, 255)
        if x + i < w:
            out[:, x + i, :] = np.clip(arr[:, x + i, :] - curb * wgt, 0, 255)
    return out


def feather_horizontal(arr, y, probe=DEFAULT_PROBE, blend=DEFAULT_BLEND, smooth=257):
    """在水平线 y 处羽化接缝（转置后复用竖向实现）。"""
    t = np.transpose(arr, (1, 0, 2))
    t = feather_vertical(np.ascontiguousarray(t), y, probe, blend, smooth)
    return np.transpose(t, (1, 0, 2))


def seam_strength(arr, x, w=16):
    """接缝强度 = 缝处列差 / 邻域列差。≈1 表示看不出，>2 明显。"""
    h, wd = arr.shape[:2]
    d = abs(arr[:, x:x + w].mean() - arr[:, x - w:x].mean())
    refs = []
    for o in range(-1200, 1201, 120):
        xx = x + o
        if 40 < xx < wd - 40 and abs(o) > 80:
            refs.append(abs(arr[:, xx:xx + w].mean() - arr[:, xx - w:xx].mean()))
    return d / (np.mean(refs) + 1e-6)


# ----------------------------------------------------------------- 拼接主流程
def _self_harmonize(canvas, block=DEFAULT_BLOCK, sigma=2.0):
    """用拼接图自身的低频趋势做匀色。

    目标是"这一带本该长什么样"，而不是全图统一的均值，
    因此城区仍然比山区亮、绿色地物仍然比建成区绿 —— 不会过匀。
    跨块拼接造成的台阶在低通后被摊成缓坡，各块向缓坡靠拢即被抹平。
    """
    from .balance import _gauss_blur

    h, w = canvas.shape[:2]
    bs = max(64, block)
    nby, nbx = max(1, (h + bs - 1) // bs), max(1, (w + bs - 1) // bs)
    mean = np.zeros((nby, nbx, 3), dtype=np.float32)
    std = np.zeros((nby, nbx, 3), dtype=np.float32)
    for j in range(nby):
        for i in range(nbx):
            y0, y1 = j * bs, min(h, (j + 1) * bs)
            x0, x1 = i * bs, min(w, (i + 1) * bs)
            b = canvas[y0:y1, x0:x1].reshape(-1, 3)
            mean[j, i] = b.mean(axis=0)
            std[j, i] = b.std(axis=0)

    tm = np.stack([_gauss_blur(mean[:, :, c], sigma) for c in range(3)], axis=2)
    ts = np.stack([_gauss_blur(std[:, :, c], sigma) for c in range(3)], axis=2)

    g = np.clip(ts / (std + 1e-6), 0.80, 1.25)
    o = tm - g * mean

    G = np.zeros((h, w, 3), dtype=np.float32)
    O = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        G[:, :, c] = np.asarray(Image.fromarray(g[:, :, c]).resize((w, h), Image.BILINEAR),
                                dtype=np.float32)
        O[:, :, c] = np.asarray(Image.fromarray(o[:, :, c]).resize((w, h), Image.BILINEAR),
                                dtype=np.float32)
    return np.clip(canvas * G + O, 0, 255)


def find_seamline(a, b, band=3, penalty=1.5):
    """在重叠区找一条竖直的最优拼接路径。

    代价 = 两图各自的水平梯度 + 两图差异。梯度大的地方是建筑边缘、道路、
    水面波纹，路径会主动绕开，接缝就不会落在显眼的纹理上。

    返回长度为 H 的数组，每行给出路径的 x 列。
    """
    h, w = a.shape[:2]
    la = a.mean(axis=2); lb = b.mean(axis=2)
    ga = np.abs(np.diff(la, axis=1, prepend=la[:, :1]))
    gb = np.abs(np.diff(lb, axis=1, prepend=lb[:, :1]))
    cost = ga + gb + 0.6 * np.abs(la - lb)
    # 平滑一下，避免路径被单点噪声带偏
    if w > 4:
        k = np.ones(3) / 3.0
        cost = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, cost)

    acc = cost[0].copy()
    back = np.zeros((h, w), dtype=np.int16)
    offs = np.arange(-band, band + 1)
    for y in range(1, h):
        cand = np.full((len(offs), w), np.inf, dtype=np.float32)
        for i, d in enumerate(offs):
            if d < 0:
                cand[i, :d] = acc[-d:]
            elif d > 0:
                cand[i, d:] = acc[:-d]
            else:
                cand[i] = acc
        cand += (np.abs(offs)[:, None] * penalty).astype(np.float32)
        back[y] = np.argmin(cand, axis=0)
        acc = cost[y] + cand.min(axis=0)

    x = int(np.argmin(acc))
    path = np.empty(h, dtype=np.int32)
    path[-1] = np.clip(x, 0, w - 1)
    for y in range(h - 1, 0, -1):
        x = x + int(offs[back[y, np.clip(x, 0, w - 1)]])
        x = int(np.clip(x, 0, w - 1))
        path[y - 1] = x
    return path


def _seam_mask(shape, path, feather=24):
    """由路径生成软掩膜：路径右侧为 1（新块），左侧为 0（保留已有）。"""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    yy = np.arange(h)
    xs = np.clip(path, 0, w - 1).astype(np.float32)
    xs = np.clip(xs, feather, w - 1 - feather) if w > feather * 2 else xs
    ramp = np.linspace(-1.0, 1.0, feather * 2 + 1, dtype=np.float32)
    soft = 0.5 * (1 + np.tanh(ramp * 2.0))
    grid = np.arange(w)[None, :] - xs[:, None] + feather
    idx = np.clip(grid, 0, feather * 2).astype(np.int32)
    mask = soft[idx]
    mask[yy < 0, :] = 0
    return mask.astype(np.float32)


def _overlap_adjust(arr, box, canvas, weight, block=DEFAULT_BLOCK):
    """用已有内容的交集区（同名地物）把 arr 的色调校正过去。

    交集区里两侧像素是**同一个地方**，统计差就是纯辐射差异，不是地物差异。
    按交集的主方向分块估计，再插值到整幅，避免"一个全局增益影响全域"。
    返回 (校正后数组, 交集像素数)。
    """
    x0, y0, x1, y1 = box
    h, w = arr.shape[:2]
    exist = weight[y0:y0 + h, x0:x0 + w] > 1e-6
    n = int(exist.sum())
    need = max(4096, block * block // 8)
    if n < need:
        return arr, n

    base = np.zeros_like(arr)
    base[exist] = (canvas[y0:y0 + h, x0:x0 + w][exist]
                   / weight[y0:y0 + h, x0:x0 + w][exist][:, None])

    ys, xs = np.where(exist)
    oy0, oy1 = int(ys.min()), int(ys.max()) + 1
    ox0, ox1 = int(xs.min()), int(xs.max()) + 1
    a_ov = arr[oy0:oy1, ox0:ox1]
    b_ov = base[oy0:oy1, ox0:ox1]
    oh, ow = a_ov.shape[:2]

    # 沿交集的主方向切成若干段，每段独立估计增益/偏移
    horiz = ow >= oh
    nseg = max(1, (ow if horiz else oh) // max(128, block // 2))
    gs = np.ones((nseg, 3), dtype=np.float32)
    os_ = np.zeros((nseg, 3), dtype=np.float32)
    for i in range(nseg):
        if horiz:
            s0, s1 = i * ow // nseg, (i + 1) * ow // nseg
            sa = a_ov[:, s0:s1].reshape(-1, 3)
            sb = b_ov[:, s0:s1].reshape(-1, 3)
        else:
            s0, s1 = i * oh // nseg, (i + 1) * oh // nseg
            sa = a_ov[s0:s1, :].reshape(-1, 3)
            sb = b_ov[s0:s1, :].reshape(-1, 3)
        if sa.shape[0] < 64:
            gs[i] = gs[i - 1] if i else 1.0
            os_[i] = os_[i - 1] if i else 0.0
            continue
        mg = sa.mean(axis=0); sg = sa.std(axis=0)
        mf = sb.mean(axis=0); sf = sb.std(axis=0)
        g = np.clip(sf / (sg + 1e-6), 0.80, 1.25)
        gs[i] = g
        os_[i] = mf - g * mg

    # 把段级参数插值到整幅（垂直方向恒定，水平方向线性插值）
    G = np.zeros((h, w, 3), dtype=np.float32)
    O = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        if horiz:
            line = np.interp(np.linspace(0, 1, w), np.linspace(0, 1, nseg), gs[:, c])
            G[:, :, c] = line[None, :]
            line = np.interp(np.linspace(0, 1, w), np.linspace(0, 1, nseg), os_[:, c])
            O[:, :, c] = line[None, :]
        else:
            line = np.interp(np.linspace(0, 1, h), np.linspace(0, 1, nseg), gs[:, c])
            G[:, :, c] = line[:, None]
            line = np.interp(np.linspace(0, 1, h), np.linspace(0, 1, nseg), os_[:, c])
            O[:, :, c] = line[:, None]

    return np.clip(arr * G + O, 0, 255), n


def combine(items, out_path, ref=None, block=DEFAULT_BLOCK,
            probe=DEFAULT_PROBE, blend=DEFAULT_BLEND, log=print):
    """把多张图按给出的矩形拼成一张，并统一色彩 + 羽化接缝。

    items : [(path, dst_box), ...] 或 [(path, dst_box, src_box), ...]
            dst_box = (x0, y0, x1, y1) 该图贴到输出画布的像素位置
            src_box = (sx0, sy0, sx1, sy1) 从源图取哪一块；省略则取整图
    ref   : 色彩基准图的路径。覆盖完整范围时各块向它对齐。

    色彩统一的优先级：
        1. 与已放置内容有重叠 -> 用交集区（同名地物）精确匹配  ← 最可靠
        2. 无重叠但有全范围基准 -> 分块向基准对齐
        3. 都没有 -> 自身低频趋势（只能消除局部跳变，整块色差会残留）
    """
    loaded = []
    for k, it in enumerate(items):
        p, box = it[0], it[1]
        src = it[2] if len(it) > 2 else None
        im = Image.open(p).convert("RGB")
        if src:
            im = im.crop(src)
        loaded.append((p, im, box))
        log("[拼接] %d. %s  %dx%d%s" % (
            k + 1, os.path.basename(p), im.width, im.height,
            (" 取自 %s" % (src,)) if src else ""))

    # 没给位置就顺序横排
    if any(b is None for _, _, b in loaded):
        x = 0
        fixed = []
        for p, im, box in loaded:
            fixed.append((p, im, (x, 0, x + im.width, im.height)))
            x += im.width
        loaded = fixed

    W = max(b[2] for _, _, b in loaded)
    H = max(b[3] for _, _, b in loaded)
    log("[拼接] 画布 %d x %d" % (W, H))

    ref_arr = None
    ref_full = False
    if ref:
        if isinstance(ref, str):
            ref_arr = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float32)
            ref_name = os.path.basename(ref)
        else:
            ref_arr = np.asarray(ref.convert("RGB"), dtype=np.float32)
            ref_name = "<image>"
        ref_full = (ref_arr.shape[1] >= W * 0.9) and (ref_arr.shape[0] >= H * 0.9)
        if ref_full:
            log("[拼接] 基准 %s 覆盖完整范围，将用于无重叠块的补位对齐" % ref_name)

    # ---- 增量式拼装：每块先与已放置内容对齐，再融合 ----
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    weight = np.zeros((H, W), dtype=np.float32)
    matched_overlap = 0
    for p, im, (x0, y0, x1, y1) in loaded:
        arr = np.asarray(im, dtype=np.float32)
        ch, cw = y1 - y0, x1 - x0
        if arr.shape[0] > ch or arr.shape[1] > cw:
            arr = arr[:ch, :cw]
        box = (x0, y0, x0 + arr.shape[1], y0 + arr.shape[0])

        # 优先级：全范围基准 > 重叠区同名像素 > 兜底
        # 基准是同一时相、整块统计，比窄条重叠区可靠；重叠区留给接缝线优化用。
        if ref_full:
            rh, rw = ref_arr.shape[:2]
            ry0 = int(round(y0 * rh / H)); ry1 = int(round((y0 + arr.shape[0]) * rh / H))
            rx0 = int(round(x0 * rw / W)); rx1 = int(round((x0 + arr.shape[1]) * rw / W))
            sub = ref_arr[max(0, ry0):max(1, ry1), max(0, rx0):max(1, rx1)]
            if sub.shape[0] >= 8 and sub.shape[1] >= 8:
                if sub.shape[:2] != arr.shape[:2]:
                    sub = np.asarray(
                        Image.fromarray(np.clip(sub, 0, 255).astype(np.uint8)).resize(
                            (arr.shape[1], arr.shape[0]), Image.BILINEAR),
                        dtype=np.float32)
                arr = harmonize(arr, sub, block)
                log("[拼接]   %s 按分块向基准对应区域对齐" % os.path.basename(p))
        else:
            arr2, n = _overlap_adjust(arr, box, canvas, weight, block)
            if n >= max(4096, block * block // 8):
                arr = arr2
                matched_overlap += 1
                log("[拼接]   %s 用重叠区 %d 个同名像素对齐" % (os.path.basename(p), n))

        wgt = _ramp_weight(arr.shape[0], arr.shape[1])
        ch, cw = arr.shape[:2]
        sl = canvas[y0:y0 + ch, x0:x0 + cw]
        sw = weight[y0:y0 + ch, x0:x0 + cw]
        exist = sw > 1e-6

        # 有足够重叠 -> 找最优接缝线，按路径拼接（避开河道、道路等显眼纹理）
        did_seam = False
        if exist.sum() > max(65536, block * block * 4):
            ys, xs = np.where(exist)
            oy0, oy1 = int(ys.min()), int(ys.max()) + 1
            ox0, ox1 = int(xs.min()), int(xs.max()) + 1
            oh, ow = oy1 - oy0, ox1 - ox0
            a_ov = arr[oy0:oy1, ox0:ox1]
            b_ov = sl[oy0:oy1, ox0:ox1] / np.maximum(sw[oy0:oy1, ox0:ox1], 1e-6)[..., None]
            m = None
            if oh > ow * 1.5 and ow > 48:
                m = _seam_mask((oh, ow), find_seamline(a_ov, b_ov))
            elif ow > oh * 1.5 and oh > 48:
                at = np.transpose(a_ov, (1, 0, 2)); bt = np.transpose(b_ov, (1, 0, 2))
                m = _seam_mask((ow, oh), find_seamline(at, bt)).T
            if m is not None:
                out = arr.copy()
                out[oy0:oy1, ox0:ox1] = a_ov * m[..., None] + b_ov * (1 - m[..., None])
                canvas[y0:y0 + ch, x0:x0 + cw] = out
                weight[y0:y0 + ch, x0:x0 + cw] = 1.0
                did_seam = True
                log("[拼接]   %s 沿最优接缝线拼入（重叠 %dx%d，绕开高梯度区）"
                    % (os.path.basename(p), ow, oh))
        if not did_seam:
            canvas[y0:y0 + ch, x0:x0 + cw] += arr * wgt[..., None]
            weight[y0:y0 + ch, x0:x0 + cw] += wgt

    cover = weight > 1e-6
    result = np.zeros_like(canvas)
    result[cover] = canvas[cover] / weight[cover][:, None]

    # 完全没有重叠依据时的兜底
    if matched_overlap == 0 and not ref_full:
        log("[拼接] ⚠ 各块无重叠且无全范围基准，改用低频趋势匀色。")
        log("[拼接]   这种情况下整块色调差异无法精确消除 —— 建议下载时留出重叠")
        result = _self_harmonize(result, block)

    # ---- 缝线羽化（收拾残余台阶）----
    seams = _detect_adjacent_seams(loaded, W, H)
    for axis, pos in seams:
        if axis == "v":
            result = feather_vertical(result, pos, probe, blend)
        else:
            result = feather_horizontal(result, pos, probe, blend)
        log("[拼接]   缝线羽化 %s @ %d" % ("竖" if axis == "v" else "横", pos))

    Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(out_path,
                                                                  quality=94, subsampling=0)
    log("[拼接] 输出 %s" % out_path)
    return {"path": out_path, "size": (W, H), "seams": seams,
            "overlap_matched": matched_overlap}


def _ramp_weight(h, w, pad=FEATHER_PAD):
    """中心为 1、四边线性衰减到 0.35 的权重图，用于重叠区融合。"""
    wy = np.ones(h, dtype=np.float32)
    wl = np.ones(w, dtype=np.float32)
    p = min(pad, max(1, h // 4), max(1, w // 4))
    ramp = 0.35 + 0.65 * (np.arange(p, dtype=np.float32) + 1) / p
    wy[:p] = ramp; wy[-p:] = ramp[::-1]
    wl[:p] = ramp; wl[-p:] = ramp[::-1]
    return np.outer(wy, wl).astype(np.float32)


def _detect_adjacent_seams(loaded, W, H):
    """找出各块之间"刚好贴上、没有重叠"的边界位置。"""
    seams = []
    boxes = [b for _, _, b in loaded]
    for i in range(len(boxes)):
        for j in range(len(boxes)):
            if i == j:
                continue
            bi, bj = boxes[i], boxes[j]
            # 竖直方向邻接：i 的右边 == j 的左边
            if abs(bi[2] - bj[0]) <= 1 and not (bj[3] <= bi[1] or bj[1] >= bi[3]):
                seams.append(("v", int(bj[0])))
            if abs(bi[3] - bj[1]) <= 1 and not (bj[2] <= bi[0] or bj[0] >= bi[2]):
                seams.append(("h", int(bj[1])))
    # 去重
    seen = set(); uniq = []
    for s in seams:
        if s not in seen:
            seen.add(s); uniq.append(s)
    return uniq


def stitch_by_geo(paths, out_path, ref=None, block=DEFAULT_BLOCK,
                  probe=DEFAULT_PROBE, blend=DEFAULT_BLEND, log=print):
    """按每张图自带的地理范围（.jgw）拼接。缺地理参考的直接报错。"""
    boxes = []
    for p in paths:
        bb = image_bbox(p)
        if not bb:
            raise ValueError("缺少地理参考文件：%s（需要同名 .jgw）" % os.path.basename(p))
        boxes.append((p, bb))
    west = min(b[0] for _, b in boxes)
    south = min(b[1] for _, b in boxes)
    east = max(b[2] for _, b in boxes)
    north = max(b[3] for _, b in boxes)
    # 用第一张的分辨率做基准
    j0 = read_jgw(boxes[0][0])
    px, py = abs(j0[0]), abs(j0[1])
    W = int(round((east - west) / px))
    H = int(round((north - south) / py))
    log("[拼接] 总范围 %.6f,%.6f ~ %.6f,%.6f -> %dx%d" % (west, south, east, north, W, H))

    items = []
    for p, (w0, s0, e0, n0) in boxes:
        x0 = int(round((w0 - west) / px))
        y0 = int(round((north - n0) / py))
        x1 = int(round((e0 - west) / px))
        y1 = int(round((north - s0) / py))
        items.append((p, (x0, y0, x1, y1)))
    return combine(items, out_path, ref=ref, block=block,
                   probe=probe, blend=blend, log=log)
