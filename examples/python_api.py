# -*- coding: utf-8 -*-
"""纯 Python 调用示例：不用命令行，直接调包。

运行前设好密钥环境变量（或改下面的 TK）：
    Windows:  set WMTSDL_TK=你的密钥
    macOS/Linux:  export WMTSDL_TK=你的密钥

    python examples/python_api.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wmtsdl import capabilities as caps
from wmtsdl import downloader as dl
from wmtsdl import mosaic as mos
from wmtsdl import balance as bal
from wmtsdl import watermark_auto as wm
from wmtsdl import geotiff

URL = "https://s0.fjmap.net/img_fj_2026_his/wmts"
TK = os.environ.get("WMTSDL_TK")          # 也可直接写死字符串
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_demo")

# 1. 读能力文档（层级、时相、CRS 全自动识别）
info = caps.fetch_capabilities(URL, "img_his", tk=TK, refresh=False)
print(info.summary())

L = max(info.level_list)                   # 默认最高级
time_value = info.time_values[0] if info.time_values else None

# 2. 范围 → 瓦片号
g = info.grid(L)
w, s, e, n = 118.05, 24.45, 118.57, 24.86
c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
jobs = [(c, r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]
print("L%d，%d 张瓦片" % (L, len(jobs)))

# 3. 下载
d = dl.Downloader(URL, info.layer, info.styles[0], caps.pick_format(info),
                  info.tilematrixset, tk=TK, time_value=time_value,
                  workers=8, delay=0.05)
def on_progress(n, total, done, skip, fail):
    if n % 200 == 0 or n == total:
        print("  %d/%d  ok=%d fail=%d" % (n, total, done, fail))


tiles = os.path.join(OUT, "t")
ok, skip, fail, failed = d.run(jobs, tiles, L, progress=on_progress)
print("下载 ok=%d fail=%d" % (ok, fail))

# 4. 拼接 + GeoTIFF
jpg = os.path.join(OUT, "merged.jpg")
tif = os.path.join(OUT, "merged.tif")
r = mos.mosaic(tiles, info, g, c0, c1, r0, r1, jpg, tif=tif)
print("拼接", r["size"], "缺", r.get("missing", 0))

# 5. 匀色
bal_jpg = os.path.join(OUT, "merged_匀色.jpg")
bal.balance_image(jpg, bal_jpg, block=512, strength=0.8)

# 6. 去水印（全自动，无需框选）
final = os.path.join(OUT, "merged_去水印.jpg")
wm.remove(bal_jpg, final, tif=os.path.join(OUT, "merged_去水印.tif"))
print("完成：", final)
