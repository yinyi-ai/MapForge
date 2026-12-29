"""Local, bounded before/after samples and a streamed index of skipped cells."""
import base64
import csv
from html import escape
import io
import shutil

from PIL import Image

from . import grid as grids
from .wm_restore import REASONS


def _png(pixels, visible):
    pixels = pixels.astype("uint8", copy=True)
    if visible is not None:
        pixels[~visible] = 255
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Review:
    def __init__(self, stream, grid, c0, r0):
        self.grid = grid
        self.c0, self.r0 = c0, r0
        self.stream = stream
        self.writer = csv.writer(stream)
        self.writer.writerow(["原因", "左上角 X", "左上角 Y", "宽度", "高度", "中心经度", "中心纬度"])
        self.examples = {key: [] for key in (*REASONS, "corrected")}

    def observe(self, location, outcome, before, after, visible):
        x, y = location
        h, w = before.shape[:2]
        g = self.grid
        lon = g.ox + (self.c0 + (x + w/2)/g.ts)*g.span
        lat = g.oy - (self.r0 + (y + h/2)/g.ts)*g.span
        if g.kind == grids.MERC:
            lon, lat = grids.merc_to_lonlat(lon, lat)
        lon, lat = round(lon, 8), round(lat, 8)
        if outcome in REASONS:
            self.writer.writerow([REASONS[outcome], x, y, w, h, lon, lat])
        group = self.examples[outcome]
        if len(group) < 4:
            group.append((x, y, lon, lat, _png(before, visible),
                          _png(after, visible) if outcome == "corrected" else None))

    def save(self, folder, result):
        review = result["wm_review"]
        counts = review["counts"]
        pending = sum(counts.values())
        done = result["wm_done"]
        review.update(pending=pending, corrected=done, checked=pending+done,
                      pixel_origin="source mosaic, top left (0,0), before reprojection")
        review["locations"] = [
            dict(x=x, y=y, lon=lon, lat=lat, reason=label)
            for key, label in REASONS.items()
            for x,y,lon,lat,_,_ in self.examples[key]
        ]
        files = []
        if pending:
            index = folder / "水印待复核.csv"
            self.stream.seek(0)
            with index.open("w", encoding="utf-8-sig", newline="") as out:
                shutil.copyfileobj(self.stream, out)
            files.append(index)
            review["index"] = index.name
        if pending or done:
            page = folder / "水印复核.html"
            page.write_text(self._page(folder.name, done, pending, counts), encoding="utf8")
            files.append(page)
            review["gallery"] = page.name
        return files

    def _page(self, stamp, done, pending, counts):
        sections = []
        for key, group in self.examples.items():
            if not group:
                continue
            title = REASONS.get(key, "已校正")
            total = counts.get(key, done)
            cards = []
            for x, y, lon, lat, src, dst in group:
                views = [(src, "校正前"), (dst, "校正后")] if dst else [(src, "未校正 · 保留输入")]
                pair = "".join(f'<figure><img src="{img}" alt="{label}"><figcaption>{label}</figcaption></figure>'
                               for img, label in views)
                cards.append(f'<article><div>{pair}</div><b>X {x}　Y {y}</b><br>中心 {lon}°, {lat}°</article>')
            sections.append(f'<section><h2>{title} · {total} 处 <small>展示前 {len(group)} 处</small></h2>'
                            f'<div class="grid">{"".join(cards)}</div></section>')
        link = '<a href="水印待复核.csv" download="水印待复核.csv">下载全部待复核位置 ↓</a>' if pending else ""
        return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>水印复核 · MapForge</title>
<style>
body{{margin:0 auto;padding:28px 4vw 60px;max-width:1160px;background:#f2f6f7;color:#183844;
font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
header,article{{background:white;border:1px solid #dce6e8;border-radius:10px;padding:18px}}
h1,h2,p,figure{{margin:0}}h1{{font-size:24px}}h2{{font-size:17px;margin:24px 0 9px}}
small,p,figcaption{{color:#516870;font-weight:400}}a,b{{color:#096961}}
strong{{display:inline-block;margin:8px 18px 6px 0;font-size:18px}}.pending{{color:#994c09}}
.grid{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))}}
article div{{display:flex;gap:8px;justify-content:center;margin-bottom:12px}}
figure{{min-width:0;flex:1;text-align:center;max-width:256px}}
img{{width:100%;aspect-ratio:1;object-fit:contain;background:#eaf0f1;image-rendering:pixelated}}
</style><header><small>MapForge　/　{escape(stamp)}</small><h1>水印复核</h1>
<strong>已校正 {done} 处</strong><strong class="pending">待复核 {pending} 处</strong>{link}
<p>按窗口抽查道路、文字和屋顶边缘。待复核表示未确认匹配，窗口里也可能没有水印。</p>
<p>截图取自水印处理步骤。启用匀色时已包含匀色效果，未叠加注记。X、Y 从重投影前拼接图左上角的 (0, 0) 起算。</p>
</header>{"".join(sections)}</html>"""
