# -*- coding: utf-8 -*-
"""本地 Web 工作台：一条命令启动图形界面。

    python -m wmtsdl.webui                 # 启动并打开浏览器
    python -m wmtsdl.webui --port 9000 --no-browser

只依赖标准库的 HTTP 服务，下载/拼接/匀色/去水印/导出全部复用本包既有模块。
监听 127.0.0.1，接口需要启动时生成的随机 token，避免本机其它网页调用。
"""
import argparse
import base64
import io
import json
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import balance as bal
from . import capabilities as caps
from . import downloader as dl
from . import geotiff
from . import mosaic as mos
from . import regions
from . import watermark_auto as wma


def _base_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE = _base_dir()
WEB_DIR = os.path.join(BASE, "wmtsdl", "web")
CONF_PATH = os.path.join(os.path.expanduser("~"), ".wmtsdl", "config.json")
TOKEN = secrets.token_urlsafe(18)
_CAPS_CACHE = {}
_TIME_CACHE = {}
_CAPS_LOCK = threading.Lock()
STREAM_PIXELS = 500_000_000


class _Quiet:
    """吞掉标准输出的编码错误。

    --windowed 打包后 stdout 可能是个 GBK 流，模块里打一个 ✳/⚠ 就会抛
    UnicodeEncodeError 把任务搞挂。界面日志走 TASK.log，这里丢掉无妨。
    """

    def __init__(self, real):
        self._real = real

    def write(self, s):
        try:
            if self._real is not None:
                self._real.write(s)
        except Exception:
            pass

    def flush(self):
        try:
            if self._real is not None:
                self._real.flush()
        except Exception:
            pass

    def __getattr__(self, k):
        return getattr(self._real, k)


def _quiet_stdio():
    try:
        sys.stdout = _Quiet(sys.stdout)
        sys.stderr = _Quiet(sys.stderr)
    except Exception:
        pass


# ---------------------------------------------------------------- 配置
def load_providers():
    with open(os.path.join(BASE, "providers.json"), encoding="utf-8") as f:
        return json.load(f)["providers"]


def load_conf():
    try:
        with open(CONF_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_conf(conf):
    os.makedirs(os.path.dirname(CONF_PATH), exist_ok=True)
    with open(CONF_PATH, "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=2)


def _tk_key(provider):
    return provider.get("tk_group") or provider["id"]

def resolve_tk(provider, given=""):
    if given:
        return given
    env = os.environ.get("WMTSDL_TK")
    if env:
        return env
    tks = load_conf().get("tk") or {}
    if isinstance(provider, dict):
        return tks.get(provider["id"]) or tks.get(_tk_key(provider)) or ""
    return tks.get(provider) or ""

def get_caps(url, layer="", tk=None, tk_param="tk", refresh=False):
    key = (url.rstrip("?"), layer or "")
    if not refresh:
        with _CAPS_LOCK:
            hit = _CAPS_CACHE.get(key)
        if hit is not None:
            return hit
    info = caps.fetch_capabilities(url, layer, tk=tk, tk_param=tk_param, refresh=refresh)
    with _CAPS_LOCK:
        _CAPS_CACHE[key] = info
    return info


def pick_provider(pid):
    for p in load_providers():
        if p["id"] == pid:
            return p
    return None


def pick_dataset(provider, short):
    for ds in provider.get("datasets", []):
        if ds.get("short") == short or ds.get("label") == short:
            return ds
    return None


# ---------------------------------------------------------------- 任务
class Task:
    STAGES = ["download", "mosaic", "balance", "watermark", "export"]

    def __init__(self):
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.reset()

    def reset(self):
        with getattr(self, "lock", threading.Lock()):
            self.stage = "idle"
            self.cur = 0
            self.total = 0
            self.done = False
            self.error = None
            self.cancelled = False
            self.out = ""
            self.files = []
            self.preview_file = ""
            self.logs = []
            self.t0 = None
            self.t1 = None
            self.meta = {}

    def log(self, msg):
        s = str(msg)
        with self.lock:
            self.logs.append(s)
            if len(self.logs) > 900:
                del self.logs[:300]

    def set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def snap(self, since=0):
        with self.lock:
            logs = self.logs[since:]
            n = len(self.logs)
            return {
                "stage": self.stage,
                "cur": self.cur,
                "total": self.total,
                "done": self.done,
                "error": self.error,
                "cancelled": self.cancelled,
                "out": self.out,
                "files": list(self.files),
                "preview": bool(self.preview_file and os.path.exists(self.preview_file)),
                "logs": logs,
                "n": n,
                "elapsed": round((self.t1 or time.time()) - self.t0, 1) if self.t0 else 0,
                "meta": dict(self.meta),
            }


TASK = Task()
RUN_LOCK = threading.Lock()


# ---------------------------------------------------------------- 探测
def probe_levels(info, url, tk, tk_param, time_value, center,
                 workers=8, timeout=12):
    """逐个层级取一张瓦片，判断这把 tk 实际能下到哪一级。"""
    lon, lat = center
    style = info.styles[0] if info.styles else "default"
    d = dl.Downloader(url, info.layer or "", style, caps.pick_format(info),
                      info.tilematrixset, tk=tk or None, tk_param=tk_param,
                      time_value=time_value or None, matrix_ids=info.matrix_id_map(), workers=1, delay=0,
                      retries=1, timeout=timeout)

    def one(L):
        try:
            g = info.grid(L)
            c, r = g.tile_of(lon, lat)
            ok, data, ext, msg = d.fetch(L, r, c)
        except Exception as e:
            return L, "error", str(e)[:120]
        if ok:
            return L, "ok", ""
        m = msg or ""
        if "无权限" in m or "401" in m or "403" in m:
            return L, "denied", m
        if "404" in m:
            return L, "nodata", m
        return L, "fail", m

    res = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(info.level_list) or 1)) as ex:
        for L, st, msg in ex.map(one, info.level_list):
            res[L] = (st, msg)

    levels = []
    for L in info.level_list:
        st, msg = res[L]
        g = info.grid(L)
        levels.append({
            "l": L,
            "state": st,
            "res": g.res_deg(),
            "res_m": g.res_m(lat),
            "msg": msg,
        })
    usable = [x["l"] for x in levels if x["state"] == "ok"]
    return levels, usable


# ---------------------------------------------------------------- 任务执行
def _tile_has_content(data):
    if not data or len(data) < 120:
        return False
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                lo, hi = im.convert("RGBA").getchannel("A").getextrema()
                if hi == 0:
                    return False
            ext = im.convert("RGB").getextrema()
            if all(lo == hi and lo in (0, 255) for lo, hi in ext):
                return False
    except Exception:
        pass
    return True

def probe_times(info, url, tk, tk_param, bbox, level=None, workers=16, timeout=8):
    times = info.time_values or []
    if not times:
        return []
    w, s, e, n = bbox
    L = int(level or 0)
    if L not in info.levels:
        L = max(info.level_list)
    g = info.grid(L)
    c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
    key = (url.rstrip("?"), info.layer or "", L, c0, c1, r0, r1, bool(tk))
    with _CAPS_LOCK:
        hit = _TIME_CACHE.get(key)
    if hit is not None:
        return list(hit)
    pts = list(dict.fromkeys([
        ((c0 + c1) // 2, (r0 + r1) // 2),
        (c0 + (c1 - c0) // 4, r0 + (r1 - r0) // 4),
        (c0 + (c1 - c0) * 3 // 4, r0 + (r1 - r0) // 4),
        (c0 + (c1 - c0) // 4, r0 + (r1 - r0) * 3 // 4),
        (c0 + (c1 - c0) * 3 // 4, r0 + (r1 - r0) * 3 // 4),
    ]))
    style = info.styles[0] if info.styles else "default"
    fmt = caps.pick_format(info)
    mids = info.matrix_id_map()
    def check_one(tv):
        d = dl.Downloader(url, info.layer or "", style, fmt, info.tilematrixset, tk=tk or None, tk_param=tk_param, time_value=tv, matrix_ids=mids, workers=1, delay=0, retries=1, timeout=timeout)
        for c, r in pts:
            try:
                ok, data, ext, _ = d.fetch(L, r, c)
                if ok and _tile_has_content(data):
                    return tv, True
            except Exception:
                pass
        return tv, False
    avail_set = set()
    with ThreadPoolExecutor(max_workers=min(workers, len(times))) as ex:
        for tv, ok in ex.map(check_one, times):
            if ok:
                avail_set.add(tv)
    avail = [tv for tv in times if tv in avail_set]
    with _CAPS_LOCK:
        _TIME_CACHE[key] = avail
    return avail

def _fmt_size(bytes_n):
    mb = bytes_n / (1024.0 * 1024.0)
    return ("%.1f MB" % mb) if mb < 1024 else ("%.2f GB" % (mb / 1024.0))

def _validate_bbox(bbox):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise RuntimeError("范围格式无效")
    w, s, e, n = [float(v) for v in bbox]
    if not (-180.0 <= w < e <= 180.0 and -90.0 <= s < n <= 90.0):
        raise RuntimeError("经纬度范围无效（需满足 -180<=西<东<=180, -90<=南<北<=90）")
    return w, s, e, n


def run_job(cfg):
    try:
        TASK.reset()
        TASK.set(t0=time.time(), stage="prepare")
        TASK.log("准备开始")

        # --- 解析服务
        custom = (cfg.get("custom_url") or "").strip()
        if custom:
            provider = {"id": "custom", "name": "自定义服务", "tk_param": "tk",
                        "center": [0, 0]}
            ds = {"url": custom, "label": "自定义 WMTS", "short": "custom"}
        else:
            provider = pick_provider(cfg.get("provider"))
            if not provider:
                raise RuntimeError("未知服务商")
            ds = pick_dataset(provider, cfg.get("dataset"))
            if not ds:
                raise RuntimeError("未知数据集")

        tk = resolve_tk(provider, cfg.get("tk") or "")
        tk_param = provider.get("tk_param", "tk")
        want_layer = (cfg.get("layer") or "").strip()
        TASK.log("服务：%s / %s" % (provider["name"], ds["label"]))
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=tk_param, refresh=False)
        TASK.log("图层 %s，层级 L%d–L%d，%s" % (
            info.layer or "-", min(info.level_list), max(info.level_list),
            "经纬度" if info.crs_kind == "geo" else "墨卡托"))

        # --- 范围
        w, s, e, n = _validate_bbox(cfg["bbox"])

        center = ((w + e) / 2.0, (s + n) / 2.0)

        # --- 层级：0 表示自动（取当前 tk 可用的最高级）
        level = int(cfg.get("level") or 0)
        if level <= 0:
            levels, usable = probe_levels(info, ds["url"], tk, tk_param,
                                          (info.time_values[0] if info.time_values else None),
                                          center)
            if not usable:
                raise RuntimeError("当前密钥没有可用的层级，请检查 tk 权限")
            level = max(usable)
            TASK.set(meta=dict(TASK.meta, **{"levels": levels}))
            TASK.log("自动匹配层级 → L%d（可用 %d 级）" % (level, len(usable)))
        if level not in info.levels:
            raise RuntimeError("L%d 不在服务层级范围 %s 内" % (level, info.level_list))

        # --- 时相
        tv = cfg.get("time") or (info.time_values[0] if info.time_values else None)
        if tv:
            TASK.log("时相 %s" % tv)

        g = info.grid(level)
        c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
        polygons = cfg.get("polygons") or []
        do_clip = bool(cfg.get("clip")) and bool(polygons)
        if do_clip:
            jobs = regions.filter_tiles(g, c0, c1, r0, r1, polygons)
            allow_tiles = set(jobs)
            TASK.log("按行政/矢量边界裁剪：仅需 %d 张瓦片" % len(jobs))
        else:
            jobs = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
            allow_tiles = None
        px_w = (c1 - c0 + 1) * info.tile_size
        px_h = (r1 - r0 + 1) * info.tile_size
        TASK.log("瓦片 %d 张，成图 %dx%d" % (len(jobs), px_w, px_h))
        TASK.set(meta=dict(TASK.meta, **{
            "level": level, "tiles": len(jobs), "w": px_w, "h": px_h,
            "res_m": g.res_m((s + n) / 2.0), "bbox": [w, s, e, n],
            "times": info.time_values[:1],
        }))

        # --- 输出目录
        name = (cfg.get("name") or "").strip() or ("成果_" + time.strftime("%Y%m%d_%H%M"))
        name = "".join(ch for ch in name if ch not in '\\/:*?"<>|').strip() or "成果"
        root = cfg.get("out") or os.path.join(os.path.expanduser("~"), "Desktop",
                                              "天地图成果")
        dst_dir = os.path.join(root, name)
        work = os.path.join(dst_dir, "_work")
        os.makedirs(work, exist_ok=True)
        TASK.log("输出 %s" % dst_dir)

        # --- 下载
        TASK.set(stage="download", total=len(jobs), cur=0)
        d = dl.Downloader(ds["url"], info.layer or "",
                          (info.styles[0] if info.styles else "default"),
                          caps.pick_format(info), info.tilematrixset,
                          tk=tk or None, tk_param=tk_param,
                          time_value=tv or None, matrix_ids=info.matrix_id_map(), workers=int(cfg.get("workers") or 16),
                          delay=float(cfg["delay"]) if cfg.get("delay") is not None else 0.0,
                          retries=int(cfg.get("retries") or 4), timeout=30)
        last = [0.0]

        def progress(cur, total, ok, skip, fail):
            TASK.set(cur=cur, total=total)
            now = time.time()
            if now - last[0] > 2.0 or cur == total:
                last[0] = now
                TASK.log("下载 %d/%d  成功 %d  跳过 %d  失败 %d" % (cur, total, ok, skip, fail))

        ok, skip, fail, failed = d.run(jobs, os.path.join(work, "t"), level,
                                       progress=progress, cancel=TASK.cancel)
        if TASK.cancel.is_set():
            TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
            TASK.log("已取消")
            return
        TASK.log("下载完成：成功 %d，跳过 %d，失败 %d" % (ok, skip, fail))
        if failed:
            TASK.log("重试 %d 张…" % len(failed))
            d.run([j for j, _ in failed], os.path.join(work, "t"), level, cancel=TASK.cancel)
            if TASK.cancel.is_set():
                TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
                return

        overlay_dir = None
        ov_url = ds.get("overlay_url") or ""
        if cfg.get("overlay") and ov_url:
            try:
                ov_info = get_caps(ov_url, "", tk=tk or None, tk_param=tk_param)
                if level in ov_info.levels:
                    TASK.log("下载叠加中文注记 (%s)…" % (ov_info.layer or "label"))
                    TASK.set(stage="download", cur=0, total=len(jobs))
                    d_ov = dl.Downloader(ov_url, ov_info.layer or "",
                                         (ov_info.styles[0] if ov_info.styles else "default"),
                                         caps.pick_format(ov_info), ov_info.tilematrixset,
                                         tk=tk or None, tk_param=tk_param,
                                         matrix_ids=ov_info.matrix_id_map(),
                                         workers=int(cfg.get("workers") or 16),
                                         delay=float(cfg["delay"]) if cfg.get("delay") is not None else 0.0,
                                         retries=int(cfg.get("retries") or 4), timeout=30)
                    ov_dir = os.path.join(work, "t_ov")
                    d_ov.run(jobs, ov_dir, level, progress=progress, cancel=TASK.cancel)
                    if TASK.cancel.is_set():
                        TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
                        return
                    overlay_dir = ov_dir
                else:
                    TASK.log("注记图层最高支持 L%d，已跳过注记叠加" % max(ov_info.level_list))
            except Exception as e:
                TASK.log("注记叠加跳过：%s" % e)

        fmt = cfg.get("format") or "tiff"
        stream_mode = (px_w > mos.JPEG_LIMIT or px_h > mos.JPEG_LIMIT or px_w * px_h > STREAM_PIXELS)
        if stream_mode:
            TASK.set(stage="mosaic", cur=0, total=len(jobs))
            TASK.log("超大幅面（%dx%d），启用低内存流式 BigTIFF 处理（支持匀色与去水印）…" % (px_w, px_h))
            tif = os.path.join(dst_dir, name + ".tif")
            vrt = os.path.join(dst_dir, name + ".vrt") if fmt in ("jpg", "both") else None
            prev = os.path.join(work, "preview.jpg")
            r = mos.mosaic_stream(
                os.path.join(work, "t"), info, g, c0, c1, r0, r1, tif,
                dst_vrt=vrt, preview_jpg=prev,
                do_balance=bool(cfg.get("balance")),
                do_watermark=bool(cfg.get("watermark")),
                overlay_dir=overlay_dir,
                clip_polygons=(polygons if do_clip else None),
                allow_tiles=allow_tiles,
                progress=lambda cur, tot: TASK.set(cur=cur, total=tot),
                stage_cb=lambda st, cur, tot: TASK.set(stage=st, cur=cur, total=tot),
                cancel=TASK.cancel, log=TASK.log,
            )
            if TASK.cancel.is_set() or r.get("kind") == "cancelled":
                TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
                TASK.log("已取消")
                return
            TASK.log("流式处理完成 %dx%d（缺 %d 张）" % (px_w, px_h, r.get("missing", 0)))
            if fmt == "jpg" and (px_w > mos.JPEG_LIMIT or px_h > mos.JPEG_LIMIT):
                TASK.log("成图超过单张 JPEG 物理上限 65535 px，已自动导出 BigTIFF (.tif) 与 VRT")
            files = [tif] + ([vrt] if vrt else [])
            sizes = {fp: _fmt_size(os.path.getsize(fp)) for fp in files if os.path.exists(fp)}
            meta = dict(TASK.meta)
            meta["sizes"] = sizes
            TASK.set(stage="export", files=files, preview_file=prev, out=dst_dir, meta=meta, done=True, t1=time.time())
        else:
            TASK.set(stage="mosaic", cur=0, total=0)
            TASK.log("拼接中…")
            merged = os.path.join(work, "merged.jpg")
            r = mos.mosaic(os.path.join(work, "t"), info, g, c0, c1, r0, r1, merged,
                           quality=int(cfg.get("quality") or 92), allow_tiles=allow_tiles)
            TASK.log("拼接完成 %dx%d（缺 %d 张）" % (r["size"][0], r["size"][1], r.get("missing", 0)))
            cur_jpg = merged

            if cfg.get("balance"):
                TASK.set(stage="balance", cur=0, total=0)
                TASK.log("匀光匀色…")
                b = os.path.join(work, "balanced.jpg")
                bal.balance_image(cur_jpg, b, block=512, strength=0.8, log=TASK.log, cancel=TASK.cancel)
                if TASK.cancel.is_set():
                    TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
                    return
                cur_jpg = b
                TASK.log("匀色完成")

            if cfg.get("watermark"):
                TASK.set(stage="watermark", cur=0, total=0)
                TASK.log("检测并去除水印（请耐心等待）…")
                wm = os.path.join(work, "clean.jpg")
                try:
                    res = wma.remove(cur_jpg, wm, log=TASK.log, progress=lambda cur, tot: TASK.set(cur=cur, total=tot), cancel=TASK.cancel)
                    if TASK.cancel.is_set() or res.get("cancelled"):
                        TASK.set(stage="cancelled", cancelled=True, done=True, t1=time.time())
                        return
                    cur_jpg = wm
                    TASK.log("去水印完成：%d 处" % res.get("done", 0))
                except Exception as e:
                    TASK.log("去水印跳过：%s" % e)

            if overlay_dir:
                TASK.log("叠加中文注记…")
                ov_out = os.path.join(work, "overlaid.jpg")
                mos.apply_overlay(cur_jpg, overlay_dir, g, c0, c1, r0, r1, ov_out,
                                  quality=int(cfg.get("quality") or 92), allow_tiles=allow_tiles)
                cur_jpg = ov_out
            if do_clip:
                TASK.log("按行政/矢量边界裁剪…")
                cl_out = os.path.join(work, "clipped.jpg")
                mos.clip_image(cur_jpg, g, c0, c1, r0, r1, polygons, cl_out,
                               quality=int(cfg.get("quality") or 92))
                cur_jpg = cl_out
            TASK.set(stage="export", cur=0, total=0)
            TASK.log("导出成果…")
            x0, y0, _, _ = mos._georef(g, c0, r0, 0, 0)
            res_unit = g.span / info.tile_size
            wkt = mos._wkt_for(info)
            files = []
            if fmt in ("tiff", "both"):
                tif = os.path.join(dst_dir, name + ".tif")
                geotiff.save(cur_jpg, tif, x0, y0, res_unit, wkt)
                files.append(tif)
                TASK.log("GeoTIFF → %s" % os.path.basename(tif))
            if fmt in ("jpg", "both"):
                jpg = os.path.join(dst_dir, name + ".jpg")
                if os.path.abspath(cur_jpg) != os.path.abspath(jpg):
                    shutil.copyfile(cur_jpg, jpg)
                base = os.path.splitext(jpg)[0]
                with open(base + ".jgw", "w", encoding="ascii") as f:
                    f.write("%r\n0.0\n0.0\n%r\n%r\n%r\n" % (res_unit, -res_unit, x0 + res_unit / 2.0, y0 - res_unit / 2.0))
                with open(base + ".prj", "w", encoding="utf-8") as f:
                    f.write(wkt)
                files.append(jpg)
                TASK.log("JPEG → %s" % os.path.basename(jpg))
            sizes = {fp: _fmt_size(os.path.getsize(fp)) for fp in files if os.path.exists(fp)}
            meta = dict(TASK.meta)
            meta["sizes"] = sizes
            TASK.set(files=files, preview_file=cur_jpg, out=dst_dir, meta=meta, done=True, t1=time.time())
        TASK.log("全部完成，用时 %.0f 秒" % ((TASK.t1 or time.time()) - TASK.t0))

    except Exception as e:
        tb = traceback.format_exc()
        TASK.set(error=str(e), done=True, t1=time.time())
        TASK.log("出错：%s" % e)
        print(tb)
    finally:
        try:
            RUN_LOCK.release()
        except RuntimeError:
            pass


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "MapForge/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---- 基础输出
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def send_file(self, path, ctype):
        try:
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)
        except OSError:
            self._send(404, b"not found", "text/plain")

    # ---- 鉴权
    def _auth(self, qs):
        t = self.headers.get("X-Token") or (qs.get("t") or [""])[0]
        if t != TOKEN:
            self.send_json({"error": "unauthorized"}, 403)
            return False
        return True

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        p = u.path

        if p in ("/", "/index.html"):
            return self.send_file(os.path.join(WEB_DIR, "index.html"),
                                  "text/html; charset=utf-8")
        if p == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if not p.startswith("/api/"):
            return self._send(404, b"not found", "text/plain")
        if not self._auth(qs):
            return

        if p == "/api/status":
            try:
                since = int((qs.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            return self.send_json(TASK.snap(since))

        if p == "/api/preview":
            src = TASK.preview_file
            if not src or not os.path.exists(src):
                return self._send(404, b"no preview", "text/plain")
            try:
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    im.thumbnail((1400, 1400), Image.BILINEAR)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=85)
                return self._send(200, buf.getvalue(), "image/jpeg")
            except Exception as e:
                return self.send_json({"error": str(e)}, 500)

        if p == "/api/regions":
            try:
                q = (qs.get("q") or [""])[0].strip()
                bound = (qs.get("bound") or [""])[0].strip()
                adcode = (qs.get("adcode") or ["100000"])[0].strip()
                if q:
                    tk = (qs.get("tk") or [""])[0].strip() or resolve_tk(pick_provider("tdt_national") or {"id": "tdt_national"}, "")
                    res = regions.search_tianditu(q, tk)
                    scope_ad = (qs.get("scope_adcode") or [""])[0].strip()
                    if scope_ad == "350000":
                        b = res.get("bbox") or [0, 0, 0, 0]
                        if b[2] < 115.5 or b[0] > 121.0 or b[3] < 23.3 or b[1] > 28.6:
                            return self.send_json({"error": "「%s」不在当前服务商（福建省）覆盖范围内，请先将服务商切换为「国家天地图」" % res.get("name", q)}, 400)
                    return self.send_json(dict({"ok": True}, **res))
                if bound:
                    return self.send_json(dict({"ok": True}, **regions.get_region_scope(bound)))
                return self.send_json({"ok": True, "items": regions.list_children(adcode)})
            except Exception as e:
                return self.send_json({"error": str(e)}, 400)

        if p == "/api/services":
            provs = load_providers()
            conf = load_conf()
            tks = dict(conf.get("tk") or {})
            tk_out = {}
            for x in provs:
                k = tks.get(x["id"]) or (tks.get(x["tk_group"]) if x.get("tk_group") else "")
                if k:
                    tk_out[x["id"]] = k
            desktop = os.path.join(os.path.expanduser("~"), "Desktop")
            return self.send_json({
                "providers": [{
                    "id": x["id"], "name": x["name"],
                    "scope_adcode": x.get("scope_adcode") or "",
                    "scope_name": x.get("scope_name") or "",
                    "center": x.get("center") or [116.4, 39.9],
                    "datasets": [{
                        "short": d.get("short") or d["label"],
                        "label": d["label"],
                        "kind": d.get("kind") or "image",
                        "has_overlay": bool(d.get("overlay_url")),
                    } for d in x["datasets"]],
                } for x in provs],
                "tk": tk_out,
                "desktop": desktop,
                "default_out": os.path.join(desktop, "天地图成果"),
            })

        return self.send_json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if not self._auth(qs):
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            body = json.loads(raw or b"{}")
        except Exception:
            return self.send_json({"error": "请求体不是合法 JSON"}, 400)

        try:
            fn = {
                "/api/probe": self.api_probe,
                "/api/probe_times": self.api_probe_times,
                "/api/estimate": self.api_estimate,
                "/api/start": self.api_start,
                "/api/cancel": self.api_cancel,
                "/api/open": self.api_open,
                "/api/save_tk": self.api_save_tk,
                "/api/scope": self.api_scope,
                "/api/quit": self.api_quit,
            }.get(u.path)
            if not fn:
                return self.send_json({"error": "unknown endpoint"}, 404)
            fn(body)
        except Exception as e:
            traceback.print_exc()
            self.send_json({"error": str(e)}, 500)

    # ---- API
    def _service(self, body):
        custom = (body.get("custom_url") or "").strip()
        if custom:
            return ({"id": "custom", "name": "自定义服务", "tk_param": "tk", "center": [0, 0], "is_custom": True},
                    {"url": custom, "label": "自定义 WMTS", "short": "custom"})
        p = pick_provider(body.get("provider"))
        if not p:
            raise RuntimeError("未知服务商")
        ds = pick_dataset(p, body.get("dataset"))
        if not ds:
            raise RuntimeError("未知数据集")
        return p, ds

    def api_probe(self, body):
        p, ds = self._service(body)
        tk = resolve_tk(p, body.get("tk") or "")
        want_layer = (body.get("layer") or "").strip()
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"), refresh=bool(body.get("refresh")))
        center = body.get("center") or p.get("center") or [116.4, 39.9]
        times = info.time_values or []
        if not tk and not p.get("is_custom"):
            lat = center[1]
            levels = [{"l": L, "state": "need_tk", "res": info.grid(L).res_deg(), "res_m": info.grid(L).res_m(lat), "msg": "请先填入许可密钥"} for L in info.level_list]
            return self.send_json({"ok": True, "service": p["name"], "dataset": ds["label"], "layer": info.layer, "layers": info.layers, "title": info.title, "crs": "经纬度" if info.crs_kind == "geo" else "墨卡托", "tile_size": info.tile_size, "levels": levels, "usable": [], "best": None, "times": times, "time_count": len(times), "note": "请填入许可密钥 (tk) 以探测可用层级", "center": center, "has_tk": False})
        levels, usable = probe_levels(info, ds["url"], tk, p.get("tk_param", "tk"), times[0] if times else None, center)
        denied = [x["l"] for x in levels if x["state"] == "denied"]
        note = ""
        if denied and usable:
            note = "L%s 无权限" % ",".join(str(x) for x in denied)
        elif not usable:
            note = "所有层级都取不到瓦片，请检查密钥"
        self.send_json({"ok": True, "service": p["name"], "dataset": ds["label"], "layer": info.layer, "layers": info.layers, "title": info.title, "crs": "经纬度" if info.crs_kind == "geo" else "墨卡托", "tile_size": info.tile_size, "levels": levels, "usable": usable, "best": max(usable) if usable else None, "times": times, "time_count": len(times), "note": note, "center": center, "has_tk": bool(tk)})

    def api_probe_times(self, body):
        p, ds = self._service(body)
        tk = resolve_tk(p, body.get("tk") or "")
        want_layer = (body.get("layer") or "").strip()
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"))
        times = info.time_values or []
        if not times:
            return self.send_json({"probed": True, "available": [], "total": 0})
        if not tk and not p.get("is_custom"):
            return self.send_json({"probed": False, "available": times, "total": len(times)})
        bbox = _validate_bbox(body["bbox"])
        level = int(body.get("level") or 0) or max(info.level_list)
        avail = probe_times(info, ds["url"], tk, p.get("tk_param", "tk"), bbox, level=level)
        self.send_json({"probed": True, "available": avail, "total": len(times)})

    def api_estimate(self, body):
        p, ds = self._service(body)
        tk = resolve_tk(p, body.get("tk") or "")
        want_layer = (body.get("layer") or "").strip()
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"))
        L = int(body.get("level") or 0) or max(info.level_list)
        if L not in info.levels:
            L = max(info.level_list)
        w, s, e, n = _validate_bbox(body["bbox"])
        g = info.grid(L)
        c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
        polygons = body.get("polygons") or []
        if body.get("clip") and polygons:
            tiles = len(regions.filter_tiles(g, c0, c1, r0, r1, polygons))
        else:
            tiles = (c1 - c0 + 1) * (r1 - r0 + 1)
        ts = info.tile_size
        px_w, px_h = (c1 - c0 + 1) * ts, (r1 - r0 + 1) * ts
        self.send_json({"level": L, "tiles": tiles, "w": px_w, "h": px_h, "cols": [c0, c1], "rows": [r0, r1], "res_deg": g.res_deg(), "res_m": g.res_m((s + n) / 2.0), "mb": tiles * 0.03, "large_stream": px_w > mos.JPEG_LIMIT or px_h > mos.JPEG_LIMIT or px_w * px_h > STREAM_PIXELS})

    def api_start(self, body):
        if not RUN_LOCK.acquire(blocking=False):
            return self.send_json({"error": "已有任务在运行"}, 409)
        if not body.get("bbox"):
            RUN_LOCK.release()
            return self.send_json({"error": "缺少范围"}, 400)
        TASK.cancel.clear()
        th = threading.Thread(target=run_job, args=(body,), daemon=True)
        th.start()
        self.send_json({"ok": True, "token_n": TOKEN[:6]})

    def api_cancel(self, body):
        TASK.cancel.set()
        TASK.log("收到取消请求…")
        self.send_json({"ok": True})

    def api_open(self, body):
        path = body.get("path") or TASK.out
        if not path or not os.path.exists(path):
            return self.send_json({"error": "路径不存在"}, 400)
        try:
            if os.name == "nt":
                os.startfile(path)
            elif sys.platform == "darwin":
                import subprocess
                subprocess.Popen(["open", path])
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            return self.send_json({"error": str(e)}, 500)
        self.send_json({"ok": True})

    def api_save_tk(self, body):
        pid = body.get("provider") or "custom"
        tk = (body.get("tk") or "").strip()
        p = pick_provider(pid)
        key = _tk_key(p) if p else pid
        conf = load_conf()
        conf.setdefault("tk", {})
        if tk:
            conf["tk"][pid] = tk
            conf["tk"][key] = tk
        else:
            conf["tk"].pop(pid, None)
            conf["tk"].pop(key, None)
        save_conf(conf)
        self.send_json({"ok": True})

    def api_quit(self, body):
        self.send_json({"ok": True})
        threading.Timer(0.4, lambda: os._exit(0)).start()

    def api_scope(self, body):
        name = body.get("name") or "scope.geojson"
        b64 = body.get("b64") or ""
        if not b64:
            return self.send_json({"error": "没有文件内容"}, 400)
        suffix = os.path.splitext(name)[1].lower() or ".geojson"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as f:
            f.write(base64.b64decode(b64))
        try:
            from . import vectorio as vec
            sc = vec.read_scope(tmp)
            self.send_json({
                "ok": True, "bbox": list(sc.bbox),
                "polygons": [[r] for r in sc.rings],
                "warning": getattr(sc, "warning", "") or "",
                "name": os.path.basename(name),
            })
        except Exception as e:
            self.send_json({"error": str(e)}, 400)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass


def serve(host="127.0.0.1", port=8765):
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def main(argv=None):
    if getattr(sys, "frozen", False):
        _quiet_stdio()
    ap = argparse.ArgumentParser(description="MapForge 本地工作台")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--token", default=None, help="固定访问令牌（默认随机）")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    global TOKEN
    if a.token:
        TOKEN = a.token

    port = a.port
    for _ in range(20):
        try:
            srv = serve(a.host, port)
            break
        except OSError:
            port += 1
    else:
        raise SystemExit("找不到可用端口")

    url = "http://%s:%d/?t=%s" % (a.host, port, TOKEN)
    print("MapForge 已启动：%s" % url)
    print("按 Ctrl+C 停止")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
