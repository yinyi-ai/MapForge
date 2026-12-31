# -*- coding: utf-8 -*-
"""本地 Web 工作台：一条命令启动图形界面。

    python -m wmtsdl.webui                 # 启动并打开浏览器
    python -m wmtsdl.webui --port 9000 --no-browser

只依赖标准库的 HTTP 服务，下载/拼接/匀色/去水印/导出全部复用本包既有模块。
监听 127.0.0.1，接口需要启动时生成的随机 token，避免本机其它网页调用。
"""
import argparse
import base64
import errno
import socket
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
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse, quote

from . import balance as bal
from . import capabilities as caps
from .custom import custom_source
from . import downloader as dl
from . import geotiff
from . import grid as gridmod
from . import mbtiles, production
from . import mosaic as mos
from . import regions
from . import __version__, wm_review


def _base_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE = _base_dir()
WEB_DIR = os.path.join(BASE, "wmtsdl", "web")
CONF_PATH = os.path.join(os.path.expanduser("~"), ".wmtsdl", "config.json")
TOKEN = secrets.token_urlsafe(18)
_CAPS_CACHE = {}
_TIME_CACHE = OrderedDict()
_PROXY_CACHE = {}
_RAW_TILE_CACHE = {}
_PROXY_DL_CACHE = {}
_INFLIGHT = {}
_PROXY_SEM = threading.Semaphore(16)
_FJ_SEM = threading.Semaphore(6)


def _get_proxy_dl(url_str, info_obj, time_v, tk_str, tk_prm, proxy):
    key = (url_str, info_obj.layer or "", time_v or "", tk_prm, tk_str or "", proxy or "")
    with _CAPS_LOCK:
        d_obj = _PROXY_DL_CACHE.get(key)
    if d_obj is None:
        d_obj = dl.Downloader(url_str, info_obj.layer or "", (info_obj.styles[0] if info_obj.styles else "default"), caps.pick_format(info_obj), info_obj.tilematrixset, tk=tk_str or None, tk_param=tk_prm, time_value=time_v or None, matrix_ids=info_obj.matrix_id_map(), proxy=proxy, workers=1, delay=0, retries=2, timeout=7)
        with _CAPS_LOCK:
            if len(_PROXY_DL_CACHE) > 64:
                _PROXY_DL_CACHE.clear()
            _PROXY_DL_CACHE[key] = d_obj
    return d_obj
_CAPS_LOCK = threading.Lock()
STREAM_PIXELS = 100_000_000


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
    if isinstance(provider,dict) and (provider["id"]=="custom" or not provider.get("tk_param","tk")):
        return ""
    env = os.environ.get("WMTSDL_TK")
    if env:
        return env
    tks = load_conf().get("tk") or {}
    if isinstance(provider, dict):
        return tks.get(provider["id"]) or tks.get(_tk_key(provider)) or (tks.get("fjmap_2026") if _tk_key(provider)=="fjmap" else "") or ""
    return tks.get(provider) or ""

def get_caps(url, layer="", tk=None, tk_param="tk", refresh=False, proxy=None, xyz_cfg=None):
    if "{z}" in url.lower() and "{x}" in url.lower():
        return caps.make_xyz_info(url, **(xyz_cfg or {}))
    key = (url.rstrip("?"), layer or "", proxy or "", tk_param, production.fingerprint(tk))
    if not refresh:
        with _CAPS_LOCK:
            hit = _CAPS_CACHE.get(key)
        if hit is not None:
            return hit
    first_tk = (dl._parse_tks(tk) or [None])[0]
    info = caps.fetch_capabilities(url, layer, tk=first_tk, tk_param=tk_param, refresh=refresh, proxy=proxy)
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
        self.reviews = OrderedDict()
        self.cancel = production.Control()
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

    def remember_review(self, files):
        # Keep only report paths generated by this service, never accept a path from the URL.
        ident = secrets.token_hex(16)
        with self.lock:
            self.reviews[ident] = {f.name:f.resolve() for f in files}
            while len(self.reviews)>80:
                self.reviews.popitem(last=False)
        return ident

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
                "cancelled": self.cancelled, "paused": not self.cancel.gate.is_set(),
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
                 workers=18, timeout=6, proxy=None, declared_only=False):
    lon, lat = center
    if getattr(info, "is_xyz", False) or declared_only:
        return [{"l": L, "state": "ok", "res": info.grid(L).res_deg(), "res_m": info.grid(L).res_m(lat), "msg": ""} for L in info.level_list], list(info.level_list)
    style = info.styles[0] if info.styles else "default"
    d = dl.Downloader(url, info.layer or "", style, caps.pick_format(info),
                      info.tilematrixset, tk=tk or None, tk_param=tk_param,
                      time_value=time_value or None,
                      matrix_ids=info.matrix_id_map(), proxy=proxy,
                      workers=1, delay=0, retries=1, timeout=timeout)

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
    if not data:
        return None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return not dl.is_blank(im)
    except Exception:
        return None

def probe_times(info, url, tk, tk_param, bbox, level=None, workers=16, timeout=8, proxy=None):
    times = info.time_values or []
    if not times:
        return []
    w, s, e, n = bbox
    L = int(level or 0)
    if L not in info.levels:
        L = max(info.level_list)
    g = info.grid(L)
    c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
    key = (url.rstrip("?"), info.layer or "", info.tilematrixset, tuple(times),
           L, c0, c1, r0, r1, tk_param, production.fingerprint(tk), proxy or "")
    with _CAPS_LOCK:
        hit = _TIME_CACHE.get(key)
        if hit is not None and time.monotonic() < hit[0]:
            _TIME_CACHE.move_to_end(key)
            return list(hit[1])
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
        d = dl.Downloader(url, info.layer or "", style, fmt, info.tilematrixset, tk=tk or None, tk_param=tk_param, time_value=tv, matrix_ids=mids, proxy=proxy, workers=1, delay=0, retries=1, timeout=timeout)
        failed = False
        for c, r in pts:
            try:
                ok, data, _, message = d.fetch(L, r, c)
                if not ok:
                    if not (message or "").startswith("HTTP 404 "):
                        failed = True
                    continue
                visible = _tile_has_content(data)
                if visible:
                    return tv, True
                if visible is None:
                    failed = True
            except Exception:
                failed = True
        return tv, None if failed else False
    avail_set = set()
    incomplete = False
    with ThreadPoolExecutor(max_workers=min(workers, len(times))) as ex:
        for tv, ok in ex.map(check_one, times):
            if ok:
                avail_set.add(tv)
            elif ok is None:
                incomplete = True
    if incomplete:
        raise ValueError("部分时相请求失败或影像无法读取，已保留原列表，请检查网络或代理后重试")
    avail = [tv for tv in times if tv in avail_set]
    with _CAPS_LOCK:
        _TIME_CACHE[key] = (time.monotonic() + 300, tuple(avail))
        _TIME_CACHE.move_to_end(key)
        while len(_TIME_CACHE) > 128:
            _TIME_CACHE.popitem(last=False)
    return avail

def _fmt_size(bytes_n):
    if bytes_n < 1024:
        return "%d B" % bytes_n
    if bytes_n < 1024**2:
        return "%.1f KB" % (bytes_n / 1024)
    mb = bytes_n / (1024.0 * 1024.0)
    return ("%.1f MB" % mb) if mb < 1024 else ("%.2f GB" % (mb / 1024.0))

def _validate_bbox(bbox):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise RuntimeError("范围格式无效")
    w, s, e, n = [float(v) for v in bbox]
    if not (-180.0 <= w < e <= 180.0 and -90.0 <= s < n <= 90.0):
        raise RuntimeError("经纬度范围无效（需满足 -180<=西<东<=180, -90<=南<北<=90）")
    return w, s, e, n


def _tiles_from_picked(g, info, level, picked_tiles):
    return gridmod.TileSelection(g, picked_tiles)


def _plan(g, bbox, cfg):
    """Use identical tile indices for the estimate, transfer and output grid."""
    picked = cfg.get("picked_tiles")
    if picked:
        jobs = gridmod.TileSelection(g,picked)
        return jobs.bounds, jobs, jobs
    bounds = g.bbox_to_tiles(*bbox)
    if cfg.get("clip") and cfg.get("polygons"):
        left,right,top,bottom = bounds
        if (right-left+1)*(bottom-top+1)>8_000_000:
            raise ValueError("裁剪范围过大，请降低层级或分区导出")
        jobs = regions.filter_tiles(g,*bounds,cfg["polygons"])
        return bounds, jobs, jobs
    return bounds, production.Rect(*bounds), None


def _size_warning(width,height,ts,cfg):
    if cfg.get("format") == "mbtiles":
        return ""
    # Bound the widest working band, including temporary buffers and halo rows.
    band = max(ts,1024 if cfg.get("watermark") else 512 if cfg.get("balance") else ts)
    bytes_per_pixel = 36 if cfg.get("balance") or cfg.get("watermark") else 12
    if width * min(height,band) * bytes_per_pixel > 2 * 1024**3:
        return "单条拼接带预计占用超过 2 GiB，请缩小东西跨度、降低层级或改用 MBTiles"
    return ""

def safe_error(e):
    if isinstance(e,dl.requests.RequestException):
        return "服务请求失败，请检查网络、代理与授权 ("+type(e).__name__+")"
    return str(e)

def run_job(cfg):
    qa = None
    files = []
    review_files = []
    def interrupted_report(status):
        if qa is None or not qa.base.get("main_status"):
            return
        if qa.base.get("change_status")=="running":
            qa.base["change_status"] = status
        elif qa.base["main_status"]!="completed":
            qa.base["main_status"] = status
        try:
            qa.save(files+review_files)
        except OSError:
            TASK.log("报告更新失败，已保留此前写入的质检记录")

    try:
        TASK.set(t0=time.time(), stage="prepare")
        TASK.log("准备开始")

        # --- 解析服务
        custom = (cfg.get("custom_url") or "").strip()
        if custom:
            provider, ds = custom_source(custom, cfg.get("tk_param", "tk"))
        else:
            provider = pick_provider(cfg.get("provider"))
            if not provider:
                raise RuntimeError("未知服务商")
            ds = pick_dataset(provider, cfg.get("dataset"))
            if not ds:
                raise RuntimeError("未知数据集")

        tk = resolve_tk(provider, cfg.get("tk") or "")
        tk_param = provider.get("tk_param", "tk")
        proxy = (cfg.get("proxy") or "").strip() or None
        want_layer = (cfg.get("layer") or "").strip()
        xyz_cfg = {"min_l": ds.get("min_level", 1), "max_l": ds.get("max_level", 18), "fmt": ds.get("fmt", "png"), "title": ds["label"]} if (ds.get("xyz") or "{z}" in ds["url"].lower()) else None
        TASK.log("服务：%s / %s" % (provider["name"], ds["label"]))
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=tk_param, refresh=False, proxy=proxy, xyz_cfg=xyz_cfg)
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
                                          center, proxy=proxy)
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
        bbox = (w,s,e,n)
        (c0,c1,r0,r1),jobs,allow_tiles = _plan(g,bbox,cfg)
        polygons = cfg.get("polygons") or []
        do_clip = bool(cfg.get("clip") and polygons)
        if cfg.get("picked_tiles"):
            w,s,e,n = mos.bbox_of(g,c0,c1,r0,r1)
            TASK.log("按自选瓦片区域：共 %d 张瓦片" % len(jobs))
        elif do_clip:
            TASK.log("按行政/矢量边界裁剪：仅需 %d 张瓦片" % len(jobs))
        px_w = (c1 - c0 + 1) * g.ts
        px_h = (r1 - r0 + 1) * g.ts
        warning = _size_warning(px_w,px_h,g.ts,cfg)
        if warning:
            raise ValueError(warning)
        TASK.log("瓦片 %d 张，成图 %dx%d" % (len(jobs), px_w, px_h))
        TASK.set(meta=dict(TASK.meta, **{
            "level": level, "tiles": len(jobs), "w": px_w, "h": px_h,
            "res_m": g.res_m((s + n) / 2.0), "bbox": [w, s, e, n],
            "times": [tv] if tv else [],
        }))

        from pathlib import Path
        from PIL import Image
        from . import production as prod
        if tv and info.time_values and tv not in info.time_values:
            raise ValueError("所选时相不在此数据源中，请重新选择")
        fmt = cfg.get("format") or "tiff"
        target = str(cfg.get('target') or '').strip()
        if target and fmt != 'tiff':
            raise ValueError("重投影请选择 GeoTIFF")
        if target:
            prod.projection(target)
            if not prod.gdal_dir():raise ValueError("未检测到 GDAL")
        if fmt not in ("jpg","tiff","both","mbtiles"):
            raise ValueError("无效的输出格式")
        # Reusing a named job is intentional only for identical source grids.
        name = prod.safe_name(cfg.get('name'))
        base = Path(cfg.get("out") or Path.home()/"Desktop"/"天地图成果") / name
        def work_key(date):
            identity = [ds["url"], info.layer, info.tilematrixset, info.styles,
                        info.supported_crs, info.tile_size, date, ds.get("overlay_url")]
            if custom and tk:
                identity.extend([tk_param, prod.fingerprint(tk)])
            return prod.fingerprint(identity)

        sig = work_key(tv)
        work = base / "_work" / sig
        work.mkdir(parents=True, exist_ok=True)
        if cfg.get('live') and shutil.disk_usage(work).free<px_w*px_h*3+5_000_000_000:
            raise ValueError('输出盘空间不足，请更换目录')
        stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(2)
        result = base / stamp
        result.mkdir()
        TASK.set(out=str(result))
        TASK.log("输出 " + str(result))
        qa = prod.Quality(result, TASK, provider["name"], ds["label"], info, tv, cfg, sig)
        min_l = max(min(info.level_list), min(level,int(cfg.get("min_level") or level))) if fmt=="mbtiles" else level
        overlay_dir = None
        ov_url = ds.get('overlay_url') if cfg.get('overlay') else None
        ov_info = None
        if ov_url:
            ov_info = get_caps(ov_url,"",tk=tk or None,tk_param=tk_param,proxy=proxy)
            overlay_dir = work / "t_ov"
        ranges = []
        total_jobs = 0
        for z in [level]+[z for z in info.level_list if min_l<=z<level]:
            gz = info.grid(z)
            if z == level:
                (a,b,c,h),selected = (c0,c1,r0,r1),jobs
            else:
                (a,b,c,h),selected,_ = _plan(gz,bbox,cfg)
            ranges.append((z,gz,a,b,c,h,selected))
            total_jobs += len(selected)
        if not total_jobs:
            raise ValueError("范围内无有效瓦片")
        if cfg.get("picked_tiles") and total_jobs > 1_000_000 and total_jobs*30000 > shutil.disk_usage(work).free:
            raise ValueError("所选瓦片估算下载量超过可用磁盘空间，请降低层级或分区下载")
        qa.plan(total_jobs)
        TASK.set(stage="download",total=total_jobs,cur=0)
        for z,gz,a,b,c,h,selected in ranges:
            for ov in ([False,True] if ov_info else [False]):
                src = ov_info if ov else info
                if z not in src.levels:
                    raise ValueError("注记图层不支持当前层级，请关闭注记")
                d = dl.Downloader(ov_url if ov else ds["url"],src.layer or "",
                    (src.styles or ["default"])[0],caps.pick_format(src),src.tilematrixset,
                    tk=tk or None,tk_param=tk_param,time_value=None if ov else tv,
                    matrix_ids=src.matrix_id_map(),proxy=proxy,workers=int(cfg.get('workers') or 12),
                    delay=float(cfg.get('delay') or 0),retries=max(0,min(10,int(cfg.get('retries',3)))),
                    timeout=25,log=TASK.log)
                d.tile_size=gz.ts
                d.repair_blank=bool(cfg.get('repair_blank')) and not ov
                qa.download(d,selected,overlay_dir if ov else work/"t",gz,ov)
        qa.base.update(main_status="running",width=px_w,height=px_h,bbox=[w,s,e,n])
        qa.save()
        if qa.valid == 0:
            raise ValueError("没有可用影像，已停止导出。请检查范围、时相或授权并查看质检报告。")
        if qa.problems:
            TASK.log("存在缺失或疑似空白，成果标为待复核")
        TASK.set(stage="mosaic",cur=0,total=len(jobs))
        prev = work / "preview.jpg"
        if fmt=="mbtiles":
            TASK.set(stage="export",cur=0,total=total_jobs)
            mb = result/(name+".mbtiles")
            res=mbtiles.build_mbtiles(work/"t",info,ranges,str(mb)+".part",name=name,
                bbox=[w,s,e,n],overlay_dir=overlay_dir,progress=lambda i,t:TASK.set(cur=i,total=t),cancel=TASK.cancel)
            if TASK.cancel.is_set():
                raise InterruptedError
            os.replace(str(mb)+".part",mb)
            files.append(mb)
            prev=None
        else:
            stream = px_w>mos.JPEG_LIMIT or px_h>mos.JPEG_LIMIT or px_w*px_h>STREAM_PIXELS
            temp=work/"export.part.tif"
            TASK.log("流式无损拼接 %dx%d" % (px_w,px_h))
            with tempfile.SpooledTemporaryFile(max_size=512*1024, mode="w+", encoding="utf8",
                                               newline="", dir=work) as index:
                review = wm_review.Review(index,g,c0,r0) if cfg.get("watermark") else None
                res=mos.mosaic_stream(work/"t",info,g,c0,c1,r0,r1,str(temp),
                    preview_jpg=str(prev),raw_preview=str(work/"source.jpg") if (cfg.get("balance") or review or overlay_dir) else None,
                    do_balance=bool(cfg.get('balance')),do_watermark=bool(review),overlay_dir=overlay_dir,
                    wm_observer=review.observe if review else None,
                    clip_polygons=polygons if do_clip else None,allow_tiles=allow_tiles,
                    progress=lambda i,t:TASK.set(cur=i,total=t),
                    stage_cb=lambda st,i,t:TASK.set(stage=st,cur=i,total=t),
                    cancel=TASK.cancel,log=TASK.log)
                if TASK.cancel.is_set() or res['kind']=='cancelled':
                    raise InterruptedError
                if res.get("missing",0)>qa.main_missing:
                    raise ValueError("拼接时部分文件不可读，请补片后重试")
                if res.get("balance_skipped"):
                    qa.base["balance_skipped"] = res["balance_skipped"]
                    TASK.set(meta=dict(TASK.meta, balance_skipped=res["balance_skipped"]))
                if review:
                    review_files=review.save(result,res)
                    qa.base["watermark"] = res["wm_review"]
                    TASK.set(meta=dict(TASK.meta,wm_done=res["wm_done"],
                                       wm_review=res["wm_review"],
                                       wm_stamp=TASK.remember_review(review_files) if review_files else None))
                    qa.save(review_files)
            TASK.set(stage="export",cur=0,total=0)
            tif=result/(name+".tif")
            x0,y0,_,_=mos._georef(g,c0,r0,0,0)
            unit=g.span/g.ts
            wkt=mos._wkt_for(info)
            if target:
                prod.warp(temp,tif,target,TASK)
                temp.unlink(missing_ok=True)
                files.append(tif)
            elif fmt!='jpg' or stream:
                temp.replace(tif)
                files.append(tif)
            if fmt in ('jpg','both'):
                if stream:
                    TASK.log("大幅面改为 BigTIFF 和 VRT，两者请放在同一目录")
                    files.append(prod.sidecar(tif,px_w,px_h,x0,y0,unit,wkt))
                else:
                    jpg=result/(name+'.jpg')
                    with Image.open(tif if fmt=='both' else temp) as im:
                        im.save(jpg,quality=95,subsampling=0)
                    jpg.with_suffix('.jgw').write_text(f"{unit}\n0\n0\n{-unit}\n{x0+unit/2}\n{y0-unit/2}\n",'ascii')
                    jpg.with_suffix('.prj').write_text(wkt,'utf8')
                    files.append(jpg)
                    temp.unlink(missing_ok=True)
        qa.base["main_files"] = [f.name for f in files]
        if TASK.cancel.is_set():
            raise InterruptedError
        qa.base["main_status"] = "completed"
        if cfg.get("previous") and cfg.get("previous_time") and fmt=="tiff" and not target:
            qa.base["change_status"] = "running"
            qa.save(files+review_files)
            if TASK.cancel.is_set():
                raise InterruptedError
            earlier = work_key(cfg['previous_time'])
            prior=base.parent/prod.safe_name(cfg['previous'])/'_work'/earlier/'t'
            if not prior.is_dir():
                raise ValueError("本期已导出。缺少前期瓦片，未生成建筑增减候选图")
            diff=result/'建筑增减候选.tif'
            stats=prod.difference(prior,work/'t',diff,info,g,(c0,c1,r0,r1),polygons if do_clip else [],
                            allow_tiles,cfg.get('change') or {'threshold':cfg.get('threshold') or 30},TASK)
            if TASK.cancel.is_set():
                raise InterruptedError
            qa.base['change']=dict(stats,previous_time=cfg['previous_time'])
            qa.base["change_status"] = "completed"
            TASK.set(meta=dict(TASK.meta,change=stats))
            files.append(diff)
        files = files + review_files
        review_files = []
        qa.base.update(elapsed_sec=round(time.time()-TASK.t0,2),output_bytes=sum(f.stat().st_size for f in files),width=px_w,height=px_h)
        qa.save(files)
        files.append(qa.path)
        wm = qa.base.get("watermark", {})
        review_needed = qa.problems or wm.get("pending") or wm.get("skipped") or qa.base.get("balance_skipped")
        TASK.log("已导出，请查看质检报告中的复核项" if review_needed else "质检通过，导出完成")
        TASK.set(files=list(map(str,files)),preview_file=str(prev or ""),meta=dict(TASK.meta,compare=bool(prev and (cfg.get("balance") or cfg.get("watermark") or overlay_dir)),
                 sizes={str(f):_fmt_size(f.stat().st_size) for f in files}),done=True,t1=time.time())
    except InterruptedError:
        interrupted_report("cancelled")
        TASK.log("任务已停止，已下载瓦片保留")
        TASK.set(cancelled=True,done=True,t1=time.time())
    except Exception as e:
        err = safe_error(e)
        interrupted_report("failed")
        TASK.set(error=err, done=True, t1=time.time())
        TASK.log("出错：%s" % err)
    finally:
        try:
            RUN_LOCK.release()
        except RuntimeError:
            pass


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "MapForge/" + __version__
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---- 基础输出
    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        for key,value in (extra or {}).items():
            self.send_header(key,str(value))
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy","no-referrer")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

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
            if (qs.get("t") or [""])[0] != TOKEN:
                return self._send(403,"当前链接已失效，请双击 MapForge.exe，使用新打开的标签页。".encode("utf-8"),"text/plain; charset=utf-8")
            return self.send_file(os.path.join(WEB_DIR, "index.html"),
                                  "text/html; charset=utf-8")
        if p in ("/label.js","/label.css"):
            return self.send_file(os.path.join(WEB_DIR,p[1:]),
                ("application/javascript" if p.endswith(".js") else "text/css")+"; charset=utf-8")
        if p == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if not p.startswith("/api/"):
            return self._send(404, b"not found", "text/plain")
        if not self._auth(qs):
            return

        if p == "/api/watermark-review":
            stamp = qs.get("id", [""])[0]
            name = "水印待复核.csv" if "csv" in qs else "水印复核.html"
            with TASK.lock:
                path = TASK.reviews.get(stamp,{}).get(name)
            if not path or not path.is_file() or path.resolve()!=path:
                return self._send(404, "链接已过期，请从原输出目录打开水印复核文件。".encode(), "text/plain; charset=utf-8")
            if "csv" in qs:
                return self.send_file(path, "text/csv; charset=utf-8")
            try:
                with open(path, encoding="utf8") as f:
                    page = f.read().replace('href="水印待复核.csv"',
                        f'href="?id={stamp}&amp;t={quote(TOKEN)}&amp;csv=1"')
            except OSError:
                return self._send(404, b"no review", "text/plain")
            return self._send(200, page.encode(), "text/html; charset=utf-8",
                              {"Content-Security-Policy":"default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'"})

        if p == "/api/watermark-demo":
            for folder in (os.path.join(BASE,"docs"),os.path.dirname(BASE)):
                gallery=os.path.join(folder,"去水印实测对照.html")
                if os.path.isfile(gallery):
                    return self.send_file(gallery,"text/html; charset=utf-8")
            return self._send(404,"请使用含实测样例的便携包。".encode("utf8"),"text/plain; charset=utf-8")

        if p == "/api/status":
            try:
                since = int((qs.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            return self.send_json(TASK.snap(since))


        if p == "/api/preview":
            src = TASK.preview_file
            if src and "raw" in qs:src=os.path.join(os.path.dirname(src),"source.jpg")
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
                return self.send_json({"error": safe_error(e)}, 500)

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
                return self.send_json({"error": safe_error(e)}, 400)

        if p == "/api/services":
            from . import samples
            provs = load_providers()
            conf = load_conf()
            tks = dict(conf.get("tk") or {})
            tk_out = {}
            for x in provs:
                k = resolve_tk(x)
                if k:
                    tk_out[x["id"]] = k
            desktop = os.path.join(os.path.expanduser("~"), "Desktop")
            return self.send_json({
                "gdal": bool(production.gdal_dir()), "providers": [{
                    "id": x["id"], "name": x["name"],
                    "scope_adcode": x.get("scope_adcode") or "",
                    "scope_name": x.get("scope_name") or "",
                    "center": x.get("center") or [116.4, 39.9],
                    "datasets": [{
                        "short": d.get("short") or d["label"],
                        "label": d["label"],
                        "url": d.get("url") or "",
                        "kind": d.get("kind") or "image",
                        "has_overlay": bool(d.get("overlay_url")),
                        "xyz": bool(d.get("xyz")),
                        "min_level": d.get("min_level", 1),
                        "max_level": d.get("max_level", 18),
                        "fmt": d.get("fmt", "png"),
                    } for d in x["datasets"]],
                    "tk_param": x.get("tk_param", "tk"),
                } for x in provs],
                "tk": tk_out,
                "desktop": desktop,
                "has_demo": all((samples.DEMO/name).is_file() for name in ("A.png", "B.png", "labels.json")),
                "default_out": os.path.join(desktop, "天地图成果"),
            })

        return self.send_json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if not self._auth(qs):
            return
        life = getattr(getattr(self, "server", None), "lifetime", None)
        if life is None:
            return self._post(u, qs)
        if not life.begin():
            self.close_connection = True
            return self.send_json({"error":"工作台正在退出"}, 503)
        try:
            return self._post(u, qs)
        finally:
            life.end()

    def _post(self, u, qs):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if u.path=="/api/samples":
                if not 0<n<=60_000_000:
                    return self.send_json({"error":"请缩小视野后再试"},413)
                from . import samples
                try:
                    return self.send_json(samples.handle(json.loads(self.rfile.read(n))))
                except (ValueError,KeyError,TypeError,OSError,AttributeError) as e:
                    return self.send_json({"error":str(e) if isinstance(e,ValueError)
                                           else "样本读写失败，请检查文件和目录权限"},400)
            if u.path=="/api/change":
                if not 0<n<=42_000_000:
                    return self.send_json({'error':'预览数据过大或为空'},413)
                from . import change
                from PIL import Image
                params={k:v[0] for k,v in qs.items()}
                try:
                    start=time.perf_counter()
                    png,stats=change.preview(self.rfile.read(n),params)
                except (ValueError,OSError,Image.DecompressionBombError):
                    return self.send_json({'error':'预览影像或参数无效，请缩小窗口后重试'},400)
                if not stats['valid']:
                    return self.send_json({'error':'没有重叠的有效影像'},400)
                elapsed=round(time.perf_counter()-start,2)
                if 'instances' in stats:
                    return self.send_json(dict(image=base64.b64encode(png).decode('ascii'),
                        objects=stats['objects'],instances=stats['instances'],elapsed=elapsed,
                        network=stats['from_network'],geometry=stats['from_geometry'],
                        filtered=stats['filtered'],filterReasons=stats['filter_reasons']))
                return self._send(200,png,'image/png',{'X-Objects':stats['retained'],
                    'X-Filtered':stats.get('filtered',0),
                    'X-Elapsed':elapsed,'X-Network':stats.get('from_network',0),
                    'X-Block-Roofs':stats['block_roofs'],
                    'X-Metal-Roofs':stats['metal_roofs'],
                    'X-Surface-Roofs':stats['surface_roofs'],
                    'X-Percent':round(100*stats['pixels']/stats['valid'],2),
                    'X-Review-Boxes':json.dumps(stats['boxes'],separators=(',',':')),
                    'X-Change-Stats':json.dumps(stats['objects'])})
            raw = self.rfile.read(n) if n else b"{}"
            body = json.loads(raw or b"{}")
        except Exception:
            return self.send_json({"error": "请求体不是合法 JSON"}, 400)

        try:
            fn = {
                "/api/maptile": self.api_maptile,
                "/api/search": self.api_search,
                "/api/regions": self.api_regions,
                "/api/probe": self.api_probe,
                "/api/probe_times": self.api_probe_times,
                "/api/estimate": self.api_estimate,
                "/api/start": self.api_start,
                "/api/cancel": self.api_cancel,
                "/api/pause": self.api_pause,
                "/api/benchmark": self.api_benchmark,
                "/api/open": self.api_open,
                "/api/save_tk": self.api_save_tk,
                "/api/scope": self.api_scope,
                "/api/page": self.api_page,
                "/api/quit": self.api_quit,
            }.get(u.path)
            if not fn:
                return self.send_json({"error": "unknown endpoint"}, 404)
            fn(body)
        except Exception as e:
            pass
            self.send_json({"error": safe_error(e)}, 500)

    # ---- API
    def api_regions(self, body):
        proxy = body.get("proxy")
        code = str(body.get("bound") or body.get("adcode") or "100000")
        if not code.isdecimal() or len(code)>12:
            raise ValueError("行政区代码无效")
        if body.get("bound"):
            return self.send_json(dict(ok=True,**regions.get_region_scope(code,proxy=proxy)))
        return self.send_json(dict(ok=True,items=regions.list_children(code,proxy=proxy)))

    def api_search(self, body):
        tk=(body.get("tk") or "").strip() or resolve_tk(pick_provider("tdt_national"))
        if not tk:raise ValueError("请先填写国家天地图许可密钥")
        data=regions.search_tianditu(str(body["q"]).strip(),dl._parse_tks(tk)[0],proxy=body.get("proxy"))
        if body.get('scope_adcode')=='350000':
            x,y,u,v=data['bbox']
            if u<115.5 or x>121 or v<23.3 or y>28.6:raise ValueError("范围超出福建，请切换国家天地图")
        self.send_json(dict(data,ok=True))

    def api_maptile(self, body):
        self._handle_tile_proxy({k:[str(v)] for k,v in body.items() if v is not None})

    def _handle_tile_proxy(self, qs):
        try:
            z = max(0, min(18, int((qs.get("z") or ["4"])[0])))
            x = max(0, min((1 << z) - 1, int((qs.get("x") or ["0"])[0])))
            y = max(0, min((1 << z) - 1, int((qs.get("y") or ["0"])[0])))
        except ValueError:
            return self._send(400, b"bad z/x/y", "text/plain")

        pid = (qs.get("provider") or [""])[0].strip()
        ds_id = (qs.get("dataset") or [""])[0].strip()
        cu = (qs.get("custom_url") or [""])[0].strip()
        want_layer = (qs.get("layer") or [""])[0].strip()
        tv = (qs.get("time") or [""])[0].strip()
        ov_on = (qs.get("overlay") or ["0"])[0] == "1"
        kind_q = (qs.get("kind") or ["image"])[0]
        proxy = (qs.get("proxy") or [""]).strip() if isinstance(qs.get("proxy"), str) else ((qs.get("proxy") or [""])[0].strip() or None)
        tk_raw = (qs.get("tk") or [""])[0].strip()

        prov = pick_provider(pid) if pid and not cu else None
        ds = pick_dataset(prov, ds_id) if prov and ds_id else None
        if not tk_raw and prov:
            tk_raw = resolve_tk(prov, "")
        first_tk = (dl._parse_tks(tk_raw) or [""])[0]
        param = (qs.get("tk_param") or ["tk"])[0] if cu else None
        if cu:
            try:
                _, ds = custom_source(cu, param)
                cu = ds["url"]
            except ValueError:
                return self._send(400, b"bad tile source", "text/plain")

        ckey = (cu or pid, ds_id, want_layer, tv, ov_on, kind_q, param, production.fingerprint(first_tk), proxy or "", z, x, y)
        with _CAPS_LOCK:
            hit = _PROXY_CACHE.get(ckey)
        if hit is not None:
            return self._send(200, hit[0], hit[1])

        from PIL import Image
        def _tile_ok(raw_bytes, allow_blank=False):
            if not raw_bytes or len(raw_bytes) < 100:
                return False
            if allow_blank:
                return True
            try:
                with Image.open(io.BytesIO(raw_bytes)) as tim:
                    return not dl.is_blank(tim)
            except Exception:
                return False

        def _fetch_one(d_obj, url_k, tv_k, L, row, col, allow_blank=False):
            rk = (url_k,proxy,allow_blank,d_obj.layer,d_obj.tms,d_obj.tk_param,tuple(d_obj.tks), tv_k or "", L, row, col)
            with _CAPS_LOCK:
                cached = _RAW_TILE_CACHE.get(rk)
            if cached is not None:
                return cached
            with _CAPS_LOCK:
                ev = _INFLIGHT.get(rk)
                is_owner = (ev is None)
                if is_owner:
                    ev = threading.Event()
                    _INFLIGHT[rk] = ev
            if not is_owner:
                ev.wait(timeout=15)
                with _CAPS_LOCK:
                    return _RAW_TILE_CACHE.get(rk)
            data_out = None
            try:
                sem = _FJ_SEM if "fjmap.net" in url_k else _PROXY_SEM
                with sem:
                    ok, data, ext, _ = d_obj.fetch(L, row, col)
                if ok and _tile_ok(data, allow_blank=allow_blank):
                    data_out = data
                    with _CAPS_LOCK:
                        if len(_RAW_TILE_CACHE) > 800:
                            _RAW_TILE_CACHE.clear()
                        _RAW_TILE_CACHE[rk] = data_out
            finally:
                with _CAPS_LOCK:
                    _INFLIGHT.pop(rk, None)
                ev.set()
            return data_out

        def _crop_subtile(raw_bytes, dz, tx, ty):
            sc = 1 << dz
            sub = 256.0 / sc
            sx = (tx & (sc - 1)) * sub
            sy = (ty & (sc - 1)) * sub
            with Image.open(io.BytesIO(raw_bytes)) as tim:
                im = mos.on_white(tim).crop((sx, sy, sx + sub, sy + sub)).resize((256, 256), Image.BILINEAR)
                ob = io.BytesIO()
                im.save(ob, format="JPEG", quality=86)
                return ob.getvalue(), "image/jpeg"

        def _compose_merc_or_geo(url_str, info_obj, time_v, tk_str, tk_prm, ov_url_str=None):
            if not info_obj.levels:
                return None
            min_l, max_l = min(info_obj.level_list), max(info_obj.level_list)
            is_lbl = (kind_q == "label")
            if info_obj.crs_kind == "merc":
                if z < min_l:
                    return None
                d0 = _get_proxy_dl(url_str, info_obj, time_v, tk_str, tk_prm, proxy)
                ov_i = None
                if ov_url_str:
                    try:
                        ov_i = get_caps(ov_url_str, "", tk=tk_str or None, tk_param=tk_prm, proxy=proxy)
                    except Exception:
                        ov_i = None
                if z > max_l:
                    dz = z - max_l
                    if dz > 5:
                        return None
                    b0 = _fetch_one(d0, url_str, time_v, max_l, y >> dz, x >> dz, allow_blank=is_lbl)
                    if not b0:
                        return None
                    b0 = _crop_subtile(b0, dz, x, y)[0]
                    b1 = None
                    if ov_i and z in ov_i.levels:
                        d1 = _get_proxy_dl(ov_url_str, ov_i, None, tk_str, tk_prm, proxy)
                        b1 = _fetch_one(d1, ov_url_str, None, z, y, x, allow_blank=True)
                elif ov_i and z in ov_i.levels:
                    d1 = _get_proxy_dl(ov_url_str, ov_i, None, tk_str, tk_prm, proxy)
                    with ThreadPoolExecutor(max_workers=2) as ex:
                        f0 = ex.submit(_fetch_one, d0, url_str, time_v, z, y, x, is_lbl)
                        f1 = ex.submit(_fetch_one, d1, ov_url_str, None, z, y, x, True)
                        b0, b1 = f0.result(), f1.result()
                else:
                    b0 = _fetch_one(d0, url_str, time_v, z, y, x, allow_blank=is_lbl)
                    b1 = None
                if not b0:
                    return None
                if b1:
                    try:
                        im0 = mos.on_white(Image.open(io.BytesIO(b0)))
                        im1 = Image.open(io.BytesIO(b1))
                        if im1.mode in ("RGBA", "LA") or (im1.mode == "P" and "transparency" in im1.info):
                            rg = im1.convert("RGBA")
                            im0.paste(rg, (0, 0), mask=rg.split()[-1])
                            obuf = io.BytesIO()
                            im0.save(obuf, format="JPEG", quality=86)
                            return obuf.getvalue(), "image/jpeg"
                    except Exception:
                        pass
                ct = "image/png" if b0[:4] == b"\x89PNG" else "image/jpeg"
                return b0, ct
            else:
                if z < min_l:
                    return None
                g_merc = gridmod.Grid(gridmod.MERC, z, 256)
                w, s, e, n = g_merc.tile_bounds(x, y)
                s, n = max(-85.05, s), min(85.05, n)
                Lz = max(min_l, min(max_l, z))
                g_geo = info_obj.grid(Lz)
                c0, c1, r0, r1 = g_geo.bbox_to_tiles(w, s, e, n)
                if (c1 - c0 + 1) * (r1 - r0 + 1) > 9:
                    return None
                d0 = _get_proxy_dl(url_str, info_obj, time_v, tk_str, tk_prm, proxy)
                jobs_g = [(cc, rr) for rr in range(r0, r1 + 1) for cc in range(c0, c1 + 1)]
                # A missing source tile is not a light-coloured roof.
                canvas = Image.new("RGBA", ((c1 - c0 + 1) * 256, (r1 - r0 + 1) * 256))
                got = 0
                for cc, rr in jobs_g:
                    bdata = _fetch_one(d0, url_str, time_v, Lz, rr, cc, allow_blank=is_lbl)
                    if bdata:
                        got += 1
                        with Image.open(io.BytesIO(bdata)) as tim:
                            canvas.paste(tim.convert("RGBA"), ((cc - c0) * 256, (rr - r0) * 256))
                if not got:
                    return None
                if ov_url_str:
                    try:
                        ov_i = get_caps(ov_url_str, "", tk=tk_str or None, tk_param=tk_prm, proxy=proxy)
                        if Lz in ov_i.levels:
                            d1 = _get_proxy_dl(ov_url_str, ov_i, None, tk_str, tk_prm, proxy)
                            for cc, rr in jobs_g:
                                bdata = _fetch_one(d1, ov_url_str, None, Lz, rr, cc, allow_blank=True)
                                if bdata:
                                    with Image.open(io.BytesIO(bdata)) as tim:
                                        if tim.mode in ("RGBA", "LA") or (tim.mode == "P" and "transparency" in tim.info):
                                            rg = tim.convert("RGBA")
                                            canvas.paste(rg, ((cc - c0) * 256, (rr - r0) * 256), mask=rg.split()[-1])
                    except Exception:
                        pass
                gox = g_geo.ox + c0 * g_geo.span
                goy = g_geo.oy - r0 * g_geo.span
                px0 = (w - gox) / g_geo.span * 256.0
                px1 = (e - gox) / g_geo.span * 256.0
                py0 = (goy - n) / g_geo.span * 256.0
                py1 = (goy - s) / g_geo.span * 256.0
                tile = canvas.crop((px0, py0, px1, py1)).resize((256, 256), Image.BILINEAR)
                obuf = io.BytesIO()
                if tile.getchannel("A").getextrema()[0]<255:
                    tile.save(obuf,format="PNG",compress_level=1)
                    return obuf.getvalue(),"image/png"
                tile.convert("RGB").save(obuf, format="JPEG", quality=86)
                return obuf.getvalue(), "image/jpeg"

        res_tile = None
        has_primary = False
        try:
            if cu:
                has_primary = True
                i_obj = get_caps(cu, want_layer, tk=first_tk or None, tk_param=param, proxy=proxy)
                res_tile = _compose_merc_or_geo(cu, i_obj, tv, first_tk, param)
            elif ds:
                need_tk = bool(prov.get("tk_param"))
                if (not need_tk) or first_tk:
                    has_primary = True
                    xyz_c = {"min_l": ds.get("min_level", 1), "max_l": ds.get("max_level", 18), "fmt": ds.get("fmt", "png"), "title": ds["label"]} if ds.get("xyz") else None
                    i_obj = get_caps(ds["url"], want_layer, tk=first_tk or None, tk_param=prov.get("tk_param", "tk"), proxy=proxy, xyz_cfg=xyz_c)
                    if z >= min(i_obj.level_list):
                        ov_u = ds.get("overlay_url") if ov_on else None
                        res_tile = _compose_merc_or_geo(ds["url"], i_obj, tv, first_tk, prov.get("tk_param", "tk"), ov_u)
                    else:
                        has_primary = False
        except Exception:
            res_tile = None

        if res_tile is not None:
            if res_tile[1]=="image/png":
                # Do not cache partial mosaics: refresh should retry gaps.
                with Image.open(io.BytesIO(res_tile[0])) as result:
                    if "A" in result.getbands() and result.getchannel("A").getextrema()[0]<255:
                        return self._send(200, res_tile[0], res_tile[1])
            with _CAPS_LOCK:
                if len(_PROXY_CACHE) > 1500:
                    _PROXY_CACHE.clear()
                _PROXY_CACHE[ckey] = res_tile
            return self._send(200, res_tile[0], res_tile[1])
        return self._send(404, b"", "text/plain")

    def _service(self, body):
        custom = (body.get("custom_url") or "").strip()
        if custom:
            return custom_source(custom, body.get("tk_param", "tk"))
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
        proxy = (body.get("proxy") or "").strip() or None
        want_layer = (body.get("layer") or "").strip()
        xyz_cfg = {"min_l": ds.get("min_level", 1), "max_l": ds.get("max_level", 18), "fmt": ds.get("fmt", "png"), "title": ds["label"]} if ds.get("xyz") else None
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"), refresh=bool(body.get("refresh")), proxy=proxy, xyz_cfg=xyz_cfg)
        center = body.get("center") or p.get("center") or [116.4, 39.9]
        bounds = info.wgs84_bbox if p.get("is_custom") else None
        if bounds:
            w, s, e, n = bounds
            center = [(w + e) / 2, (s + n) / 2]
        times = info.time_values or []
        if not tk and p.get("tk_param") and not p.get("is_custom") and not ds.get("xyz"):
            lat = center[1]
            levels = [{"l": L, "state": "need_tk", "res": info.grid(L).res_deg(), "res_m": info.grid(L).res_m(lat), "msg": "请先填入许可密钥"} for L in info.level_list]
            return self.send_json({"ok": True, "service": p["name"], "dataset": ds["label"], "layer": info.layer, "layers": info.layers, "title": info.title, "crs": "经纬度" if info.crs_kind == "geo" else "墨卡托", "tile_size": info.tile_size, "levels": levels, "usable": [], "best": None, "times": times, "time_count": len(times), "note": "请填入许可密钥 (tk) 以探测可用层级", "center": center, "has_tk": False})
        # A missing tile at one point cannot rule out a regional layer.
        levels, usable = probe_levels(info, ds["url"], tk, p.get("tk_param", "tk"),
                                      times[0] if times else None, center, proxy=proxy,
                                      declared_only=p.get("is_custom") and not bounds)
        if p.get("is_custom"):
            usable = [x["l"] for x in levels if x["state"] in ("ok", "nodata")]
        denied = [x["l"] for x in levels if x["state"] == "denied"]
        note = ""
        if denied and usable:
            note = "L%s 无权限" % ",".join(str(x) for x in denied)
        elif not usable and p.get("is_custom") and not denied:
            note = "未取得瓦片，请检查服务地址、图层范围和网络连接"
        elif not usable:
            note = "所有层级都取不到瓦片，请检查密钥"
        self.send_json({"ok": True, "service": p["name"], "dataset": ds["label"], "layer": info.layer, "layers": info.layers, "title": info.title, "crs": "经纬度" if info.crs_kind == "geo" else "墨卡托", "tile_size": info.tile_size, "levels": levels, "usable": usable, "best": max(usable) if usable else None, "times": times, "time_count": len(times), "note": note, "center": center, "bounds": bounds, "has_tk": bool(tk)})

    def api_probe_times(self, body):
        p, ds = self._service(body)
        tk = resolve_tk(p, body.get("tk") or "")
        want_layer = (body.get("layer") or "").strip()
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"), proxy=body.get("proxy"))
        times = info.time_values or []
        if not times:
            return self.send_json({"probed": True, "available": [], "total": 0})
        if not tk and not p.get("is_custom"):
            return self.send_json({"probed": False, "available": times, "total": len(times)})
        bbox = _validate_bbox(body["bbox"])
        level = int(body.get("level") or 0) or max(info.level_list)
        avail = probe_times(info, ds["url"], tk, p.get("tk_param", "tk"), bbox, level=level, proxy=body.get("proxy"))
        self.send_json({"probed": True, "available": avail, "total": len(times)})

    def api_estimate(self, body):
        p, ds = self._service(body)
        tk = resolve_tk(p, body.get("tk") or "")
        want_layer = (body.get("layer") or "").strip()
        xyz_cfg = {"min_l": ds.get("min_level", 1), "max_l": ds.get("max_level", 18), "fmt": ds.get("fmt", "png"), "title": ds["label"]} if ds.get("xyz") else None
        info = get_caps(ds["url"], want_layer, tk=tk or None, tk_param=p.get("tk_param", "tk"), proxy=body.get("proxy"), xyz_cfg=xyz_cfg)
        L = int(body.get("level") or 0) or max(info.level_list)
        if L not in info.levels:
            L = max(info.level_list)
        g = info.grid(L)
        min_l = max(min(info.level_list), min(L,int(body.get("min_level") or L)))
        parts = body.get("parts")
        tiles, largest, warning, large_stream = 0, {}, "", False
        for index,part in enumerate(parts or [body],1):
            cfg = dict(part,clip=True) if parts else body
            bbox = _validate_bbox(cfg["bbox"])
            bounds,jobs,_ = _plan(g,bbox,cfg)
            c0,c1,r0,r1 = bounds
            tiles += len(jobs)
            if body.get("format") == "mbtiles":
                for z in info.level_list:
                    if min_l <= z < L:
                        tiles += len(_plan(info.grid(z),bbox,cfg)[1])
            w,h = (c1-c0+1)*g.ts,(r1-r0+1)*g.ts
            issue = _size_warning(w,h,g.ts,body)
            if issue and not warning:
                warning = (f"第 {index} 个地块，" if parts else "") + issue
            large_stream |= max(w,h)>mos.JPEG_LIMIT or w*h>STREAM_PIXELS
            if not largest or w*h > largest["w"]*largest["h"]:
                largest = dict(w=w,h=h,cols=[c0,c1],rows=[r0,r1],
                               res_m=g.res_m((bbox[1]+bbox[3])/2))
        self.send_json(dict(largest,warning=warning,level=L,tiles=tiles,
                            res_deg=g.res_deg(),mb=tiles*0.03,large_stream=large_stream))

    def api_start(self, body):
        if not RUN_LOCK.acquire(blocking=False):
            return self.send_json({"error": "已有任务在运行"}, 409)
        if not body.get("bbox"):
            RUN_LOCK.release()
            return self.send_json({"error": "缺少范围"}, 400)
        TASK.reset()
        TASK.set(stage="prepare")
        TASK.cancel.clear()
        th = threading.Thread(target=run_job, args=(body,), daemon=True)
        th.start()
        self.send_json({"ok": True})

    def api_benchmark(self,body):
        """Choose a small number of representative tiles to plan a real-network run."""
        import math, statistics
        p=pick_provider('fjmap_2026')
        ds=p['datasets'][0]
        tk=resolve_tk(p,body.get("tk",""))
        if not tk:raise ValueError("请先设置福建 2026 的许可密钥")
        proxy=(body.get('proxy') or '').strip() or None
        info=get_caps(ds['url'],tk=tk,proxy=proxy,refresh=True)
        if info.crs_kind!='geo' or not info.time_values:
            raise ValueError('福建时相服务有变化，请手动选择图层与范围')
        lon,lat=119.28,26.055
        for z in sorted((v for v in info.level_list if 16<=v<=18),reverse=True):
            g=info.grid(z)
            x,y=g.tile_of(lon,lat)
            for tv in info.time_values[:3]:
                d=dl.Downloader(ds['url'],info.layer,(info.styles or ['default'])[0],
                       caps.pick_format(info),info.tilematrixset,tk=tk,time_value=tv,
                       matrix_ids=info.matrix_id_map(),proxy=proxy,workers=4,timeout=8,retries=0)
                def sample(pair):
                    dx,dy=pair
                    ok,b,_,msg=d.fetch(z,y+dy,x+dx)
                    return len(b) if ok and _tile_has_content(b) else 0
                if not sample((0,0)):continue
                with ThreadPoolExecutor(max_workers=4) as ex:
                    sizes=list(ex.map(sample,[(i,j) for i in (-72,-24,24,72) for j in (-72,-24,24,72)]))
                if sum(bool(v) for v in sizes)<8:continue
                avg=statistics.mean(sizes)
                side=min(420,max(96,round(math.sqrt(3_000_000_000/avg))))
                left,top=x-side//2,y-side//2
                w,_,_,n=g.tile_bounds(left,top)
                _,s,e,_=g.tile_bounds(left+side-1,top+side-1)
                return self.send_json(dict(level=z,bbox=[w,s,e,n],time=tv,tiles=side**2,
                    gb=round(avg*side**2/1e9,2),disk=round((avg+g.ts*g.ts*3)*side**2/1e9+1,1)))
        raise ValueError('未找到覆盖充分且可访问的时相，请确认授权和网络')

    def api_pause(self, body):
        if body.get("paused") and not TASK.cancel.stop.is_set():
            TASK.cancel.gate.clear()
        else:
            TASK.cancel.gate.set()
        self.send_json({"ok": True})

    def api_cancel(self, body):
        TASK.cancel.set()
        TASK.log("收到取消请求…")
        self.send_json({"ok": True})

    def api_open(self, body):
        path = body.get("path") or TASK.out
        if not path or not os.path.isdir(path):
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
            return self.send_json({"error": safe_error(e)}, 500)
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

    def api_page(self, body):
        key = body.get("id")
        if not isinstance(key, str) or not 1 <= len(key) <= 64:
            return self.send_json({"error":"页面编号无效"}, 400)
        life = getattr(self.server, "lifetime", None)
        if life:
            life.page(key, body.get("closed") is True)
        self.send_json({"ok": True})

    def api_quit(self, body):
        life = getattr(self.server, "lifetime", None)
        if RUN_LOCK.locked() or (life and not life.quit(RUN_LOCK)):
            return self.send_json({"error":"仍有任务或请求正在处理，请稍后退出"},409)
        self.send_json({"ok": True})
        if not life:
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def api_scope(self,body):
        self.send_json(production.read_features(body))

class LocalHTTPServer(ThreadingHTTPServer):
    # On Windows HTTPServer's SO_REUSEADDR can silently share a live port
    # with another MapForge instance. Each process owns a different token.
    allow_reuse_address = False
    allow_reuse_port = False

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(host="127.0.0.1", port=8765):
    return LocalHTTPServer((host, port), Handler)


def start_server(host, port):
    for candidate in range(port, min(port + 20, 65536)):
        try:
            return serve(host, candidate)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES, 10048, 10013):
                raise
    # All preferred ports busy or reserved. Ask the OS for a free one.
    return serve(host, 0)


def start_url(server):
    host, port = server.server_address[:2]
    return "http://%s:%d/?t=%s" % (host, port, quote(TOKEN, safe=""))


def main(argv=None):
    if getattr(sys, "frozen", False):
        _quiet_stdio()
    ap = argparse.ArgumentParser(description="MapForge 本地工作台")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--token", default=None, help="固定访问令牌（默认随机）")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.host not in ("localhost","127.0.0.1"):ap.error("仅支持本机访问")

    global TOKEN
    if a.token:
        TOKEN = a.token

    if not 0 <= a.port <= 65535:
        ap.error("端口必须在 0 到 65535 之间")
    from .lifecycle import Instance, Lifetime
    instance = Instance()
    if not instance.acquire(reopen=not a.no_browser):
        print("MapForge 已在运行，复用已有服务。")
        return
    try:
        with start_server(a.host, a.port) as srv:
            srv.timeout = 0.4
            srv.lifetime = life = Lifetime(auto=not a.no_browser)
            url = start_url(srv)
            print("MapForge 已启动：%s" % url)
            print("按 Ctrl+C 停止")
            def open_window():
                life.opening()
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            # Collapse simultaneous launches into one request.
            pending = instance.requested()
            if pending or not a.no_browser:
                open_window()
            next_check = time.monotonic() + 0.5
            while True:
                srv.handle_request()
                now = time.monotonic()
                if now >= next_check:
                    if instance.requested():
                        open_window()
                    if life.finished(RUN_LOCK):
                        break
                    next_check = now + 0.4
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        instance.close()


if __name__ == "__main__":
    main()
