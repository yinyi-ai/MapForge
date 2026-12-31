# -*- coding: utf-8 -*-
"""并发瓦片下载：WMTS/XYZ 双协议、多域名分流、多 tk 轮换、429 全局限流、HTTP 代理、快速续传。"""
import os
import random
import re
import threading
import time
from urllib.parse import quote

from .tile_image import is_blank
from .custom import HEADER_AUTH, auth_options
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:
    from pip._vendor import requests
HTTPAdapter=requests.adapters.HTTPAdapter

UA = "MapForge/2.0 (OGC WMTS/XYZ Client)"


def _expand_hosts(url):
    if "://t0.tianditu.gov.cn/" in url:
        return [url.replace("://t0.tianditu.gov.cn/", "://t%d.tianditu.gov.cn/" % i, 1) for i in range(8)]
    if "://server.arcgisonline.com/" in url:
        return [url, url.replace("://server.arcgisonline.com/", "://services.arcgisonline.com/", 1)]
    if "{s}" in url:
        return [url.replace("{s}", ch) for ch in ("a", "b", "c")]
    return [url]


def _parse_tks(tk):
    if not tk:
        return []
    return [k.strip() for k in re.split(r"[,;\s]+", str(tk)) if k.strip()]


class Downloader:
    def __init__(self, url, layer, style, fmt, tilematrixset,
                 tk=None, tk_param="tk", time_value=None,
                 matrix_ids=None, proxy=None,
                 workers=16, delay=0.0, retries=4, timeout=25, log=None):
        self.url = url
        self._urls = _expand_hosts(url)
        self.is_xyz = ("{z}" in url.lower() and "{x}" in url.lower())
        self.layer = layer
        self.style = style
        self.fmt = fmt
        self.tms = tilematrixset
        self.tks = _parse_tks(tk)
        self._tk_idx = 0
        self.tk_param = tk_param
        self.time_value = time_value
        self.matrix_ids = matrix_ids or {}
        self.proxy = (proxy or "").strip() or None
        self.workers = max(1, min(64, int(workers)))
        self.delay = max(0.0, float(delay))
        self.retries = retries
        self.timeout = timeout
        self.log = log
        self._local = threading.local()
        self._lock = threading.Lock()
        self._throttle_until = 0.0

    def _session(self):
        s = getattr(self._local, "sess", None)
        if s is None:
            s = requests.Session()
            ad = HTTPAdapter(pool_connections=32, pool_maxsize=32)
            s.mount("https://", ad)
            s.mount("http://", ad)
            s.headers.update({"User-Agent": UA})
            if self.proxy:
                s.trust_env = False
                s.proxies = {"http": self.proxy, "https": self.proxy}
            self._local.sess = s
        return s

    def params(self, L, row, col, tk=None):
        p = {
            "SERVICE": "WMTS",
            "VERSION": "1.0.0",
            "REQUEST": "GetTile",
            "LAYER": self.layer,
            "STYLE": self.style,
            "FORMAT": self.fmt,
            "TILEMATRIXSET": self.tms,
            "TILEMATRIX": self.matrix_ids.get(L, str(L)),
            "TILEROW": str(row),
            "TILECOL": str(col),
        }
        if self.time_value:
            p["TIME"] = self.time_value
        if tk and self.tk_param and self.tk_param not in HEADER_AUTH:
            p[self.tk_param] = tk
        return p

    def _xyz_url(self, tpl, L, row, col, tk=None):
        u = re.sub(r"\{z\}", str(L), tpl, flags=re.I)
        u = re.sub(r"\{x\}", str(col), u, flags=re.I)
        u = re.sub(r"\{-y\}", str((1 << L) - 1 - row), u, flags=re.I)
        u = re.sub(r"\{y\}", str(row), u, flags=re.I)
        if tk and "{tk}" in u:
            u = u.replace("{tk}", quote(tk, safe=""))
        return u

    def fetch(self, L, row, col):
        last = ""
        n_hosts = len(self._urls)
        base_idx = (col + row) % n_hosts
        sess = self._session()
        max_tries = self.retries + max(0, len(self.tks) - 1) + 1
        for attempt in range(max_tries):
            wait = self._throttle_until - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 15.0))
            tk_idx = self._tk_idx
            cur_tk = self.tks[tk_idx] if self.tks and tk_idx < len(self.tks) else None
            tpl = self._urls[(base_idx + attempt) % n_hosts]
            try:
                if self.is_xyz:
                    target_url = self._xyz_url(tpl, L, row, col, cur_tk)
                    prms = {self.tk_param: cur_tk} if (cur_tk and self.tk_param and self.tk_param not in HEADER_AUTH and "{tk}" not in tpl) else None
                else:
                    target_url = tpl
                    prms = self.params(L, row, col, cur_tk)
                r = sess.get(target_url, params=prms, timeout=self.timeout,
                             **auth_options(self.tk_param, cur_tk))
                ct = (r.headers.get("Content-Type") or "").lower()
                if r.status_code == 200 and ("image" in ct or self.is_xyz and len(r.content) > 64 and not r.content[:20].lstrip().startswith((b"<", b"{"))):
                    if "png" in ct or r.content[:4] == b"\x89PNG":
                        ext = "png"
                    elif "jpe" in ct or "jpg" in ct or r.content[:2] == b"\xff\xd8":
                        ext = "jpg"
                    else:
                        ext = "img"
                    return True, r.content, ext, ""
                if r.status_code == 200:
                    if cur_tk:
                        return False, None, None, "服务端返回非图片，请检查服务地址和认证方式"
                    return False, None, None, "服务端返回非图片(%s): %s" % (ct, r.text[:160])
                if r.status_code in (401, 403):
                    switched = False
                    with self._lock:
                        if self.tks and tk_idx == self._tk_idx and self._tk_idx + 1 < len(self.tks):
                            self._tk_idx += 1
                            switched = True
                            if self.log:
                                self.log("[下载] 密钥受限(%d)，自动切换至第 %d/%d 把备用密钥" % (r.status_code, self._tk_idx + 1, len(self.tks)))
                    if switched:
                        continue
                    if cur_tk:
                        return False, None, None, "HTTP %d 无权限，请核对密钥与图层授权" % r.status_code
                    hint = ""
                    try:
                        j = r.json()
                        hint = j.get("resolve") or j.get("msg") or ""
                    except Exception:
                        hint = r.text[:160]
                    return False, None, None, "HTTP %d 无权限：%s" % (r.status_code, hint)
                if r.status_code == 404:
                    return False, None, None, "HTTP 404 该格无影像（超出范围或本期无数据）"
                if r.status_code in (429, 503):
                    try:
                        ra = float(r.headers.get("Retry-After") or 2.0)
                    except ValueError:
                        ra = 2.0
                    ra = max(1.0, min(ra, 15.0))
                    with self._lock:
                        self._throttle_until = max(self._throttle_until, time.monotonic() + ra)
                    last = "HTTP %d 限流，退避 %.1fs" % (r.status_code, ra)
                    time.sleep(min(ra, 3.0))
                    continue
                last = "HTTP %d %s" % (r.status_code, ct)
            except requests.RequestException as e:
                last = "网络异常：" + type(e).__name__
            time.sleep((2 ** min(attempt, 4)) * 0.3 + random.random() * 0.25)
        return False, None, None, last

    def run(self, jobs, out_dir, level, progress=None, cancel=None, resume=True):
        """Bound outstanding work independently of the size of the job."""
        from concurrent.futures import wait, FIRST_COMPLETED
        from PIL import Image
        import io
        from pathlib import Path
        root = Path(out_dir) / str(level)
        root.mkdir(exist_ok=True, parents=True)
        total = len(jobs)
        done = skip = 0
        failed = []
        self.blank = []
        self.transferred = 0
        expected = getattr(self, 'tile_size', 256)

        def check(raw):
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (expected, expected):
                    raise ValueError('瓦片尺寸不匹配')
                im.load()
                return is_blank(im)

        def work(job):
            col, row = job
            folder = root / str(col)
            if cancel is not None and cancel.is_set():
                return 'cancel', 0, False, ''
            if resume:
                for ext in ('jpg','png','img'):
                    old = folder / f'{row}.{ext}'
                    if not old.is_file():
                        continue
                    try:
                        blank = check(old.read_bytes())
                        if not blank or not getattr(self, 'repair_blank', False):
                            return 'skip', 0, blank, ''
                    except (ValueError, OSError, SyntaxError):
                        pass
                    old.unlink(missing_ok=True)
            ok, data, ext, msg = self.fetch(level, row, col)
            if self.delay:
                time.sleep(self.delay)
            if not ok:
                return 'fail', 0, False, msg
            try:
                blank = check(data)
                folder.mkdir(exist_ok=True)
                tmp = folder / f'{row}.part'
                tmp.write_bytes(data)
                tmp.replace(folder / f'{row}.{ext}')
                return 'ok', len(data), blank, ''
            except (ValueError, OSError, SyntaxError) as e:
                return 'fail', 0, False, str(e)

        iterator = iter(jobs)
        pending = {}
        last = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while True:
                if cancel is not None and cancel.is_set():
                    for fut in pending:
                        fut.cancel()
                    break
                while len(pending) < self.workers * 3:
                    j = next(iterator, None)
                    if j is None:
                        break
                    pending[pool.submit(work, j)] = j
                if not pending:
                    break
                ready, _ = wait(pending, timeout=.3, return_when=FIRST_COMPLETED)
                for fut in ready:
                    j = pending.pop(fut)
                    st, size, blank, msg = fut.result()
                    if st == 'ok':
                        done += 1
                        self.transferred += size
                    elif st == 'skip':
                        skip += 1
                    elif st == 'fail':
                        failed.append((j, msg))
                    if blank:
                        self.blank.append(j)
                n = done + skip + len(failed)
                if progress and (time.monotonic() - last >= .25 or n == total):
                    progress(n,total,done,skip,len(failed))
                    last = time.monotonic()
        return done, skip, len(failed), failed
