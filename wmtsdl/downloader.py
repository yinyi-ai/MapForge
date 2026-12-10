# -*- coding: utf-8 -*-
"""并发瓦片下载：多域名分流、快速断点续传、自适应重试、取消。"""
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter

UA = "wmtsdl/1.0 (WMTS tile downloader)"


def _expand_hosts(url):
    if "://t0.tianditu.gov.cn/" in url:
        return [url.replace("://t0.tianditu.gov.cn/", "://t%d.tianditu.gov.cn/" % i, 1) for i in range(8)]
    return [url]


class Downloader:
    def __init__(self, url, layer, style, fmt, tilematrixset,
                 tk=None, tk_param="tk", time_value=None,
                 matrix_ids=None,
                 workers=16, delay=0.0, retries=4, timeout=25):
        self.url = url
        self._urls = _expand_hosts(url)
        self.layer = layer
        self.style = style
        self.fmt = fmt
        self.tms = tilematrixset
        self.tk = tk
        self.tk_param = tk_param
        self.time_value = time_value
        self.matrix_ids = matrix_ids or {}
        self.workers = max(1, int(workers))
        self.delay = max(0.0, float(delay))
        self.retries = retries
        self.timeout = timeout
        self._local = threading.local()

    def _session(self):
        s = getattr(self._local, "sess", None)
        if s is None:
            s = requests.Session()
            ad = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            s.mount("https://", ad)
            s.mount("http://", ad)
            s.headers.update({"User-Agent": UA})
            self._local.sess = s
        return s

    def params(self, L, row, col):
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
        if self.tk:
            p[self.tk_param] = self.tk
        return p

    def url_of(self, L, row, col):
        return requests.Request("GET", self.url, params=self.params(L, row, col)).prepare().url

    def fetch(self, L, row, col):
        last = ""
        n_hosts = len(self._urls)
        base_idx = (col + row) % n_hosts
        prms = self.params(L, row, col)
        sess = self._session()
        for attempt in range(self.retries):
            target_url = self._urls[(base_idx + attempt) % n_hosts]
            try:
                r = sess.get(target_url, params=prms, timeout=self.timeout)
                ct = (r.headers.get("Content-Type") or "").lower()
                if r.status_code == 200 and "image" in ct:
                    if "png" in ct:
                        ext = "png"
                    elif "jpe" in ct or "jpg" in ct:
                        ext = "jpg"
                    else:
                        ext = "img"
                    return True, r.content, ext, ""
                if r.status_code == 200:
                    return False, None, None, "服务端返回非图片(%s): %s" % (ct, r.text[:160])
                if r.status_code in (401, 403):
                    hint = ""
                    try:
                        j = r.json()
                        hint = j.get("resolve") or j.get("msg") or ""
                    except Exception:
                        hint = r.text[:160]
                    return False, None, None, "HTTP %d 无权限：%s" % (r.status_code, hint)
                if r.status_code == 404:
                    return False, None, None, "HTTP 404 该格无影像（超出范围或本期无数据）"
                last = "HTTP %d %s" % (r.status_code, ct)
            except requests.RequestException as e:
                last = "网络异常：%s" % e
            time.sleep((2 ** attempt) * 0.3 + random.random() * 0.25)
        return False, None, None, last

    def _scan_existing(self, out_dir, level):
        existing = set()
        lvl_dir = os.path.join(out_dir, str(level))
        if not os.path.isdir(lvl_dir):
            return existing
        try:
            with os.scandir(lvl_dir) as it_c:
                for ce in it_c:
                    if not ce.is_dir():
                        continue
                    try:
                        c_int = int(ce.name)
                    except ValueError:
                        continue
                    with os.scandir(ce.path) as it_r:
                        for re_ in it_r:
                            if not re_.is_file():
                                continue
                            stem, ext = os.path.splitext(re_.name)
                            if ext.lower() in (".jpg", ".png", ".img") and re_.stat().st_size > 0:
                                try:
                                    existing.add((c_int, int(stem)))
                                except ValueError:
                                    pass
        except OSError:
            pass
        return existing

    def run(self, jobs, out_dir, level, progress=None, cancel=None, resume=True):
        os.makedirs(out_dir, exist_ok=True)
        total = len(jobs)
        done = skip = fail = 0
        failed = []
        lock = threading.Lock()
        made_dirs = set()

        if resume and total > 500:
            existing = self._scan_existing(out_dir, level)
            pending = []
            for j in jobs:
                if j in existing:
                    skip += 1
                else:
                    pending.append(j)
        else:
            pending = list(jobs)

        if not pending:
            if progress:
                progress(total, total, done, skip, fail)
            return done, skip, fail, failed

        step_cb = max(20, min(200, total // 100 or 20))

        def work(job):
            col, row = job
            d = os.path.join(out_dir, str(level), str(col))
            if resume and total <= 500:
                for e in ("jpg", "png", "img"):
                    p = os.path.join(d, "%d.%s" % (row, e))
                    if os.path.exists(p) and os.path.getsize(p) > 0:
                        return "skip", job, ""
            ok, data, ext, msg = self.fetch(level, row, col)
            if self.delay:
                time.sleep(self.delay)
            if ok:
                try:
                    if d not in made_dirs:
                        os.makedirs(d, exist_ok=True)
                        with lock:
                            made_dirs.add(d)
                    with open(os.path.join(d, "%d.%s" % (row, ext)), "wb") as f:
                        f.write(data)
                except OSError as e:
                    return "fail", job, "写入失败：%s" % e
                return "ok", job, ""
            return "fail", job, msg

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(work, j): j for j in pending}
            n = skip
            for fut in as_completed(futs):
                if cancel is not None and cancel.is_set():
                    for f in futs:
                        f.cancel()
                    break
                st, job, msg = fut.result()
                n += 1
                with lock:
                    if st == "ok":
                        done += 1
                    elif st == "skip":
                        skip += 1
                    else:
                        fail += 1
                        if len(failed) < 5000:
                            failed.append((job, msg))
                if progress and (n % step_cb == 0 or n == total):
                    progress(n, total, done, skip, fail)

        return done, skip, fail, failed
