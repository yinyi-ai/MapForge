# -*- coding: utf-8 -*-
"""并发瓦片下载：断点续传、重试、限速、取消。"""
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

UA = "wmtsdl/1.0 (WMTS tile downloader)"


class Downloader:
    def __init__(self, url, layer, style, fmt, tilematrixset,
                 tk=None, tk_param="tk", time_value=None,
                 matrix_ids=None,
                 workers=6, delay=0.08, retries=4, timeout=25):
        self.url = url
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
            # 不设置浏览器 UA / Referer：服务器端许可的 key 带上这些反而会被拒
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
        """返回 (ok, data, ext, msg)"""
        last = ""
        for attempt in range(self.retries):
            try:
                r = self._session().get(self.url, params=self.params(L, row, col),
                                        timeout=self.timeout)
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
            time.sleep((2 ** attempt) * 0.4 + random.random() * 0.3)
        return False, None, None, last

    # ------------------------------------------------------------------
    def run(self, jobs, out_dir, level, progress=None, cancel=None, resume=True):
        """jobs: [(col,row)]；返回 (ok, skip, fail, failed_list)"""
        os.makedirs(out_dir, exist_ok=True)
        done = skip = fail = 0
        failed = []
        total = len(jobs)
        lock = threading.Lock()

        def work(job):
            col, row = job
            d = os.path.join(out_dir, str(level), str(col))
            if resume:
                for e in ("jpg", "png", "img"):
                    p = os.path.join(d, "%d.%s" % (row, e))
                    if os.path.exists(p) and os.path.getsize(p) > 0:
                        return "skip", job, ""
            ok, data, ext, msg = self.fetch(level, row, col)
            if self.delay:
                time.sleep(self.delay)
            if ok:
                try:
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, "%d.%s" % (row, ext)), "wb") as f:
                        f.write(data)
                except OSError as e:
                    return "fail", job, "写入失败：%s" % e
                return "ok", job, ""
            return "fail", job, msg

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(work, j): j for j in jobs}
            n = 0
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
                if progress and (n % 20 == 0 or n == total):
                    progress(n, total, done, skip, fail)

        return done, skip, fail, failed
