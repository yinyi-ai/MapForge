# -*- coding: utf-8 -*-
"""图形界面：选服务 → 定范围 → 选层级 → 下载 → 拼接。"""
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import capabilities as caps
from . import downloader as dl
from . import grid as G
from . import mosaic as mos
from . import vectorio as vec

APP_NAME = "WMTS 瓦片下载器"
CONF_DIR = os.path.join(os.path.expanduser("~"), ".wmtsdl")
CONF_PATH = os.path.join(CONF_DIR, "config.json")
BIG_JOBS = 20000          # 超过这个数提示确认

HELP_TEXT = """使用步骤
1. 选服务与数据集（首次会自动读取服务能力）
2. 填入服务方给你的许可密钥（tk），点「测试」
3. 确定范围：直接填经纬度，或「导入矢量」
4. 选层级，确认预估张数后下载

关于密钥
密钥需自行向服务方申请，本工具不附带、不转借。
天地图全国服务在 tianditu.gov.cn 申请；天地图·福建在 fjmap 门户申请，两者不通用。

关于范围文件
支持 .geojson / .shp / .dxf。DWG 请先在 CAD 里 DXFOUT 另存为 DXF。
投影坐标的 SHP 会读 .prj 自动反算经纬度；DXF 需东坐标带带号。
"""


class App(tk.Tk):
    def __init__(self, providers_path=None):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1080x720")
        self.minsize(980, 660)

        self.providers = []
        self.info = None
        self.scope = None
        self.worker = None
        self.cancel_flag = threading.Event()
        self.q = queue.Queue()
        self.last_dir = os.path.expanduser("~")
        self.conf = self._load_conf()

        self._build()
        self._load_providers(providers_path)
        self.after(120, self._pump)

    # ------------------------------------------------------------------ 配置
    def _load_conf(self):
        try:
            with open(CONF_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_conf(self):
        try:
            os.makedirs(CONF_DIR, exist_ok=True)
            with open(CONF_PATH, "w", encoding="utf-8") as f:
                json.dump(self.conf, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ------------------------------------------------------------------ 界面
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use("vista")
        except Exception:
            pass
        style.configure("Head.TLabel", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Run.TButton", font=("Microsoft YaHei UI", 10, "bold"))

        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # ---------- 左：参数 ----------
        left = ttk.Frame(root)
        left.pack(side="left", fill="y", padx=(0, 10))

        # 服务
        box1 = ttk.LabelFrame(left, text=" 1. 服务 ", padding=8)
        box1.pack(fill="x", pady=(0, 8))
        ttk.Label(box1, text="服务商").grid(row=0, column=0, sticky="w")
        self.cb_provider = ttk.Combobox(box1, state="readonly", width=34)
        self.cb_provider.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        self.cb_provider.bind("<<ComboboxSelected>>", lambda e: self._on_provider())

        ttk.Label(box1, text="数据集").grid(row=1, column=0, sticky="w")
        self.cb_dataset = ttk.Combobox(box1, state="readonly", width=34)
        self.cb_dataset.grid(row=1, column=1, columnspan=2, sticky="ew", pady=2)
        self.cb_dataset.bind("<<ComboboxSelected>>", lambda e: self._on_dataset())

        ttk.Label(box1, text="许可密钥").grid(row=2, column=0, sticky="w")
        self.en_tk = ttk.Entry(box1, width=26, show="*")
        self.en_tk.grid(row=2, column=1, sticky="ew", pady=2)
        self.var_show = tk.BooleanVar(value=False)
        ttk.Checkbutton(box1, text="显示", variable=self.var_show,
                        command=self._toggle_tk).grid(row=2, column=2, sticky="w")
        self.var_remember = tk.BooleanVar(value=False)
        ttk.Checkbutton(box1, text="记住密钥（存在本机 ~/.wmtsdl）",
                        variable=self.var_remember).grid(row=3, column=1, columnspan=2, sticky="w")
        ttk.Button(box1, text="测试连接", command=self._test).grid(row=4, column=1, sticky="w", pady=(4, 0))
        box1.columnconfigure(1, weight=1)

        # 时相
        box2 = ttk.LabelFrame(left, text=" 2. 时相 ", padding=8)
        box2.pack(fill="x", pady=(0, 8))
        ttk.Label(box2, text="影像期次").grid(row=0, column=0, sticky="w")
        self.cb_time = ttk.Combobox(box2, state="disabled", width=30)
        self.cb_time.grid(row=0, column=1, sticky="ew", pady=2)
        self.lb_time_note = ttk.Label(box2, text="（该服务无历史时相）", foreground="#888")
        self.lb_time_note.grid(row=1, column=0, columnspan=2, sticky="w")
        box2.columnconfigure(1, weight=1)

        # 范围
        box3 = ttk.LabelFrame(left, text=" 3. 范围 ", padding=8)
        box3.pack(fill="x", pady=(0, 8))
        self.en_box = {}
        labels = [("西 W", "w", 0, 0), ("东 E", "e", 0, 2), ("南 S", "s", 1, 0), ("北 N", "n", 1, 2)]
        for text, key, r, c in labels:
            ttk.Label(box3, text=text).grid(row=r, column=c, sticky="w")
            e = ttk.Entry(box3, width=14)
            e.grid(row=r, column=c + 1, sticky="ew", pady=2, padx=(2, 8))
            e.insert(0, "")
            e.bind("<KeyRelease>", lambda ev: self._estimate())
            self.en_box[key] = e
        ttk.Button(box3, text="导入矢量文件…", command=self._import_vector)\
            .grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(box3, text="清空", command=self._clear_box)\
            .grid(row=2, column=2, columnspan=2, sticky="ew", pady=(6, 0))
        self.lb_vec = ttk.Label(box3, text="", foreground="#0a6", wraplength=330)
        self.lb_vec.grid(row=3, column=0, columnspan=4, sticky="w")
        box3.columnconfigure(1, weight=1)
        box3.columnconfigure(3, weight=1)

        # 层级
        box4 = ttk.LabelFrame(left, text=" 4. 层级与输出 ", padding=8)
        box4.pack(fill="x", pady=(0, 8))
        ttk.Label(box4, text="缩放级").grid(row=0, column=0, sticky="w")
        self.cb_level = ttk.Combobox(box4, state="readonly", width=28)
        self.cb_level.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        self.cb_level.bind("<<ComboboxSelected>>", lambda e: self._estimate())

        ttk.Label(box4, text="输出目录").grid(row=1, column=0, sticky="w")
        self.en_out = ttk.Entry(box4, width=28)
        self.en_out.grid(row=1, column=1, sticky="ew", pady=2)
        self.en_out.insert(0, os.path.join(self.last_dir, "影像下载"))
        ttk.Button(box4, text="…", width=3, command=self._pick_dir).grid(row=1, column=2, padx=(2, 0))

        self.var_merge = tk.BooleanVar(value=True)
        ttk.Checkbutton(box4, text="下载完自动拼接", variable=self.var_merge)\
            .grid(row=2, column=1, sticky="w")

        # --- 匀光匀色 ---
        bal_row = ttk.Frame(box4)
        bal_row.grid(row=3, column=1, sticky="ew", pady=2)
        self.var_balance = tk.BooleanVar(value=True)
        ttk.Checkbutton(bal_row, text="拼接后匀色", variable=self.var_balance)\
            .pack(side="left")
        ttk.Label(bal_row, text="块").pack(side="left", padx=(8, 0))
        self.cb_balblock = ttk.Combobox(bal_row, state="readonly", width=6,
                                        values=("256", "512", "1024", "2048"))
        self.cb_balblock.set("512")
        self.cb_balblock.pack(side="left")
        ttk.Label(bal_row, text="强度").pack(side="left", padx=(8, 0))
        self.sp_balstr = ttk.Spinbox(bal_row, from_=0.1, to=1.0, increment=0.1,
                                     width=5, format="%.1f")
        self.sp_balstr.set(0.8)
        self.sp_balstr.pack(side="left")

        self.var_tif = tk.BooleanVar(value=False)
        ttk.Checkbutton(box4, text="同时输出 GeoTIFF（内嵌坐标）",
                        variable=self.var_tif).grid(row=4, column=1, sticky="w")

        ttk.Label(box4, text="并发").grid(row=5, column=0, sticky="w")
        self.sp_workers = ttk.Spinbox(box4, from_=1, to=16, width=6)
        self.sp_workers.set(6)
        self.sp_workers.grid(row=5, column=1, sticky="w")
        box4.columnconfigure(1, weight=1)

        self.btn_run = ttk.Button(left, text="开始下载", style="Run.TButton", command=self._start)
        self.btn_run.pack(fill="x", pady=(4, 0))
        self.btn_cancel = ttk.Button(left, text="取消", command=self._cancel, state="disabled")
        self.btn_cancel.pack(fill="x", pady=(4, 0))
        self.btn_balance = ttk.Button(left, text="对已有拼接图匀色…",
                                      command=self._balance_existing)
        self.btn_balance.pack(fill="x", pady=(4, 0))
        self.btn_stitch = ttk.Button(left, text="多期影像拼接…",
                                     command=self._stitch_images)
        self.btn_stitch.pack(fill="x", pady=(4, 0))

        # ---------- 右：信息 + 日志 ----------
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        box5 = ttk.LabelFrame(right, text=" 预估 ", padding=8)
        box5.pack(fill="x", pady=(0, 8))
        self.lb_est = ttk.Label(box5, text="—", justify="left")
        self.lb_est.pack(anchor="w")

        box6 = ttk.LabelFrame(right, text=" 日志 ", padding=6)
        box6.pack(fill="both", expand=True)
        self.txt = tk.Text(box6, wrap="word", height=20, font=("Consolas", 9))
        sb = ttk.Scrollbar(box6, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(fill="both", expand=True)

        bar = ttk.Frame(self, padding=(10, 0, 10, 8))
        bar.pack(fill="x")
        self.pb = ttk.Progressbar(bar, mode="determinate")
        self.pb.pack(side="left", fill="x", expand=True)
        self.lb_status = ttk.Label(bar, text="就绪", width=28, anchor="e")
        self.lb_status.pack(side="right", padx=(8, 0))

        self.log("提示：本工具不含任何密钥与数据。密钥需自行向服务方申请并遵守其服务条款。")
        self.log("服务条款禁止转让密钥与转售数据；下载成果仅限自用或内部生产。")

    # ------------------------------------------------------------------ 工具
    def log(self, msg):
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")

    def _toggle_tk(self):
        self.en_tk.configure(show="" if self.var_show.get() else "*")

    def _status(self, s):
        self.lb_status.configure(text=s)

    def _load_providers(self, path):
        if not path:
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "providers.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.providers = data.get("providers", [])
        except Exception as e:
            messagebox.showerror(APP_NAME, "读取服务配置失败：%s\n%s" % (path, e))
            self.providers = []
        names = [p["name"] for p in self.providers]
        self.cb_provider["values"] = names
        if names:
            self.cb_provider.current(0)
            self._on_provider()

    def _cur_provider(self):
        i = self.cb_provider.current()
        return self.providers[i] if 0 <= i < len(self.providers) else None

    def _cur_dataset(self):
        p = self._cur_provider()
        if not p:
            return None
        i = self.cb_dataset.current()
        ds = p.get("datasets", [])
        return ds[i] if 0 <= i < len(ds) else None

    def _on_provider(self):
        p = self._cur_provider()
        if not p:
            return
        self.cb_dataset["values"] = [d["label"] for d in p.get("datasets", [])]
        if p.get("datasets"):
            self.cb_dataset.current(0)
        tkv = self.conf.get("tk", {}).get(p["id"], "")
        self.en_tk.delete(0, "end")
        if tkv:
            self.en_tk.insert(0, tkv)
            self.var_remember.set(True)
        self._on_dataset()

    def _on_dataset(self):
        ds = self._cur_dataset()
        if not ds:
            return
        self.info = None
        self.cb_level["values"] = []
        self.cb_level.set("")
        self.cb_time["values"] = []
        self.cb_time.set("")
        self.cb_time.configure(state="disabled")
        self.lb_time_note.configure(text="正在读取服务能力…")
        self._status("读取能力文档…")
        # tkinter 控件只能在主线程访问，密钥先取出来再交给后台线程
        tkv = self.en_tk.get().strip() or None
        p = self._cur_provider()
        if p and p.get("tk_param") and not tkv:
            self.lb_time_note.configure(text="请填入许可密钥，再点「测试连接」")
            self._status("等待密钥")
            return
        t = threading.Thread(target=self._load_caps, args=(ds["url"], tkv), daemon=True)
        t.start()

    def _load_caps(self, url, tkv=None):
        try:
            info = caps.fetch_capabilities(url, None, tk=tkv)
            self.q.put(("caps_ok", info, url))
        except Exception as e:
            self.q.put(("caps_err", e, url))

    # ------------------------------------------------------------------ 范围
    def _read_box(self):
        try:
            w = float(self.en_box["w"].get())
            e = float(self.en_box["e"].get())
            s = float(self.en_box["s"].get())
            n = float(self.en_box["n"].get())
        except ValueError:
            return None
        if not (w < e and s < n):
            return None
        return w, s, e, n

    def _clear_box(self):
        for e in self.en_box.values():
            e.delete(0, "end")
        self.scope = None
        self.lb_vec.configure(text="")
        self._estimate()

    def _import_vector(self):
        p = filedialog.askopenfilename(
            title="选择范围文件",
            filetypes=[("矢量范围", "*.geojson *.json *.shp *.dxf"),
                       ("GeoJSON", "*.geojson *.json"),
                       ("Shapefile", "*.shp"),
                       ("DXF", "*.dxf"),
                       ("全部文件", "*.*")])
        if not p:
            return
        try:
            sc = vec.read_scope(p)
            b = sc.bbox
        except vec.VectorError as e:
            messagebox.showwarning("导入失败", str(e))
            return
        except Exception as e:
            messagebox.showwarning("导入失败", "读取文件出错：%s" % e)
            return
        self.scope = sc
        for k, v in zip(("w", "s", "e", "n"), b):
            self.en_box[k].delete(0, "end")
            self.en_box[k].insert(0, "%.6f" % v)
        msg = "已导入 %s：%d 个几何，%d 个点" % (os.path.basename(p), len(sc.rings),
                                              sum(len(r) for r in sc.rings))
        if sc.warning:
            msg += "\n⚠ " + sc.warning
        self.lb_vec.configure(text=msg)
        self.log(msg)
        self._estimate()

    # ------------------------------------------------------------------ 预估
    def _estimate(self):
        if not self.info:
            return
        try:
            L = int(self.cb_level.get().split("│")[0].strip().lstrip("L"))
        except Exception:
            self.lb_est.configure(text="—")
            return
        bb = self._read_box()
        if not bb:
            self.lb_est.configure(text="请填写有效范围（西<东、南<北）")
            return
        g = self.info.grid(L)
        c0, c1, r0, r1 = g.bbox_to_tiles(*bb)
        cnt = (c1 - c0 + 1) * (r1 - r0 + 1)
        w, s, e, n = mos.bbox_of(g, c0, c1, r0, r1)
        W = (c1 - c0 + 1) * g.ts
        H = (r1 - r0 + 1) * g.ts
        size = W * H * 3 / 1024.0 / 1024.0
        lines = [
            "瓦片：%d 张（%d 列 × %d 行）" % (cnt, c1 - c0 + 1, r1 - r0 + 1),
            "实际覆盖：%.6f, %.6f  ~  %.6f, %.6f" % (w, s, e, n),
            "成图尺寸：%d × %d 像素" % (W, H),
            "分辨率：%s" % G.pretty_res(g, (bb[1] + bb[3]) / 2.0),
            "未压缩体积：约 %.0f MB" % size,
        ]
        if W > mos.JPEG_LIMIT or H > mos.JPEG_LIMIT:
            lines.append("⚠ 尺寸超过 %d，将生成 VRT（QGIS 可直接打开）" % mos.JPEG_LIMIT)
        if cnt > BIG_JOBS:
            lines.append("⚠ 张数较多，建议缩小范围或降低层级")
        self.lb_est.configure(text="\n".join(lines))

    # ------------------------------------------------------------------ 动作
    def _pick_dir(self):
        d = filedialog.askdirectory(title="选择输出目录", initialdir=self.en_out.get() or self.last_dir)
        if d:
            self.en_out.delete(0, "end")
            self.en_out.insert(0, d)

    def _test(self):
        ds = self._cur_dataset()
        if not ds:
            return
        self.en_tk.configure(state="normal")
        tkv = self.en_tk.get().strip()
        if not tkv:
            messagebox.showinfo(APP_NAME, "请先填入服务方给你的许可密钥")
            return
        self._status("测试中…")
        self.log("—— 测试连接 ——")

        def job():
            try:
                info = caps.fetch_capabilities(ds["url"], None, tk=tkv, refresh=True)
                self.q.put(("test_ok", info, ds["url"]))
            except Exception as e:
                self.q.put(("test_err", e, ds["url"]))
        threading.Thread(target=job, daemon=True).start()

    def _start(self):
        if not self.info:
            messagebox.showinfo(APP_NAME, "服务能力还没读到，稍等或点「测试连接」")
            return
        bb = self._read_box()
        if not bb:
            messagebox.showinfo(APP_NAME, "请填写有效范围（西<东、南<北）")
            return
        try:
            L = int(self.cb_level.get().split("│")[0].strip().lstrip("L"))
        except Exception:
            messagebox.showinfo(APP_NAME, "请选择缩放级")
            return
        g = self.info.grid(L)
        c0, c1, r0, r1 = g.bbox_to_tiles(*bb)
        cnt = (c1 - c0 + 1) * (r1 - r0 + 1)
        if cnt > BIG_JOBS:
            if not messagebox.askyesno(APP_NAME, "要下载 %d 张瓦片，可能耗时很久。继续？" % cnt):
                return
        out_root = self.en_out.get().strip()
        if not out_root:
            messagebox.showinfo(APP_NAME, "请选择输出目录")
            return

        ds_cur = self._cur_dataset()
        pdt = ds_cur.get("short") or ds_cur["label"]
        tv = self.cb_time.get() if self.info.time_values else ""
        sub = "%s_L%d" % (pdt, L)
        if tv:
            sub += "_" + tv[:10].replace("-", "")
        out_dir = os.path.join(out_root, sub)

        tkv = self.en_tk.get().strip() or None
        if self.var_remember.get() and tkv:
            self.conf.setdefault("tk", {})[self._cur_provider()["id"]] = tkv
            self._save_conf()

        p = self._cur_provider()
        d = dl.Downloader(self.info_url, self.info.layer or "",
                          (self.info.styles[0] if self.info.styles else "default"),
                          caps.pick_format(self.info), self.info.tilematrixset,
                          tk=tkv, tk_param=p.get("tk_param", "tk"),
                          time_value=tv or None,
                          workers=int(self.sp_workers.get() or 6))
        jobs = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]

        self.cancel_flag.clear()
        self.btn_run.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.pb.configure(value=0, maximum=len(jobs))
        self.log("—— 开始下载 ——")
        self.log("服务：%s / %s" % (p["name"], pdt))
        self.log("时相：%s" % (tv or "当前一期"))
        self.log("层级：L%d   瓦片：%d 张   输出：%s" % (L, len(jobs), out_dir))

        def job():
            try:
                ok, skip, fail, failed = d.run(
                    jobs, out_dir, L,
                    progress=lambda n, t, ok_, sk, fa: self.q.put(("prog", n, t, ok_, sk, fa)),
                    cancel=self.cancel_flag)
                self.q.put(("dl_done", ok, skip, fail, failed, out_dir, L,
                            (c0, c1, r0, r1)))
            except Exception as e:
                self.q.put(("dl_err", e))
        threading.Thread(target=job, daemon=True).start()

    @property
    def info_url(self):
        ds = self._cur_dataset()
        return ds["url"] if ds else ""

    def _cancel(self):
        self.cancel_flag.set()
        self._status("正在停止…")

    # ------------------------------------------------------------------ 事件泵
    def _pump(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "caps_ok":
                    self._apply_caps(item[1], item[2])
                elif kind == "caps_err":
                    self._caps_failed(item[1])
                elif kind == "test_ok":
                    self._apply_caps(item[1], item[2])
                    self.log("✅ 连接成功")
                    self.log(item[1].summary())
                    self._status("连接正常")
                elif kind == "test_err":
                    self._caps_failed(item[1])
                elif kind == "prog":
                    _, n, t, ok, sk, fa = item
                    self.pb.configure(value=n)
                    self._status("下载 %d/%d  成功%d 跳过%d 失败%d" % (n, t, ok, sk, fa))
                elif kind == "dl_done":
                    self._on_done(item)
                elif kind == "dl_err":
                    self.log("❌ 下载异常：%r" % (item[1],))
                    self._reset_buttons()
        except queue.Empty:
            pass
        self.after(120, self._pump)

    def _caps_failed(self, e):
        s = str(e)
        self.lb_time_note.configure(text="读取失败")
        self.log("❌ 读取服务能力失败：%s" % s)
        if "403" in s or "401" in s:
            self.log("   → 多为密钥无效、过期，或该密钥没有此服务的权限。")
            self.log("     天地图全国与福建的密钥不通用，需分别申请。")
        self._status("读取失败")

    def _apply_caps(self, info, url):
        self.info = info
        self.lb_time_note.configure(text="")
        # 时相
        if info.time_values:
            self.cb_time.configure(state="readonly")
            self.cb_time["values"] = info.time_values
            self.cb_time.current(0)
            self.lb_time_note.configure(text="共 %d 期，最新在上" % len(info.time_values))
        else:
            self.cb_time.configure(state="disabled")
            self.cb_time["values"] = []
            self.cb_time.set("")
            self.lb_time_note.configure(text="（该服务无历史时相，仅当前一期）")
        # 层级
        vals = []
        for L in info.level_list:
            g = info.grid(L)
            vals.append("L%-2d │ %s" % (L, G.pretty_res(g, 26.0)))
        self.cb_level["values"] = vals
        if vals:
            self.cb_level.current(len(vals) - 1)
        self.log("—— 服务能力 ——")
        self.log(info.summary())
        self._estimate()

    def _run_balance(self, src_path):
        """对拼接结果做匀光匀色，输出 *_匀色.jpg，并补一份地理参考副本。"""
        from . import balance as bal
        try:
            block = int(self.cb_balblock.get())
        except Exception:
            block = 1024
        try:
            strength = float(self.sp_balstr.get())
        except Exception:
            strength = 0.7

        stem, ext = os.path.splitext(src_path)
        dst = stem + "_匀色" + ext
        self._status("匀色中…")
        self.log("—— 匀光匀色 ——")
        self.log("源图：%s" % os.path.basename(src_path))
        self.log("参数：分块 %d px，强度 %.1f（模板=本图低频趋势）" % (block, strength))
        self.update_idletasks()
        try:
            res = bal.balance_image(src_path, dst, block=block, strength=strength,
                                    log=self.log)
            self.log("输出：%s" % dst)
            # 地理参考文件同名复制一份，QGIS 才能认
            import shutil as _sh
            for aux in (".jgw", ".prj"):
                s = stem + aux
                if os.path.exists(s):
                    try:
                        _sh.copyfile(s, stem + "_匀色" + aux)
                    except Exception:
                        pass
            self.log("已复制 .jgw/.prj 副本，可直接拖进 QGIS")
        except Exception as e:
            self.log("❌ 匀色失败：%r" % (e,))
        finally:
            self._status("完成")

    def _balance_existing(self):
        """对已有图片单独匀色，方便反复调参。"""
        p = filedialog.askopenfilename(
            title="选择要匀色的拼接图",
            initialdir=self.en_out.get() or self.last_dir,
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff"), ("全部", "*.*")])
        if not p:
            return
        self._run_balance(p)

    def _stitch_images(self):
        """多张（可跨期/跨区域）影像拼接：统一色彩 + 羽化接缝。"""
        paths = filedialog.askopenfilenames(
            title="选择要拼接的影像（可多选，顺序不重要）",
            initialdir=self.en_out.get() or self.last_dir,
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff"), ("全部", "*.*")])
        if not paths:
            return
        paths = list(paths)
        if len(paths) < 2:
            self.log("⚠ 至少选两张")
            return
        ref = filedialog.askopenfilename(
            title="选基准影像（其余影像向它对齐色调；取消则用最后选中的那张）",
            initialdir=os.path.dirname(paths[0]),
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff")])
        out = filedialog.asksaveasfilename(
            title="输出文件",
            initialdir=os.path.dirname(paths[0]),
            defaultextension=".jpg",
            initialvalue="拼接_统一色彩.jpg")
        if not out:
            return

        from . import multimosaic as mm
        self._status("拼接中…")
        self.log("—— 多期影像拼接 ——")
        self.log("共 %d 张，基准：%s" % (len(paths), os.path.basename(ref or paths[-1])))
        self.update_idletasks()
        try:
            geo = all(mm.image_bbox(p) for p in paths)
            if geo:
                res = mm.stitch_by_geo(paths, out, ref=(ref or None), log=self.log)
            else:
                self.log("⚠ 有影像缺少 .jgw 地理参考，改按顺序横向拼接")
                res = mm.combine([(p, None) for p in paths], out,
                                 ref=(ref or None), log=self.log)
            self.log("拼接完成：%dx%d，处理接缝 %d 处" %
                     (res["size"][0], res["size"][1], len(res["seams"])))
            self.log("输出：%s" % out)
        except Exception as e:
            self.log("❌ 拼接失败：%r" % (e,))
        finally:
            self._status("完成")

    def _reset_buttons(self):
        self.btn_run.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def _on_done(self, item):
        _, ok, skip, fail, failed, out_dir, L, box = item
        self.log("—— 下载结束 ——")
        self.log("成功 %d，跳过 %d，失败 %d" % (ok, skip, fail))
        if failed:
            fp = os.path.join(out_dir, "failed.txt")
            try:
                with open(fp, "w", encoding="utf-8") as f:
                    for (c, r), m in failed:
                        f.write("%d,%d\t%s\n" % (c, r, m))
                self.log("失败清单：%s（重跑同范围可断点续传）" % fp)
            except Exception:
                pass
            self.log("首个失败原因：%s" % failed[0][1][:200])

        if self.var_merge.get() and ok + skip > 0:
            try:
                g = self.info.grid(L)
                c0, c1, r0, r1 = box
                dst = os.path.join(out_dir, "merged_L%d.jpg" % L)
                self._status("拼接中…")
                tif_path = os.path.join(out_dir, "merged_L%d.tif" % L) if self.var_tif.get() else None
                r = mos.mosaic(out_dir, self.info, g, c0, c1, r0, r1, dst,
                               tif=tif_path)
                if r.get("kind") == "vrt":
                    self.log("拼接：尺寸 %dx%d 过大，已生成 VRT" % r["size"])
                    self.log("      %s" % r["path"])
                    self.log("      " + r.get("note", "").replace("\n", "\n      "))
                else:
                    self.log("拼接完成：%s  尺寸 %dx%d  缺 %d 张"
                             % (r["path"], r["size"][0], r["size"][1], r.get("missing", 0)))
                self.log("已写 .jgw / .prj，可直接拖进 QGIS")
                if r.get("tif"):
                    self.log("GeoTIFF 已输出：%s（坐标内嵌）" % r["tif"]["path"])

                # ---- 匀光匀色 ----
                if self.var_balance.get():
                    if r.get("kind") == "vrt":
                        self.log("⚠ 成图过大走了 VRT，匀色需先导出为图片，本次跳过")
                    else:
                        self._run_balance(r["path"])
            except Exception as e:
                self.log("❌ 拼接失败：%r" % (e,))
        self.pb.configure(value=self.pb["maximum"])
        self._status("完成")
        self._reset_buttons()


def main(providers_path=None):
    app = App(providers_path)
    app.mainloop()
