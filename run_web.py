# -*- coding: utf-8 -*-
"""MapForge 启动入口（同时用于 PyInstaller 打包）。

    python run_web.py                  # 启动并自动打开浏览器
    python run_web.py --port 9000      # 指定端口
    python run_web.py --no-browser     # 只起服务
"""
import os
# Tiny dense layers run faster without a thread pool per tile.
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import sys

# --windowed 打包后没有标准输出，避免任何 print 掉进 None
if sys.stdout is None or sys.stderr is None:
    _null = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = sys.stdout or _null
    sys.stderr = sys.stderr or _null

if getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(sys.executable))
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wmtsdl.webui import main  # noqa: E402

if __name__ == "__main__":
    main()
