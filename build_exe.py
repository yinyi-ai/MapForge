# -*- coding: utf-8 -*-
"""打 Windows 单文件 exe。

    python build_exe.py

产物：dist/MapForge.exe（双击启动，自动打开工作台）
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--onefile",
        "--windowed",
        "--name", "MapForge",
        "--add-data", "wmtsdl/web;wmtsdl/web",
        "--add-data", "providers.json;.",
        "--collect-submodules", "PIL",
        "run_web.py",
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=HERE, check=True)
    exe = os.path.join(HERE, "dist", "MapForge.exe")
    if os.path.exists(exe):
        print("\n完成：%s  (%.1f MB)" % (exe, os.path.getsize(exe) / 1e6))
    else:
        print("未找到产物，检查上面的日志")


if __name__ == "__main__":
    main()
