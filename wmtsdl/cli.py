# -*- coding: utf-8 -*-
"""命令行入口：一条命令完成 下载 → 拼接 → 匀色 → GeoTIFF。

层级默认取服务**最高级**；传 --level 15 就按 L15 下载，不做重采样。

    python -m wmtsdl --provider fjmap_2026 --dataset fj2026_his \
        --bbox 118.05,24.45,118.57,24.86 --out 输出目录 \
        --tk 你的密钥 --level 15

    # 不传 --level → 自动用最高级（如 L18）
"""
import os
import sys
import argparse

from . import capabilities as caps
from . import downloader as dl
from . import mosaic as mos
from . import balance as bal
from . import watermark_auto as wma


CONF_PATH = os.path.join(os.path.expanduser("~"), ".wmtsdl", "config.json")


def load_providers(path):
    import json
    with open(path, encoding="utf-8") as f:
        return json.load(f)["providers"]


def resolve_tk(provider, cli_tk=None):
    if cli_tk:
        return cli_tk
    env = os.environ.get("WMTSDL_TK")
    if env:
        return env
    try:
        import json
        with open(CONF_PATH, encoding="utf-8") as f:
            tks = json.load(f).get("tk") or {}
        if isinstance(provider, dict):
            pid, grp = provider.get("id"), provider.get("tk_group")
            return tks.get(pid) or (tks.get(grp) if grp else None)
        return tks.get(provider)
    except Exception:
        return None


def find_dataset(providers, provider_id=None, dataset=None):
    for p in providers:
        if provider_id and p.get("id") != provider_id:
            continue
        for ds in p["datasets"]:
            key = ds.get("short") or ds["label"]
            if dataset and dataset not in (key, ds["label"]):
                continue
            return p, ds
        if provider_id and dataset is None:
            return p, p["datasets"][0]
    return None, None


def run(args):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    providers = load_providers(os.path.join(root, "providers.json"))
    p, ds = find_dataset(providers, args.provider, args.dataset)
    if not ds:
        raise SystemExit("找不到服务/数据集，检查 --provider / --dataset")

    tk = resolve_tk(p, args.tk)
    if not tk:
        print("提示：未提供密钥。能力文档通常可匿名读取；下载瓦片时若报 401/403，"
              "请用 --tk、环境变量 WMTSDL_TK，或在 GUI 里勾选「记住密钥」。")

    info = caps.fetch_capabilities(ds["url"], args.layer or "",
                                   tk=tk, tk_param=p.get("tk_param", "tk"),
                                   refresh=args.refresh)
    print("服务: %s / %s" % (p["name"], ds["label"]))
    print(info.summary())

    # 层级：默认最高级
    if args.level is None:
        L = max(info.level_list)
        print("未指定 --level，自动使用最高级 L%d" % L)
    else:
        L = int(args.level)
        if L not in info.levels:
            raise SystemExit("L%d 不在服务可用层级 %s 内" % (L, info.level_list))

    # 时相：默认最新
    tv = args.time
    if tv is None and info.time_values:
        tv = info.time_values[0]
    print("层级 L%d，时相 %s" % (L, tv or "当前一期"))

    g = info.grid(L)
    # 范围：--vector 优先，其次 --bbox
    if args.vector:
        from . import vectorio as vec
        scope = vec.read_scope(args.vector)
        w, s, e, n = scope.bbox
        print("范围来自矢量 %s：%.6f,%.6f,%.6f,%.6f%s" %
              (os.path.basename(args.vector), w, s, e, n,
               "（" + scope.warning + "）" if scope.warning else ""))
    elif args.bbox:
        w, s, e, n = [float(v) for v in args.bbox.split(",")]
        print("范围来自 --bbox：%.6f,%.6f,%.6f,%.6f（西,南,东,北）" % (w, s, e, n))
    else:
        raise SystemExit("请指定 --bbox 西,南,东,北 或 --vector 矢量文件")
    if not (w < e and s < n):
        raise SystemExit("范围无效：要求 西<东 且 南<北")
    c0, c1, r0, r1 = g.bbox_to_tiles(w, s, e, n)
    jobs = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    print("瓦片 %d 张（col %d-%d, row %d-%d）" %
          (len(jobs), c0, c1, r0, r1))

    out_dir = os.path.join(args.out, "L%d" % L)
    os.makedirs(out_dir, exist_ok=True)
    d = dl.Downloader(ds["url"], info.layer or "",
                      (info.styles[0] if info.styles else "default"),
                      caps.pick_format(info), info.tilematrixset,
                      tk=tk, tk_param=p.get("tk_param", "tk"),
                      time_value=tv or None,
                      matrix_ids=info.matrix_id_map(),
                      workers=args.workers, delay=args.delay,
                      retries=args.retries, timeout=args.timeout)
    n_done = [0]
    def progress(cur, total, done, skip, fail):
        if cur % 200 == 0 or cur == total:
            print("  下载 %d/%d (ok=%d skip=%d fail=%d)" %
                  (cur, total, done, skip, fail), flush=True)
    ok, skip, fail, failed = d.run(jobs, os.path.join(out_dir, "t"), L,
                                   progress=progress)
    print("下载完成 ok=%d skip=%d fail=%d" % (ok, skip, fail))
    if failed and not args.no_retry:
        print("重试 %d 张…" % len(failed))
        d.run([j for j, _ in failed], os.path.join(out_dir, "t"), L)

    jpg = os.path.join(out_dir, "merged_L%d.jpg" % L)
    tif = os.path.join(out_dir, "merged_L%d.tif" % L) if args.tif else None
    r = mos.mosaic(os.path.join(out_dir, "t"), info, g, c0, c1, r0, r1,
                   jpg, quality=args.quality, tif=tif)
    if r.get("kind") == "vrt":
        print("尺寸过大，已生成 VRT: %s" % r["path"])
        print(r.get("note", ""))
        return r
    print("拼接完成 %s  %dx%d  缺 %d 张" %
          (r["path"], r["size"][0], r["size"][1], r.get("missing", 0)))

    cur = jpg
    if not args.no_balance:
        import shutil
        bal_jpg = os.path.join(out_dir, "merged_L%d_匀色.jpg" % L)
        bal_tif = os.path.join(out_dir, "merged_L%d_匀色.tif" % L) if (args.tif and not args.watermark) else None
        bal.balance_image(cur, bal_jpg, block=args.block, strength=args.strength, tif=bal_tif)
        for aux in (".jgw", ".prj"):
            sa = os.path.splitext(cur)[0] + aux
            if os.path.exists(sa):
                shutil.copyfile(sa, os.path.splitext(bal_jpg)[0] + aux)
        cur = bal_jpg
        print("匀色完成 %s" % cur)
    if args.watermark:
        wm_jpg = os.path.join(out_dir, "merged_L%d_去水印.jpg" % L)
        wm_tif = os.path.join(out_dir, "merged_L%d_去水印.tif" % L) if args.tif else None
        try:
            wma.remove(cur, wm_jpg, tif=wm_tif)
            cur = wm_jpg
            print("去水印完成 %s" % cur)
        except Exception as e:
            print("去水印跳过：%s" % e)

    return r


def main():
    p = argparse.ArgumentParser(
        description="WMTS 下载拼接工具（层级默认最高，可用 --level 指定）")
    p.add_argument("--provider", default="fjmap_2026", help="服务商 id")
    p.add_argument("--dataset", default=None, help="数据集 short 或名称")
    p.add_argument("--layer", default=None, help="图层名（默认从能力文档读）")
    bbox_g = p.add_mutually_exclusive_group(required=True)
    bbox_g.add_argument("--bbox",
                        help="范围 西,南,东,北（经纬度），如 118.05,24.45,118.57,24.86")
    bbox_g.add_argument("--vector",
                        help="矢量范围文件 .geojson/.json/.shp/.dxf，自动取外包矩形")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--tk", default=None, help="许可密钥")
    p.add_argument("--level", default=None,
                   help="缩放层级，如 15；不传则用服务最高级")
    p.add_argument("--time", default=None, help="时相，默认最新")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delay", type=float, default=0.05)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--quality", type=int, default=92)
    p.add_argument("--tif", action="store_true", help="同时输出 GeoTIFF")
    p.add_argument("--block", type=int, default=512, help="匀色分块")
    p.add_argument("--strength", type=float, default=0.8, help="匀色强度")
    p.add_argument("--no-balance", action="store_true")
    p.add_argument("--watermark", action="store_true", help="自动去除规则网格水印")
    p.add_argument("--no-retry", action="store_true")
    p.add_argument("--refresh", action="store_true", help="强制刷新能力文档")
    run(p.parse_args())


if __name__ == "__main__":
    main()
