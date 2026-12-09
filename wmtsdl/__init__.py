# -*- coding: utf-8 -*-
"""wmtsdl —— 通用 WMTS 瓦片下载与拼接工具。

模块：
    capabilities  能力文档解析（层级 / CRS / 时相）
    grid          瓦片网格计算（经纬度 4490 / 墨卡托 3857）
    downloader    并发下载
    mosaic        拼接与地理参考
    vectorio      矢量范围读取（geojson / shp / dxf）
    balance       匀光匀色
    inpaint       内容感知填充
    watermark_auto 水印全自动检测与去除
    geotiff       GeoTIFF 输出（坐标内嵌，无需 GDAL）
    cli           命令行入口（层级默认最高，--level 可指定）
    webui         本地 Web 工作台
    gui           图形界面
"""
__version__ = "1.0.0"
