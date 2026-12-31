# MapForge

MapForge 用来下载和拼接地图影像。框选一片街区，或者导入地块边界，就能导出一张带坐标的 GeoTIFF，直接拖进 QGIS 或 ArcGIS。

**[下载 Windows 64 位便携版 · 3.5（40 MB）](https://github.com/yinyi-ai/MapForge/releases/download/v3.5.0/MapForge_3.5_win64.zip)**　[版本说明](https://github.com/yinyi-ai/MapForge/releases/tag/v3.5.0)　[使用指南](docs/guide.md)

完整解压后双击 `MapForge.exe`，工作台会在浏览器里打开。点「试用福州双期标注演示」就能看到下面这组影像，无需地图密钥。

![福州同一街区 1 月和 11 月的影像，蓝框标出两图中的同一位置](docs/fuzhou.png)

看蓝框里的长屋顶。1 月还在，到了 11 月，同一位置已经是工地。蓝色表示疑似拆除，红色表示疑似新增。阴影也可能触发误报，两张图可以同步放大，方便逐栋核对。

## 下载一张底图

1. 选国家天地图、天地图·福建，或填入自己的 WMTS / XYZ 地址。需要授权的图源请自备密钥。
2. 点「框选范围」在地图上拖出矩形，或导入 GeoJSON、SHP、DXF。一个文件里有多个地块时，勾选「按地块分任务」可以分别出图。
3. 选导出层级，核对瓦片数和成图尺寸，指定输出目录，点「开始处理」。除了 GeoTIFF，也能导出 JPEG 和 MBTiles。

**第一次建议只框一个街区。** 以 XYZ 为例，在第 10 级选中 1 块，按第 18 级导出，同一范围就有 65,536 张瓦片。只想下载眼前这一块时，点「按选片层级 L10 导出」。

## 从源码运行

单位内网图源需要 Token 或请求头认证？请按[接入指南](docs/guide.md#接入单位图源源码预览版)运行源码版。新增的认证方式和 WMTS 图层定位尚未包含在 3.5 便携版中。

建议用 Python 3.12，在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python run_web.py
```

福州演示影像仅随便携版提供。从源码启动后，可以[用自己的图源对比两期建筑](docs/guide.md#对比两期建筑)。

代码采用 [MIT 许可](LICENSE)。影像下载、处理和分享请遵守图源的授权条款。

感谢 [LINUX DO](https://linux.do/) 社区为开源项目提供交流空间。
