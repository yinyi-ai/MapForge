"""Offline regressions for tile selection, previews and workbench jobs."""
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from wmtsdl import capabilities, grid, regions, tile_image, webui


def png(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


class WorkbenchTests(unittest.TestCase):
    def test_large_selection_is_counted_without_expanding(self):
        jobs = grid.TileSelection(grid.Grid(grid.MERC, 18), [(4, 9, 5), (5, 18, 10)])
        self.assertEqual(len(jobs), 268435456)
        self.assertIn((9 << 14, 5 << 14), jobs)
        self.assertNotIn((10 << 14, 5 << 14), jobs)
        self.assertTrue(webui._size_warning(16384*256, 16384*256, 256, {}))

    def test_equator_and_merged_rows(self):
        jobs = grid.TileSelection(grid.Grid(grid.GEO, 10), [(10, 512, 511)])
        self.assertEqual(jobs.bounds, (512, 512, 255, 255))
        jobs = grid.TileSelection(grid.Grid(grid.MERC, 5),
                                  [(4, 3, 2), (5, 7, 4), (6, 16, 8)])
        self.assertEqual(list(jobs), [(6, 4), (7, 4), (8, 4), (6, 5), (7, 5)])

    def test_hole_preserves_island_in_either_order(self):
        def square(a, b):
            return [(a, a), (b, a), (b, b), (a, b)]
        island = [square(7, 9)]
        ring = [square(1, 15), square(4, 12)]
        distant = [square(40, 80), square(50, 70)]
        a = regions.strip_mask(16, 8, [island, ring, distant], 6)
        b = regions.strip_mask(16, 8, [ring, island], 6)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[2, 8])
        self.assertFalse(a[2, 5])
        tiles = regions.MaskTiles(a, 20, 30)
        self.assertIn((28, 32), tiles)
        self.assertEqual(len(tiles), len(set(tiles)))

    def test_transparent_palette(self):
        image = Image.new("P", (256, 256))
        image.putpalette([255, 0, 0] * 256)
        image.info["transparency"] = 0
        data = png(image)
        self.assertFalse(webui._tile_has_content(data))
        with Image.open(io.BytesIO(data)) as tile:
            self.assertTrue(tile_image.is_blank(tile))
            self.assertEqual(tile_image.on_white(tile).getextrema(), ((255, 255),)*3)

    def test_reports_survive_reset_and_expire(self):
        task = webui.Task()
        path = Path("review.html")
        key = task.remember_review([path])
        task.reset()
        self.assertEqual(task.reviews[key][path.name], path.resolve())
        for _ in range(80):
            task.remember_review([path])
        self.assertNotIn(key, task.reviews)

    def test_time_retry_and_proxy_isolation(self):
        url = "https://example.invalid/{z}/{x}/{y}.png"
        info = capabilities.make_xyz_info(url)
        info.time_values = ["2025", "2024"]
        def probe(proxy):
            return webui.probe_times(info, url, "", "tk", (118, 26, 118.001, 26.001),
                                     level=10, proxy=proxy)
        data = png(Image.new("RGB", (256, 256), "blue"))
        with patch.dict(webui._TIME_CACHE, clear=True), patch.object(webui.dl, "Downloader") as factory:
            fetch = factory.return_value.fetch
            fetch.side_effect = TimeoutError
            with self.assertRaises(ValueError):
                probe("http://localhost:8001")
            fetch.side_effect = None
            fetch.return_value = True, data, "png", ""
            self.assertEqual(probe("http://localhost:8001"), info.time_values)
            count = fetch.call_count
            probe("http://localhost:8001")
            self.assertEqual(fetch.call_count, count)
            probe("http://localhost:8002")
            self.assertGreater(fetch.call_count, count)
            self.assertEqual(factory.call_args.kwargs["proxy"], "http://localhost:8002")

    def run_export(self, **options):
        task = webui.Task()
        tile = png(Image.new("RGB", (256, 256), "blue"))
        bbox = [round(v, 6) for v in grid.Grid(grid.MERC, 18).tile_bounds(217943, 111372)]
        with tempfile.TemporaryDirectory() as out, patch.object(webui, "TASK", task), \
                patch.object(webui, "RUN_LOCK", threading.Lock()), \
                patch.object(webui.dl.Downloader, "fetch", return_value=(True, tile, "png", "")):
            webui.run_job(dict(custom_url="https://example.invalid/{z}/{x}/{y}.png",
                               out=out, name="sample", level=18, bbox=bbox,
                               picked_tiles=[[18, 217943, 111372]], **options))
            report = Path(task.out) / "质检报告.json"
            self.assertTrue(report.exists(), task.error)
            return task, json.loads(report.read_text("utf8"))

    def test_change_failure_preserves_main_and_diagnostics(self):
        task, report = self.run_export(balance=True, watermark=True, previous="missing", previous_time="2024")
        self.assertIn("缺少前期瓦片", task.error)
        self.assertEqual((report["width"], report["height"]), (256, 256))
        self.assertEqual(report["main_status"], "completed")
        self.assertEqual(report["change_status"], "failed")
        self.assertIn("watermark", report)
        self.assertTrue(report["balance_skipped"])
        self.assertIn("sample.tif", report["main_files"])

    def test_cancel_during_jpeg_save(self):
        save = Image.Image.save
        def cancel(image, target, *args, **kwargs):
            save(image, target, *args, **kwargs)
            if isinstance(target, Path) and target.name == "sample.jpg":
                webui.TASK.cancel.set()
        with patch.object(Image.Image, "save", cancel):
            task, report = self.run_export(format="jpg")
        self.assertTrue(task.cancelled, task.error)
        self.assertEqual(report["main_status"], "cancelled")
