"""Local HTTP integration checks. No external tile service is required."""
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from wmtsdl import capabilities, downloader, grid, webui
from wmtsdl.custom import custom_source


XML = b"""<Capabilities><Contents>
<Layer><Identifier>town</Identifier><Format>image/png</Format>
<WGS84BoundingBox><LowerCorner>119 25</LowerCorner><UpperCorner>120 27</UpperCorner></WGS84BoundingBox>
<TileMatrixSetLink><TileMatrixSet>web</TileMatrixSet></TileMatrixSetLink></Layer>
<TileMatrixSet><Identifier>web</Identifier><SupportedCRS>EPSG:3857</SupportedCRS>
<TileMatrix><Identifier>web:18</Identifier><MatrixWidth>262144</MatrixWidth>
<MatrixHeight>262144</MatrixHeight></TileMatrix></TileMatrixSet>
</Contents></Capabilities>"""


class TileService(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        self.server.calls.append((url.path, query, self.headers))
        if url.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/unexpected")
            self.end_headers()
            return
        if url.path == "/wmts":
            if query.get("token") != ["abc+123"] or query.get("map") != ["a b"]:
                return self.send_error(403)
        elif self.headers.get("Authorization") != "Bearer demo":
            return self.send_error(401)
        caps = query.get("REQUEST") == ["GetCapabilities"]
        if not caps and self.server.empty:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/xml" if caps else "image/png")
        self.end_headers()
        self.wfile.write(XML if caps else self.server.tile)


def local_service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), TileService)
    server.calls = []
    server.empty = False
    data = io.BytesIO()
    Image.linear_gradient("L").convert("RGB").save(data, "PNG")
    server.tile = data.getvalue()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class CustomTests(unittest.TestCase):
    def setUp(self):
        self.server = local_service()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        self.handler = object.__new__(webui.Handler)
        self.handler.send_json = Mock()
        self.handler._send = Mock()
        self.config = dict(custom_url=self.url + "/wmts?map=a%20b&request=GetCapabilities&SERVICE=WMTS",
                           tk_param="token", tk="abc+123")
        env = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        env.start()
        self.addCleanup(env.stop)

    def test_probe_preview_estimate_export(self):
        self.handler.api_probe(self.config)
        info = self.handler.send_json.call_args.args[0]
        self.assertEqual(info["usable"], [18])
        self.assertEqual(info["center"], [119.5, 26.0])
        self.assertEqual(info["bounds"], [119, 25, 120, 27])
        x, y = grid.Grid(grid.MERC, 18).tile_of(*info["center"])
        self.handler.api_maptile(dict(self.config, x=x, y=y, z=18))
        self.assertEqual(self.handler._send.call_args.args[:2], (200, self.server.tile))
        bbox = list(grid.Grid(grid.MERC, 18).tile_bounds(x, y))
        job = dict(self.config, name="demo", bbox=bbox, level=18, picked_tiles=[[18, x, y]], format="tiff")
        self.handler.api_estimate(job)
        self.assertEqual(self.handler.send_json.call_args.args[0]["tiles"], 1)
        task = webui.Task()
        with tempfile.TemporaryDirectory() as out, patch.object(webui, "TASK", task), \
                patch.object(webui, "RUN_LOCK", threading.Lock()):
            webui.run_job(dict(job, out=out))
            self.assertFalse(task.error)
            report = (Path(task.out) / "质检报告.json").read_text("utf8")
            self.assertNotIn(self.config["tk"], report)
            self.assertEqual(json.loads(report)["width"], 256)
            self.assertTrue(list(Path(task.out).glob("*.tif")))
        self.assertGreaterEqual(len(self.server.calls), 4)
        for _, query, _ in self.server.calls:
            self.assertNotIn("tk", query)
            self.assertNotIn("request", query)
            if query["REQUEST"] == ["GetTile"]:
                self.assertEqual(query["TILEMATRIX"], ["web:18"])
                self.assertEqual(query["TILEROW"], [str(y)])
                self.assertEqual(query["TILECOL"], [str(x)])

    def test_regional_gap_and_credentials(self):
        self.server.empty = True
        self.handler.api_probe(self.config)
        self.assertEqual(self.handler.send_json.call_args.args[0]["usable"], [18])
        with self.assertRaisesRegex(ValueError, "403"):
            self.handler.api_probe(dict(self.config, tk_param="key"))
        self.assertIsNone(capabilities.parse_capabilities(XML.replace(b"119 25", b"invalid")).wgs84_bbox)

    def test_header_and_xyz_aliases(self):
        body = dict(custom_url=self.url + "/tile/{level}/{row}/{col}", tk="demo", tk_param="@bearer")
        self.handler.api_maptile(dict(body, z=4, x=3, y=2))
        self.assertEqual(self.handler._send.call_args.args[0], 200)
        self.assertEqual(self.server.calls[-1][:2], ("/tile/4/2/3", {}))
        self.handler.api_maptile(dict(body, z=4, x=3, y=2, tk_param="@api-key"))
        self.assertEqual(self.handler._send.call_args.args[0], 404)
        self.assertEqual(self.server.calls[-1][2]["X-API-Key"], "demo")
        self.assertEqual(self.server.calls[-1][1], {})
        with self.assertRaisesRegex(ValueError, "重定向"):
            capabilities.fetch_capabilities(self.url + "/redirect", tk_param="@api-key", tk="demo")
        self.assertEqual(self.server.calls[-1][0], "/redirect")

    def test_template_and_anonymous(self):
        with self.assertRaises(ValueError):
            custom_source(self.url + "/tile/{z}/{y}")
        with self.assertRaises(ValueError):
            custom_source(self.url + "/{z}/{x}/{y}?token={tk}", "@bearer")
        p, ds = custom_source(self.url + "/tiles/{z}/{x}/{-y}?token={tk}")
        with patch.dict(os.environ, {"WMTSDL_TK": "unrelated"}):
            self.assertEqual(webui.resolve_tk(p), "")
        client = downloader.Downloader(ds["url"], "", "", "", "")
        actual = client._xyz_url(ds["url"], 3, 2, 4, "a&b")
        self.assertEqual(actual, self.url + "/tiles/3/4/5?token=a%26b")
