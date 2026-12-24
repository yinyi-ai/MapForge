"""Regression tests for local port ownership, launch URLs and authentication."""
import socket
import threading
import unittest
from http.client import HTTPConnection
from urllib.parse import parse_qs, urlsplit

from wmtsdl import webui


class LaunchTest(unittest.TestCase):
    def test_existing_reusable_listener(self):
        # Simulate a running 2.0 HTTP server, even on Windows where SO_REUSEADDR
        # used to allow different instances to listen on the very same port.
        with socket.socket() as legacy:
            legacy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            legacy.bind(('127.0.0.1', 0))
            legacy.listen()
            used = legacy.getsockname()[1]
            with webui.start_server('127.0.0.1', used) as first:
                with webui.start_server('127.0.0.1', used) as second:
                    self.assertEqual(len({used,first.server_port,second.server_port}),3)
                    with self.assertRaises(OSError):
                        with webui.serve(port=first.server_port):
                            pass

    def test_ephemeral_port_and_login(self):
        with webui.start_server('127.0.0.1', 0) as server:
            address = urlsplit(webui.start_url(server))
            self.assertEqual(address.port,server.server_port)
            self.assertGreater(address.port,0)
            self.assertEqual(parse_qs(address.query)['t'],[webui.TOKEN])
            worker=threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                for path,code in [('/',403),('/?t=stale',403),('/api/status',403),
                                  ('/?'+address.query,200),('/api/status?'+address.query,200)]:
                    client=HTTPConnection(address.hostname,address.port,timeout=4)
                    try:
                        client.request('GET',path)
                        res=client.getresponse()
                        self.assertEqual(res.status,code)
                        data=res.read()
                        if code==403:self.assertNotIn(webui.TOKEN.encode(),data)
                        if path.startswith('/?') and code==200:self.assertIn(b'MapForge',data)
                    finally:
                        client.close()
            finally:
                server.shutdown()
                worker.join()


if __name__=='__main__':
    unittest.main()
