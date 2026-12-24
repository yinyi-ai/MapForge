"""Offline full-pipeline benchmark. Serves a sample raster as a repeating tile grid."""
import os, threading, time, socket, subprocess, json, tempfile, secrets, io, math, sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
from PIL import Image
from wmtsdl import geotiff
Image.MAX_IMAGE_PIXELS=None
img=Image.open(sys.argv[1])
data=[]
for j in range(16):
    for i in range(24):
        b=io.BytesIO()
        img.crop((256*i,256*j,256*(i+1),256*(j+1))).convert('RGB').save(b,'PNG',compress_level=1)
        data.append(b.getvalue())
img.close()
nw,nh=288,108
print('sample',len(data),'mean',sum(map(len,data))//len(data),'planned',nw*nh)
class Tile(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def do_GET(self):
        _,z,x,y=self.path.split('/')
        raw=data[(int(x)+29*int(y))%len(data)]
        self.send_response(200)
        self.send_header('Content-Type','image/png')
        self.send_header('Content-Length',len(raw))
        self.end_headers()
        self.wfile.write(raw)
    def log_message(self,*a):pass
srv=ThreadingHTTPServer(('127.0.0.1',0),Tile)
threading.Thread(target=srv.serve_forever,daemon=True).start()
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
token='b'+secrets.token_urlsafe()
op=build_opener(ProxyHandler({}))
def api(route,body=None):
    req=Request(f'http://127.0.0.1:{port}/api/'+route,data=None if body is None else json.dumps(body).encode(),headers={'X-Token':token,'Content-Type':'application/json'})
    with op.open(req,timeout=6) as r:return json.load(r)
with tempfile.TemporaryDirectory(prefix='MapForge_qa_') as td:
    p=subprocess.Popen([str(Path('../MapForge.exe').resolve()),'--port',str(port),'--no-browser','--token',token],env=dict(os.environ,USERPROFILE=td,HOME=td,NO_PROXY='127.0.0.1,localhost',WMTSDL_TK=''))
    try:
        for i in range(40):
            try:api('status');break
            except OSError:time.sleep(.2)
        level=16
        n=2**level
        def lon(x):return x/n*360-180
        def lat(y):return math.degrees(math.atan(math.sinh(math.pi*(1-2*y/n))))
        x=54000;y=28000
        bbox=[lon(x+.1),lat(y+nh-.1),lon(x+nw-.1),lat(y+.1)]
        config=dict(name='stress',bbox=bbox,out=td,level=level,format='tiff',workers=12,
                    custom_url='http://127.0.0.1:%d/{z}/{x}/{y}'%srv.server_port)
        t=time.monotonic()
        print('launcher',p.pid,'estimate',api('estimate',config))
        print(api('start',config))
        last=0
        while True:
            time.sleep(1)
            v=api('status')
            if time.monotonic()-last>=15 or v['done']:
                print(v['elapsed'],v['stage'],v['cur'],v['total'],v['meta'].get('bytes'),v['error'])
                last=time.monotonic()
            if v['done']:break
        print(v['logs'][-10:],v['meta'].get('quality'))
        assert not v['error']
        f=Path(v['files'][0])
        print('output',f.stat().st_size,geotiff.read_info(f))
        import struct,zlib,hashlib
        with Image.open(f) as im:
            offsets=im.tag_v2[273];sizes=im.tag_v2[279]
            assert im.size==(nw*256,nh*256)
        with f.open('rb') as buf:
            for j in range(nh):
                buf.seek(offsets[j])
                strip=zlib.decompress(buf.read(sizes[j]))
                assert len(strip)==nw*256*256*3
                for i in (0,nw//2,nw-1):
                    tile=Image.open(io.BytesIO(data[(x+i+29*(y+j))%len(data)]))
                    assert Image.frombytes('RGB',(nw*256,256),strip).crop((i*256,0,i*256+256,256)).tobytes()==tile.tobytes()
        assert f.stat().st_size>2**32
        print('PASS all strips, sampled tiles',nh*3)
    finally:
        try:api('quit',{});p.wait(timeout=8)
        finally:srv.shutdown()
