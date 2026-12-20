"""Loopback read-only viewer, restricted to completed runs. Supports HTML5 byte ranges."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import unquote,urlsplit,quote
from pathlib import Path
import sys,re,mimetypes
ROOT=Path(__file__).resolve().parents[1]/'output'
class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):self.do_GET(False)
    def do_GET(self,send=True):
        url=unquote(urlsplit(self.path).path)
        if url=='/':
            choices=sorted(ROOT.glob('*/index.html'),reverse=True)
            if not choices:return self.send_error(404)
            self.send_response(302);self.send_header('Location','/'+quote(choices[0].parent.name)+'/');self.end_headers();return
        if url.endswith('/'):url+='index.html'
        try:
            p=(ROOT/url.lstrip('/')).resolve()
            rel=p.relative_to(ROOT)
            if len(rel.parts)<2 or not (ROOT/rel.parts[0]/'index.html').is_file() or not p.is_file() or ':' in url:raise ValueError
            size=p.stat().st_size
        except (OSError,ValueError):return self.send_error(404)
        ran=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        start=int(ran[1]) if ran else 0
        end=min(size-1,int(ran[2])) if ran and ran[2] else size-1
        if start>end:return self.send_error(416)
        self.send_response(206 if ran else 200)
        if ran:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Accept-Ranges','bytes')
        mime={'.md':'text/plain; charset=utf-8','.js':'text/javascript','.css':'text/css','.mp4':'video/mp4'}.get(p.suffix,mimetypes.guess_type(str(p))[0] or 'application/octet-stream')
        self.send_header('Content-Type',mime);self.send_header('Content-Length',str(end-start+1))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        if not send:return
        with p.open('rb') as f:
            f.seek(start)
            try:
                while start<=end:
                    buf=f.read(min(262144,end-start+1))
                    if not buf:break
                    self.wfile.write(buf);start+=len(buf)
            except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):pass
    def log_message(self,*args):pass
if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
