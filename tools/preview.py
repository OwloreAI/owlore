"""The site on this computer, with the addresses it has online (/engine, not engine.html): python tools/preview.py [port]"""
import functools, http.server, pathlib, sys
SITE = pathlib.Path(__file__).resolve().parent.parent / 'site'
class Page(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        f = pathlib.Path(super().translate_path(path)); page = f.with_name(f.name + '.html'); return str(page if page.is_file() and not path.split('?')[0].endswith('/') else f)
    def send_error(self, code, *a):
        if code != 404: return super().send_error(code, *a)
        b = (SITE / '404.html').read_bytes(); self.send_response(404); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090; print(f'http://127.0.0.1:{port}', flush=True)
http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(Page, directory=str(SITE))).serve_forever()
