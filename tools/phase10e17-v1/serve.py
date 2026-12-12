"""Loopback review service. Only metadata drafts can be written."""
import argparse
import html
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from projects import DRAFTS, E15, HERE, ROOT, identity, latest, load_projects, save, validate

SPEC = ROOT / 'reports/phase10e15-v1/seven-category-annotation-spec.md'


class Handler(BaseHTTPRequestHandler):
    def local(self):
        allowed = [f'{name}:{self.server.server_port}' for name in ('localhost', '127.0.0.1')]
        return self.headers.get('Host') in allowed

    def emit(self, status, data, mime='application/json'):
        if mime == 'application/json':
            data = json.dumps(data, allow_nan=False).encode()
        elif isinstance(data, str):
            data = data.encode()
        self.send_response(status)
        for key, value in {
                'Content-Type': mime, 'Content-Length': str(len(data)), 'Cache-Control': 'no-store',
                'Referrer-Policy': 'no-referrer', 'X-Content-Type-Options': 'nosniff',
                'Content-Security-Policy': "default-src 'none'; script-src 'self'; img-src 'self' blob:; "
                    "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        }.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.local():
            return self.emit(403, 'Loopback required')
        path = urlsplit(self.path).path
        projects = self.server.projects
        if path == '/':
            links = ''.join(f'<li><a href="/review/{key}"><img width="220" alt="" src="/preview/{key}"><br>'
                            f'{html.escape(p["title"])}</a></li>' for key, p in projects.items() if p.get('preview'))
            return self.emit(200, '<!doctype html><meta charset=utf-8><title>Modern-room review</title>'
                             '<main style="max-width:50rem;margin:3rem auto;font:18px system-ui"><h1>Modern-room review</h1>'
                             '<p>Open a photograph to inspect its source and annotate visible furniture.</p><ul>' +
                             links + '</ul><p><a href="/creator">Creator photograph intake</a></p></main>', 'text/html; charset=utf-8')
        if path in ('/creator', '/intake.html') or path.removeprefix('/review/') in projects and path.startswith('/review/'):
            markup = (E15 / 'intake.html').read_text().replace('</html>', '<script src="/review.js" defer></script></html>')
            return self.emit(200, markup, 'text/html; charset=utf-8')
        if path == '/slots':
            return self.emit(200, json.loads((HERE / 'slots.json').read_bytes()))
        files = {'/review.js': (HERE / 'review.js', 'text/javascript'), '/intake.js': (E15 / 'intake.js', 'text/javascript'),
                 '/taxonomy': (SPEC, 'text/plain; charset=utf-8')}
        if path in files:
            file, mime = files[path]
            return self.emit(200, file.read_bytes(), mime)
        for key, p in projects.items():
            if path == '/preview/' + key and p.get('preview'):
                return self.emit(200, p['preview'].read_bytes(), 'image/jpeg')
            if path == '/photo/' + key:
                return self.emit(200, p['file'].read_bytes(), 'image/png' if p['file'].suffix == '.png' else 'image/jpeg')
            if path == '/project/' + key:
                draft = latest(self.server.store / key)
                if draft is not None:
                    validate(p, draft)
                return self.emit(200, dict(identity=identity(p), title=p['title'], rights=p['rights'],
                                           observations=p['observations'], draft=draft))
        self.emit(404, 'Unknown route')

    def do_POST(self):
        host = self.headers.get('Host')
        if not self.local() or self.headers.get('Origin') != 'http://' + host:
            return self.emit(403, 'Same-origin loopback request required')
        key = self.path.removeprefix('/draft/')
        if self.path != '/draft/' + key or key not in self.server.projects:
            return self.emit(404, 'No such draft operation')
        if self.headers.get('Content-Type') != 'application/json' or self.headers.get('Transfer-Encoding'):
            return self.emit(415, 'Draft JSON required')
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 1024 * 1024:
                return self.emit(413, 'Draft size outside limit')
            draft = json.loads(self.rfile.read(size))
            revision = save(self.server.store / key, self.server.projects[key], draft)
        except FileExistsError:
            return self.emit(409, 'Concurrent draft revision. Reload before editing.')
        except (ValueError, RecursionError) as error:
            return self.emit(400, str(error))
        self.emit(201, {'revision': revision, 'active': False})

    def log_message(self, *args):
        pass


def server(port, projects, store):
    http = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    http.projects, http.store = projects, store
    return http


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8785)
    args = parser.parse_args()
    os.umask(0o077)
    with server(args.port, load_projects(), DRAFTS) as http:
        print(f'Modern-room review at http://localhost:{http.server_port}/', flush=True)
        http.serve_forever()
