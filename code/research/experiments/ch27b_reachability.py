"""Chapter 27b's TCP checker against a controlled loopback HTTP application."""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import socket
import threading
from rt4_common import ROOT, cli, finish, run

class Handler(BaseHTTPRequestHandler):
    status = 503
    def do_GET(self):
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(b'rt4\n')
    def log_message(self, *_):
        pass

def main(argv=None):
    args = cli('27b', argv)
    rows = []
    with HTTPServer(('127.0.0.1', 0), Handler) as server, socket.socket() as closed:
        closed.bind(('127.0.0.1', 0))  # Reserve but do not listen: deterministic negative control.
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval':.01}, daemon=True)
        thread.start()
        try:
            targets = [f'127.0.0.1:{port}', f'127.0.0.1:{closed.getsockname()[1]}']
            check = run(['bash', ROOT/'code/nvidia/net_check.sh', *targets], timeout=7)
            (args.out/'net_check.txt').write_text(check.stdout)
            assert f'{targets[0]}: TCP reachable' in check.stdout
            assert f'{targets[1]}: TCP unavailable' in check.stdout
            for status in [503, 200]:
                Handler.status = status
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                conn.request('GET', '/')
                response = conn.getresponse()
                body = response.read()
                conn.close()
                rows.append(dict(tcp=True, http=response.status, body_bytes=len(body)))
        finally:
            server.shutdown()
            thread.join(timeout=1)
    rows.append(dict(tcp=False, http=None, body_bytes=0))
    output = 'arm TCP HTTP body_bytes\n' + ''.join(
        f"{label} {r['tcp']} {r['http']} {r['body_bytes']}\n"
        for label, r in zip(['unhealthy', 'healthy', 'no_listener'], rows))
    return finish(args, '27b', rows, output, ['code/nvidia/net_check.sh'])

if __name__ == '__main__':
    main()
