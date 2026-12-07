"""Local HTTP server for A1 web-vs-Python parity testing (Subjects 5 and 8 only)."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web_reference import OUTPUT, PROJECT, subject_folder  # noqa: E402

HOST = "127.0.0.1"
PORT = 8766
ALLOWED_SUBJECTS = {5, 8}
CHUNK_SIZE = 1024 * 1024

VIDEO_RE = re.compile(r"^/a1/video/(\d+)\.avi$")
RESULT_RE = re.compile(r"^/a1/result/(\d+)$")
SNAPSHOT_RE = re.compile(r"^/a1/snapshot/([A-Za-z0-9_-]+)\.png$")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class A1Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PROJECT), **kwargs)

    def _video_path(self, subject_str: str) -> Path | None:
        subject = int(subject_str)
        if subject not in ALLOWED_SUBJECTS:
            self.send_error(403, f"Subject {subject} is not allowed in A1")
            return None
        path = subject_folder(subject) / "vid.avi"
        if not path.is_file():
            self.send_error(404, f"Missing video for subject {subject}")
            return None
        return path

    def _send_video(self, send_body: bool) -> None:
        match = VIDEO_RE.match(self.path.split("?", 1)[0])
        if not match:
            self.send_error(404, "Not found")
            return
        path = self._video_path(match.group(1))
        if path is None:
            return
        size = path.stat().st_size
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header:
            rm = RANGE_RE.match(range_header.strip())
            if not rm:
                self.send_error(416, "Invalid Range header")
                return
            s_str, e_str = rm.groups()
            if s_str == "" and e_str == "":
                self.send_error(416, "Empty Range")
                return
            if s_str == "":
                suffix = int(e_str)
                start = max(0, size - suffix)
                end = size - 1
            else:
                start = int(s_str)
                end = int(e_str) if e_str else size - 1
            end = min(end, size - 1)
            if start < 0 or start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/x-msvideo")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if not send_body:
            return
        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_HEAD(self) -> None:
        if self.path.startswith("/a1/video/"):
            self._send_video(send_body=False)
        else:
            super().do_HEAD()

    def do_GET(self) -> None:
        if self.path.startswith("/a1/video/"):
            self._send_video(send_body=True)
        else:
            super().do_GET()

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)

        m_res = RESULT_RE.match(clean_path)
        if m_res:
            subject = int(m_res.group(1))
            if subject not in ALLOWED_SUBJECTS:
                self.send_error(403, f"Subject {subject} is not allowed in A1")
                return
            out_path = OUTPUT / "a1" / f"browser_subject{subject}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(body)
            self._send_ok(out_path)
            return

        m_snap = SNAPSHOT_RE.match(clean_path)
        if m_snap:
            name = m_snap.group(1)
            out_path = OUTPUT / "a1" / "anomalies" / f"{name}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(body)
            self._send_ok(out_path)
            return

        self.send_error(404, "Not found")

    def _send_ok(self, path: Path) -> None:
        payload = f'{{"ok": true, "file": "{path.name}"}}'.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), A1Handler)
    print(f"A1 server listening on http://{HOST}:{PORT} (root: {PROJECT})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
