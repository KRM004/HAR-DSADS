"""Serveur facultatif de consultation DSADS, limité au poste local."""
import argparse
import json
import logging
import mimetypes
import re
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from zipfile import ZipFile

import joblib
import numpy as np

from src.dashboard import encode_windows, index_archive
from src.data import verify
from src.utils import ROOT, load_config

ASSETS = {
    "/": "observation.html",
    **{f"/interface/{name}": f"interface/{name}"
       for name in ("style.css", "app.js", "data.js", "imu.png")},
}


def serve(open_browser: bool) -> None:
    """Sert uniquement les ressources de l'interface et les fenêtres validées du ZIP."""
    cfg = load_config()
    paths = cfg["paths"]
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    verify(paths["archive"], meta["dataset_sha256"])
    model = joblib.load(paths["model"])
    with ZipFile(paths["archive"]) as archive:
        index = index_archive(archive)
        port = cfg["report"]["dashboard_port"]
        address = f"127.0.0.1:{port}"
        lock = Lock()

        @lru_cache(maxsize=64)
        def observation(key: tuple[int, int, int]) -> bytes:
            with archive.open(index[key]) as stream:
                window = np.loadtxt(stream, dtype=np.float32, delimiter=",")
            return json.dumps(encode_windows(model, window[None])[0], allow_nan=False).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.headers.get("Host") not in (address, f"localhost:{port}"):
                    self.send_error(403)
                    return
                route = self.path.partition("?")[0]
                match = re.fullmatch(r"/segment/([0-9]{1,2})/([0-9])/([0-9]{1,2})", route)
                if route in ASSETS:
                    path = ROOT / ASSETS[route]
                    body = path.read_bytes()
                    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                    if route == "/":
                        body = body.replace(b'data-local="false"', b'data-local="true"')
                elif match and (key := tuple(map(int, match.groups()))) in index:
                    with lock:
                        body = observation(key)
                    mime = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
            logging.warning("KinéLab sur http://%s/ — Ctrl+C pour arrêter", address)
            if open_browser:
                webbrowser.open(f"http://{address}/")
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    serve(not parser.parse_args().no_browser)
