"""
09_serve_site.py - show the results website and keep it up to date while you work.

Leave this running in its own VS Code terminal. It:
  1. saves finished results as a run (run_history.py) and builds the site (08_build_site.py),
  2. serves it at http://localhost:8000 and opens your browser,
  3. watches qc/, models/, predictions/, splits/, runs/ and run_history/ - whenever a
     pipeline script (00-07) or 10_runs.py writes there, it waits until the files stop
     changing, saves the run if it is finished, rebuilds every page, and the open
     browser tab reloads by itself. Older runs stay available in the switcher.

Usage:
    python scripts/09_serve_site.py              (port 8000)
    python scripts/09_serve_site.py --port 8080
Stop it with Ctrl+C.
"""
from pathlib import Path
import argparse
import functools
import importlib.util
import os
import sys
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C

spec = importlib.util.spec_from_file_location("build_site", Path(__file__).with_name("08_build_site.py"))
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)

WATCH = [C.QC_DIR, C.MODELS_DIR, C.PRED_DIR, C.SPLITS_DIR, site.RUNS_DIR, site.H.HIST_DIR]
QUIET_SECONDS = 4          # rebuild only after outputs stop changing for this long
POLL_SECONDS = 2


def signature():
    """(number of files, newest modification time) over the watched folders."""
    n, newest = 0, 0.0
    for d in WATCH:
        if not d.exists():
            continue
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    t = os.stat(os.path.join(root, f)).st_mtime
                except OSError:
                    continue
                n += 1
                newest = max(newest, t)
    return n, newest


def rebuild(reason: str):
    t0 = time.time()
    try:
        site.build()
        print(f"[{time.strftime('%H:%M:%S')}] site rebuilt ({reason}) in {time.time() - t0:.1f}s")
    except Exception as ex:          # never stop the server because of one bad build
        print(f"[{time.strftime('%H:%M:%S')}] rebuild failed, keeping the previous page: {ex!r}")


def watch_loop(stop: threading.Event):
    last = signature()
    changed_at = None
    while not stop.wait(POLL_SECONDS):
        cur = signature()
        if cur != last:
            last, changed_at = cur, time.time()
        elif changed_at and time.time() - changed_at >= QUIET_SECONDS:
            changed_at = None
            rebuild("new results")


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):     # keep the terminal quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    rebuild("start")
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 functools.partial(Handler, directory=str(site.SITE_DIR)))
    url = f"http://localhost:{args.port}/"
    stop = threading.Event()
    threading.Thread(target=watch_loop, args=(stop,), daemon=True).start()
    print(f"Serving {site.SITE_DIR} at {url}")
    print("Run the pipeline scripts in another terminal; this page updates on its own. Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        print("stopped")


if __name__ == "__main__":
    main()
