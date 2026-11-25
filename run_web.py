"""Start the Industrial Vision Platform web UI (Flask) on this PC only:

    python run_web.py                 -> http://127.0.0.1:7880  (opens the browser)
    python run_web.py --port 7900 --no-browser

The server binds to 127.0.0.1 (never to the network) and uses Werkzeug's threaded server; it is a single-user,
local-only station. Ctrl+C stops it cleanly (live session closed, background tasks asked to stop; a running
training process keeps its own state on disk and is followed again after the next start).
"""
import argparse
import sys
import threading
import webbrowser

from werkzeug.serving import make_server


def already_running(port, host="127.0.0.1"):
    """True when something already accepts connections on the port (Windows lets a second server bind the same port
    with SO_REUSEADDR, so binding is not a reliable test)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, int(port))) == 0


def same_platform(port):
    """The server on the port is THIS installation (same code folder) - not another program / an older packaged app."""
    import json
    import os
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/identity", timeout=2) as r:
            code = json.loads(r.read().decode("utf-8"))["data"]["code"]
    except Exception:  # noqa: BLE001 - no identity endpoint = another program
        return False
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normcase(os.path.abspath(code)) == os.path.normcase(here)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7880)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    url = f"http://127.0.0.1:{a.port}/"
    if already_running(a.port):                         # one platform per port: a second server would take over the
        if same_platform(a.port):                       # port on Windows and fight the first one
            print(f"Vision Platform is already running: {url}", flush=True)
            if not a.no_browser:
                webbrowser.open(url)
            return 0
        busy = a.port                                   # another program (e.g. an older packaged app) holds the port
        while already_running(a.port):
            a.port += 1
        url = f"http://127.0.0.1:{a.port}/"
        print(f"Port {busy} is used by ANOTHER program (not this platform) - starting on {url} instead.", flush=True)
    from vision_platform.web import create_app, shutdown, start_run_driver
    app = create_app()
    start_run_driver(app)                                  # runs advance without an open browser
    srv = make_server("127.0.0.1", a.port, app, threaded=True)
    print(f"Vision Platform web UI: {url}   (workspace {app.config['VP_PLATFORM'].ws.root})", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("stopping…", flush=True)
        shutdown(app)
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
