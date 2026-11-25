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

from vision_platform.exit_codes import ALREADY_RUNNING, CONFIG_INVALID, OK


def already_running(port, host="127.0.0.1"):
    """True when something already accepts connections on the port (Windows lets a second server bind the same port
    with SO_REUSEADDR, so binding is not a reliable test)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, int(port))) == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7880)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    url = f"http://127.0.0.1:{a.port}/"
    if already_running(a.port):                         # one platform per port: a second server would take over the
        print(f"Vision Platform is already running: {url}", flush=True)   # port on Windows and fight the first one
        if not a.no_browser:
            webbrowser.open(url)
        return ALREADY_RUNNING                          # this process started nothing: never 0 (exit_codes.py)
    from vision_platform.config import ConfigError
    from vision_platform.web import create_app, shutdown, start_run_driver
    try:
        app = create_app()
    except ConfigError as e:
        print(f"CONFIGURATION ERROR: {e}", flush=True)
        return CONFIG_INVALID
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
    return OK                                           # served until a clean stop (Ctrl+C)


if __name__ == "__main__":
    sys.exit(main())
