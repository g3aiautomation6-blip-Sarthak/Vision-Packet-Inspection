"""Minimal real-browser driver for UI tests: headless Microsoft Edge (or Chrome) controlled through the Chrome DevTools
Protocol over a local websocket. No Selenium / Playwright needed (not installed on the target PC, no internet).

Real browser, real JavaScript, real mouse events (Input.dispatchMouseEvent) - used for the annotation canvas test and
for checking that every page loads without JavaScript errors.
"""
import atexit
import base64
import itertools
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request

CANDIDATES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def find_browser():
    return next((c for c in CANDIDATES if os.path.exists(c)), None)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Browser:
    def __init__(self, width=1500, height=950, extra_args=(), headless=True):
        """extra_args e.g. ("--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream") for a synthetic
        camera with permission granted; only the second one = the REAL camera, permission granted."""
        from websockets.sync.client import connect
        exe = find_browser()
        if exe is None:
            raise RuntimeError("no Edge / Chrome found")
        self.port = free_port()
        self.profile = tempfile.mkdtemp(prefix="vp_browser_")
        atexit.register(self.close)                          # also when a test fails before closing it
        mode = ["--headless=new"] if headless else ["--window-position=-2400,0"]    # off-screen real window
        self.proc = subprocess.Popen([exe, *mode, f"--remote-debugging-port={self.port}",
                                      "--remote-allow-origins=*", f"--user-data-dir={self.profile}", "--no-first-run",
                                      "--no-default-browser-check", "--disable-gpu", "--disable-extensions",
                                      f"--window-size={width},{height}", *extra_args, "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        for _ in range(100):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=1).read())
                page = next((t for t in tabs if t.get("type") == "page"), None)
                if page:
                    ws_url = page["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ws_url:
            self.close()
            raise RuntimeError("browser did not start")
        self.ws = connect(ws_url, max_size=None, open_timeout=10)
        self._ids = itertools.count(1)
        self.events, self.errors, self.dialogs = [], [], []
        for m in ("Page.enable", "Runtime.enable", "Log.enable"):
            self.call(m)
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    # ---------------------------------------------------------------- protocol
    def _handle_event(self, msg):
        m = msg.get("method")
        if m == "Page.javascriptDialogOpening":            # confirm() / beforeunload: answer like a user clicking OK
            self.dialogs.append(msg["params"].get("message", "") or msg["params"].get("type"))
            self.ws.send(json.dumps({"id": next(self._ids), "method": "Page.handleJavaScriptDialog",
                                     "params": {"accept": True}}))
        elif m == "Runtime.exceptionThrown":
            d = msg["params"]["exceptionDetails"]
            self.errors.append("exception: " + (d.get("exception", {}).get("description") or d.get("text", "")))
        elif m == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error":
            self.errors.append("console.error: " + " ".join(str(a.get("value", a.get("description", "")))
                                                            for a in msg["params"]["args"]))
        elif m == "Log.entryAdded" and msg["params"]["entry"]["level"] == "error":
            e = msg["params"]["entry"]
            self.errors.append(f"log: {e.get('text')} {e.get('url', '')}")
        self.events.append(msg)

    def call(self, method, timeout=60, **params):
        i = next(self._ids)
        self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        end = time.time() + timeout
        while time.time() < end:
            msg = json.loads(self.ws.recv(timeout=max(0.1, end - time.time())))
            if msg.get("id") == i:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self._handle_event(msg)
        raise TimeoutError(method)

    def pump(self, seconds=0.2):
        end = time.time() + seconds
        while time.time() < end:
            try:
                self._handle_event(json.loads(self.ws.recv(timeout=max(0.01, end - time.time()))))
            except TimeoutError:
                break

    # ---------------------------------------------------------------- high level
    def goto(self, url, wait=None, timeout=30):
        self.events.clear()
        self.call("Page.navigate", url=url)
        end = time.time() + timeout
        while time.time() < end and not any(e.get("method") == "Page.loadEventFired" for e in self.events):
            self.pump(0.1)
        if wait:
            self.wait(wait, timeout)

    def eval(self, expr, timeout=60):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, timeout=timeout * 1000)
        if r.get("exceptionDetails"):
            raise RuntimeError(f"JS error: {r['exceptionDetails'].get('exception', {}).get('description') or r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    def wait(self, expr, timeout=30, interval=0.2):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            try:
                last = self.eval(f"!!({expr})")
                if last:
                    return True
            except RuntimeError:
                pass
            self.pump(interval)
        raise TimeoutError(f"condition not met within {timeout}s: {expr}")

    def click(self, selector):
        self.eval(f"(() => {{ const el = document.querySelector({json.dumps(selector)}); if (!el) throw new Error('no element ' + {json.dumps(selector)}); el.click(); return true; }})()")

    def rect(self, selector):
        return self.eval(f"(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return {{x: r.x, y: r.y, w: r.width, h: r.height}}; }})()")

    def mouse(self, kind, x, y, buttons=1, button="left"):
        self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button=button if kind != "mouseMoved" else "none",
                  buttons=buttons if kind != "mouseReleased" else 0, clickCount=1)

    def drag(self, x1, y1, x2, y2, steps=8):
        self.mouse("mouseMoved", x1, y1, buttons=0)
        self.call("Input.dispatchMouseEvent", type="mousePressed", x=x1, y=y1, button="left", buttons=1, clickCount=1)
        for k in range(1, steps + 1):
            self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x1 + (x2 - x1) * k / steps,
                      y=y1 + (y2 - y1) * k / steps, button="left", buttons=1)
        self.call("Input.dispatchMouseEvent", type="mouseReleased", x=x2, y=y2, button="left", buttons=0, clickCount=1)

    def key(self, key, code=None, vk=None, modifiers=0):
        params = {"key": key, "code": code or key, "modifiers": modifiers}
        if vk:
            params["windowsVirtualKeyCode"] = vk
        self.call("Input.dispatchKeyEvent", type="keyDown", **params)
        self.call("Input.dispatchKeyEvent", type="keyUp", **params)

    def set_files(self, selector, paths):
        """Give real local files to an <input type=file> (as the user's file picker would); fires 'change'."""
        root = self.call("DOM.getDocument", depth=-1, pierce=True)["root"]["nodeId"]
        node = self.call("DOM.querySelector", nodeId=root, selector=selector)["nodeId"]
        if not node:
            raise RuntimeError(f"no element {selector}")
        self.call("DOM.setFileInputFiles", files=[str(p) for p in paths], nodeId=node)

    def screenshot(self, path):
        data = self.call("Page.captureScreenshot", format="png")["data"]
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(data))

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.ws.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            pass
        _kill_profile(self.profile)
        shutil.rmtree(self.profile, ignore_errors=True)


def _kill_profile(profile):
    """Every browser process started with THIS temporary profile. On Windows the launched msedge.exe hands over to
    other processes (browser, GPU, renderers), so terminating the launcher alone left whole instances running."""
    try:
        import psutil
    except ImportError:
        return
    mine = []
    for p in psutil.process_iter(["cmdline"]):
        try:
            if any(profile in a for a in (p.info["cmdline"] or [])):
                mine.append(p)
        except (psutil.Error, TypeError):
            pass
    for p in mine:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(mine, timeout=10)
