"""Station camera (the backend opens the camera itself) on Windows and on Linux / Raspberry Pi.

Backends (platform_config.yaml -> camera.backend):
  auto       Windows: DirectShow.  Linux: Raspberry Pi camera modules (CSI ribbon) first, then USB cameras.
  dshow      Windows DirectShow (USB camera)
  v4l2       Linux V4L2: USB (UVC) cameras, found by their driver - a Pi 5 has ~30 /dev/video* nodes of its own
             (rp1-cfe, pispbe) that are NOT cameras, so "/dev/video0" is often the wrong device there
  picamera2  Raspberry Pi camera module through libcamera's Python binding (apt: python3-picamera2)
  rpicam     Raspberry Pi camera module through the rpicam-vid program (raw YUV over a pipe): no Python binding
             needed - used when picamera2 cannot be imported (e.g. a venv whose numpy differs from the system one)

Camera index on Linux (auto): the Pi camera modules come first (0, 1), then the USB cameras.

Every backend returns an object with the cv2.VideoCapture methods the platform uses (isOpened, read, set, get,
release), delivering BGR frames, so the inspection code does not care which camera it reads.
"""
import glob
import os
import shutil
import subprocess
import sys
import threading

SETTINGS = {"backend": "auto", "source": "auto"}
BACKENDS = ("auto", "dshow", "v4l2", "picamera2", "rpicam")
IS_LINUX = sys.platform.startswith("linux")
IS_WINDOWS = os.name == "nt"
_CACHE = {}


def configure(cam_cfg):
    """Called once at start with the `camera:` section of the configuration."""
    cam_cfg = cam_cfg or {}
    b = str(cam_cfg.get("backend") or "auto").lower()
    SETTINGS["backend"] = b if b in BACKENDS else "auto"
    s = str(cam_cfg.get("source") or "auto").lower()
    SETTINGS["source"] = s if s in ("auto", "browser", "station") else "auto"
    _CACHE.clear()


def is_raspberry_pi():
    try:
        with open("/proc/device-tree/model", "rb") as f:
            return b"raspberry pi" in f.read().lower()
    except OSError:
        return False


def live_camera_source():
    """Who opens the live camera: 'browser' (getUserMedia in the page) or 'station' (this backend).
    auto: Windows keeps the browser camera (endpoint protection there gives python only black frames); Linux / the
    Raspberry Pi uses the station camera (the Pi camera module is not visible to the browser at all)."""
    s = SETTINGS["source"]
    if s != "auto":
        return s
    return "station" if IS_LINUX else "browser"


# ------------------------------------------------------------------ discovery (Linux)
def _picamera2_ok():
    if "picamera2" not in _CACHE:
        try:
            from picamera2 import Picamera2
            _CACHE["picamera2"] = len(Picamera2.global_camera_info())
        except Exception:  # noqa: BLE001 - not installed / numpy ABI mismatch / no libcamera
            _CACHE["picamera2"] = None
    return _CACHE["picamera2"]


def _rpicam_exe():
    return shutil.which("rpicam-vid") or shutil.which("libcamera-vid")


def _rpicam_count():
    if "rpicam" not in _CACHE:
        n = 0
        exe = shutil.which("rpicam-hello") or shutil.which("libcamera-hello")
        if exe and _rpicam_exe():
            try:
                out = subprocess.run([exe, "--list-cameras"], capture_output=True, text=True, timeout=8)
                txt = (out.stdout or "") + (out.stderr or "")
                n = sum(1 for ln in txt.splitlines() if ln.strip()[:1].isdigit() and " : " in ln)
            except Exception:  # noqa: BLE001
                n = 0
        _CACHE["rpicam"] = n
    return _CACHE["rpicam"]


def csi_cameras():
    """(count, backend) of the Raspberry Pi camera modules."""
    n = _picamera2_ok()
    if n:
        return n, "picamera2"
    n = _rpicam_count()
    return (n, "rpicam") if n else (0, None)


def usb_cameras():
    """/dev/videoN paths of the USB (UVC) cameras' picture nodes, in order (metadata nodes and the Pi's own
    ISP / CSI-receiver nodes are skipped)."""
    found = []
    for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1] or 0)):
        try:
            drv = os.path.basename(os.path.realpath(os.path.join(d, "device", "driver")))
            idx = open(os.path.join(d, "index")).read().strip() if os.path.exists(os.path.join(d, "index")) else "0"
        except OSError:
            continue
        if drv == "uvcvideo" and idx == "0":
            found.append("/dev/" + os.path.basename(d))
    return found


def resolve(idx):
    """camera index -> (backend, what to open: index / device path)."""
    b = SETTINGS["backend"]
    if IS_WINDOWS:
        return ("dshow" if b in ("auto", "dshow") else b), idx
    if not IS_LINUX:
        return "any", idx
    if b in ("picamera2", "rpicam"):
        return b, idx
    n_csi, csi_backend = csi_cameras() if b == "auto" else (0, None)
    if idx < n_csi:
        return csi_backend, idx
    usb = usb_cameras()
    k = idx - n_csi
    return "v4l2", (usb[k] if 0 <= k < len(usb) else idx)      # no UVC camera listed: plain /dev/video<idx>


def backend_for(idx):
    return resolve(idx)[0]


def describe():
    """What the station sees (Advanced / diagnostics, and `python -m vision_platform.camera`)."""
    n, b = csi_cameras() if IS_LINUX else (0, None)
    return {"platform": sys.platform, "raspberry_pi": is_raspberry_pi(), "backend_setting": SETTINGS["backend"],
            "live_camera_source": live_camera_source(), "pi_camera_modules": n, "pi_camera_backend": b,
            "usb_cameras": usb_cameras() if IS_LINUX else [],
            "picamera2_importable": _picamera2_ok() is not None, "rpicam_vid": _rpicam_exe()}


# ------------------------------------------------------------------ captures
class PiCameraCapture:
    """picamera2 behind the cv2.VideoCapture interface. 'RGB888' in libcamera is B,G,R in memory = OpenCV's BGR."""

    def __init__(self, idx, width, height):
        from picamera2 import Picamera2
        self.cam, self._open = Picamera2(idx), False
        size = (int(width or 1280), int(height or 720))
        conf = self.cam.create_video_configuration(main={"size": size, "format": "RGB888"}, buffer_count=4)
        self.cam.configure(conf)
        self.cam.start()
        self._open = True
        try:                                          # Camera Module 3: continuous autofocus (others: no AF control)
            from libcamera import controls
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        except Exception:  # noqa: BLE001
            pass

    def isOpened(self):  # noqa: N802 - cv2 interface
        return self._open

    def read(self):
        if not self._open:
            return False, None
        try:
            frame = self.cam.capture_array("main")
        except Exception:  # noqa: BLE001 - camera unplugged / stopped
            return False, None
        if frame is not None and frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]
        return frame is not None, frame

    def set(self, *_a):
        return False

    def get(self, _prop):
        return 0

    def release(self):
        if self._open:
            self._open = False
            try:
                self.cam.stop()
            finally:
                self.cam.close()


class RpicamCapture:
    """rpicam-vid writing raw YUV420 frames to a pipe; a reader thread keeps only the NEWEST frame (the AI never works
    on a backlog). Continuous autofocus is rpicam-vid's default on the Camera Module 3."""

    def __init__(self, idx, width, height, fps=30):
        import numpy as np
        self._np = np
        self.w = max(64, int(width or 1280)) // 64 * 64     # rows without padding
        self.h = max(48, int(height or 720)) // 2 * 2
        self.size = self.w * self.h * 3 // 2
        cmd = [_rpicam_exe(), "--camera", str(int(idx)), "-t", "0", "-n", "--codec", "yuv420",
               "--width", str(self.w), "--height", str(self.h), "--framerate", str(int(fps)), "--flush", "-o", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self.err, self._buf, self._seq, self._taken, self._ended = [], None, 0, 0, False
        self._cond = threading.Condition()
        threading.Thread(target=self._read_loop, daemon=True, name="rpicam-read").start()
        threading.Thread(target=self._err_loop, daemon=True, name="rpicam-log").start()

    def _read_loop(self):
        out = self.p.stdout
        while True:
            chunks, need = [], self.size
            while need:
                b = out.read(need)
                if not b:
                    with self._cond:
                        self._ended = True                   # the newest frame stays readable
                        self._cond.notify_all()
                    return
                chunks.append(b)
                need -= len(b)
            with self._cond:
                self._buf, self._seq = b"".join(chunks), self._seq + 1
                self._cond.notify_all()

    def _err_loop(self):
        for ln in iter(self.p.stderr.readline, b""):
            self.err = (self.err + [ln.decode("utf-8", "replace").strip()])[-15:]

    def isOpened(self):  # noqa: N802
        return not self._ended or self._seq != self._taken

    def read(self, timeout=5.0):
        import cv2
        with self._cond:
            if not self._cond.wait_for(lambda: self._ended or self._seq != self._taken, timeout):
                return False, None
            if self._seq == self._taken:                     # ended and nothing new
                return False, None
            buf, self._taken = self._buf, self._seq
        yuv = self._np.frombuffer(buf, self._np.uint8).reshape(self.h * 3 // 2, self.w)
        return True, cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

    def last_error(self):
        return " | ".join(x for x in self.err[-4:] if x)

    def set(self, *_a):
        return False

    def get(self, _prop):
        return 0

    def release(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.kill()


def open_capture(idx, width=1280, height=720):
    """-> (capture, backend name). The capture may not be opened (isOpened() False): the caller reports it."""
    import cv2
    backend, target = resolve(idx)
    if backend == "picamera2":
        return PiCameraCapture(target, width, height), backend
    if backend == "rpicam":
        if not _rpicam_exe():
            raise RuntimeError("rpicam-vid is not installed (sudo apt install rpicam-apps)")
        return RpicamCapture(target, width, height), backend
    if backend == "dshow":
        cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
    elif backend == "v4l2":
        cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
        if not cap.isOpened():                        # some builds have no V4L2 backend: let OpenCV choose
            cap.release()
            cap = cv2.VideoCapture(target)
    else:
        cap = cv2.VideoCapture(target)
    if cap.isOpened() and width and height:           # default is 640x480 unless asked: same picture as the browser
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if backend == "v4l2":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # newest frame, not a queue of old ones
    return cap, (f"v4l2 {target}" if backend == "v4l2" else backend)


def help_text(backend):
    """What the operator / technician checks when the camera does not open."""
    backend = (backend or "").split()[0]
    if backend in ("picamera2", "rpicam"):
        return ("check the ribbon cable (power off before plugging it) and run 'rpicam-hello --list-cameras'; close "
                "any other program using the camera (rpicam-*, another platform instance)")
    if backend == "v4l2":
        return ("no USB camera found or it cannot be opened: check the cable, run 'v4l2-ctl --list-devices'; the user "
                "must be in the 'video' group (sudo usermod -aG video $USER, then log in again). For the Pi camera "
                "module: sudo apt install rpicam-apps python3-picamera2")
    return "another program (another browser tab, Teams, the Camera app) may hold it, or its privacy shutter is closed"


if __name__ == "__main__":                             # python -m vision_platform.camera [index]  -> test on the Pi
    import json
    import time
    print(json.dumps(describe(), indent=2))
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap, b = open_capture(i)
    print(f"camera {i}: backend {b}, opened={cap.isOpened()}")
    t0, n, f = time.monotonic(), 0, None
    while time.monotonic() - t0 < 3 and cap.isOpened():
        ok, fr = cap.read()
        if ok:
            n, f = n + 1, fr
    cap.release()
    if f is None:
        print("NO FRAMES -", help_text(b))
        sys.exit(1)
    import cv2
    cv2.imwrite("camera_test.jpg", f)
    print(f"{n} frames in 3 s ({n / 3:.1f} fps), {f.shape[1]}x{f.shape[0]}, mean {f.mean():.0f} -> camera_test.jpg")
